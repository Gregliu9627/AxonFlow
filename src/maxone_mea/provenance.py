from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any


_CACHE_OR_RAW_SUFFIXES = {".dat", ".raw", ".h5", ".hdf5", ".nwb", ".bin"}


def fast_file_hash(
    path: str | Path,
    block_size: int = 1024 * 1024,
    *,
    n_blocks: int = 16,
) -> str:
    """Fingerprint file size plus up to `n_blocks` evenly strided 1 MiB blocks."""
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.blake2b(digest_size=32)
    digest.update(str(size).encode())
    with path.open("rb") as handle:
        if size <= block_size:
            digest.update(handle.read(block_size))
        else:
            max_offset = max(0, size - block_size)
            n_samples = max(2, int(n_blocks))
            offsets = sorted(
                {
                    int(round(i * max_offset / (n_samples - 1)))
                    for i in range(n_samples)
                }
            )
            for off in offsets:
                handle.seek(off)
                digest.update(handle.read(block_size))
    return digest.hexdigest()


def full_sha256(path: str | Path, block_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def package_versions(names: list[str]) -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for name in names:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


# Tables up to this size are bound by a full content hash; larger inputs (raw
# H5, prepared binaries) by size + 16 evenly strided 1 MiB blocks across the file.
FULL_HASH_MAX_BYTES = 64 * 1024 * 1024
_DIRECTORY_HASH_MAX_FILES = 5000


def pipeline_version() -> str:
    from . import __version__

    return __version__


def pipeline_git_commit() -> str | None:
    """Commit of the pipeline's own checkout, never of the caller's directory.

    The analysis is normally launched from a data project; asking git about the
    current working directory would record that project's commit (or nothing)
    as if it were the code version.
    """
    package_dir = Path(__file__).resolve().parent
    try:
        top = subprocess.check_output(
            ["git", "-C", str(package_dir), "rev-parse", "--show-toplevel"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        # Only trust a repository that actually tracks this package.
        subprocess.check_output(
            ["git", "-C", str(package_dir), "ls-files", "--error-unmatch", "__init__.py"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        commit = subprocess.check_output(
            ["git", "-C", top, "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if commit:
            dirty = (
                subprocess.call(
                    ["git", "-C", top, "diff-index", "--quiet", "HEAD", "--"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                != 0
            )
            if dirty:
                commit = f"{commit}-dirty"
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit or None


def input_fingerprint(path: str | Path) -> dict[str, Any]:
    """Content fingerprint of one stage input (file or directory)."""
    path = Path(path)
    if not path.exists():
        return {"kind": "missing"}
    if path.is_file():
        size = path.stat().st_size
        if size <= FULL_HASH_MAX_BYTES:
            return {"kind": "file", "size": size, "sha256": full_sha256(path)}
        return {"kind": "file", "size": size, "fast_blake2b": fast_file_hash(path)}
    digest = hashlib.blake2b(digest_size=32)
    n_files = 0
    total = 0
    for child in sorted(item for item in path.rglob("*") if item.is_file()):
        size = child.stat().st_size
        n_files += 1
        total += size
        digest.update(str(child.relative_to(path)).encode())
        digest.update(str(size).encode())
        if n_files <= _DIRECTORY_HASH_MAX_FILES:
            digest.update(fast_file_hash(child).encode())
    return {
        "kind": "directory",
        "n_files": n_files,
        "size": total,
        "tree_blake2b": digest.hexdigest(),
    }


# CLI command -> the top-level configuration sections that determine its
# output. A stage is out of date when one of these differs from the
# configuration it ran with, even if every input file is unchanged.
STAGE_CONFIG_SECTIONS: dict[str, tuple[str, ...]] = {
    "qc": ("qc", "artifact_scan", "preprocessing", "input"),
    "scan-artifacts": ("artifact_scan", "preprocessing", "events", "input"),
    "drift-audit": ("drift_audit", "artifact_scan", "input"),
    "vendor-mua": ("vendor_mua", "input"),
    "lfp": ("lfp", "artifact_scan", "input"),
    "lfp-pac": ("lfp", "lfp_pac", "artifact_scan", "input"),
    "spike-field": ("lfp", "spike_field", "artifact_scan", "input"),
    "prepare": ("preprocessing", "artifact_scan", "sorting", "input"),
    "sort": ("preprocessing", "artifact_scan", "sorting", "input"),
    "sort-prepared": ("sorting",),
    "compare-sorters": (),
    "postprocess": ("preprocessing", "artifact_scan", "curation", "postprocessing", "waveform_clustering", "input"),
    "export-waveform-review": ("waveform_review", "postprocessing"),
    "apply-waveform-curation": ("waveform_review",),
    "sua-detailed": ("activity_patterns", "waveform_clustering"),
    "summary-figures": ("waveform_clustering",),
    "unit-features": ("features",),
    "network": ("network",),
    "array-waveform-map": ("array_waveform_map", "preprocessing", "postprocessing", "input"),
    "cluster-waveforms-group": ("waveform_clustering",),
    "cluster-baseline-activity": ("features", "baseline_activity_clustering"),
    "cluster-hierarchical-taxonomy": (
        "features",
        "baseline_activity_clustering",
        "hierarchical_taxonomy",
    ),
    "sua-cluster-downstream": ("cluster_downstream", "project"),
    "phenotype-signatures": ("phenotype_signatures", "group", "project"),
    "score-phenotype-signature": ("phenotype_signatures", "group", "project"),
    "group-summary": ("group", "project"),
    "inventory": ("events", "project"),
    "validate": ("events", "project"),
    "split-maxone-slices": ("spatial_split", "events", "project"),
}


def config_fingerprint(command: str, pipeline_config: dict[str, Any]) -> dict[str, str] | None:
    """Per-section hash of the configuration that determines ``command``'s output.

    ``None`` for a command with no declared sections (an unknown command cannot
    be checked and is reported as unverifiable by the caller).
    """
    sections = STAGE_CONFIG_SECTIONS.get(command)
    if sections is None:
        if command.startswith(("recipe:", "playbook:")):
            canonical = json.dumps(
                pipeline_config or {}, sort_keys=True, ensure_ascii=False, default=str
            )
            return {
                "pipeline_config": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
            }
        return None
    result: dict[str, str] = {}
    for section in sections:
        canonical = json.dumps(
            pipeline_config.get(section), sort_keys=True, ensure_ascii=False, default=str
        )
        result[section] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return result


def stale_manifest_config(
    manifest_path: str | Path, pipeline_config: dict[str, Any]
) -> list[dict[str, str]]:
    """Compare the configuration a stage ran with against the current one."""
    manifest_path = Path(manifest_path)
    manifest = read_run_manifest(manifest_path)
    if manifest is None:
        return []  # reported by stale_manifest_inputs
    # These releases fitted an unbounded waveform model and included non-SUA
    # templates in the PCA basis, even with an identical waveform YAML.
    if (manifest.get("command") in {"postprocess", "cluster-waveforms-group"}
            and manifest.get("pipeline_version") in {"1.0.0", "1.0.1", "1.1.0"}):
        return [{"status": "changed", "path": str(manifest_path),
                 "reason": "waveform scaling and PCA fit cohort changed in 1.1.1; rerun this stage"}]
    recorded = manifest.get("config_fingerprint")
    current = config_fingerprint(str(manifest.get("command", "")), pipeline_config)
    if not isinstance(recorded, dict) or current is None:
        return [
            {
                "status": "unverifiable",
                "path": str(manifest_path),
                "reason": "manifest records no configuration fingerprint",
            }
        ]
    stale: list[dict[str, str]] = []
    for section, digest in current.items():
        if recorded.get(section) == digest:
            continue
        # A prepared AP binary written with `centered_masked_then_sorter_native` can
        # legitimately feed BOTH kilosort* (native preprocessing) and comparison/fallback
        # sorters such as mountainsort5 (external AP filtering applied in-process by
        # `run_sorting_from_prepared_binary`). Switching `sorting.primary_sorter` across
        # compatible sorters must therefore not invalidate an otherwise current AP cache.
        if manifest.get("command") == "prepare" and section == "sorting":
            extra = manifest.get("extra") or {}
            sig = str(extra.get("signal_preprocessing", ""))
            target_sorter = str((pipeline_config.get("sorting") or {}).get("primary_sorter", ""))
            wants_native = target_sorter.startswith("kilosort") and bool(
                (pipeline_config.get("preprocessing") or {}).get("kilosort_native_preprocessing", True)
            )
            compatible = (sig == "centered_masked_then_sorter_native") or (
                (not wants_native) and sig == "external_ap_filtered_referenced_masked"
            )
            if compatible:
                continue
        stale.append(
            {
                "status": "changed",
                "path": str(manifest_path),
                "reason": (
                    f"configuration section '{section}' differs from the one the "
                    "stage ran with"
                ),
            }
        )
    return stale


def read_run_manifest(path: str | Path) -> dict[str, Any] | None:
    path = Path(path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def stale_manifest_inputs(manifest_path: str | Path) -> list[dict[str, str]]:
    """Compare a stage's recorded input fingerprints with what is on disk now.

    Returns one record per input that no longer matches:

    - ``unverifiable``: the manifest is absent or records no fingerprints;
    - ``changed``: the input was regenerated or edited after the stage ran.

    An input that has since been removed (a cleaned ``prepared_ap`` cache, a
    raw file on an unmounted disk) cannot have changed under the stage and is
    not reported.
    """
    manifest_path = Path(manifest_path)
    manifest = read_run_manifest(manifest_path)
    if manifest is None:
        return [
            {
                "status": "unverifiable",
                "path": str(manifest_path),
                "reason": "no run manifest",
            }
        ]
    recorded = manifest.get("input_fingerprints")
    if not isinstance(recorded, dict):
        return [
            {
                "status": "unverifiable",
                "path": str(manifest_path),
                "reason": "manifest records no input fingerprints",
            }
        ]
    problems: list[dict[str, str]] = []
    for input_path, expected in recorded.items():
        if not isinstance(expected, dict):
            problems.append(
                {
                    "status": "unverifiable",
                    "path": str(input_path),
                    "reason": "malformed input fingerprint entry",
                }
            )
            continue
        current = input_fingerprint(input_path)
        if current.get("kind") == "missing":
            # Only raw recording files, cleaned binary caches (e.g. recording.dat), and
            # directories may legitimately be absent after a stage completes. Missing
            # tables/configs/manifests (.csv, .parquet, .yaml, .json, .xlsx) are stale.
            suffix = Path(input_path).suffix.lower()
            is_exempt_missing = (
                manifest.get("command") not in {"sua-detailed", "summary-figures"}
                and (expected.get("kind") == "directory" or suffix in _CACHE_OR_RAW_SUFFIXES)
            )
            if is_exempt_missing:
                continue
            problems.append(
                {
                    "status": "changed",
                    "path": str(input_path),
                    "reason": "recorded input file is missing on disk",
                }
            )
            continue
        if current != expected:
            problems.append(
                {
                    "status": "changed",
                    "path": str(input_path),
                    "reason": "content differs from what the stage consumed",
                }
            )
    return problems


def require_current_waveform_group(directory: Path, local_waveforms: Path, config: dict, *,
                                   allow_unreviewed: bool = False) -> None:
    """Validate the group model and its review across every contributing recording."""
    path = directory / "run_manifest.json"
    manifest = read_run_manifest(path) or {}
    inputs = manifest.get("input_fingerprints", {})
    extra = manifest.get("extra", {})
    def stale(reason):
        raise ValueError(f"{path}: {reason}. Rerun cluster-waveforms-group before using its assignments.")

    if manifest.get("command") != "cluster-waveforms-group" or str(local_waveforms.resolve()) not in inputs:
        stale("group manifest does not bind this recording's waveform table")
    if not allow_unreviewed and not extra.get("manual_decisions_bound_to_current_metrics"):
        stale("group assignments have no verified manual review")
    for name, expected in inputs.items():
        if input_fingerprint(name) != expected:
            stale(f"changed or missing input {name}")
    problems = stale_manifest_config(path, config)
    if problems:
        stale(problems[0]["reason"])
    outputs = extra.get("output_fingerprints", {})
    for name in ("global_waveform_cluster_assignments.parquet", "global_waveform_cluster_centers.parquet",
                 "global_waveform_cluster_selection_summary.parquet"):
        if input_fingerprint(directory / name) != outputs.get(name):
            stale(f"changed, missing or unverified output {name}")


def write_run_manifest(
    output_path: str | Path,
    command: str,
    inputs: list[str | Path],
    config: dict[str, Any],
    extra: dict[str, Any] | None = None,
    pipeline_config: dict[str, Any] | None = None,
    metadata_inputs: dict[str, str | Path | None] | None = None,
    report_fields: dict[str, Any] | None = None,
) -> None:
    """Write a stage manifest.

    ``config`` is what the manifest shows. ``pipeline_config`` is the full
    pipeline configuration when ``config`` is a stage-specific digest; it is
    only used to fingerprint the sections that determine the stage's output.
    """
    metadata_paths = {role: str(Path(path).resolve()) for role, path in (metadata_inputs or {}).items()
                      if path is not None}
    resolved_inputs: list[str] = []
    for item in inputs:
        raw_text = str(item)
        if ";" in raw_text:
            for tok in raw_text.split(";"):
                tok = tok.strip()
                if tok:
                    resolved_inputs.append(str(Path(tok).expanduser().resolve()))
        else:
            resolved_inputs.append(str(Path(item).expanduser().resolve()))
    resolved_inputs.extend(path for path in metadata_paths.values() if path not in resolved_inputs)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "pipeline_version": pipeline_version(),
        "inputs": resolved_inputs,
        "metadata_inputs": metadata_paths,
        "stale_upstream_override_requested": "--allow-stale-upstream" in sys.argv,
        "input_fingerprints": {
            item: input_fingerprint(item) for item in dict.fromkeys(resolved_inputs)
        },
        "config": config,
        "config_fingerprint": config_fingerprint(
            command, pipeline_config if pipeline_config is not None else config
        ),
        "git_commit": pipeline_git_commit(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": package_versions(
            [
                "axonflow-mea",
                "axonflow",
                "mea-analysis-pipeline",
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "h5py",
                "spikeinterface",
                "neo",
                "kilosort",
            ]
        ),
        "extra": extra or {},
    }
    if report_fields:
        if payload.keys() & report_fields.keys():
            raise ValueError("Workflow report would overwrite a provenance field")
        payload.update(report_fields)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(output_path.parent),
        prefix=".tmp_manifest_",
        suffix=".json",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            tmp_file.write(serialized)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_name, output_path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
