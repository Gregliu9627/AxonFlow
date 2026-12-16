"""Streamlined, stateful project-level CLI commands for human users (`mea <cmd>`).

Wraps the 22-stage engine and 5 legacy helper scripts into a guided, stateful
workflow bound to a single ``project.yaml`` + ``experiment_sheet.xlsx``:

  mea doctor    -> Check Python, GPU/CUDA, sorters, and free disk vs cache size
  mea init      -> Scan .h5 folder and create pre-filled experiment_sheet.xlsx
  mea precheck  -> Validate sheet, run closed-loop QC + drift audit + LFP, render qc_report.html
  mea upstream  -> Run sorting + postprocessing + export spike_waveform_review.html
  mea status    -> Inspect per-recording stage completion, drift badges, and lock state
  mea resume    -> Apply manual waveform review CSV, compute unit features, freeze bundle_lock.json
  mea analyze   -> Run washin-washout / dose-response / blocker-challenge / cohort-compare in seconds
  mea report    -> Render summary_report.html and auto-filled English methods_draft.md
  mea clean     -> Dry-run-first removal of prepared_ap/recording.dat ONLY after bundle_lock.json
"""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Annotated, Any

import pandas as pd
import typer
import yaml

from .. import __version__
from ..config import bundled_config_path, load_config, resolve_config_path
from ..contracts import read_table
from ..core.bundle import (
    BUNDLE_LOCK_NAME,
    bundle_lock_path,
    freeze_canonical_bundle,
    load_canonical_bundle,
    unit_features_stale_reasons,
)
from ..io import AmbiguousMaxwellSelection, extract_well_rec, inspect_maxwell_h5
from ..paths import (
    AUTOMATIC_METRICS_NAME,
    CURATED_METRICS_NAME,
    ProjectLayout,
    list_recording_ids,
    run_manifest_path,
    safe_name,
)
from ..provenance import full_sha256, stale_manifest_config, stale_manifest_inputs
from ..preprocessing import validate_ap_band
from ..recipes import AVAILABLE_RECIPES, run_standard_recipe
from ..waveform_review import verify_manual_curation_freshness
from .excel_sheet import compile_experiment_sheet, init_experiment_project
from .reports import (
    _discover_recipes_by_freshness,
    _verify_bundle_integrity,
    generate_qc_report_html,
    generate_summary_report_html,
)

HUMAN_PANEL = "Project Workflow Commands (Recommended)"
STATE_FILENAME = "project_state.json"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def resolve_project_context(path: Path, *, sorter_override: str | None = None) -> dict[str, Any]:
    """Resolve either a project folder (with `project.yaml`) or a `derivatives/` folder."""
    target = Path(path).expanduser().resolve()
    proj_yaml = target / "project.yaml"
    state_file = target / STATE_FILENAME
    state_data: dict[str, Any] = {}
    if state_file.is_file():
        try:
            loaded_state = json.loads(state_file.read_text(encoding="utf-8"))
            if isinstance(loaded_state, dict):
                state_data = loaded_state
        except (OSError, ValueError, TypeError):
            state_data = {}
    if proj_yaml.is_file():
        meta = yaml.safe_load(proj_yaml.read_text(encoding="utf-8")) or {}
        deriv = Path(meta.get("derivatives_dir", target / "derivatives")).expanduser()
        if not deriv.is_absolute():
            deriv = (target / deriv).resolve()
        sheet = Path(meta.get("sheet_path", target / "experiment_sheet.xlsx")).expanduser()
        if not sheet.is_absolute():
            sheet = (target / sheet).resolve()
        raw_cfg = meta.get("config_path")
        if raw_cfg:
            cfg = Path(raw_cfg).expanduser()
            if not cfg.is_absolute():
                cfg = (target / cfg).resolve()
            if not cfg.is_file() and (bundled_config_path(cfg.name)).is_file():
                cfg = bundled_config_path(cfg.name)
        else:
            cfg = bundled_config_path("maxwell_pharmacology.yaml")
        resolved_sorter = str(
            sorter_override
            or state_data.get("active_sorter")
            or meta.get("primary_sorter", "kilosort4")
        )
        return {
            "project_dir": target,
            "derivatives_dir": deriv,
            "sheet_path": sheet,
            "config_path": cfg,
            "default_recipe": str(meta.get("default_recipe", "washin-washout")),
            "primary_sorter": resolved_sorter,
            "estimated_cache_gib": float(meta.get("total_estimated_cache_gib", 0.0)),
            "allow_partial_coverage": bool(meta.get("allow_partial_coverage", False)),
            "strict_subject_ids": bool(meta.get("strict_subject_ids", False)),
        }

    # Fallback: `target` is itself a `derivatives/` directory
    return {
        "project_dir": target,
        "derivatives_dir": target,
        "sheet_path": target / "experiment_sheet.xlsx",
        "config_path": bundled_config_path("maxwell_pharmacology.yaml"),
        "default_recipe": "washin-washout",
        "primary_sorter": str(sorter_override or state_data.get("active_sorter") or "kilosort4"),
        "estimated_cache_gib": 0.0,
        "allow_partial_coverage": False,
        "strict_subject_ids": False,
    }


def _resolved_pulses_csv(meta_dir: Path) -> Path | None:
    """Resolve active `pulses.csv` via `protocol_table_manifest.json` so cleared sheets never reuse stale files."""
    manifest_file = meta_dir / "protocol_table_manifest.json"
    if manifest_file.is_file():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        p_val = manifest.get("pulses_csv")
        if not p_val or int(manifest.get("n_pulses", 0)) <= 0:
            return None
        cand = Path(str(p_val))
        return cand if cand.is_file() else None
    fallback = meta_dir / "pulses.csv"
    return fallback if fallback.is_file() else None


def _sheet_needs_recompile(
    sheet_path: Path,
    meta_dir: Path,
    *,
    allow_partial_coverage: bool | None = None,
) -> tuple[bool, str]:
    """Detect whether `experiment_sheet.xlsx` has never been compiled or changed since compilation."""
    if not sheet_path.exists():
        return False, "no_sheet"
    if not (meta_dir / "recordings.csv").is_file() or not (meta_dir / "events.csv").is_file():
        return True, "missing compiled recordings.csv/events.csv"
    manifest_file = meta_dir / "protocol_table_manifest.json"
    if not manifest_file.is_file():
        return True, "missing protocol_table_manifest.json"
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return True, "unreadable protocol_table_manifest.json"
    if (
        allow_partial_coverage is not None
        and bool(manifest.get("allow_partial_coverage", False)) != bool(allow_partial_coverage)
    ):
        return True, (
            f"allow_partial_coverage changed ({bool(manifest.get('allow_partial_coverage', False))} -> "
            f"{bool(allow_partial_coverage)})"
        )
    recorded_sha = manifest.get("source_sheet_sha256")
    if sheet_path.is_file() and recorded_sha:
        current_sha = full_sha256(sheet_path)
        if str(recorded_sha) != current_sha:
            return True, f"{sheet_path.name} modified after last compile ({str(recorded_sha)[:12]} -> {current_sha[:12]})"
    return False, "fresh"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _update_project_state(project_dir: Path, **updates: Any) -> dict[str, Any]:
    state_file = project_dir / STATE_FILENAME
    current = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
    current.update(updates)
    current["updated_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_write_text(state_file, json.dumps(current, indent=2, ensure_ascii=False) + "\n")
    return current


def _py_env() -> dict[str, str]:
    env = os.environ.copy()
    repo = _repo_root()
    src_dir = repo / "src"
    if (repo / "pyproject.toml").is_file() and (src_dir / "maxone_mea" / "__init__.py").is_file():
        src = str(src_dir)
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = src if not existing else f"{src}:{existing}"
    return env


def _run_stage_cmd(
    cmd: list[str],
    *,
    env: dict[str, str],
    stage_label: str,
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd,
            env=env,
            check=True,
            capture_output=capture_output,
            text=capture_output,
        )
    except subprocess.CalledProcessError as exc:
        typer.secho(
            f"[ERROR] Stage {stage_label!r} failed (exit code {exc.returncode}).",
            fg=typer.colors.RED,
            err=True,
        )
        if capture_output and exc.stderr:
            typer.echo(exc.stderr.rstrip(), err=True)
        raise typer.Exit(code=int(exc.returncode) if exc.returncode else 1) from None


def collect_doctor_report(target_dir: Path | None = None) -> dict[str, Any]:
    """Inspect Python packages, PyTorch/CUDA GPU status, sorters, and free disk space."""
    checks: dict[str, Any] = {
        "pipeline_version": __version__,
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "packages": {},
        "cuda_available": False,
        "cuda_device_name": None,
        "installed_sorters": [],
        "disk_check": None,
        "ready_for_qc_and_downstream": True,
        "ready_for_gpu_kilosort": False,
    }
    for pkg in (
        "numpy",
        "scipy",
        "pandas",
        "pyarrow",
        "h5py",
        "sklearn",
        "matplotlib",
        "yaml",
        "typer",
        "numba",
        "networkx",
        "spikeinterface",
        "kilosort",
        "mountainsort5",
        "openpyxl",
    ):
        spec = importlib.util.find_spec(pkg)
        checks["packages"][pkg] = bool(spec is not None)

    core_required = (
        "numpy",
        "scipy",
        "pandas",
        "pyarrow",
        "h5py",
        "sklearn",
        "matplotlib",
        "yaml",
        "typer",
        "numba",
        "networkx",
        "spikeinterface",
    )
    missing_core = [k for k in core_required if not checks["packages"][k]]
    checks["missing_core_packages"] = missing_core
    if missing_core:
        checks["ready_for_qc_and_downstream"] = False

    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            checks["packages"]["torch"] = str(torch.__version__)
            checks["cuda_available"] = bool(torch.cuda.is_available())
            if checks["cuda_available"]:
                checks["cuda_device_name"] = str(torch.cuda.get_device_name(0))
        except Exception as exc:
            checks["packages"]["torch"] = f"error: {exc}"
    else:
        checks["packages"]["torch"] = False

    if checks["packages"]["spikeinterface"]:
        try:
            import spikeinterface.sorters as ss

            checks["installed_sorters"] = list(ss.installed_sorters())
        except Exception:
            checks["installed_sorters"] = []

    checks["ready_for_gpu_kilosort"] = bool(
        checks["cuda_available"] and ("kilosort4" in checks["installed_sorters"] or checks["packages"]["kilosort"])
    )

    probe_dir = Path(target_dir).expanduser().resolve() if target_dir else Path.cwd().resolve()
    est_gib = 0.0
    disk_target = probe_dir
    if (probe_dir / "project.yaml").is_file():
        ctx = resolve_project_context(probe_dir)
        est_gib = ctx["estimated_cache_gib"]
        disk_target = ctx["derivatives_dir"]
    check_anchor = disk_target
    while not check_anchor.exists() and check_anchor != check_anchor.parent:
        check_anchor = check_anchor.parent
    if check_anchor.exists():
        usage = shutil.disk_usage(check_anchor)
        free_gib = usage.free / (1024.0**3)
        checks["disk_check"] = {
            "path": str(check_anchor),
            "free_gib": round(free_gib, 2),
            "estimated_prepared_cache_gib": round(est_gib, 2),
            "sufficient_space": bool(free_gib >= max(2.0, est_gib * 1.25)),
        }
    return checks


def inspect_project_status(project_or_deriv: Path, *, sorter_override: str | None = None) -> dict[str, Any]:
    """Summarize recording-by-recording progress across upstream stages, bundle lock, and recipes."""
    ctx = resolve_project_context(project_or_deriv, sorter_override=sorter_override)
    deriv: Path = ctx["derivatives_dir"]
    sorter: str = ctx["primary_sorter"]
    has_lock, lock_verified, integrity_error = _verify_bundle_integrity(deriv)
    lock_data: dict[str, Any] = {}
    if has_lock:
        try:
            loaded_lock = json.loads(bundle_lock_path(deriv).read_text(encoding="utf-8"))
            if isinstance(loaded_lock, dict):
                lock_data = loaded_lock
        except (OSError, ValueError, TypeError):
            lock_data = {}

    rec_ids = list_recording_ids(deriv)
    if not rec_ids and (deriv / "metadata" / "recordings.csv").is_file():
        rec_ids = read_table(deriv / "metadata" / "recordings.csv")["recording_id"].astype(str).tolist()

    rows: list[dict[str, Any]] = []
    for rid in rec_ids:
        layout = ProjectLayout(deriv, rid, sorter)
        qc_done = (layout.qc / "qc_summary.json").is_file()
        art_done = (layout.artifacts / "artifact_scan_summary.json").is_file()
        drift_status = None
        if (layout.drift_audit / "drift_audit_summary.json").is_file():
            try:
                drift_payload = json.loads((layout.drift_audit / "drift_audit_summary.json").read_text(encoding="utf-8"))
                drift_status = drift_payload.get("primary_status") if isinstance(drift_payload, dict) else None
            except (OSError, ValueError, TypeError):
                drift_status = None
        sort_done = (layout.sorting / "sorting_summary.json").is_file() or (layout.sorting / "sorting").is_dir()
        auto_path = layout.sua / AUTOMATIC_METRICS_NAME
        curated_path = layout.sua / CURATED_METRICS_NAME
        post_done = auto_path.is_file()
        curated_done = curated_path.is_file()
        rec_lock = lock_data.get("recordings", {}).get(rid, {}) if has_lock else {}
        bypassed_flag = bool(
            lock_data.get("manual_curation_bypassed", False)
            or rec_lock.get("manual_review_bypassed", False)
        )
        if curated_done and post_done:
            try:
                verify_manual_curation_freshness(curated_path, auto_path)
                review_state = "applied"
            except Exception:
                review_state = "stale_review"
        elif curated_done:
            review_state = "applied"
        elif has_lock and rid in lock_data.get("recordings", {}) and bypassed_flag:
            review_state = "bypassed"
        elif post_done:
            review_state = "awaiting_review"
        else:
            review_state = "pending"
        feat_done = (layout.features / "sorted_unit_spikes.parquet").is_file()
        rows.append(
            {
                "recording_id": rid,
                "qc_and_mask": "done" if (qc_done and art_done) else ("partial" if qc_done else "pending"),
                "drift_verdict": drift_status or "pending",
                "sorting_and_postprocess": "done" if (sort_done and post_done) else ("sorted" if sort_done else "pending"),
                "manual_review": review_state,
                "unit_features": "done" if feat_done else "pending",
                "bundle_locked": bool(has_lock and lock_verified and rid in lock_data.get("recordings", {})),
            }
        )

    current_recipes, stale_recipe_entries = _discover_recipes_by_freshness(
        deriv, bundle_integrity=(has_lock, lock_verified, integrity_error)
    )
    completed_recipes = [p.name for p in current_recipes]
    stale_recipes = [{"recipe": p.name, "reason": reason} for p, reason in stale_recipe_entries]

    proto_manifest_file = deriv / "metadata" / "protocol_table_manifest.json"
    placeholder_subjects = False
    if proto_manifest_file.is_file():
        try:
            placeholder_subjects = bool(
                json.loads(proto_manifest_file.read_text(encoding="utf-8")).get(
                    "placeholder_subject_ids_detected", False
                )
            )
        except (OSError, json.JSONDecodeError):
            placeholder_subjects = False

    return {
        "project_dir": str(ctx["project_dir"]),
        "derivatives_dir": str(deriv),
        "primary_sorter": sorter,
        "bundle_locked": has_lock,
        "bundle_integrity_ok": lock_verified,
        "bundle_integrity_error": integrity_error,
        "placeholder_subject_ids_detected": placeholder_subjects,
        "qc_report_html": str(deriv / "qc_report.html") if (deriv / "qc_report.html").is_file() else None,
        "summary_report_html": str(deriv / "summary_report.html") if (deriv / "summary_report.html").is_file() else None,
        "completed_recipes": completed_recipes,
        "stale_recipes": stale_recipes,
        "recordings": rows,
    }


def _persist_project_yaml_overrides(
    project_dir: Path,
    *,
    primary_sorter: str | None = None,
    config_path: Path | None = None,
    allow_partial_coverage: bool | None = None,
    strict_subject_ids: bool | None = None,
) -> None:
    """Persist explicitly overridden CLI options into `project.yaml` when present."""
    if (
        primary_sorter is None
        and config_path is None
        and allow_partial_coverage is None
        and strict_subject_ids is None
    ):
        return
    proj_yaml = project_dir / "project.yaml"
    if not proj_yaml.is_file():
        return
    p_meta = yaml.safe_load(proj_yaml.read_text(encoding="utf-8")) or {}
    if primary_sorter is not None:
        p_meta["primary_sorter"] = primary_sorter
    if config_path is not None:
        p_meta["config_path"] = str(config_path)
    if allow_partial_coverage is not None:
        p_meta["allow_partial_coverage"] = bool(allow_partial_coverage)
    if strict_subject_ids is not None:
        p_meta["strict_subject_ids"] = bool(strict_subject_ids)
    _atomic_write_text(proj_yaml, yaml.safe_dump(p_meta, sort_keys=False, allow_unicode=True))


def _stage_fresh_ignoring_cleaned_prepared_bin(
    manifest_path: Path,
    loaded_cfg: dict[str, Any],
    cleaned_bin_path: Path,
) -> bool:
    """Return True if a stage manifest is fresh, allowing only an intentionally deleted prepared binary."""
    if not manifest_path.is_file():
        return False
    if stale_manifest_config(manifest_path, loaded_cfg):
        return False
    bin_resolved = str(cleaned_bin_path.resolve())
    for prob in stale_manifest_inputs(manifest_path):
        prob_path = str(Path(str(prob.get("path", ""))).resolve()) if prob.get("path") else ""
        if prob_path == bin_resolved and "missing" in str(prob.get("reason", "")).lower():
            continue
        return False
    return True


def _audit_upstream_cache_freshness(
    deriv: Path,
    meta_dir: Path,
    used_sorter: str,
    loaded_cfg: dict[str, Any],
    pulses_csv: Path | None,
    *,
    skip_completed: bool = True,
) -> tuple[list[str], bool, bool, list[Path], list[Path]]:
    """Evaluate precheck and prepared_ap freshness per recording for `mea upstream`."""
    recs_df = read_table(meta_dir / "recordings.csv")
    events_df = read_table(meta_dir / "events.csv")
    max_event_stop_by_rec: dict[str, float] = {}
    if not events_df.empty and {"recording_id", "stop_s"} <= set(events_df.columns):
        for rid_key, grp in events_df.groupby(events_df["recording_id"].astype(str), sort=False):
            stops = pd.to_numeric(grp["stop_s"], errors="coerce").dropna()
            if not stops.empty:
                max_event_stop_by_rec[str(rid_key)] = float(stops.max())

    rec_ids = list(recs_df["recording_id"].astype(str))
    rec_paths_by_id: dict[str, str] = {}
    if "recording_path" in recs_df.columns:
        for row in recs_df.itertuples(index=False):
            rec_paths_by_id[str(row.recording_id)] = str(row.recording_path)

    from ..bundled_workflows.run_mea_pipeline import (
        _post_scan_pulses_satisfied,
        _recording_parts_match_manifest,
    )

    wants_native = used_sorter.startswith("kilosort") and bool(
        loaded_cfg.get("preprocessing", {}).get("kilosort_native_preprocessing", True)
    )
    precheck_fresh_by_rec: dict[str, bool] = {}
    prepared_reusable_by_rec: dict[str, bool] = {}
    stale_prepared_dirs: list[Path] = []
    aborted_sorting_dirs: list[Path] = []

    for rid in rec_ids:
        lay = ProjectLayout(deriv, rid, used_sorter, meta_dir / "events.csv")
        rec_raw_path = rec_paths_by_id.get(rid)
        qc_man = run_manifest_path(lay.qc)
        art_man = run_manifest_path(lay.artifacts)
        scan_sum_path = lay.artifacts / "artifact_scan_summary.json"
        rec_precheck_ok = True
        if (
            not (lay.qc / "channel_qc.parquet").is_file()
            or not (lay.artifacts / "bad_intervals.parquet").is_file()
            or not scan_sum_path.is_file()
            or stale_manifest_inputs(qc_man)
            or stale_manifest_config(qc_man, loaded_cfg)
            or stale_manifest_inputs(art_man)
            or stale_manifest_config(art_man, loaded_cfg)
        ):
            rec_precheck_ok = False
        else:
            try:
                scan_sum = json.loads(scan_sum_path.read_text(encoding="utf-8"))
                qc_man_data = json.loads(qc_man.read_text(encoding="utf-8"))
                art_man_data = json.loads(art_man.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                scan_sum, qc_man_data, art_man_data = {}, {}, {}
            if scan_sum.get("full_recording_scanned") is not True:
                rec_precheck_ok = False
            scan_dur = scan_sum.get("scan_duration_s")
            max_ev_stop = max_event_stop_by_rec.get(rid)
            if scan_dur is not None and max_ev_stop is not None and float(scan_dur) + 1.0 < float(max_ev_stop):
                rec_precheck_ok = False
            if rec_precheck_ok and rec_raw_path:
                if not _recording_parts_match_manifest(rec_raw_path, qc_man_data, base_dir=meta_dir):
                    rec_precheck_ok = False
                elif not _recording_parts_match_manifest(rec_raw_path, art_man_data, base_dir=meta_dir):
                    rec_precheck_ok = False
            if rec_precheck_ok and pulses_csv is not None:
                art_fp = art_man_data.get("input_fingerprints") or {}
                if str(pulses_csv.resolve()) not in art_fp:
                    rec_precheck_ok = False
        precheck_fresh_by_rec[rid] = rec_precheck_ok

        if (
            lay.sorting.exists()
            and any(lay.sorting.iterdir())
            and not (lay.sorting / "sorting").exists()
            and not run_manifest_path(lay.sorting).is_file()
        ):
            aborted_sorting_dirs.append(lay.sorting)

        prep_dir = lay.prepared_ap
        rec_prep_ok = rec_precheck_ok
        bin_path = prep_dir / "recording.dat"
        meta_path = prep_dir / "recording_metadata.json"
        prep_man = run_manifest_path(prep_dir)
        sua_man = run_manifest_path(lay.sua)
        try:
            prep_man_data = json.loads(prep_man.read_text(encoding="utf-8")) if prep_man.is_file() else {}
        except (OSError, json.JSONDecodeError):
            prep_man_data = {}
        try:
            sua_man_data = json.loads(sua_man.read_text(encoding="utf-8")) if sua_man.is_file() else {}
        except (OSError, json.JSONDecodeError):
            sua_man_data = {}

        # If --clean-prepared-on-the-fly already deleted recording.dat AFTER sort-prepared &
        # postprocess succeeded (and their manifests remain fresh for current inputs/config),
        # do NOT treat prepared_ap as stale or rmtree/re-prepare it when skip_completed=True.
        sort_and_post_already_fresh = (
            skip_completed
            and rec_precheck_ok
            and prep_man.is_file()
            and not stale_manifest_inputs(prep_man)
            and not stale_manifest_config(prep_man, loaded_cfg)
            and (
                not rec_raw_path
                or (
                    _recording_parts_match_manifest(rec_raw_path, prep_man_data, base_dir=meta_dir)
                    and _recording_parts_match_manifest(rec_raw_path, sua_man_data, base_dir=meta_dir)
                )
            )
            and _post_scan_pulses_satisfied(lay, pulses_csv, prep_man_data.get("input_fingerprints") or {})
            and _post_scan_pulses_satisfied(lay, pulses_csv, sua_man_data.get("input_fingerprints") or {})
            and (lay.sorting / "sorting_summary.json").is_file()
            and (lay.sua / AUTOMATIC_METRICS_NAME).is_file()
            and (lay.sua / "unit_waveform_features.parquet").is_file()
            and _stage_fresh_ignoring_cleaned_prepared_bin(
                run_manifest_path(lay.sorting), loaded_cfg, bin_path
            )
            and _stage_fresh_ignoring_cleaned_prepared_bin(
                sua_man, loaded_cfg, bin_path
            )
        )
        if sort_and_post_already_fresh:
            rec_prep_ok = True
        elif rec_prep_ok and bin_path.is_file() and meta_path.is_file() and prep_man.is_file():
            try:
                prep_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                rec_prep_ok = False
                prep_meta = {}
            if rec_prep_ok and bin_path.stat().st_size != int(prep_meta.get("expected_bytes", -1)):
                rec_prep_ok = False
            if rec_prep_ok and (stale_manifest_inputs(prep_man) or stale_manifest_config(prep_man, loaded_cfg)):
                rec_prep_ok = False
            if rec_prep_ok and rec_raw_path and not _recording_parts_match_manifest(
                rec_raw_path, prep_man_data, base_dir=meta_dir
            ):
                rec_prep_ok = False
            if rec_prep_ok and not _post_scan_pulses_satisfied(
                lay, pulses_csv, prep_man_data.get("input_fingerprints") or {}
            ):
                rec_prep_ok = False
            if rec_prep_ok:
                sig_prep = str(prep_meta.get("signal_preprocessing", ""))
                sig_compatible = (sig_prep == "centered_masked_then_sorter_native") or (
                    (not wants_native) and sig_prep == "external_ap_filtered_referenced_masked"
                )
                if not sig_compatible:
                    rec_prep_ok = False
        else:
            rec_prep_ok = False

        prepared_reusable_by_rec[rid] = rec_prep_ok
        if not rec_prep_ok and prep_dir.exists() and any(prep_dir.iterdir()):
            stale_prepared_dirs.append(prep_dir)

    precheck_fresh = bool(rec_ids) and all(precheck_fresh_by_rec.values())
    prepared_reusable_all = bool(rec_ids) and all(prepared_reusable_by_rec.values())
    return rec_ids, precheck_fresh, prepared_reusable_all, stale_prepared_dirs, aborted_sorting_dirs


def doctor_cmd(
    project_dir: Annotated[
        Path | None, typer.Option("--dir", "-d", help="Optional project directory to check disk space against.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Check Python environment, GPU/CUDA, installed sorters, and free disk space."""
    rep = collect_doctor_report(project_dir)
    disk_ok = True if not rep["disk_check"] else bool(rep["disk_check"]["sufficient_space"])
    if as_json:
        typer.echo(json.dumps(rep, indent=2, ensure_ascii=False))
        if not rep["ready_for_qc_and_downstream"] or not disk_ok:
            raise typer.Exit(code=1)
        return
    typer.echo(f"AxonFlow v{rep['pipeline_version']} ({rep['python_executable']})")
    typer.echo(f"  Core QC & Downstream Ready : {'YES' if rep['ready_for_qc_and_downstream'] else 'NO'}")
    if rep.get("missing_core_packages"):
        typer.echo(
            f"  Missing Core Packages      : {', '.join(rep['missing_core_packages'])} "
            "(install with: pip install axonflow-mea)"
        )
    typer.echo(
        f"  CUDA GPU Available         : {rep['cuda_available']}"
        + (f" ({rep['cuda_device_name']})" if rep["cuda_device_name"] else "")
    )
    typer.echo(f"  Installed Sorters          : {', '.join(rep['installed_sorters']) or 'none'}")
    if rep["disk_check"]:
        dc = rep["disk_check"]
        typer.echo(
            f"  Disk Free Space            : {dc['free_gib']:.2f} GiB free "
            f"(estimated prepared_ap cache: {dc['estimated_prepared_cache_gib']:.2f} GiB -> "
            f"{'OK' if dc['sufficient_space'] else 'LOW DISK WARNING'})"
        )
    if not rep["ready_for_qc_and_downstream"] or not disk_ok:
        raise typer.Exit(code=1)


def init_cmd(
    h5_dir: Annotated[
        Path, typer.Option("--h5-dir", help="Folder containing MaxOne .h5 / .raw.h5 recordings (or single .h5 file).")
    ],
    out: Annotated[Path, typer.Option("--out", "-o", help="New project folder to create.")],
    template: Annotated[
        str,
        typer.Option(
            "--template", "-t", help="Protocol preset: washin-washout | dose-response | blocker-challenge | cohort-compare"
        ),
    ] = "washin-washout",
    config: Annotated[Path | None, typer.Option("--config", help="Optional custom pipeline YAML.")] = None,
    overwrite: Annotated[bool, typer.Option("--overwrite", help="Overwrite existing experiment_sheet.xlsx.")] = False,
) -> None:
    """Scan .h5 recordings and generate a pre-filled Excel `experiment_sheet.xlsx` + `project.yaml`."""
    try:
        meta = init_experiment_project(
            h5_dir, out, protocol_template=template, config_path=config, overwrite=overwrite
        )
    except AmbiguousMaxwellSelection as exc:
        raise typer.BadParameter(str(exc)) from exc
    _update_project_state(
        Path(meta["project_dir"]), phase="initialized", n_recordings=meta["n_recordings_discovered"]
    )
    typer.echo("Draft phases only. Check subject IDs, settling, compounds, concentrations and times. "
               "Set Phases.confirm_status to confirmed after review, then rerun precheck before freezing.")
    typer.echo(f"Initialized project at {meta['project_dir']}")
    typer.echo(f"  Discovered recordings      : {meta['n_recordings_discovered']}")
    typer.echo(f"  Estimated sorting cache    : {meta['total_estimated_cache_gib']} GiB")
    typer.echo(f"  1) Fill group/phase times in: {meta['sheet_path']} (write 'END' for final stop_time)")
    typer.echo(f"  2) Run pre-sorting QC      : mea precheck {meta['project_dir']}")


def _check_project_ap_bands(recordings: pd.DataFrame, cfg: dict, *, sorting: bool) -> None:
    """Allow exploratory QC, but catch invalid AP bands before any sorter or cache rebuild."""
    prep = cfg.get("preprocessing", {})
    if "sampling_rate_hz" not in recordings or not {"freq_min_hz", "freq_max_hz"} <= set(prep):
        return
    for rec in recordings.itertuples(index=False):
        if pd.isna(rec.sampling_rate_hz):
            continue
        try:
            validate_ap_band(rec.sampling_rate_hz, prep)
        except ValueError as exc:
            msg = f"{rec.recording_id}: {exc}"
            if sorting:
                raise typer.BadParameter(msg) from exc
            typer.echo(f"WARNING: {msg}", err=True)


def precheck_cmd(
    project: Annotated[Path, typer.Argument(help="Project folder (containing project.yaml) or derivatives root.")],
    config: Annotated[Path | None, typer.Option("--config", help="Override pipeline YAML.")] = None,
    skip_completed: Annotated[
        bool,
        typer.Option(
            "--skip-completed/--no-skip-completed",
            help="Skip per-recording precheck stages that are already complete and fresh.",
        ),
    ] = True,
    allow_partial_coverage: Annotated[
        bool | None,
        typer.Option(
            "--allow-partial-coverage/--no-allow-partial-coverage",
            help="Allow non-contiguous or partial-duration phase intervals in experiment_sheet.xlsx.",
        ),
    ] = None,
    strict_subject_ids: Annotated[
        bool | None,
        typer.Option(
            "--strict-subject-ids/--no-strict-subject-ids",
            help="Refuse default sequential placeholder subject_id values (ANIMAL_001..N).",
        ),
    ] = None,
) -> None:
    """Compile Excel sheet, run closed-loop QC + drift audit + MUA + eligible LFP, and render `qc_report.html`."""
    from ..bundled_workflows.run_mea_pipeline import (
        _per_recording_stage_completed,
        _resolve_canonical_pulses,
    )

    ctx = resolve_project_context(project)
    deriv: Path = ctx["derivatives_dir"]
    cfg_path: Path = resolve_config_path(config) if config else ctx["config_path"]
    loaded_cfg = load_config(cfg_path)
    eff_allow_partial = (
        ctx["allow_partial_coverage"] if allow_partial_coverage is None else bool(allow_partial_coverage)
    )
    eff_strict_subjects = (
        ctx["strict_subject_ids"] if strict_subject_ids is None else bool(strict_subject_ids)
    )
    _persist_project_yaml_overrides(
        ctx["project_dir"],
        config_path=cfg_path if config is not None else None,
        allow_partial_coverage=allow_partial_coverage,
        strict_subject_ids=strict_subject_ids,
    )
    meta_dir = deriv / "metadata"

    if ctx["sheet_path"].exists():
        prep_cfg = loaded_cfg.get("preprocessing", {})
        compile_info = compile_experiment_sheet(
            ctx["sheet_path"],
            meta_dir,
            allow_partial_coverage=eff_allow_partial,
            strict_subject_ids=eff_strict_subjects,
            default_blank_before_ms=float(prep_cfg.get("stim_blank_before_ms", 0.2)),
            default_blank_after_ms=float(prep_cfg.get("stim_blank_after_ms", 1.5)),
            reader=str((loaded_cfg.get("input") or {}).get("reader", "auto")),
            reader_kwargs=loaded_cfg.get("input", {}).get("reader_kwargs"),
        )
        typer.echo(
            f"Compiled {compile_info['n_recordings']} recordings, {compile_info['n_events']} phase rows, "
            f"{compile_info['n_pulses']} pulses -> {meta_dir}"
        )
    elif not (meta_dir / "recordings.csv").is_file():
        raise typer.BadParameter(f"Neither {ctx['sheet_path']} nor {meta_dir / 'recordings.csv'} exists.")

    recordings_df = read_table(meta_dir / "recordings.csv")
    _check_project_ap_bands(recordings_df, loaded_cfg, sorting=False)
    events_csv = meta_dir / "events.csv"
    from ..core.bundle import _require_reviewed_events
    try:
        _require_reviewed_events(read_table(events_csv))
    except ValueError as exc:
        typer.echo(f"WARNING: Exploratory QC only. {exc}", err=True)
    pulses_csv = _resolved_pulses_csv(meta_dir)
    env = _py_env()
    cli_base = [sys.executable, "-m", "maxone_mea.cli"]

    for rec in recordings_df.to_dict(orient="records"):
        rid = str(rec["recording_id"])
        h5_file = Path(str(rec["recording_path"]))
        layout = ProjectLayout(deriv, rid, ctx["primary_sorter"], events_csv)

        if not (
            skip_completed
            and _per_recording_stage_completed(
                "qc", layout, loaded_cfg, pulses_csv, events_path=events_csv, recording_path=h5_file
            )
        ):
            qc_cmd = [
                *cli_base, "qc", "--recording", str(h5_file), "--events", str(events_csv),
                "--recording-id", rid, "--config", str(cfg_path), "-o", str(layout.qc),
            ]
            if pulses_csv is not None:
                qc_cmd += ["--pulses", str(pulses_csv)]
            _run_stage_cmd(qc_cmd, env=env, stage_label=f"qc:{rid}")
        if not (
            skip_completed
            and _per_recording_stage_completed(
                "scan-artifacts", layout, loaded_cfg, pulses_csv, events_path=events_csv, recording_path=h5_file
            )
        ):
            scan_cmd = [
                *cli_base, "scan-artifacts", "--recording", str(h5_file),
                "--channel-qc", str(layout.qc / "channel_qc.parquet"),
                "--events", str(events_csv), "--recording-id", rid,
                "--config", str(cfg_path), "-o", str(layout.artifacts),
            ]
            if pulses_csv is not None:
                scan_cmd += ["--pulses", str(pulses_csv)]
            _run_stage_cmd(scan_cmd, env=env, stage_label=f"scan-artifacts:{rid}")

        eff_qc = layout.artifacts / "channel_qc_effective.parquet"
        qc_for_downstream = eff_qc if eff_qc.is_file() else (layout.qc / "channel_qc.parquet")
        bad_parquet = layout.artifacts / "bad_intervals.parquet"
        post_scan_pulses = _resolve_canonical_pulses(layout, pulses_csv)

        has_vendor = False
        try:
            well_id_p, rec_name_p = extract_well_rec(loaded_cfg.get("input", {}).get("reader_kwargs"))
            has_vendor = inspect_maxwell_h5(
                h5_file, well=well_id_p, rec=rec_name_p, hash_mode="none"
            ).has_vendor_spikes
        except (OSError, ValueError, KeyError):
            has_vendor = False
        if has_vendor and not (
            skip_completed
            and _per_recording_stage_completed(
                "vendor-mua", layout, loaded_cfg, pulses_csv, events_path=events_csv, recording_path=h5_file
            )
        ):
            vm_cmd = [
                *cli_base, "vendor-mua", "--recording", str(h5_file), "--events", str(events_csv),
                "--channel-qc", str(qc_for_downstream), "--bad-intervals", str(bad_parquet),
                "--recording-id", rid, "--config", str(cfg_path), "-o", str(layout.vendor_mua),
            ]
            if post_scan_pulses is not None:
                vm_cmd += ["--pulses", str(post_scan_pulses)]
            _run_stage_cmd(vm_cmd, env=env, stage_label=f"vendor-mua:{rid}")

        if not (
            skip_completed
            and _per_recording_stage_completed(
                "drift-audit", layout, loaded_cfg, pulses_csv, events_path=events_csv, recording_path=h5_file
            )
        ):
            drift_cmd = [
                *cli_base, "drift-audit", "--recording", str(h5_file),
                "--channel-qc", str(qc_for_downstream), "--bad-intervals", str(bad_parquet),
                "--events", str(events_csv), "--recording-id", rid,
                "--config", str(cfg_path), "-o", str(layout.drift_audit),
            ]
            vendor_sp = layout.vendor_mua / "vendor_mua_spikes.parquet"
            if vendor_sp.is_file():
                drift_cmd += ["--vendor-spikes", str(vendor_sp)]
            if post_scan_pulses is not None:
                drift_cmd += ["--pulses", str(post_scan_pulses)]
            _run_stage_cmd(drift_cmd, env=env, stage_label=f"drift-audit:{rid}")

        if not (
            skip_completed
            and _per_recording_stage_completed(
                "lfp", layout, loaded_cfg, pulses_csv, events_path=events_csv, recording_path=h5_file
            )
        ):
            _run_stage_cmd(
                [*cli_base, "lfp", "--recording", str(h5_file), "--events", str(events_csv),
                 "--channel-qc", str(qc_for_downstream), "--bad-intervals", str(bad_parquet),
                 "--recording-id", rid, "--config", str(cfg_path), "-o", str(layout.lfp)],
                env=env,
                stage_label=f"lfp:{rid}",
            )

    qc_html = generate_qc_report_html(deriv)
    _update_project_state(ctx["project_dir"], phase="precheck_complete", qc_report_html=str(qc_html))
    typer.echo(f"Precheck complete! Open QC report: {qc_html}")
    typer.echo(f"Next step (spike sorting + waveform review): mea upstream {ctx['project_dir']}")


def upstream_cmd(
    project: Annotated[Path, typer.Argument(help="Project folder or derivatives root.")],
    sorter: Annotated[str | None, typer.Option("--sorter", help="Override primary sorter (default from project.yaml).")] = None,
    config: Annotated[Path | None, typer.Option("--config", help="Override pipeline YAML.")] = None,
    skip_completed: Annotated[
        bool,
        typer.Option(
            "--skip-completed/--no-skip-completed",
            help="Skip already-completed, fresh per-recording upstream stages (default: True).",
        ),
    ] = True,
    clean_prepared_on_the_fly: Annotated[
        bool,
        typer.Option(
            "--clean-prepared-on-the-fly",
            help="Delete each recording's prepared_ap/recording.dat right after postprocess finishes.",
        ),
    ] = False,
    allow_partial_coverage: Annotated[
        bool | None,
        typer.Option(
            "--allow-partial-coverage/--no-allow-partial-coverage",
            help="Allow non-contiguous or partial-duration phase intervals in experiment_sheet.xlsx.",
        ),
    ] = None,
    strict_subject_ids: Annotated[
        bool | None,
        typer.Option(
            "--strict-subject-ids/--no-strict-subject-ids",
            help="Refuse default sequential placeholder subject_id values (ANIMAL_001..N).",
        ),
    ] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print stage commands without executing.")] = False,
) -> None:
    """Run AP preparation, whole-recording spike sorting, postprocessing, and export manual waveform review HTML."""
    valid_sorter = safe_name(sorter, "sorter name") if sorter else None
    ctx = resolve_project_context(project, sorter_override=valid_sorter)
    deriv: Path = ctx["derivatives_dir"]
    cfg_path: Path = resolve_config_path(config) if config else ctx["config_path"]
    used_sorter: str = ctx["primary_sorter"]
    meta_dir = deriv / "metadata"
    loaded_cfg = load_config(cfg_path)
    loaded_cfg.setdefault("sorting", {})["primary_sorter"] = used_sorter
    eff_allow_partial = (
        ctx["allow_partial_coverage"] if allow_partial_coverage is None else bool(allow_partial_coverage)
    )
    eff_strict_subjects = (
        ctx["strict_subject_ids"] if strict_subject_ids is None else bool(strict_subject_ids)
    )
    if not dry_run:
        _persist_project_yaml_overrides(
            ctx["project_dir"],
            allow_partial_coverage=allow_partial_coverage,
            strict_subject_ids=strict_subject_ids,
        )
    needs_recompile, recompile_reason = _sheet_needs_recompile(
        ctx["sheet_path"], meta_dir, allow_partial_coverage=eff_allow_partial
    )
    if needs_recompile:
        if dry_run and (meta_dir / "recordings.csv").is_file() and (meta_dir / "events.csv").is_file():
            typer.echo(
                f"# NOTE: {ctx['sheet_path'].name} needs recompile ({recompile_reason}); will recompile on execute."
            )
        else:
            prep_cfg = loaded_cfg.get("preprocessing", {})
            compile_info = compile_experiment_sheet(
                ctx["sheet_path"],
                meta_dir,
                allow_partial_coverage=eff_allow_partial,
                strict_subject_ids=eff_strict_subjects,
                default_blank_before_ms=float(prep_cfg.get("stim_blank_before_ms", 0.2)),
                default_blank_after_ms=float(prep_cfg.get("stim_blank_after_ms", 1.5)),
                reader=str((loaded_cfg.get("input") or {}).get("reader", "auto")),
                reader_kwargs=loaded_cfg.get("input", {}).get("reader_kwargs"),
            )
            typer.echo(
                f"Recompiled {ctx['sheet_path'].name} ({recompile_reason}): "
                f"{compile_info['n_recordings']} recordings, {compile_info['n_events']} phase rows -> {meta_dir}"
            )
    elif eff_strict_subjects:
        proto_manifest_file = meta_dir / "protocol_table_manifest.json"
        if proto_manifest_file.is_file():
            try:
                p_man = json.loads(proto_manifest_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                p_man = {}
            if p_man.get("placeholder_subject_ids_detected"):
                raise typer.BadParameter(
                    "Refusing to run upstream under --strict-subject-ids: "
                    "metadata/recordings.csv still carries default placeholder subject_id values "
                    "(ANIMAL_001..N). Fill true animal/donor IDs in experiment_sheet.xlsx and re-run `mea precheck`."
                )

    if (meta_dir / "recordings.csv").is_file():
        _check_project_ap_bands(read_table(meta_dir / "recordings.csv"), loaded_cfg, sorting=not dry_run)
    pulses_csv = _resolved_pulses_csv(meta_dir)
    (
        rec_ids,
        precheck_fresh,
        prepared_reusable_all,
        stale_prepared_dirs,
        aborted_sorting_dirs,
    ) = _audit_upstream_cache_freshness(
        deriv, meta_dir, used_sorter, loaded_cfg, pulses_csv, skip_completed=skip_completed
    )

    ran_precheck_in_upstream = False
    if prepared_reusable_all:
        typer.echo(
            f"Reusing compatible prepared_ap cache for sorter '{used_sorter}' ({len(rec_ids)} recording(s))."
        )
        stages = "sort-prepared,postprocess,export-waveform-review"
    else:
        if stale_prepared_dirs:
            if dry_run:
                typer.echo(
                    f"# NOTE: {len(stale_prepared_dirs)} stale/incompatible prepared_ap directory(ies) "
                    "will be rebuilt on execute (healthy prepared_ap caches & existing spikes/* preserved)."
                )
            else:
                typer.echo(
                    f"Rebuilding {len(stale_prepared_dirs)} stale/incompatible prepared_ap directory(ies) "
                    f"for sorter '{used_sorter}' (preserving healthy caches & all existing spikes/* results)."
                )
                for pdir in stale_prepared_dirs:
                    shutil.rmtree(pdir)
        if precheck_fresh:
            stages = "prepare,sort-prepared,postprocess,export-waveform-review"
        else:
            ran_precheck_in_upstream = True
            recs_df_up = read_table(meta_dir / "recordings.csv")
            vendor_flags: list[bool] = []
            well_id_u, rec_name_u = extract_well_rec(loaded_cfg.get("input", {}).get("reader_kwargs"))
            for rec_u in recs_df_up.to_dict(orient="records"):
                h5_u = Path(str(rec_u["recording_path"]))
                try:
                    vendor_flags.append(
                        bool(
                            inspect_maxwell_h5(
                                h5_u, well=well_id_u, rec=rec_name_u, hash_mode="none"
                            ).has_vendor_spikes
                        )
                    )
                except (OSError, ValueError, KeyError):
                    vendor_flags.append(False)
            if vendor_flags and all(vendor_flags):
                stages = (
                    "qc,scan-artifacts,vendor-mua,drift-audit,lfp,"
                    "prepare,sort-prepared,postprocess,export-waveform-review"
                )
            elif any(vendor_flags) and not dry_run:
                # Mixed cohort: run per-recording precheck (conditional vendor-mua + drift-audit --vendor-spikes + lfp)
                precheck_cmd(
                    ctx["project_dir"],
                    config=cfg_path,
                    skip_completed=skip_completed,
                    allow_partial_coverage=eff_allow_partial,
                    strict_subject_ids=eff_strict_subjects,
                )
                stages = "prepare,sort-prepared,postprocess,export-waveform-review"
            else:
                stages = (
                    "qc,scan-artifacts,drift-audit,lfp,"
                    "prepare,sort-prepared,postprocess,export-waveform-review"
                )

    if aborted_sorting_dirs and not dry_run:
        for sdir in aborted_sorting_dirs:
            typer.echo(f"Cleaning incomplete previous sorting directory: {sdir}")
            shutil.rmtree(sdir)
    cmd = [
        sys.executable,
        "-m",
        "maxone_mea.bundled_workflows.run_mea_pipeline",
        "--recordings", str(meta_dir / "recordings.csv"),
        "--events", str(meta_dir / "events.csv"),
        "--config", str(cfg_path),
        "--output-root", str(deriv),
        "--sorter", used_sorter,
        "--stages", stages,
    ]
    if skip_completed:
        cmd.append("--skip-completed")
    if clean_prepared_on_the_fly:
        cmd.append("--clean-prepared-on-the-fly")
    if pulses_csv is not None:
        cmd.extend(["--pulses", str(pulses_csv)])
    if not dry_run:
        cmd.append("--execute")
    res = subprocess.run(cmd, env=_py_env(), check=False)
    review_html = deriv / "group" / used_sorter / "waveform_review" / "spike_waveform_review.html"
    if res.returncode in {0, 3}:
        if not dry_run:
            if ran_precheck_in_upstream:
                generate_qc_report_html(deriv)
            _persist_project_yaml_overrides(
                ctx["project_dir"],
                primary_sorter=used_sorter if valid_sorter is not None else None,
                config_path=cfg_path if config is not None else None,
                allow_partial_coverage=allow_partial_coverage,
                strict_subject_ids=strict_subject_ids,
            )
            _update_project_state(
                ctx["project_dir"],
                phase="awaiting_manual_review" if res.returncode == 3 else "upstream_complete",
                active_sorter=used_sorter,
                waveform_review_html=str(review_html),
            )
            typer.echo(f"Upstream sorting complete ({used_sorter}). Review waveforms in browser: {review_html}")
            typer.echo(
                f"Then lock bundle with: mea resume {ctx['project_dir']} --review-csv <manual_waveform_review.csv>"
            )
        return
    raise typer.Exit(code=res.returncode)


def status_cmd(
    project: Annotated[Path, typer.Argument(help="Project folder or derivatives root.")],
    sorter: Annotated[str | None, typer.Option("--sorter", help="Inspect a specific sorter tree.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Show per-recording stage status, drift alerts, manual-review state, and completed recipes."""
    st = inspect_project_status(project, sorter_override=sorter)
    if as_json:
        typer.echo(json.dumps(st, indent=2, ensure_ascii=False))
        return
    typer.echo(f"Project     : {st['project_dir']}")
    typer.echo(f"Derivatives : {st['derivatives_dir']} (sorter: {st['primary_sorter']})")
    if st["bundle_locked"] and st["bundle_integrity_ok"]:
        lock_str = "LOCKED (verified, ready for instant downstream)"
    elif st["bundle_locked"]:
        lock_str = f"INVALID / TAMPERED ({st['bundle_integrity_error']})"
    else:
        lock_str = "UNLOCKED"
    typer.echo(f"Bundle Lock : {lock_str}")
    if st.get("placeholder_subject_ids_detected"):
        typer.echo(
            "Warning     : Default placeholder subject_id values (ANIMAL_001..N) detected; "
            "verify true animal/donor IDs in experiment_sheet.xlsx to avoid slice pseudoreplication."
        )
    if st["completed_recipes"]:
        typer.echo(f"Recipes Run : {', '.join(st['completed_recipes'])}")
    if st.get("stale_recipes"):
        stale_str = ", ".join(f"{r['recipe']} ({r['reason']})" for r in st["stale_recipes"])
        typer.echo(f"Stale Recipe: {stale_str}")
    if st["recordings"]:
        df = pd.DataFrame(st["recordings"])
        typer.echo("\n" + df.to_string(index=False))


def resume_cmd(
    project: Annotated[Path, typer.Argument(help="Project folder or derivatives root.")],
    review_csv: Annotated[
        Path | None,
        typer.Option("--review-csv", exists=True, readable=True, help="CSV exported from spike_waveform_review.html."),
    ] = None,
    sorter: Annotated[str | None, typer.Option("--sorter", help="Override primary sorter.")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c", help="Override pipeline YAML.")] = None,
    allow_partial_coverage: Annotated[
        bool | None,
        typer.Option(
            "--allow-partial-coverage/--no-allow-partial-coverage",
            help="Allow non-contiguous or partial-duration phase intervals in experiment_sheet.xlsx.",
        ),
    ] = None,
    strict_subject_ids: Annotated[
        bool | None,
        typer.Option(
            "--strict-subject-ids/--no-strict-subject-ids",
            help="Refuse default sequential placeholder subject_id values (ANIMAL_001..N).",
        ),
    ] = None,
    ignore_manual_curation: Annotated[
        bool,
        typer.Option("--ignore-manual-curation", help="Deliberately bypass manual review (recorded in bundle_lock.json)."),
    ] = False,
    with_network: Annotated[
        bool,
        typer.Option(
            "--with-network/--no-with-network",
            help="Automatically compute per-recording network burst & STTC tables before locking bundle (default: True).",
        ),
    ] = True,
) -> None:
    """Apply human waveform curation CSV, extract/refresh unit features, and freeze `bundle_lock.json`."""
    valid_sorter = safe_name(sorter, "sorter name") if sorter else None
    ctx = resolve_project_context(project, sorter_override=valid_sorter)
    deriv: Path = ctx["derivatives_dir"]
    cfg_path: Path = resolve_config_path(config) if config else ctx["config_path"]
    used_sorter: str = ctx["primary_sorter"]
    loaded_cfg = load_config(cfg_path)
    loaded_cfg.setdefault("sorting", {})["primary_sorter"] = used_sorter
    eff_allow_partial = (
        ctx["allow_partial_coverage"] if allow_partial_coverage is None else bool(allow_partial_coverage)
    )
    eff_strict_subjects = (
        ctx["strict_subject_ids"] if strict_subject_ids is None else bool(strict_subject_ids)
    )
    _persist_project_yaml_overrides(
        ctx["project_dir"],
        config_path=cfg_path if config is not None else None,
        allow_partial_coverage=allow_partial_coverage,
        strict_subject_ids=strict_subject_ids,
    )
    env = _py_env()
    cli_base = [sys.executable, "-m", "maxone_mea.cli"]
    meta_dir = deriv / "metadata"
    if ctx["sheet_path"].is_file():
        needs_rec, rec_reason = _sheet_needs_recompile(
            ctx["sheet_path"], meta_dir, allow_partial_coverage=eff_allow_partial
        )
        if needs_rec and ("modified after last compile" in rec_reason or "allow_partial_coverage changed" in rec_reason):
            raise typer.BadParameter(
                f"Refusing to lock canonical bundle: {rec_reason}. "
                f"Re-run `mea precheck {ctx['project_dir']}` or `mea upstream {ctx['project_dir']}` "
                "so compiled metadata/events.csv and upstream stages match the edited Excel sheet."
            )
    if eff_strict_subjects:
        proto_manifest_file = meta_dir / "protocol_table_manifest.json"
        if proto_manifest_file.is_file():
            try:
                p_man = json.loads(proto_manifest_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                p_man = {}
            if p_man.get("placeholder_subject_ids_detected"):
                raise typer.BadParameter(
                    "Refusing to lock canonical bundle under --strict-subject-ids: "
                    "metadata/recordings.csv still carries sequential default placeholder subject_id values "
                    "(ANIMAL_001..N). Fill true animal/donor IDs in experiment_sheet.xlsx and re-run `mea precheck`."
                )

    recordings_df = read_table(deriv / "metadata" / "recordings.csv")
    events_csv = deriv / "metadata" / "events.csv"
    rec_id_flags = [
        arg for rid in recordings_df["recording_id"].astype(str) for arg in ("--recording-id", rid)
    ]

    if review_csv is not None:
        _run_stage_cmd(
            [*cli_base, "apply-waveform-curation", "--derivatives", str(deriv),
             "--sorter", used_sorter, "--config", str(cfg_path), "--browser-csv", str(review_csv.resolve()),
             *rec_id_flags],
            env=env,
            stage_label="apply-waveform-curation",
        )
    elif not ignore_manual_curation:
        review_idx = deriv / "group" / used_sorter / "waveform_review" / "waveform_review_index.csv"
        if review_idx.is_file():
            idx_df = read_table(review_idx)
            if idx_df.empty:
                missing_curated = any(
                    (ProjectLayout(deriv, str(rid), used_sorter).sua / AUTOMATIC_METRICS_NAME).is_file()
                    and not (ProjectLayout(deriv, str(rid), used_sorter).sua / CURATED_METRICS_NAME).is_file()
                    for rid in recordings_df["recording_id"].astype(str)
                )
                if missing_curated:
                    _run_stage_cmd(
                        [*cli_base, "apply-waveform-curation", "--derivatives", str(deriv),
                         "--sorter", used_sorter, "--config", str(cfg_path), *rec_id_flags],
                        env=env,
                        stage_label="apply-waveform-curation",
                    )

    for rec in recordings_df.to_dict(orient="records"):
        rid = str(rec["recording_id"])
        layout = ProjectLayout(deriv, rid, used_sorter, events_csv)
        stale_reasons = unit_features_stale_reasons(
            layout, loaded_cfg, ignore_manual_curation=ignore_manual_curation
        )
        if stale_reasons:
            if not (layout.sorting / "sorting").is_dir():
                raise typer.BadParameter(
                    f"Recording {rid!r} has stale or missing unit-features ({'; '.join(stale_reasons)}) "
                    f"and {layout.sorting / 'sorting'} is absent, so sorted_unit_spikes.parquet cannot be regenerated."
                )
            uf_cmd = [
                *cli_base, "unit-features",
                "--sorting", str(layout.sorting / "sorting"),
                "--events", str(events_csv),
                "--quality-metrics", str(layout.sua / AUTOMATIC_METRICS_NAME),
                "--recording-id", rid,
                "--config", str(cfg_path),
                "-o", str(layout.features),
            ]
            if (layout.artifacts / "bad_intervals.parquet").is_file():
                uf_cmd += ["--bad-intervals", str(layout.artifacts / "bad_intervals.parquet")]
            for p_cand in (
                layout.pulses / "stim_pulses.parquet",
                layout.artifacts / "stim_pulses.parquet",
                deriv / "metadata" / "pulses.csv",
            ):
                if p_cand.is_file():
                    uf_cmd += ["--pulses", str(p_cand)]
                    break
            if ignore_manual_curation:
                uf_cmd.append("--ignore-manual-curation")
            _run_stage_cmd(uf_cmd, env=env, stage_label=f"unit-features:{rid}")

        if with_network and (layout.features / "sorted_unit_spikes.parquet").is_file():
            net_summary = layout.network / "network_condition_summary.parquet"
            net_manifest = run_manifest_path(layout.network)
            net_needs_run = (
                not net_summary.is_file()
                or not net_manifest.is_file()
                or bool(stale_manifest_inputs(net_manifest))
                or bool(stale_manifest_config(net_manifest, loaded_cfg))
            )
            if net_needs_run:
                net_cmd = [
                    *cli_base, "network",
                    "--spikes", str(layout.features / "sorted_unit_spikes.parquet"),
                    "--events", str(events_csv),
                    "--recording-id", rid,
                    "--config", str(cfg_path),
                    "-o", str(layout.network),
                ]
                if (layout.artifacts / "bad_intervals.parquet").is_file():
                    net_cmd += ["--bad-intervals", str(layout.artifacts / "bad_intervals.parquet")]
                for p_cand in (
                    layout.pulses / "stim_pulses.parquet",
                    layout.artifacts / "stim_pulses.parquet",
                    deriv / "metadata" / "pulses.csv",
                ):
                    if p_cand.is_file():
                        net_cmd += ["--pulses", str(p_cand)]
                        break
                _run_stage_cmd(net_cmd, env=env, stage_label=f"network:{rid}")

    bundle = freeze_canonical_bundle(
        deriv,
        recordings_path=deriv / "metadata" / "recordings.csv",
        events_path=events_csv,
        sorter=used_sorter,
        pipeline_config=loaded_cfg,
        ignore_manual_curation=ignore_manual_curation,
    )
    _update_project_state(
        ctx["project_dir"],
        phase="bundle_locked",
        active_sorter=used_sorter,
        n_locked_recordings=len(bundle.recording_ids),
    )
    typer.echo(f"Canonical MEA Bundle locked at {bundle_lock_path(deriv)} ({len(bundle.recording_ids)} recordings).")
    typer.echo(f"Run downstream analysis in seconds: mea analyze {ctx['project_dir']} --recipe {ctx['default_recipe']}")


def analyze_cmd(
    project: Annotated[Path, typer.Argument(help="Project folder or derivatives root.")],
    recipe: Annotated[
        str | None, typer.Option("--recipe", "-r", help=f"Standard recipe: {' | '.join(AVAILABLE_RECIPES)}")
    ] = None,
    detrend: Annotated[
        bool,
        typer.Option(
            "--detrend/--no-detrend",
            help="Apply baseline-washout rundown detrending in washin-washout (default: off to preserve irreversible drug effects).",
        ),
    ] = False,
    submode: Annotated[
        str, typer.Option("--submode", help="For blocker-challenge: auto | pulse_evoked | chemical_challenge.")
    ] = "auto",
    vehicle_arm: Annotated[
        str, typer.Option("--vehicle-arm", help="Vehicle control arm name for DiD / cohort rundown.")
    ] = "Vehicle",
    treatment_arm: Annotated[
        str | None, typer.Option("--treatment-arm", help="Optional treatment arm name for cohort-compare DiD.")
    ] = None,
    healthy_group: Annotated[
        str | None, typer.Option("--healthy-group", help="Optional healthy/control reference group for cohort-compare.")
    ] = None,
    disease_group: Annotated[
        str | None, typer.Option("--disease-group", help="Optional disease/target group for cohort-compare.")
    ] = None,
    output_dir: Annotated[
        Path | None, typer.Option("--output-dir", "-o", help="Optional custom output directory for recipe artifacts.")
    ] = None,
    min_n: Annotated[
        int, typer.Option("--min-n", help="Minimum biological replicates N required for hypothesis p-values.")
    ] = 6,
) -> None:
    """Run a standard downstream recipe on the hash-locked `CanonicalMEABundle`."""
    ctx = resolve_project_context(project)
    chosen = recipe or ctx["default_recipe"]
    summary = run_standard_recipe(
        ctx["derivatives_dir"],
        chosen,
        output_dir=output_dir,
        detrend=detrend,
        submode=submode,
        vehicle_arm=vehicle_arm,
        treatment_arm=treatment_arm,
        healthy_group=healthy_group,
        disease_group=disease_group,
        minimum_n_for_test=min_n,
    )
    _update_project_state(ctx["project_dir"], last_recipe=chosen, last_recipe_dir=summary["output_dir"])
    typer.echo(
        f"Recipe {chosen!r} complete ({summary['n_inference_units']} {summary['inference_unit_type']}s) -> {summary['output_dir']}"
    )
    typer.echo(f"Generate full HTML report & Methods draft: mea report {ctx['project_dir']}")


def report_cmd(
    project: Annotated[Path, typer.Argument(help="Project folder or derivatives root.")],
) -> None:
    """Generate `summary_report.html` and auto-filled English `methods_draft.md`."""
    ctx = resolve_project_context(project)
    deriv: Path = ctx["derivatives_dir"]
    if list_recording_ids(deriv) and not (deriv / "qc_report.html").is_file():
        generate_qc_report_html(deriv)
    html_path, methods_path = generate_summary_report_html(deriv)
    _update_project_state(ctx["project_dir"], summary_report_html=str(html_path), methods_draft_md=str(methods_path))
    typer.echo(f"Summary HTML report : {html_path}")
    typer.echo(f"English Methods draft: {methods_path}")


def clean_cmd(
    project: Annotated[Path, typer.Argument(help="Project folder or derivatives root.")],
    apply: Annotated[bool, typer.Option("--apply", help="Actually delete eligible prepared_ap/recording.dat caches.")] = False,
    minimum_gib: Annotated[float, typer.Option("--minimum-gib", help="Minimum size in GiB to include.")] = 0.5,
    force_unlocked: Annotated[
        bool, typer.Option("--force-unlocked", help="Allow deletion even if bundle_lock.json is absent.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Safely inventory or delete reproducible `prepared_ap/recording.dat` caches after bundle lock."""
    ctx = resolve_project_context(project)
    deriv: Path = ctx["derivatives_dir"].resolve()
    if apply and not force_unlocked:
        if not bundle_lock_path(deriv).is_file():
            raise typer.BadParameter(
                f"Refusing to delete prepared_ap caches before {BUNDLE_LOCK_NAME} is frozen! "
                "Complete `mea resume` first so SUA curation and features are verified, or pass --force-unlocked."
            )
        try:
            load_canonical_bundle(deriv, verify_hashes=True)
        except Exception as exc:
            raise typer.BadParameter(
                f"Refusing to delete prepared_ap caches because {BUNDLE_LOCK_NAME} failed "
                f"SHA-256 verification ({exc}). Re-freeze with `mea resume` or pass --force-unlocked."
            ) from exc
    cmd = [
        sys.executable,
        "-m",
        "maxone_mea.cli_human.cache_cleaner",
        str(deriv),
        "--minimum-gib",
        str(minimum_gib),
    ]
    if apply:
        cmd += ["--apply", "--confirm-root", str(deriv)]
    proc = _run_stage_cmd(cmd, env=_py_env(), stage_label="cache-clean", capture_output=True)
    if as_json:
        typer.echo(proc.stdout.rstrip())
        return
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        typer.echo(proc.stdout.rstrip())
        return
    mode_lbl = "APPLIED (deleted)" if payload.get("applied") else "DRY RUN (no files deleted)"
    typer.echo(f"Cache Clean [{mode_lbl}] under {payload.get('root', deriv)}")
    typer.echo(
        f"  Eligible caches : {payload.get('n_candidates', 0)} file(s), "
        f"{float(payload.get('total_gib', 0.0)):.2f} GiB"
    )
    if not payload.get("applied") and int(payload.get("n_candidates", 0)) > 0:
        typer.echo(f"  Re-run with --apply to reclaim disk space: mea clean {ctx['project_dir']} --apply")


_HUMAN_COMMANDS = (
    ("doctor", doctor_cmd),
    ("init", init_cmd),
    ("precheck", precheck_cmd),
    ("upstream", upstream_cmd),
    ("status", status_cmd),
    ("resume", resume_cmd),
    ("analyze", analyze_cmd),
    ("report", report_cmd),
    ("clean", clean_cmd),
)


def register_human_commands(app: typer.Typer) -> None:
    """Attach the 9 streamlined project-level commands to the main `mea` Typer application."""
    for name, handler in _HUMAN_COMMANDS:
        app.command(name, rich_help_panel=HUMAN_PANEL)(handler)
