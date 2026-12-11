"""Shared CLI helpers, path resolvers, and option types for AxonFlow stage commands."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Annotated

import pandas as pd
import typer

from ..config import _resolve_config_file, bundled_config_path
from ..contracts import read_table
from ..paths import run_manifest_path
from ..provenance import input_fingerprint, read_run_manifest

DEFAULT_CONFIG_PATH = bundled_config_path("default.yaml")


def _resolve_cli_config_path(value: Path) -> Path:
    resolved = _resolve_config_file(value)
    if not resolved.is_file():
        raise typer.BadParameter(f"Directory or file '{value}' does not exist.")
    return resolved


ConfigOption = Annotated[
    Path,
    typer.Option(
        "--config",
        "-c",
        callback=_resolve_cli_config_path,
        help="Pipeline YAML configuration (file path or bundled config name such as maxwell_pharmacology.yaml).",
    ),
]


def _mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_json(path: Path, payload: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _resolve_effective_channel_qc_path(
    channel_qc_path: Path | None,
    *,
    bad_intervals_path: Path | None = None,
    output_dir: Path | None = None,
    upgrade_when_none: bool = False,
) -> Path | None:
    """Auto-upgrade sampled ``qc/channel_qc.parquet`` to closed-loop ``channel_qc_effective.parquet``."""
    bad_res = bad_intervals_path.expanduser().resolve() if bad_intervals_path is not None else None
    out_res = output_dir.expanduser().resolve() if output_dir is not None else None
    if channel_qc_path is None:
        if upgrade_when_none and bad_res is not None:
            sibling = bad_res.parent / "channel_qc_effective.parquet"
            if sibling.is_file():
                return sibling
        return None
    qc_res = channel_qc_path.expanduser().resolve()
    if qc_res.name == "channel_qc_effective.parquet":
        return channel_qc_path
    if bad_res is not None:
        sibling = bad_res.parent / "channel_qc_effective.parquet"
        if sibling.is_file():
            return sibling
    if qc_res.name == "channel_qc.parquet":
        if qc_res.parent.name == "qc":
            sibling = qc_res.parent.parent / "artifacts" / "channel_qc_effective.parquet"
            if sibling.is_file():
                return sibling
        if out_res is not None:
            for base in (out_res.parent, out_res.parent.parent.parent):
                sibling = base / "artifacts" / "channel_qc_effective.parquet"
                if sibling.is_file():
                    return sibling
    return channel_qc_path


def _resolve_lfp_siblings(
    *,
    channel_qc_path: Path | None = None,
    bad_intervals_path: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path | None, Path | None]:
    """Locate sibling vendor MUA condition rates and resolved stimulus pulses for LFP/downstream stages."""
    bad_res = bad_intervals_path.expanduser().resolve() if bad_intervals_path is not None else None
    qc_res = channel_qc_path.expanduser().resolve() if channel_qc_path is not None else None
    out_res = output_dir.expanduser().resolve() if output_dir is not None else None

    rec_roots: list[Path] = []
    for candidate in (bad_res, qc_res):
        if candidate is not None and candidate.parent.name in {"artifacts", "qc"}:
            rec_roots.append(candidate.parent.parent)
    if out_res is not None:
        if out_res.name in {"lfp", "lfp_pac", "prepared_ap", "drift_audit", "vendor_mua"}:
            rec_roots.append(out_res.parent)
        if out_res.parent.parent.name == "spikes":
            rec_roots.append(out_res.parent.parent.parent)

    mua_path: Path | None = None
    pulses_path: Path | None = None
    # Match CanonicalMEABundle precedence: pulses/stim_pulses.parquet before artifacts/stim_pulses.parquet.
    for root in rec_roots:
        if mua_path is None:
            cand_mua = root / "vendor_mua" / "vendor_mua_condition_rates.parquet"
            if cand_mua.is_file():
                mua_path = cand_mua
        if pulses_path is None:
            for rel in (("pulses", "stim_pulses.parquet"), ("artifacts", "stim_pulses.parquet")):
                cand_p = root.joinpath(*rel)
                if cand_p.is_file():
                    pulses_path = cand_p
                    break
    if pulses_path is None and bad_res is not None:
        cand = bad_res.parent / "stim_pulses.parquet"
        if cand.is_file():
            pulses_path = cand
    return mua_path, pulses_path


def _resolve_pulses_path(
    pulses_path: Path | None,
    *,
    bad_intervals_path: Path | None = None,
    output_dir: Path | None = None,
) -> Path | None:
    """Resolve an explicit `--pulses` file or sibling `stim_pulses.parquet`."""
    if pulses_path is not None:
        return pulses_path
    _, sibling = _resolve_lfp_siblings(
        bad_intervals_path=bad_intervals_path,
        output_dir=output_dir,
    )
    return sibling


def _default_recording_id(h5_path: Path | str) -> str:
    from ..io import split_recording_paths

    parts = split_recording_paths(h5_path)
    return parts[0].stem if parts else Path(h5_path).stem


def _stage_config(cfg: dict, section: str) -> dict:
    """Attach the platform adapter to a stage without duplicating YAML keys."""
    result = dict(cfg[section])
    input_config = cfg.get("input", {})
    if "reader" in input_config:
        result["reader"] = input_config["reader"]
    if "reader_kwargs" in input_config:
        result["reader_kwargs"] = input_config["reader_kwargs"]
    if section in {"preprocessing", "lfp", "drift_audit"}:
        art_cfg = cfg.get("artifact_scan", {})
        if "adc_min_count" not in result and art_cfg.get("adc_min_count") is not None:
            result["adc_min_count"] = art_cfg["adc_min_count"]
        if "adc_max_count" not in result and art_cfg.get("adc_max_count") is not None:
            result["adc_max_count"] = art_cfg["adc_max_count"]
    return result


def _check_events_binding(artifact: Path | None, events: Path | None) -> None:
    """Also protect direct CLI calls that consume pipeline-generated QC or masks."""
    if artifact is None or events is None:
        return
    manifest = read_run_manifest(run_manifest_path(artifact.parent)) or {}
    if manifest.get("command") not in {"qc", "scan-artifacts"}:
        return  # standalone, user-supplied table
    saved = manifest.get("input_fingerprints", {})
    current_fp = input_fingerprint(events)
    meta_events = (manifest.get("metadata_inputs") or {}).get("events")
    if meta_events:
        if saved.get(meta_events) == current_fp:
            return
    else:
        inputs = manifest.get("inputs", [])
        pos = 1 if manifest["command"] == "qc" else 2
        if len(inputs) > pos and saved.get(inputs[pos]) == current_fp:
            return
    from click import get_current_context

    context = get_current_context(silent=True)
    if context and context.find_root().params.get("allow_stale_upstream"):
        typer.echo(f"WARNING: overriding different event binding on {artifact}", err=True)
        return
    raise typer.BadParameter(
        f"{artifact} was produced with a different or missing events table. "
        "Rerun qc and scan-artifacts with the current --events."
    )


def _read_many_tables(paths: list[Path] | None) -> pd.DataFrame:
    return pd.concat([read_table(path) for path in paths], ignore_index=True) if paths else pd.DataFrame()


def _write_table_pair(output_dir: Path, name: str, table: pd.DataFrame) -> None:
    table.to_parquet(output_dir / f"{name}.parquet", index=False)
    table.to_csv(output_dir / f"{name}.csv", index=False)


def _gated_quality_metrics(
    quality_metrics_path: Path | None, ignore_manual_curation: bool
) -> tuple[Path | None, dict]:
    """Run the shared manual-review gate at execution time (see waveform_review)."""
    from ..waveform_review import manual_curation_ignored, resolve_quality_metrics

    if quality_metrics_path is None:
        return None, {}
    try:
        resolved, audit = resolve_quality_metrics(
            quality_metrics_path,
            ignore_manual_curation=ignore_manual_curation or manual_curation_ignored(),
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    if audit["manual_curation_applied"]:
        typer.echo(f"Manual curation verified and applied: {resolved}")
    elif audit["manual_curation_ignored"]:
        typer.echo(f"Manual curation IGNORED on request; using {resolved}")
    return resolved, audit


def _validate_recording_option(value: Path | None) -> Path | None:
    """Validate single or `;`-separated multi-H5 recording paths for Typer CLI options."""
    if value is None:
        return None
    from ..io import split_recording_paths

    try:
        parts = split_recording_paths(value)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    for part in parts:
        if not part.exists():
            raise typer.BadParameter(f"Recording path does not exist: {part}")
        if not os.access(part, os.R_OK):
            raise typer.BadParameter(f"Recording path is not readable: {part}")
    return value
