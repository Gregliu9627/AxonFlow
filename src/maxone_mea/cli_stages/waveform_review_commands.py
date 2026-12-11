"""Manual waveform review export and curation-application CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer

from ..config import load_config
from ..paths import (
    AUTOMATIC_METRICS_NAME,
    CURATED_METRICS_NAME,
    MANUAL_CURATION_MANIFEST_NAME,
    detect_sorter,
    list_recording_ids,
    require_current_layout,
    run_manifest_path,
    stage_dir,
)
from ..provenance import full_sha256, read_run_manifest, write_run_manifest
from .common import (
    DEFAULT_CONFIG_PATH,
    ConfigOption,
    _mkdir,
    _resolve_effective_channel_qc_path,
)


def _review_layout(
    derivatives: Path, recording_ids: list[str] | None, sorter: str | None
) -> tuple[str, list[tuple[str, Path, Path]]]:
    """Resolve (sorter, [(recording_id, sua_dir, qc_dir)]) through the layout."""
    try:
        require_current_layout(derivatives)
        sorter_name = sorter or detect_sorter(derivatives)
    except SystemExit as error:
        raise typer.BadParameter(str(error)) from error
    selected = list(recording_ids) if recording_ids else list_recording_ids(derivatives)
    if not selected:
        raise typer.BadParameter(f"no recordings under {derivatives}/recordings")
    rows = []
    for recording_id in selected:
        try:
            sua_dir = stage_dir(derivatives, "sua", recording=recording_id, sorter=sorter_name)
            qc_dir = stage_dir(derivatives, "qc", recording=recording_id)
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
        rows.append((recording_id, sua_dir, qc_dir))
    return sorter_name, rows


def _collect_recording_review_payload(
    review_rows: list[tuple[str, Path, Path]],
    cfg: dict,
    *,
    primary_tiers: list[str],
    all_units: bool,
    max_spikes: int,
    quantile_low: float,
    quantile_high: float,
) -> tuple[list[pd.DataFrame], dict[str, dict], dict[str, np.ndarray], list[Path], dict[str, str], dict[str, int]]:
    """Load reviewable units, snippets, footprints, and time axes across recordings."""
    from ..waveform_review import (
        build_review_units,
        load_unit_footprints,
        load_unit_snippets,
        snippet_summary,
        unit_key,
    )

    unit_parts: list[pd.DataFrame] = []
    summaries: dict[str, dict] = {}
    time_axes: dict[str, np.ndarray] = {}
    inputs: list[Path] = []
    source_metrics_hashes: dict[str, str] = {}
    reviewable_counts: dict[str, int] = {}

    for _layout_recording_id, sua_dir, qc_dir in review_rows:
        quality_path = sua_dir / AUTOMATIC_METRICS_NAME
        features_path = sua_dir / "unit_waveform_features.parquet"
        channel_qc_path = _resolve_effective_channel_qc_path(qc_dir / "channel_qc.parquet")
        if not quality_path.exists() or not features_path.exists():
            raise typer.BadParameter(
                f"{sua_dir} is not a postprocessed SUA directory (run postprocess first)"
            )
        inputs.extend([quality_path, features_path])
        if channel_qc_path is not None and channel_qc_path.exists():
            inputs.append(channel_qc_path)
        quality_sha256 = full_sha256(quality_path)
        quality = pd.read_parquet(quality_path)
        features = pd.read_parquet(features_path)
        channel_qc = (
            pd.read_parquet(channel_qc_path)
            if channel_qc_path is not None and channel_qc_path.exists()
            else None
        )
        dup_path = sua_dir / "duplicate_unit_candidates.parquet"
        dup_pairs = pd.read_parquet(dup_path) if dup_path.is_file() else None
        units = build_review_units(
            quality,
            features,
            channel_qc,
            primary_tiers=primary_tiers,
            all_units=all_units,
            duplicate_pairs=dup_pairs,
        )
        if units.empty:
            empty_recording_id = (
                str(quality["recording_id"].iloc[0])
                if len(quality) and "recording_id" in quality
                else _layout_recording_id
            )
            source_metrics_hashes[empty_recording_id] = quality_sha256
            reviewable_counts[empty_recording_id] = 0
            typer.echo(f"No reviewable units in {sua_dir}; recorded as zero-unit review")
            continue
        review_unit_ids = [str(u) for u in units["unit_id"].tolist()]
        analyzer_obj = None
        analyzer_fs: float | None = None
        try:
            import spikeinterface as _si

            analyzer_obj = _si.load_sorting_analyzer(
                str(sua_dir / "sorting_analyzer"), load_extensions=True
            )
            analyzer_fs = float(analyzer_obj.sampling_frequency)
        except Exception:
            analyzer_obj = None
            analyzer_fs = None
        snippets = load_unit_snippets(
            str(sua_dir / "sorting_analyzer"),
            max_spikes_per_unit=max_spikes,
            unit_ids=review_unit_ids,
            analyzer=analyzer_obj,
        )
        try:
            footprints = load_unit_footprints(
                str(sua_dir / "sorting_analyzer"),
                unit_ids=review_unit_ids,
                analyzer=analyzer_obj,
            )
        except Exception:
            footprints = {}
        analyzer_recording_id = str(units["recording_id"].iloc[0])
        source_metrics_hashes[analyzer_recording_id] = quality_sha256
        reviewable_counts[analyzer_recording_id] = int(len(units))
        ms_before = float(cfg["postprocessing"].get("waveform_ms_before", 1.0))
        ms_after = float(cfg["postprocessing"].get("waveform_ms_after", 2.0))
        for unit_id in units["unit_id"]:
            key = unit_key(analyzer_recording_id, unit_id)
            if str(unit_id) not in snippets:
                raise typer.BadParameter(
                    f"{sua_dir}: unit {unit_id} is in the quality table but not in the sorting analyzer"
                )
            summary = snippet_summary(
                snippets[str(unit_id)], quantile_low=quantile_low, quantile_high=quantile_high
            )
            if str(unit_id) in footprints:
                summary["footprint"] = footprints[str(unit_id)]
            summaries[key] = summary
            n_samples = len(summary["mean"])
            if analyzer_fs is not None and analyzer_fs > 0:
                dt_ms = 1000.0 / analyzer_fs
                nbefore = int(round(ms_before * analyzer_fs / 1000.0))
                time_axes[key] = (np.arange(n_samples, dtype=float) - nbefore) * dt_ms
            else:
                dt_ms = (ms_before + ms_after) / max(1, n_samples)
                time_axes[key] = -ms_before + np.arange(n_samples, dtype=float) * dt_ms
        unit_parts.append(units)

    return unit_parts, summaries, time_axes, inputs, source_metrics_hashes, reviewable_counts


def export_waveform_review_command(
    derivatives: Annotated[
        Path,
        typer.Option(
            "--derivatives",
            exists=True,
            readable=True,
            help="Derivatives root (holds recordings/ and group/).",
        ),
    ],
    recording_ids: Annotated[
        list[str] | None,
        typer.Option(
            "--recording-id",
            help="Repeat to restrict to some recordings; default: every recording.",
        ),
    ] = None,
    sorter: Annotated[
        str | None,
        typer.Option("--sorter", help="Sorter tree to review; detected when only one carries SUA."),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option("--output-dir", "-o", help="Default: group/<sorter>/waveform_review."),
    ] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    all_units: Annotated[
        bool,
        typer.Option("--all-units", help="Also review units outside the primary SUA tiers."),
    ] = False,
) -> None:
    """Render one offline HTML page for manual spike-waveform review."""
    from ..waveform_review import (
        REVIEW_INDEX_COLUMNS,
        REVIEW_RECORDINGS_NAME,
        SOURCE_METRICS_HASH_COLUMN,
        build_review_index,
        build_units_payload,
        payload_fingerprint,
        render_review_html,
        triage_sort,
    )

    cfg = load_config(config)
    review_cfg = cfg.get("waveform_review", {})
    primary_tiers = list(review_cfg.get("primary_tiers", ["SUA_strict", "SUA_lenient"]))
    sorter_name, review_rows = _review_layout(derivatives, recording_ids, sorter)
    output_dir = _mkdir(output_dir or stage_dir(derivatives, "waveform_review", sorter=sorter_name))

    (
        unit_parts,
        summaries,
        time_axes,
        inputs,
        source_metrics_hashes,
        reviewable_counts,
    ) = _collect_recording_review_payload(
        review_rows,
        cfg,
        primary_tiers=primary_tiers,
        all_units=all_units,
        max_spikes=int(review_cfg.get("max_spikes_per_unit", 500)),
        quantile_low=float(review_cfg.get("snippet_quantile_low", 0.10)),
        quantile_high=float(review_cfg.get("snippet_quantile_high", 0.90)),
    )
    if unit_parts:
        ordered = triage_sort(pd.concat(unit_parts, ignore_index=True))
        ordered["n_review_waveforms"] = [int(summaries[key]["n_waveforms"]) for key in ordered["unit_key"]]
        index = build_review_index(ordered)
        payload = build_units_payload(ordered, summaries, time_ms=time_axes)
    else:
        ordered = pd.DataFrame(columns=["recording_id", "unit_key"])
        index = pd.DataFrame(columns=REVIEW_INDEX_COLUMNS)
        payload = []

    review_fingerprint = payload_fingerprint(payload)
    index["review_fingerprint"] = review_fingerprint
    index[SOURCE_METRICS_HASH_COLUMN] = index["recording_id"].astype(str).map(source_metrics_hashes)

    html_path = output_dir / "spike_waveform_review.html"
    index_path = output_dir / "waveform_review_index.csv"
    units_path = output_dir / "units.json"
    html_path.write_text(render_review_html(payload, review_fingerprint=review_fingerprint), encoding="utf-8")
    index.to_csv(index_path, index=False)
    pd.DataFrame(
        {
            "recording_id": list(source_metrics_hashes),
            SOURCE_METRICS_HASH_COLUMN: list(source_metrics_hashes.values()),
            "n_reviewable_units": [reviewable_counts[key] for key in source_metrics_hashes],
            "review_fingerprint": review_fingerprint,
        }
    ).to_csv(output_dir / REVIEW_RECORDINGS_NAME, index=False)
    units_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    write_run_manifest(
        run_manifest_path(output_dir),
        command="export-waveform-review",
        inputs=inputs,
        config=cfg,
        extra={
            "n_units": len(ordered),
            "n_recordings": int(len(source_metrics_hashes)),
            "n_recordings_without_reviewable_units": int(
                sum(count == 0 for count in reviewable_counts.values())
            ),
            "scope": "all_units" if all_units else "primary_sua_tiers",
            "primary_tiers": primary_tiers,
            "review_order": "duplicate_candidates, invalid waveform metrics, tier, ascending SNR",
            "default_semantics": "unmarked units pass; marked units are deleted",
            "review_numbers_are_stable": False,
            "review_fingerprint": review_fingerprint,
            "source_metrics_sha256": source_metrics_hashes,
            "html_sha256": full_sha256(html_path),
            "index_sha256": full_sha256(index_path),
            "units_json_sha256": full_sha256(units_path),
        },
    )
    typer.echo(
        f"Waveform review page ready: {len(ordered)} units from "
        f"{ordered['recording_id'].nunique()} recording(s) -> {html_path} "
        f"(page fingerprint {review_fingerprint})"
    )


def _apply_curation_to_recordings(
    review_rows: list[tuple[str, Path, Path]],
    binding: pd.DataFrame,
    decisions: pd.DataFrame,
    primary_tiers: list[str],
    allow_stale_metrics: bool,
) -> tuple[list[tuple[Path, pd.DataFrame]], dict[str, dict], bool]:
    """Validate source metric hashes and build curated quality-metrics tables per recording."""
    from ..waveform_review import (
        SOURCE_METRICS_HASH_COLUMN,
        check_curation_source_metrics,
        curate_quality_metrics,
    )

    exports: list[tuple[Path, pd.DataFrame]] = []
    per_recording: dict[str, dict] = {}
    stale_metrics_override_used = False
    for layout_recording_id, sua_dir, _qc_dir in review_rows:
        metrics_path = sua_dir / AUTOMATIC_METRICS_NAME
        if not metrics_path.exists():
            raise typer.BadParameter(f"{metrics_path} not found")
        metrics = pd.read_parquet(metrics_path)
        recording_id = str(metrics["recording_id"].iloc[0]) if len(metrics) else layout_recording_id
        try:
            metrics_audit = check_curation_source_metrics(
                binding, recording_id, metrics_path, allow_stale_metrics=allow_stale_metrics
            )
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
        stale_metrics_override_used |= bool(metrics_audit["stale_metrics_override"])
        curated = curate_quality_metrics(metrics, decisions, primary_tiers=primary_tiers)
        curated[SOURCE_METRICS_HASH_COLUMN] = metrics_audit["current_metrics_sha256"]
        curated_path = sua_dir / CURATED_METRICS_NAME
        exports.append((curated_path, curated))
        per_recording[recording_id] = {
            "n_units": int(len(curated)),
            "n_reviewed": int(curated["manual_waveform_reviewed"].sum()),
            "n_manually_excluded": int(curated["manual_waveform_exclude"].sum()),
            "n_primary_after_curation": int(curated["include_in_primary_sua_manual"].sum()),
            "curated_table": str(curated_path),
            "source_metrics_sha256": metrics_audit["current_metrics_sha256"],
            "stale_metrics_override": bool(metrics_audit["stale_metrics_override"]),
        }
        typer.echo(
            f"{recording_id}: {per_recording[recording_id]['n_manually_excluded']} units excluded, "
            f"{per_recording[recording_id]['n_primary_after_curation']} primary SUA remain"
        )
    return exports, per_recording, stale_metrics_override_used


def apply_waveform_curation_command(
    derivatives: Annotated[
        Path,
        typer.Option(
            "--derivatives",
            exists=True,
            readable=True,
            help="Derivatives root (holds recordings/ and group/).",
        ),
    ],
    review_dir: Annotated[
        Path | None,
        typer.Option(
            "--review-dir",
            exists=True,
            readable=True,
            help=(
                "Directory holding waveform_review_index.csv "
                "(default: group/<sorter>/waveform_review)."
            ),
        ),
    ] = None,
    recording_ids: Annotated[
        list[str] | None,
        typer.Option(
            "--recording-id",
            help="Repeat to restrict to some recordings; default: every recording.",
        ),
    ] = None,
    sorter: Annotated[
        str | None,
        typer.Option("--sorter", help="Sorter tree to review; detected when only one carries SUA."),
    ] = None,
    browser_csv: Annotated[
        Path | None,
        typer.Option(
            "--browser-csv",
            exists=True,
            readable=True,
            help="CSV downloaded from the review page (preferred: keyed on unit_key).",
        ),
    ] = None,
    numbers_file: Annotated[
        Path | None,
        typer.Option(
            "--numbers-file",
            exists=True,
            readable=True,
            help="Plain list of review numbers copied from the page (fallback).",
        ),
    ] = None,
    review_fingerprint: Annotated[
        str | None,
        typer.Option(
            "--review-fingerprint",
            help=(
                "Fingerprint printed on the review page. Required with "
                "--numbers-file: review numbers are only meaningful for one "
                "generated page."
            ),
        ),
    ] = None,
    output_dir: Annotated[Path | None, typer.Option("--output-dir", "-o")] = None,
    allow_stale_metrics: Annotated[
        bool,
        typer.Option(
            "--allow-stale-metrics",
            help=(
                "Escape hatch: apply the review although the quality-metrics "
                "table no longer matches the one the review was exported from "
                "(records stale_metrics_override in the manifest). The default "
                "abort is correct after a re-sort — re-export the review."
            ),
        ),
    ] = False,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
) -> None:
    """Apply a completed waveform review; unmarked units pass, marked ones are dropped."""
    from ..waveform_review import (
        DECISION_DELETE,
        REVIEW_RECORDINGS_NAME,
        SOURCE_METRICS_HASH_COLUMN,
        _decisions_from_keys,
        parse_browser_csv,
        parse_numbers_file,
    )

    cfg = load_config(config)
    review_cfg = cfg.get("waveform_review", {})
    primary_tiers = list(review_cfg.get("primary_tiers", ["SUA_strict", "SUA_lenient"]))
    if browser_csv is not None and numbers_file is not None:
        raise typer.BadParameter("Pass only one of --browser-csv or --numbers-file")
    sorter_name, review_rows = _review_layout(derivatives, recording_ids, sorter)
    review_dir = review_dir or stage_dir(derivatives, "waveform_review", sorter=sorter_name)
    index_path = review_dir / "waveform_review_index.csv"
    if not index_path.exists():
        raise typer.BadParameter(f"{index_path} not found; run export-waveform-review first")
    export_manifest = read_run_manifest(run_manifest_path(review_dir)) or {}
    index_hash = export_manifest.get("extra", {}).get("index_sha256")
    if index_hash and full_sha256(index_path) != index_hash:
        raise typer.BadParameter("The waveform review index changed after export. Export a fresh review page.")
    index = pd.read_csv(
        index_path,
        dtype={"unit_key": str, "recording_id": str, "unit_id": str, "review_fingerprint": str},
        keep_default_na=False,
    )
    if browser_csv is None and numbers_file is None and len(index):
        raise typer.BadParameter(
            "Pass exactly one of --browser-csv or --numbers-file (a decisions "
            "file may only be omitted when the review page lists no unit)"
        )
    recordings_path = review_dir / REVIEW_RECORDINGS_NAME
    binding = index.reindex(columns=["recording_id", SOURCE_METRICS_HASH_COLUMN]).dropna()
    if recordings_path.exists():
        binding = (
            pd.concat(
                [
                    binding,
                    pd.read_csv(recordings_path, dtype=str, keep_default_na=False).reindex(
                        columns=["recording_id", SOURCE_METRICS_HASH_COLUMN]
                    ),
                ],
                ignore_index=True,
            )
            .dropna()
            .drop_duplicates()
        )
    expected_fingerprint: str | None = None
    if "review_fingerprint" in index.columns and len(index):
        fingerprints = set(index["review_fingerprint"].astype(str).str.strip())
        if len(fingerprints) != 1:
            raise typer.BadParameter(
                f"{index_path} carries conflicting review fingerprints: {sorted(fingerprints)}"
            )
        expected_fingerprint = fingerprints.pop()
    decision_path = browser_csv if browser_csv is not None else numbers_file
    try:
        decisions = (
            _decisions_from_keys(index, set(), "no_reviewable_units")
            if decision_path is None
            else parse_browser_csv(
                decision_path.read_text(encoding="utf-8-sig"), index, expected_fingerprint=expected_fingerprint
            )
            if browser_csv is not None
            else parse_numbers_file(
                decision_path.read_text(encoding="utf-8-sig"),
                index,
                expected_fingerprint=expected_fingerprint,
                provided_fingerprint=review_fingerprint,
            )
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error

    output_dir = _mkdir(output_dir or review_dir)
    exports, per_recording, stale_metrics_override_used = _apply_curation_to_recordings(
        review_rows, binding, decisions, primary_tiers, allow_stale_metrics
    )
    for curated_path, curated in exports:
        curated.to_parquet(curated_path, index=False)
    decisions.to_csv(output_dir / "manual_waveform_decisions.csv", index=False)
    drops = decisions.loc[decisions["manual_decision"].eq(DECISION_DELETE)]
    drops.to_csv(output_dir / "manual_waveform_drop_units.csv", index=False)

    write_run_manifest(
        output_dir / MANUAL_CURATION_MANIFEST_NAME,
        command="apply-waveform-curation",
        inputs=[index_path] + ([decision_path] if decision_path is not None else []),
        config=cfg,
        extra={
            "decision_input": str(decision_path) if decision_path is not None else None,
            "decision_input_sha256": full_sha256(decision_path) if decision_path is not None else None,
            "review_index_sha256": full_sha256(index_path),
            "review_fingerprint": expected_fingerprint,
            "stale_metrics_override": stale_metrics_override_used,
            "n_reviewed_units": int(len(decisions)),
            "n_deleted_units": int(len(drops)),
            "default_semantics": "unmarked units pass; marked units are deleted",
            "preservation_policy": (
                "automated tiers frozen as automated_quality_tier[_enhanced]; "
                "unit_quality_metrics.parquet is never modified"
            ),
            "per_recording": per_recording,
        },
    )
