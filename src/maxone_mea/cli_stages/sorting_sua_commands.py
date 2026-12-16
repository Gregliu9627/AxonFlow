"""Sorting, postprocessing, binary preparation, unit-features, and network CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer

from ..celltypes import (
    cluster_waveform_features_detailed,
    extract_normalized_templates,
    extract_template_features,
    waveform_eligible_mask,
)
from ..config import load_config
from ..contracts import read_table
from ..features import unit_condition_features
from ..network import compute_sttc_edges, detect_network_bursts, summarize_network
from ..paths import AUTOMATIC_METRICS_NAME, CURATED_METRICS_NAME, recording_id_from_path, run_manifest_path
from ..postprocessing import analyze_sorting
from ..provenance import input_fingerprint, write_run_manifest
from ..sorting import (
    load_saved_sorting,
    prepare_sorting_binary,
    run_sorting,
    run_sorting_from_prepared_binary,
)
from .common import (
    DEFAULT_CONFIG_PATH,
    ConfigOption,
    _check_events_binding,
    _default_recording_id,
    _gated_quality_metrics,
    _mkdir,
    _resolve_effective_channel_qc_path,
    _resolve_pulses_path,
    _stage_config,
    _validate_recording_option,
)


def sort_command(
    h5_path: Annotated[Path, typer.Option("--recording", callback=_validate_recording_option)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    channel_qc_path: Annotated[Path | None, typer.Option("--channel-qc", exists=True, readable=True)] = None,
    bad_intervals_path: Annotated[
        Path | None, typer.Option("--bad-intervals", exists=True, readable=True)
    ] = None,
    pulses_path: Annotated[Path | None, typer.Option("--pulses", exists=True, readable=True)] = None,
    sorter: Annotated[str | None, typer.Option(help="Override the configured sorter.")] = None,
    duration_s: Annotated[
        float | None, typer.Option(help="Smoke test only: sort the initial N seconds.")
    ] = None,
    max_channels: Annotated[
        int | None, typer.Option(help="Smoke test only: deterministic channel subset.")
    ] = None,
    recording_id: Annotated[
        str | None,
        typer.Option(
            "--recording-id",
            help="Recording key used to select bad-interval rows (default: the H5 stem).",
        ),
    ] = None,
    allow_filtered_input_for_native_sorter: Annotated[
        bool,
        typer.Option(
            "--allow-filtered-input-for-native-sorter",
            help=(
                "Escape hatch: run a native-preprocessing sorter (kilosort*) on "
                "externally band-passed traces anyway (double filtering). The "
                "default error is correct — keep "
                "preprocessing.kilosort_native_preprocessing true instead."
            ),
        ),
    ] = False,
) -> None:
    """Run sorting. Omit duration/max-channels for a production full-recording run."""
    cfg = load_config(config)
    if sorter is not None:
        cfg.setdefault("sorting", {})["primary_sorter"] = str(sorter)
    resolved_qc_path = _resolve_effective_channel_qc_path(
        channel_qc_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    channel_qc = pd.read_parquet(resolved_qc_path) if resolved_qc_path else None
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    resolved_pulses_path = _resolve_pulses_path(
        pulses_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    pulses_df = read_table(resolved_pulses_path) if resolved_pulses_path else None
    _, summary = run_sorting(
        h5_path=h5_path,
        output_dir=output_dir,
        preprocessing_config=_stage_config(cfg, "preprocessing"),
        sorting_config=cfg["sorting"],
        channel_qc=channel_qc,
        bad_intervals=bad_intervals,
        sorter_name=sorter,
        duration_s=duration_s,
        max_channels=max_channels,
        recording_id=recording_id or _default_recording_id(h5_path),
        allow_filtered_input_for_native_sorter=allow_filtered_input_for_native_sorter,
        pulses=pulses_df,
    )
    write_run_manifest(
        run_manifest_path(Path(output_dir)),
        command="sort",
        inputs=[h5_path]
        + ([resolved_qc_path] if resolved_qc_path else [])
        + ([bad_intervals_path] if bad_intervals_path else [])
        + ([resolved_pulses_path] if resolved_pulses_path else []),
        config=cfg,
        extra=summary,
    )
    typer.echo(f"Sorting complete: {summary['n_units']} units ({summary['sorter_name']})")


def _export_postprocess_waveforms_and_clusters(
    analyzer,
    metrics: pd.DataFrame,
    recording_id: str,
    output_dir: Path,
    cfg: dict,
):
    """Extract templates/waveform features, run per-recording W clustering, and write parquets."""
    waveform_features = extract_template_features(
        analyzer,
        fit_unit_ids=set(
            metrics.loc[waveform_eligible_mask(metrics, cfg["waveform_clustering"]), "unit_id"].astype(str)
        ),
        waveform_upsample_factor=int(cfg["waveform_clustering"].get("waveform_upsample_factor", 10)),
        exclude_positive_inverted_from_pca_fit=bool(
            cfg["waveform_clustering"].get("exclude_positive_inverted_from_somatic_fit", False)
        ),
    )
    if "recording_id" not in waveform_features:
        waveform_features.insert(0, "recording_id", recording_id)
    waveform_features_for_export = waveform_features.copy()
    waveform_features_for_export.attrs = {}
    waveform_features_for_export.to_parquet(output_dir / "unit_waveform_features.parquet", index=False)

    template_waveforms = extract_normalized_templates(analyzer)
    if "recording_id" not in template_waveforms:
        template_waveforms.insert(0, "recording_id", recording_id)
    template_waveforms.to_parquet(output_dir / "unit_template_waveforms.parquet", index=False)

    clustering = cluster_waveform_features_detailed(waveform_features, metrics, cfg["waveform_clustering"])
    clustering.assignments.to_parquet(output_dir / "putative_waveform_classes.parquet", index=False)
    clustering.centers.to_parquet(output_dir / "waveform_cluster_centers.parquet", index=False)
    clustering.model_diagnostics.to_parquet(
        output_dir / "waveform_cluster_model_diagnostics.parquet", index=False
    )
    clustering.sensitivity_assignments.to_parquet(
        output_dir / "waveform_cluster_sensitivity_assignments.parquet", index=False
    )
    clustering.feature_manifest.to_parquet(
        output_dir / "waveform_cluster_feature_manifest.parquet", index=False
    )
    clustering.pca_explained_variance.to_parquet(
        output_dir / "waveform_cluster_pca_explained_variance.parquet", index=False
    )
    clustering.selection_summary.to_parquet(
        output_dir / "waveform_cluster_selection_summary.parquet", index=False
    )
    clustering.feature_modality_diagnostics.to_parquet(
        output_dir / "waveform_cluster_feature_modality_diagnostics.parquet", index=False
    )
    return clustering


def postprocess_command(
    h5_path: Annotated[Path, typer.Option("--recording", callback=_validate_recording_option)],
    sorting_path: Annotated[Path, typer.Option("--sorting", exists=True, readable=True)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    recording_id: Annotated[str | None, typer.Option("--recording-id")] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    channel_qc_path: Annotated[Path | None, typer.Option("--channel-qc", exists=True, readable=True)] = None,
    bad_intervals_path: Annotated[
        Path | None,
        typer.Option(
            "--bad-intervals",
            exists=True,
            readable=True,
            help=(
                "artifacts/bad_intervals.parquet; enables valid-time quality "
                "metrics and masks the H5 fallback recording."
            ),
        ),
    ] = None,
    prepared_binary_path: Annotated[
        Path | None, typer.Option("--prepared-binary", exists=True, readable=True)
    ] = None,
    prepared_metadata_path: Annotated[
        Path | None, typer.Option("--prepared-metadata", exists=True, readable=True)
    ] = None,
    events_path: Annotated[
        Path | None,
        typer.Option(
            "--events",
            exists=True,
            readable=True,
            help="Optional reviewed events table; protects SUA curation during depolarizing challenges.",
        ),
    ] = None,
    pulses_path: Annotated[Path | None, typer.Option("--pulses", exists=True, readable=True)] = None,
) -> None:
    """Compute sparse waveforms, quality metrics, locations, and SUA tiers."""
    cfg = load_config(config)
    output_dir = _mkdir(output_dir)
    resolved_qc_path = _resolve_effective_channel_qc_path(
        channel_qc_path,
        bad_intervals_path=bad_intervals_path,
        output_dir=output_dir,
        upgrade_when_none=True,
    )
    channel_qc = pd.read_parquet(resolved_qc_path) if resolved_qc_path else None
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    events_df = read_table(events_path) if events_path else None
    resolved_pulses_path = _resolve_pulses_path(
        pulses_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    if events_path is not None:
        _check_events_binding(bad_intervals_path or channel_qc_path, events_path)
    pulses_df = read_table(resolved_pulses_path) if resolved_pulses_path else None
    out_resolved = output_dir.expanduser().resolve()
    recording_id = recording_id or recording_id_from_path(out_resolved) or out_resolved.parent.name
    metrics, analyzer = analyze_sorting(
        h5_path=h5_path,
        sorting_path=sorting_path,
        analyzer_dir=output_dir / "sorting_analyzer",
        preprocessing_config=_stage_config(cfg, "preprocessing"),
        curation_config=cfg["curation"],
        postprocessing_config=cfg.get("postprocessing", {}),
        channel_qc=channel_qc,
        prepared_binary_path=prepared_binary_path,
        prepared_metadata_path=prepared_metadata_path,
        bad_intervals=bad_intervals,
        recording_id=recording_id,
        events=events_df,
        pulses=pulses_df,
    )
    if "recording_id" not in metrics:
        metrics.insert(0, "recording_id", recording_id)
    metrics.to_parquet(output_dir / "unit_quality_metrics.parquet", index=False)

    clustering = _export_postprocess_waveforms_and_clusters(analyzer, metrics, recording_id, output_dir, cfg)
    duplicate_pairs = getattr(analyzer, "_maxone_duplicate_candidate_pairs", pd.DataFrame())
    duplicate_pairs.to_parquet(output_dir / "duplicate_unit_candidates.parquet", index=False)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="postprocess",
        metadata_inputs={"events": events_path},
        inputs=[h5_path, sorting_path]
        + ([resolved_qc_path] if resolved_qc_path else [])
        + ([bad_intervals_path] if bad_intervals_path else [])
        + ([resolved_pulses_path] if (resolved_pulses_path and resolved_pulses_path.exists()) else [])
        + ([prepared_binary_path] if prepared_binary_path else [])
        + ([prepared_metadata_path] if prepared_metadata_path else [])
        + ([events_path] if events_path else []),
        config=cfg,
        extra={
            "recording_id": recording_id,
            "n_units": len(metrics),
            "n_waveform_clusters": int(clustering.selection_summary.iloc[0]["selected_k"]),
            "waveform_clustering_outcome": str(clustering.selection_summary.iloc[0]["outcome"]),
            "waveform_clustering_selection_reason": str(
                clustering.selection_summary.iloc[0]["selection_reason"]
            ),
            "selected_waveform_model": str(
                clustering.model_diagnostics.loc[
                    clustering.model_diagnostics["selected_primary"].fillna(False),
                    "model_id",
                ].iloc[0]
            ),
            "n_duplicate_candidates": int(
                duplicate_pairs.get("duplicate_candidate", pd.Series(dtype=bool)).fillna(False).sum()
            ),
        },
    )
    typer.echo(f"Postprocessed {len(metrics)} units")


def prepare_command(
    h5_path: Annotated[Path, typer.Option("--recording", callback=_validate_recording_option)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    channel_qc_path: Annotated[Path | None, typer.Option("--channel-qc", exists=True, readable=True)] = None,
    bad_intervals_path: Annotated[
        Path | None, typer.Option("--bad-intervals", exists=True, readable=True)
    ] = None,
    pulses_path: Annotated[Path | None, typer.Option("--pulses", exists=True, readable=True)] = None,
    sorter: Annotated[
        str | None, typer.Option("--sorter", help="Override sorting.primary_sorter when preparing AP binary.")
    ] = None,
    recording_id: Annotated[
        str | None,
        typer.Option(
            "--recording-id",
            help="Recording key used to select bad-interval rows (default: the H5 stem).",
        ),
    ] = None,
) -> None:
    """Materialize centered/masked AP data before launching a GPU sorter."""
    cfg = load_config(config)
    if sorter is not None:
        cfg.setdefault("sorting", {})["primary_sorter"] = str(sorter)
    resolved_qc_path = _resolve_effective_channel_qc_path(
        channel_qc_path,
        bad_intervals_path=bad_intervals_path,
        output_dir=output_dir,
        upgrade_when_none=True,
    )
    channel_qc = pd.read_parquet(resolved_qc_path) if resolved_qc_path else None
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    resolved_pulses_path = _resolve_pulses_path(
        pulses_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    pulses_df = read_table(resolved_pulses_path) if resolved_pulses_path else None
    binary_path, metadata = prepare_sorting_binary(
        h5_path=h5_path,
        output_dir=output_dir,
        preprocessing_config=_stage_config(cfg, "preprocessing"),
        sorting_config=cfg["sorting"],
        channel_qc=channel_qc,
        bad_intervals=bad_intervals,
        recording_id=recording_id or _default_recording_id(h5_path),
        pulses=pulses_df,
        sorter_name=sorter,
    )
    write_run_manifest(
        run_manifest_path(output_dir),
        command="prepare",
        inputs=[h5_path]
        + ([resolved_qc_path] if resolved_qc_path else [])
        + ([bad_intervals_path] if bad_intervals_path else [])
        + ([resolved_pulses_path] if resolved_pulses_path else []),
        config=cfg,
        extra={
            "binary_path": str(binary_path.resolve()),
            "n_channels": metadata["n_channels"],
            "n_frames": metadata["n_frames"],
            "expected_bytes": metadata["expected_bytes"],
            "fast_hash_blake2b": metadata["fast_hash_blake2b"],
            "signal_preprocessing": metadata["signal_preprocessing"],
            "n_pulses_blanked": int(len(pulses_df)) if pulses_df is not None else 0,
        },
    )
    typer.echo(f"Prepared {metadata['n_channels']} channels, {metadata['expected_bytes']:,} bytes")


def sort_prepared_command(
    binary_path: Annotated[Path, typer.Option("--binary", exists=True, readable=True)],
    metadata_path: Annotated[Path, typer.Option("--metadata", exists=True, readable=True)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    sorter: Annotated[str | None, typer.Option(help="Override the configured sorter.")] = None,
    allow_filtered_input_for_native_sorter: Annotated[
        bool,
        typer.Option(
            "--allow-filtered-input-for-native-sorter",
            help=(
                "Escape hatch: run a native-preprocessing sorter (kilosort*) on an "
                "externally filtered prepared binary anyway. The default error is "
                "correct — regenerate the binary with `prepare` instead."
            ),
        ),
    ] = False,
) -> None:
    """Run a sorter in a fresh process from a validated prepared AP binary."""
    cfg = load_config(config)
    if sorter is not None:
        cfg.setdefault("sorting", {})["primary_sorter"] = str(sorter)
    _, summary = run_sorting_from_prepared_binary(
        binary_path=binary_path,
        metadata_path=metadata_path,
        output_dir=output_dir,
        sorting_config=cfg["sorting"],
        sorter_name=sorter,
        allow_filtered_input_for_native_sorter=allow_filtered_input_for_native_sorter,
    )
    write_run_manifest(
        run_manifest_path(output_dir),
        command="sort-prepared",
        inputs=[binary_path, metadata_path],
        config=cfg,
        extra=summary,
    )
    typer.echo(f"Sorting complete: {summary['n_units']} units ({summary['sorter_name']})")


def _resolve_unit_channels_from_quality(quality_metrics_path: Path | None) -> dict[str, str]:
    """Map unit_id -> main channel from sibling waveform features or quality metrics."""
    unit_channels: dict[str, str] = {}
    if quality_metrics_path is None:
        return unit_channels
    wf_sibling = quality_metrics_path.parent / "unit_waveform_features.parquet"
    def _norm_ch_id(raw_ch: object) -> str:
        if raw_ch is None or pd.isna(raw_ch):
            return ""
        text = str(raw_ch).strip()
        if text.endswith(".0") and text[:-2].lstrip("-").isdigit():
            return text[:-2]
        return text

    if wf_sibling.exists():
        try:
            wf_df = pd.read_parquet(wf_sibling)
            if {"unit_id", "main_channel_id"}.issubset(wf_df.columns):
                for uid_v, ch_v in zip(wf_df["unit_id"].astype(str), wf_df["main_channel_id"], strict=True):
                    ch_norm = _norm_ch_id(ch_v)
                    if ch_norm:
                        unit_channels[uid_v] = ch_norm
        except Exception:
            pass
    if not unit_channels:
        qm_df = pd.read_parquet(quality_metrics_path)
        for ch_col in ("main_channel_id", "extremum_channel_id", "channel_id"):
            if {"unit_id", ch_col}.issubset(qm_df.columns):
                for uid_v, ch_v in zip(qm_df["unit_id"].astype(str), qm_df[ch_col], strict=True):
                    ch_norm = _norm_ch_id(ch_v)
                    if ch_norm:
                        unit_channels[uid_v] = ch_norm
                break
    return unit_channels


def unit_features_command(
    sorting_path: Annotated[Path, typer.Option("--sorting", exists=True, readable=True)],
    events_path: Annotated[Path, typer.Option("--events", exists=True, readable=True)],
    recording_id: Annotated[str, typer.Option("--recording-id")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    bad_intervals_path: Annotated[
        Path | None, typer.Option("--bad-intervals", exists=True, readable=True)
    ] = None,
    pulses_path: Annotated[Path | None, typer.Option("--pulses", exists=True, readable=True)] = None,
    quality_metrics_path: Annotated[
        Path | None, typer.Option("--quality-metrics", exists=True, readable=True)
    ] = None,
    quality_tiers: Annotated[
        str,
        typer.Option(
            "--quality-tiers",
            help="Comma-separated tiers retained when --quality-metrics is supplied.",
        ),
    ] = "SUA_strict,SUA_lenient",
    ignore_manual_curation: Annotated[
        bool,
        typer.Option(
            "--ignore-manual-curation",
            help=(
                "Bypass the mandatory manual review and use the automatic "
                "quality tiers (also enabled by MEA_IGNORE_MANUAL_CURATION). "
                "Recorded in the run manifest."
            ),
        ),
    ] = False,
) -> None:
    """Compute condition-wise firing and ISI features for manually reviewed SUA."""
    _check_events_binding(bad_intervals_path, events_path)
    cfg = load_config(config)
    quality_metrics_path, curation_audit = _gated_quality_metrics(
        quality_metrics_path, ignore_manual_curation
    )
    sorting = load_saved_sorting(sorting_path)
    selected_tiers: list[str] | None = None
    if quality_metrics_path is not None:
        quality_metrics = pd.read_parquet(quality_metrics_path)
        selected_tiers = [item.strip() for item in quality_tiers.split(",") if item.strip()]
        if not selected_tiers:
            raise typer.BadParameter("--quality-tiers must contain at least one tier")
        selected_mask = quality_metrics["quality_tier"].isin(selected_tiers)
        if "quality_tier_enhanced" in quality_metrics:
            selected_mask |= quality_metrics["quality_tier_enhanced"].isin(selected_tiers)
        selected_ids = quality_metrics.loc[selected_mask, "unit_id"].astype(str)
        available = {str(unit_id): unit_id for unit_id in sorting.unit_ids}
        unit_ids = [available[unit_id] for unit_id in selected_ids if unit_id in available]
        if not unit_ids:
            typer.echo(
                f"WARNING: no sorting units match quality tiers {', '.join(selected_tiers)} "
                "(e.g. all candidates manually excluded); writing empty, schema-stable feature tables.",
                err=True,
            )
        sorting = sorting.select_units(unit_ids)
    events = read_table(events_path)
    events = events.loc[events["recording_id"].astype(str) == str(recording_id)]
    if events.empty:
        raise typer.BadParameter(f"No events for {recording_id}")
    summary_path = sorting_path.parent / "sorting_summary.json"
    sorting_duration_s = None
    if summary_path.exists():
        sorting_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        sorting_duration_s = sorting_summary.get("duration_s")
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    resolved_pulses_path = _resolve_pulses_path(
        pulses_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    pulses_df = read_table(resolved_pulses_path) if resolved_pulses_path else None
    unit_channels = _resolve_unit_channels_from_quality(quality_metrics_path)
    features, spikes = unit_condition_features(
        sorting,
        events,
        cfg["features"],
        recording_id,
        sorting_duration_s=sorting_duration_s,
        bad_intervals=bad_intervals,
        pulses=pulses_df,
        unit_channels=unit_channels or None,
    )
    output_dir = _mkdir(output_dir)
    features_file = output_dir / "unit_condition_features.parquet"
    spikes_file = output_dir / "sorted_unit_spikes.parquet"
    features.to_parquet(features_file, index=False)
    spikes.to_parquet(spikes_file, index=False)
    unit_spike_counts = {
        str(uid): int(len(sorting.get_unit_spike_train(unit_id=uid, segment_index=0)))
        for uid in sorting.unit_ids
    }
    write_run_manifest(
        run_manifest_path(output_dir),
        command="unit-features",
        metadata_inputs={"events": events_path},
        inputs=[sorting_path, events_path]
        + ([bad_intervals_path] if bad_intervals_path else [])
        + ([resolved_pulses_path] if resolved_pulses_path else [])
        + ([quality_metrics_path] if quality_metrics_path else []),
        config=cfg,
        extra={
            "n_units": int(features["unit_id"].nunique()),
            "n_spikes": len(spikes),
            "quality_tiers": selected_tiers,
            "manual_curation": curation_audit,
            "unit_spike_counts": unit_spike_counts,
            "output_fingerprints": {
                "sorted_unit_spikes.parquet": input_fingerprint(spikes_file),
                "unit_condition_features.parquet": input_fingerprint(features_file),
            },
        },
    )
    typer.echo(f"Computed condition features for {features['unit_id'].nunique()} units")


def _filter_duplicate_candidate_spikes(
    spikes: pd.DataFrame,
    spikes_path: Path,
    node_column: str,
    include_duplicate_candidates: bool,
) -> tuple[pd.DataFrame, int, Path | None]:
    """Exclude duplicate_candidate_exclude units from network burst/STTC spikes when configured."""
    if node_column != "unit_id" or include_duplicate_candidates or spikes.empty:
        return spikes, 0, None
    spikes_res = spikes_path.expanduser().resolve()
    qm_dir_candidates = (spikes_res.parent, spikes_res.parent.parent / "sua")
    qm_path: Path | None = None
    for qm_dir in qm_dir_candidates:
        cur_p = qm_dir / "unit_quality_metrics_manual_curated.parquet"
        auto_p = qm_dir / "unit_quality_metrics.parquet"
        if cur_p.exists():
            if auto_p.exists():
                try:
                    from ..waveform_review import verify_manual_curation_freshness

                    verify_manual_curation_freshness(cur_p, auto_p)
                    qm_path = cur_p
                    break
                except ValueError:
                    qm_path = auto_p
                    break
            qm_path = cur_p
            break
        if auto_p.exists():
            qm_path = auto_p
            break
    if qm_path is None:
        return spikes, 0, None
    try:
        qm_tbl = pd.read_parquet(qm_path)
        if {"unit_id", "duplicate_candidate_exclude"}.issubset(qm_tbl.columns):
            dup_rows = qm_tbl.loc[qm_tbl["duplicate_candidate_exclude"].fillna(False).astype(bool)]
            if not dup_rows.empty:
                if "recording_id" in dup_rows.columns and "recording_id" in spikes.columns:
                    dup_keys = set(
                        zip(dup_rows["recording_id"].astype(str), dup_rows["unit_id"].astype(str), strict=True)
                    )
                    keep_mask = [
                        (r, u) not in dup_keys
                        for r, u in zip(
                            spikes["recording_id"].astype(str), spikes["unit_id"].astype(str), strict=True
                        )
                    ]
                    # The metrics table includes tiers and manually deleted units
                    # that never reached the network input. Count only removals.
                    removed = spikes.loc[~np.asarray(keep_mask), ["recording_id", "unit_id"]]
                    return spikes.loc[keep_mask].copy(), len(removed.drop_duplicates()), qm_path
                dup_ids = set(dup_rows["unit_id"].astype(str))
                spike_ids = spikes["unit_id"].astype(str)
                removed = spike_ids.isin(dup_ids)
                return spikes.loc[~removed].copy(), int(spike_ids[removed].nunique()), qm_path
        return spikes, 0, qm_path
    except Exception as exc:
        import warnings

        warnings.warn(
            f"Could not read duplicate-candidate flags from {qm_path}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return spikes, 0, None


def network_command(
    spikes_path: Annotated[Path, typer.Option("--spikes", exists=True, readable=True)],
    events_path: Annotated[Path, typer.Option("--events", exists=True, readable=True)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    node_column: Annotated[str, typer.Option(help="unit_id for SUA or channel_id for MUA.")] = "unit_id",
    bad_intervals_path: Annotated[
        Path | None, typer.Option("--bad-intervals", exists=True, readable=True)
    ] = None,
    pulses_path: Annotated[Path | None, typer.Option("--pulses", exists=True, readable=True)] = None,
    recording_id: Annotated[
        str | None,
        typer.Option(
            "--recording-id",
            help="Optional recording id fallback used when spikes table is empty (0 curated units).",
        ),
    ] = None,
    include_duplicate_candidates: Annotated[
        bool,
        typer.Option(
            "--include-duplicate-candidates",
            help="Include units flagged duplicate_candidate_exclude in sibling quality_metrics.",
        ),
    ] = False,
) -> None:
    """Detect network bursts and compute condition-wise STTC edges."""
    _check_events_binding(bad_intervals_path, events_path)
    cfg = load_config(config)
    spikes = pd.read_parquet(spikes_path)
    spikes, excluded_duplicate_candidates_n, qm_used_path = _filter_duplicate_candidate_spikes(
        spikes, spikes_path, node_column, include_duplicate_candidates
    )
    events = read_table(events_path)
    recording_ids = set(spikes["recording_id"].dropna().astype(str).unique())
    if not recording_ids:
        fallback_rid = recording_id or recording_id_from_path(spikes_path)
        if fallback_rid:
            recording_ids = {str(fallback_rid)}
    events = events.loc[events["recording_id"].astype(str).isin(recording_ids)].copy()
    if "sorting_duration_s" in spikes.columns and not spikes.empty:
        duration_by_recording = (
            spikes.assign(_rid=spikes["recording_id"].astype(str))
            .groupby("_rid", observed=True)["sorting_duration_s"]
            .first()
        )
        clipped = []
        for rec_id_k, event_group in events.groupby(events["recording_id"].astype(str), observed=True):
            raw_dur = duration_by_recording.get(str(rec_id_k), np.nan)
            duration = float(raw_dur) if pd.notna(raw_dur) else float("nan")
            if np.isfinite(duration) and duration > 0.0:
                event_group = event_group.loc[event_group["start_s"] < duration].copy()
                event_group["stop_s"] = event_group["stop_s"].clip(upper=duration)
                clipped.append(event_group.loc[event_group["stop_s"] > event_group["start_s"]])
            else:
                clipped.append(event_group)
        events = pd.concat(clipped, ignore_index=True) if clipped else events.iloc[0:0].copy()
    if node_column not in spikes.columns:
        raise typer.BadParameter(f"{node_column!r} is not present in {spikes_path}")
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    resolved_pulses_path = _resolve_pulses_path(
        pulses_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    pulses_df = read_table(resolved_pulses_path) if resolved_pulses_path else None
    unit_channels: dict[str, str] | None = None
    wf_channel_path: Path | None = None
    if node_column == "unit_id":
        sua_dir_cand = qm_used_path.parent if qm_used_path is not None else (spikes_path.parent.parent / "sua")
        wf_cand = sua_dir_cand / "unit_waveform_features.parquet"
        if wf_cand.is_file():
            wf_channel_path = wf_cand
        qm_for_ch = qm_used_path
        if qm_for_ch is None:
            for cand_name in (CURATED_METRICS_NAME, AUTOMATIC_METRICS_NAME):
                cand_p = sua_dir_cand / cand_name
                if cand_p.is_file():
                    qm_for_ch = cand_p
                    break
        if qm_for_ch is not None:
            resolved_ch = _resolve_unit_channels_from_quality(qm_for_ch)
            if resolved_ch:
                unit_channels = resolved_ch
        elif wf_channel_path is not None:
            try:
                wf_df = pd.read_parquet(wf_channel_path)
                if {"unit_id", "main_channel_id"}.issubset(wf_df.columns):
                    unit_channels = {
                        str(u): str(c).strip().removesuffix(".0")
                        if str(c).strip().endswith(".0") and str(c).strip()[:-2].lstrip("-").isdigit()
                        else str(c).strip()
                        for u, c in zip(wf_df["unit_id"], wf_df["main_channel_id"], strict=True)
                        if pd.notna(c) and str(c).strip()
                    } or None
            except Exception:
                unit_channels = None
    output_dir = _mkdir(output_dir)
    bursts = detect_network_bursts(
        spikes,
        events,
        cfg["network"],
        node_column=node_column,
        bad_intervals=bad_intervals,
        pulses=pulses_df,
    )
    edges = compute_sttc_edges(
        spikes,
        events,
        cfg["network"],
        node_column=node_column,
        bad_intervals=bad_intervals,
        pulses=pulses_df,
        unit_channels=unit_channels,
    )
    summary, node_metrics = summarize_network(
        edges,
        bursts,
        descriptive_threshold=float(cfg["network"]["descriptive_edge_threshold"]),
        events=events,
        bad_intervals=bad_intervals,
        pulses=pulses_df,
    )
    bursts.to_parquet(output_dir / "network_bursts.parquet", index=False)
    edges.to_parquet(output_dir / "sttc_edges.parquet", index=False)
    summary.to_parquet(output_dir / "network_condition_summary.parquet", index=False)
    node_metrics.to_parquet(output_dir / "network_node_metrics.parquet", index=False)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="network",
        metadata_inputs={"events": events_path},
        inputs=[spikes_path, events_path]
        + ([bad_intervals_path] if bad_intervals_path else [])
        + ([resolved_pulses_path] if resolved_pulses_path else [])
        + ([qm_used_path] if qm_used_path is not None else [])
        + ([wf_channel_path] if wf_channel_path is not None else []),
        config=cfg,
        extra={
            "node_column": node_column,
            "n_bursts": len(bursts),
            "n_edges": len(edges),
            "descriptive_edge_threshold": cfg["network"]["descriptive_edge_threshold"],
            "include_duplicate_candidates": bool(include_duplicate_candidates),
            "excluded_duplicate_candidates_n": int(excluded_duplicate_candidates_n),
        },
    )
    typer.echo(f"Network complete: {len(bursts)} bursts, {len(edges)} STTC edges")
