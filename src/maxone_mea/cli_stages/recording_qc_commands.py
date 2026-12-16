"""Inventory, QC, artifact scan, drift audit, vendor MUA, and array-waveform-map CLI commands."""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from ..artifacts import reconcile_channel_qc_with_artifacts, scan_artifacts
from ..config import load_config
from ..contracts import read_table
from ..drift_audit import audit_recording_drift
from ..events import parse_inventory_events, parse_inventory_timepoints
from ..io import build_inventory, extract_well_rec, inspect_maxwell_h5, load_recording
from ..paths import recording_id_from_path, run_manifest_path
from ..provenance import write_run_manifest
from ..qc import compute_sampled_qc
from ..stim_blanking import audit_optogenetic_becquerel_artifact, resolve_stimulus_pulses
from ..vendor_spikes import export_vendor_spikes
from .common import (
    DEFAULT_CONFIG_PATH,
    ConfigOption,
    _check_events_binding,
    _default_recording_id,
    _gated_quality_metrics,
    _mkdir,
    _resolve_effective_channel_qc_path,
    _resolve_pulses_path,
    _save_json,
    _stage_config,
    _validate_recording_option,
    _write_table_pair,
)


def inventory_command(
    input_glob: Annotated[str, typer.Option("--input-glob", help="Glob selecting MaxOne H5 files.")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    hash_mode: Annotated[str | None, typer.Option(help="none, fast, or full")] = None,
) -> None:
    """Audit H5 structure and create filename-derived perfusion intervals."""
    cfg = load_config(config)
    paths = sorted(Path(item) for item in glob.glob(input_glob))
    if not paths:
        raise typer.BadParameter(f"No files match: {input_glob}")
    output_dir = _mkdir(output_dir)
    selected_hash_mode = hash_mode or cfg["project"].get("hash_mode", "fast")
    well, rec = extract_well_rec(cfg.get("input", {}).get("reader_kwargs"))
    frame = build_inventory(paths, hash_mode=selected_hash_mode, well=well, rec=rec)
    frame.to_parquet(output_dir / "inventory.parquet", index=False)
    metadata_template = frame[["recording_id", "file_path"]].copy()
    metadata_template["animal_id"] = (
        metadata_template["recording_id"] if cfg["events"].get("one_recording_per_animal", False) else ""
    )
    metadata_template["slice_id"] = metadata_template["recording_id"]
    metadata_template["experimental_unit"] = cfg["events"].get("experimental_unit", "recording")
    metadata_template["experimental_unit_id"] = metadata_template["slice_id"]
    metadata_template["subject_id"] = metadata_template["animal_id"]
    metadata_template["group"] = ""
    for column in [
        "subject_group",
        "sex",
        "age",
        "brain_region",
        "hemisphere",
        "temperature_c",
        "perfusion_rate",
        "drug_concentration_notes",
        "operator",
        "chip_id",
        "notes",
    ]:
        metadata_template[column] = ""
    metadata_template.to_csv(output_dir / "recordings_metadata_template.csv", index=False)
    events, warnings = parse_inventory_events(frame, cfg["events"])
    events.to_csv(output_dir / "events.csv", index=False)
    events.to_csv(output_dir / "events_draft.csv", index=False)
    timepoints = parse_inventory_timepoints(frame, cfg["events"])
    timepoints.to_csv(output_dir / "perfusion_timepoints.csv", index=False)
    timepoints.to_csv(output_dir / "stimulus_timepoints_draft.csv", index=False)
    warnings.to_csv(output_dir / "event_parse_warnings.csv", index=False)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="inventory",
        inputs=paths,
        config=cfg,
        extra={"n_recordings": len(paths), "hash_mode": selected_hash_mode},
    )
    typer.echo(f"Wrote {len(frame)} recordings and {len(events)} perfusion intervals to {output_dir}")


def qc_command(
    h5_path: Annotated[Path, typer.Option("--recording", callback=_validate_recording_option)],
    events_path: Annotated[Path | None, typer.Option("--events", exists=True, readable=True)] = None,
    pulses_path: Annotated[Path | None, typer.Option("--pulses", exists=True, readable=True)] = None,
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")] = Path("derivatives/qc"),
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    recording_id: Annotated[str | None, typer.Option("--recording-id")] = None,
) -> None:
    """Run fast distributed-chunk channel QC on one recording."""
    cfg = load_config(config)
    events = read_table(events_path) if events_path is not None else None
    selected_recording_id = recording_id or _default_recording_id(h5_path)
    if events is not None:
        events = events.loc[events["recording_id"].astype(str) == str(selected_recording_id)]
        if events.empty:
            raise typer.BadParameter(f"No event rows for {selected_recording_id}")
    read_h5_events = bool(cfg.get("artifact_scan", {}).get("auto_read_h5_events", False))
    need_pulses = bool(pulses_path is not None or read_h5_events)
    prep_cfg = cfg.get("preprocessing", {})
    input_rk = cfg.get("input", {}).get("reader_kwargs")
    pulses = (
        resolve_stimulus_pulses(
            recording_id=str(selected_recording_id),
            h5_path=h5_path if need_pulses else None,
            pulses_table=pulses_path,
            auto_read_h5_events=read_h5_events,
            default_blank_before_ms=float(prep_cfg.get("stim_blank_before_ms", 0.2)),
            default_blank_after_ms=float(prep_cfg.get("stim_blank_after_ms", 1.5)),
            reader_kwargs=input_rk,
        )
        if need_pulses
        else None
    )
    output_dir = _mkdir(output_dir)
    channel_qc, chunks, summary = compute_sampled_qc(
        h5_path,
        _stage_config(cfg, "qc"),
        events=events,
        recording_id=selected_recording_id,
        pulses=pulses,
    )
    channel_qc.to_parquet(output_dir / "channel_qc.parquet", index=False)
    chunks.to_parquet(output_dir / "sampled_chunks_qc.parquet", index=False)
    _save_json(output_dir / "qc_summary.json", summary)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="qc",
        metadata_inputs={"events": events_path},
        inputs=[h5_path] + ([events_path] if events_path else []) + ([pulses_path] if pulses_path else []),
        config=cfg,
        extra=summary,
    )
    typer.echo(f"QC complete: {summary['n_good_channels']}/{summary['n_channels']} channels pass sampled QC")


def scan_artifacts_command(
    h5_path: Annotated[Path, typer.Option("--recording", callback=_validate_recording_option)],
    channel_qc_path: Annotated[Path, typer.Option("--channel-qc", exists=True, readable=True)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    events_path: Annotated[Path | None, typer.Option("--events", exists=True, readable=True)] = None,
    pulses_path: Annotated[Path | None, typer.Option("--pulses", exists=True, readable=True)] = None,
    train_specs_path: Annotated[Path | None, typer.Option("--train-specs", exists=True, readable=True)] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    max_duration_s: Annotated[
        float | None, typer.Option(help="Smoke test only: scan the initial N seconds.")
    ] = None,
    recording_id: Annotated[str | None, typer.Option("--recording-id")] = None,
) -> None:
    """Scan voltage over time, apply closed-loop channel demotion, and generate sorting-safe bad intervals."""
    _check_events_binding(channel_qc_path, events_path)
    cfg = load_config(config)
    channel_qc = pd.read_parquet(channel_qc_path)
    events = read_table(events_path) if events_path else None
    selected_recording_id = recording_id or _default_recording_id(h5_path)
    if events is not None:
        events = events.loc[events["recording_id"].astype(str) == str(selected_recording_id)]
        if events.empty:
            raise typer.BadParameter(f"No event rows for {selected_recording_id}")
    artifact_cfg = _stage_config(cfg, "artifact_scan")
    read_h5_events = bool(artifact_cfg.get("auto_read_h5_events", False))
    need_pulses = bool(pulses_path is not None or train_specs_path is not None or read_h5_events)
    prep_cfg = cfg.get("preprocessing", {})
    pulses = resolve_stimulus_pulses(
        recording_id=str(selected_recording_id),
        h5_path=h5_path if need_pulses else None,
        pulses_table=pulses_path,
        train_specs=train_specs_path,
        auto_read_h5_events=read_h5_events,
        default_blank_before_ms=float(prep_cfg.get("stim_blank_before_ms", 0.2)),
        default_blank_after_ms=float(prep_cfg.get("stim_blank_after_ms", 1.5)),
        reader_kwargs=cfg.get("input", {}).get("reader_kwargs"),
    )
    artifact_cfg["transition_exclude_before_s"] = cfg["events"]["transition_exclude_before_s"]
    artifact_cfg["transition_exclude_after_s"] = cfg["events"]["transition_exclude_after_s"]
    output_dir = _mkdir(output_dir)
    run_cfg = dict(artifact_cfg)
    want_closed_loop = bool(run_cfg.pop("closed_loop_channel_demotion", False))
    intervals, candidates, summary = scan_artifacts(
        h5_path,
        channel_qc,
        run_cfg,
        events=events,
        max_duration_s=max_duration_s,
        recording_id=selected_recording_id,
        pulses=pulses if not pulses.empty else None,
    )
    effective_qc_path = output_dir / "channel_qc_effective.parquet"
    if not want_closed_loop and effective_qc_path.exists():
        effective_qc_path.unlink(missing_ok=True)
    effective_qc_for_audit = channel_qc
    if want_closed_loop:
        effective_qc, intervals, demotion_report = reconcile_channel_qc_with_artifacts(
            channel_qc=channel_qc,
            candidates=candidates,
            scan_summary=summary,
            config=artifact_cfg,
            events=events,
            pulses=pulses if not pulses.empty else None,
        )
        effective_qc_for_audit = effective_qc
        effective_qc.to_parquet(output_dir / "channel_qc_effective.parquet", index=False)
        from ..intervals import bad_for_recording as _bfr

        scan_dur = float(summary["scan_duration_s"])
        shared_union = _bfr(intervals, str(selected_recording_id))
        masked_s = float((shared_union.stop_s - shared_union.start_s).sum()) if not shared_union.empty else 0.0
        shared_only = _bfr(intervals, str(selected_recording_id), ())
        shared_s = float((shared_only.stop_s - shared_only.start_s).sum()) if not shared_only.empty else 0.0
        summary.update(
            {
                "shared_bad_duration_s": shared_s,
                "shared_bad_fraction": shared_s / scan_dur if scan_dur else 0.0,
                "additional_local_bad_duration_s": masked_s - shared_s,
                "additional_local_bad_fraction": (masked_s - shared_s) / scan_dur if scan_dur else 0.0,
                "n_bad_intervals": len(intervals),
                "bad_duration_s": masked_s,
                "bad_fraction": masked_s / scan_dur if scan_dur else 0.0,
                "closed_loop_demotion": demotion_report,
            }
        )
    if (
        not pulses.empty
        and "stim_type" in pulses.columns
        and (pulses["stim_type"].astype(str).str.lower() == "optogenetic").any()
    ):
        rec_for_opto = load_recording(
            h5_path,
            reader=str(cfg.get("input", {}).get("reader", "auto")),
            reader_kwargs=cfg.get("input", {}).get("reader_kwargs"),
        )
        if (
            effective_qc_for_audit is not None
            and not effective_qc_for_audit.empty
            and "is_good" in effective_qc_for_audit.columns
        ):
            avail_opto = {str(ch): ch for ch in rec_for_opto.channel_ids}
            good_opto = [
                avail_opto[str(ch)]
                for ch in effective_qc_for_audit.loc[effective_qc_for_audit["is_good"], "channel_id"].astype(str)
                if str(ch) in avail_opto
            ]
            if good_opto:
                rec_for_opto = rec_for_opto.select_channels(good_opto)
        becquerel_df = audit_optogenetic_becquerel_artifact(
            rec_for_opto,
            pulses,
            recording_id=str(selected_recording_id),
        )
        becquerel_df.to_parquet(output_dir / "optogenetic_becquerel_audit.parquet", index=False)
        summary["optogenetic_becquerel_audit_run"] = True
        summary["n_optogenetic_becquerel_suspect_channels"] = (
            int(becquerel_df["becquerel_suspect"].fillna(False).sum()) if not becquerel_df.empty else 0
        )
    stim_pulses_file = output_dir / "stim_pulses.parquet"
    if not pulses.empty:
        pulses.to_parquet(stim_pulses_file, index=False)
    elif stim_pulses_file.exists():
        stim_pulses_file.unlink()
    intervals.to_parquet(output_dir / "bad_intervals.parquet", index=False)
    candidates.to_parquet(output_dir / "artifact_candidate_bins.parquet", index=False)
    _save_json(output_dir / "artifact_scan_summary.json", summary)
    manifest_inputs = [h5_path, channel_qc_path]
    for opt_in in (events_path, pulses_path, train_specs_path):
        if opt_in:
            manifest_inputs.append(opt_in)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="scan-artifacts",
        metadata_inputs={"events": events_path},
        inputs=manifest_inputs,
        config=cfg,
        extra=summary,
    )
    if summary.get("n_adc_resolution_limited_bins", 0):
        typer.echo(
            f"WARNING: {summary['n_adc_resolution_limited_bins']} common-mode windows are within "
            "one ADC count of baseline. These shifts alone cannot establish a motion artifact.",
            err=True,
        )
    if summary.get("voltage_scan_hpf_hz", 0) > 0 and summary.get("voltage_scan_hpf_applied_s") == 0:
        typer.echo("WARNING: Voltage scan chunks too short or sampling rate too low for the "
                   "requested high-pass filter. Common-mode diagnostics used median centering only.", err=True)
    typer.echo(
        f"Artifact scan complete: {summary['n_bad_intervals']} intervals, "
        f"{summary['bad_fraction']:.3%} of scanned time"
    )


def drift_audit_command(
    h5_path: Annotated[Path, typer.Option("--recording", callback=_validate_recording_option)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    channel_qc_path: Annotated[Path | None, typer.Option("--channel-qc", exists=True, readable=True)] = None,
    bad_intervals_path: Annotated[Path | None, typer.Option("--bad-intervals", exists=True, readable=True)] = None,
    vendor_spikes_path: Annotated[Path | None, typer.Option("--vendor-spikes", exists=True, readable=True)] = None,
    events_path: Annotated[Path | None, typer.Option("--events", exists=True, readable=True)] = None,
    pulses_path: Annotated[Path | None, typer.Option("--pulses", exists=True, readable=True)] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    recording_id: Annotated[str | None, typer.Option("--recording-id")] = None,
) -> None:
    """Audit longitudinal MUA decline, spike-amplitude Z-coupling decay, MAD drift, and XY shift."""
    if events_path is not None:
        _check_events_binding(bad_intervals_path or channel_qc_path, events_path)
    cfg = load_config(config)
    selected_recording_id = str(recording_id or _default_recording_id(h5_path))
    resolved_qc_path = _resolve_effective_channel_qc_path(
        channel_qc_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    resolved_pulses_path = _resolve_pulses_path(
        pulses_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    channel_qc = pd.read_parquet(resolved_qc_path) if resolved_qc_path else None
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    vendor_spikes = pd.read_parquet(vendor_spikes_path) if vendor_spikes_path else None
    events = read_table(events_path) if events_path else None
    pulses_df = read_table(resolved_pulses_path) if resolved_pulses_path else None
    drift_cfg = (
        _stage_config(cfg, "drift_audit")
        if "drift_audit" in cfg
        else {"reader": cfg.get("input", {}).get("reader", "auto")}
    )
    window_df, summary = audit_recording_drift(
        h5_path,
        channel_qc=channel_qc,
        config=drift_cfg,
        bad_intervals=bad_intervals,
        vendor_spikes=vendor_spikes,
        events=events,
        recording_id=selected_recording_id,
        pulses=pulses_df,
    )
    output_dir = _mkdir(output_dir)
    _write_table_pair(output_dir, "recording_drift_audit", window_df)
    _save_json(output_dir / "drift_audit_summary.json", summary)
    inputs = [h5_path]
    for opt_path in (resolved_qc_path, bad_intervals_path, vendor_spikes_path, events_path, resolved_pulses_path):
        if opt_path is not None:
            inputs.append(opt_path)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="drift-audit",
        metadata_inputs={"events": events_path},
        inputs=inputs,
        config=cfg,
        extra=summary,
    )
    typer.echo(f"Drift audit complete: {summary['primary_status']} ({summary['n_estimable_windows']} windows)")


def vendor_mua_command(
    h5_path: Annotated[Path, typer.Option("--recording", callback=_validate_recording_option)],
    events_path: Annotated[Path, typer.Option("--events", exists=True, readable=True)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    channel_qc_path: Annotated[Path | None, typer.Option("--channel-qc", exists=True, readable=True)] = None,
    bad_intervals_path: Annotated[
        Path | None, typer.Option("--bad-intervals", exists=True, readable=True)
    ] = None,
    pulses_path: Annotated[Path | None, typer.Option("--pulses", exists=True, readable=True)] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    recording_id: Annotated[str | None, typer.Option("--recording-id")] = None,
) -> None:
    """Export MaxLab detections as electrode-level MUA, never as SUA."""
    _check_events_binding(bad_intervals_path, events_path)
    cfg = load_config(config)
    selected_recording_id = recording_id or _default_recording_id(h5_path)
    events = read_table(events_path)
    events = events.loc[events["recording_id"].astype(str) == selected_recording_id]
    if events.empty:
        raise typer.BadParameter(f"No event rows for {selected_recording_id}")
    resolved_qc_path = _resolve_effective_channel_qc_path(
        channel_qc_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    resolved_pulses_path = _resolve_pulses_path(
        pulses_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    channel_qc = pd.read_parquet(resolved_qc_path) if resolved_qc_path else None
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    pulses_df = read_table(resolved_pulses_path) if resolved_pulses_path else None
    output_dir = _mkdir(output_dir)
    spikes, rates, network_rate, summary = export_vendor_spikes(
        h5_path,
        events,
        channel_qc,
        bad_intervals=bad_intervals,
        recording_id=selected_recording_id,
        allow_unmasked_frame_drops=bool(
            cfg.get("vendor_mua", {}).get("allow_unmasked_frame_drops", False)
        ),
        pulses=pulses_df,
        reader_kwargs=cfg.get("input", {}).get("reader_kwargs"),
    )
    spikes.to_parquet(output_dir / "vendor_mua_spikes.parquet", index=False)
    rates.to_parquet(output_dir / "vendor_mua_condition_rates.parquet", index=False)
    network_rate.to_parquet(output_dir / "vendor_population_rate_1s.parquet", index=False)
    _save_json(output_dir / "vendor_mua_summary.json", summary)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="vendor-mua",
        metadata_inputs={"events": events_path},
        inputs=[h5_path, events_path]
        + ([resolved_qc_path] if resolved_qc_path else [])
        + ([bad_intervals_path] if bad_intervals_path else [])
        + ([resolved_pulses_path] if resolved_pulses_path else []),
        config=cfg,
        extra=summary,
    )
    if summary["partial_qc_match"]:
        typer.echo(
            f"WARNING: {summary['n_unmatched_qc_spikes']:,} detections outside the QC table; "
            f"matched {summary['qc_channel_match_fraction']:.1%} of channel IDs and "
            f"{summary['qc_spike_match_fraction']:.1%} of detections.",
            err=True,
        )
    typer.echo(
        f"Exported {len(spikes):,} electrode-level detections; "
        f"{summary['n_spikes_in_condition_rates']:,} included in condition rates."
    )


def _export_array_waveform_outputs(
    output_dir: Path,
    results: list,
    channel_qc: pd.DataFrame,
    map_cfg: dict,
    selected_recording_id: str,
    curation_audit: dict,
    events_path: Path | None,
    inputs: list[Path],
    cfg: dict,
) -> None:
    """Export array-waveform source tables, rendered figures, summary JSON, and run manifest."""
    import matplotlib.pyplot as plt

    from ..array_waveform_map import glyph_crowding, plot_array_waveform_map

    glyph_width = float(map_cfg.get("glyph_width_um", 125.0))
    glyph_height = float(map_cfg.get("glyph_height_um", 86.0))
    summaries = pd.concat([result.summary for result in results], ignore_index=True)
    waveform_table = pd.concat([result.waveform_table() for result in results], ignore_index=True)
    _write_table_pair(output_dir, "array_waveform_map_sites", summaries)
    _write_table_pair(output_dir, "array_waveform_map_waveforms", waveform_table)

    figure = plot_array_waveform_map(
        results,
        channel_qc,
        glyph_width_um=glyph_width,
        glyph_height_um=glyph_height,
        colormap=str(map_cfg.get("colormap", "viridis")),
    )
    formats = [str(item) for item in map_cfg.get("formats", ["png", "svg", "pdf"])]
    for suffix in formats:
        figure.savefig(
            output_dir / f"array_waveform_map.{suffix}",
            dpi=int(map_cfg.get("dpi", 300)),
            bbox_inches="tight",
        )
    figure.clf()
    plt.close(figure)

    summary = {
        "recording_id": selected_recording_id,
        "views": [result.view for result in results],
        "amplitude_unit": results[0].amplitude_unit,
        "glyph_normalization": "shape_normalized_amplitude_in_colour_only",
        "crowding": {result.view: glyph_crowding(result.summary, glyph_width) for result in results},
        "views_detail": {result.view: result.metadata for result in results},
        "formats": formats,
        "manual_curation": curation_audit,
    }
    _save_json(output_dir / "array_waveform_map_summary.json", summary)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="array-waveform-map",
        metadata_inputs={"events": events_path},
        inputs=inputs,
        config=cfg,
        extra=summary,
    )
    for result in results:
        typer.echo(f"{result.view}: {len(result.summary)} glyphs ({result.amplitude_unit})")


def array_waveform_map_command(
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    channel_qc_path: Annotated[Path, typer.Option("--channel-qc", exists=True, readable=True)],
    h5_path: Annotated[
        Path | None,
        typer.Option(
            "--recording",
            callback=_validate_recording_option,
            help="Raw recording, required for the MUA view and for the verified LSB.",
        ),
    ] = None,
    mua_spikes_path: Annotated[
        Path | None,
        typer.Option("--mua-spikes", exists=True, readable=True, help="vendor_mua_spikes.parquet"),
    ] = None,
    waveform_features_path: Annotated[
        Path | None,
        typer.Option(
            "--waveform-features",
            exists=True,
            readable=True,
            help="unit_waveform_features.parquet, enables the SUA view.",
        ),
    ] = None,
    templates_path: Annotated[
        Path | None,
        typer.Option("--templates", exists=True, readable=True, help="unit_template_waveforms.parquet"),
    ] = None,
    analyzer_dir: Annotated[
        Path | None,
        typer.Option(
            "--sorting-analyzer",
            help="Fallback template source when --templates is unavailable.",
        ),
    ] = None,
    quality_metrics_path: Annotated[
        Path | None, typer.Option("--quality-metrics", exists=True, readable=True)
    ] = None,
    events_path: Annotated[Path | None, typer.Option("--events", exists=True, readable=True)] = None,
    bad_intervals_path: Annotated[
        Path | None, typer.Option("--bad-intervals", exists=True, readable=True)
    ] = None,
    window_label: Annotated[
        str | None,
        typer.Option(
            "--window-label",
            help="Reviewed event label the MUA average is built from, e.g. baseline_VEHICLE.",
        ),
    ] = None,
    label_column: Annotated[str, typer.Option("--label-column")] = "phase",
    recording_id: Annotated[str | None, typer.Option("--recording-id")] = None,
    quality_tiers: Annotated[str, typer.Option("--quality-tiers")] = "SUA_strict,SUA_lenient",
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    ignore_manual_curation: Annotated[
        bool,
        typer.Option(
            "--ignore-manual-curation",
            help=(
                "Use the automatic quality tiers even when a manually curated "
                "table exists beside --quality-metrics (also enabled by "
                "MEA_IGNORE_MANUAL_CURATION). Recorded in the run manifest."
            ),
        ),
    ] = False,
) -> None:
    """Draw MUA and SUA waveforms at the electrode positions that recorded them."""
    from ..array_waveform_map import extract_mua_channel_waveforms, extract_sua_template_waveforms

    _check_events_binding(bad_intervals_path, events_path)
    if analyzer_dir is not None and not analyzer_dir.exists():
        analyzer_dir = None
    cfg = load_config(config)
    quality_metrics_path, curation_audit = _gated_quality_metrics(
        quality_metrics_path, ignore_manual_curation
    )
    map_cfg = _stage_config(cfg, "array_waveform_map")
    selected_recording_id = recording_id or (
        _default_recording_id(h5_path)
        if h5_path
        else recording_id_from_path(channel_qc_path) or channel_qc_path.parent.parent.name
    )
    resolved_qc_path = _resolve_effective_channel_qc_path(
        channel_qc_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    assert resolved_qc_path is not None
    channel_qc = pd.read_parquet(resolved_qc_path)
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    events = read_table(events_path) if events_path else None
    output_dir = _mkdir(output_dir)

    lsb_uv: float | None = None
    if h5_path is not None:
        try:
            well, rec = extract_well_rec(cfg.get("input", {}).get("reader_kwargs"))
            info = inspect_maxwell_h5(h5_path, well=well, rec=rec)
            if info.lsb_volts:
                lsb_uv = float(info.lsb_volts) * 1e6
        except Exception as error:
            typer.echo(f"Could not read a verified LSB ({error}); amplitudes stay in ADC counts")

    results = []
    inputs: list[Path] = [resolved_qc_path]
    for opt_p in (bad_intervals_path, events_path, h5_path):
        if opt_p is not None:
            inputs.append(opt_p)
    if mua_spikes_path is not None:
        if h5_path is None:
            raise typer.BadParameter("--recording is required to average MUA waveforms")
        recording = load_recording(
            h5_path,
            reader=cfg["input"].get("reader", "auto"),
            reader_kwargs=cfg["input"].get("reader_kwargs"),
        )
        results.append(
            extract_mua_channel_waveforms(
                recording,
                pd.read_parquet(mua_spikes_path),
                channel_qc,
                recording_id=selected_recording_id,
                preprocessing_config=_stage_config(cfg, "preprocessing"),
                events=events,
                bad_intervals=bad_intervals,
                window_label=window_label,
                label_column=label_column,
                min_spikes_per_channel=int(map_cfg.get("min_spikes_per_channel", 100)),
                max_spikes_per_channel=int(map_cfg.get("max_spikes_per_channel", 24)),
                ms_before=float(cfg["postprocessing"].get("waveform_ms_before", 1.0)),
                ms_after=float(cfg["postprocessing"].get("waveform_ms_after", 2.0)),
                lsb_uv=lsb_uv,
            )
        )
        inputs.append(mua_spikes_path)
    if waveform_features_path is not None:
        templates = pd.read_parquet(templates_path) if templates_path else None
        results.append(
            extract_sua_template_waveforms(
                pd.read_parquet(waveform_features_path),
                templates,
                quality_metrics=pd.read_parquet(quality_metrics_path) if quality_metrics_path else None,
                quality_tiers=[item.strip() for item in quality_tiers.split(",") if item.strip()],
                analyzer_dir=analyzer_dir,
                lsb_uv=lsb_uv,
            )
        )
        inputs.append(waveform_features_path)
        for opt_p in (templates_path, analyzer_dir, quality_metrics_path):
            if opt_p is not None:
                inputs.append(opt_p)
    if not results:
        raise typer.BadParameter(
            "Nothing to draw: pass --mua-spikes (with --recording) and/or --waveform-features"
        )
    _export_array_waveform_outputs(
        output_dir, results, channel_qc, map_cfg, selected_recording_id, curation_audit, events_path, inputs, cfg
    )
