"""LFP PSD/coherence/spectrogram, LFP PAC, and spike-field coupling CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer

from ..config import load_config
from ..contracts import read_table
from ..io import extract_well_rec, inspect_maxwell_h5, load_recording
from ..lfp import (
    _get_traces as _get_lfp_traces,
    assess_lfp_eligibility,
    audit_global_cmr_synchrony_cancellation,
    compute_band_timecourse,
    compute_condition_psd,
    compute_lfp_coherence,
    compute_lfp_spectrogram,
    valid_analysis_windows,
)
from ..paths import run_manifest_path, safe_name
from ..provenance import input_fingerprint, write_run_manifest
from .common import (
    DEFAULT_CONFIG_PATH,
    ConfigOption,
    _check_events_binding,
    _default_recording_id,
    _mkdir,
    _resolve_effective_channel_qc_path,
    _resolve_lfp_siblings,
    _save_json,
    _stage_config,
    _validate_recording_option,
    _write_table_pair,
)


def _inspect_lfp_eligibility_inputs(
    recording_path: Path | str,
    cfg: dict,
    lfp_cfg: dict,
) -> tuple[float | None, bool, bool]:
    """Read (hardware_hpf_hz, spike_only, has_continuous) for MaxWell or non-MaxWell readers."""
    input_cfg = cfg.get("input", {}) if isinstance(cfg.get("input"), dict) else {}
    reader = str(lfp_cfg.get("reader", input_cfg.get("reader", "auto"))).strip().lower()
    rk = lfp_cfg.get("reader_kwargs", input_cfg.get("reader_kwargs"))
    well, rec = extract_well_rec(rk)
    try:
        info = inspect_maxwell_h5(recording_path, well=well, rec=rec)
        return float(info.hardware_hpf_hz), bool(info.spike_only), bool(not info.spike_only)
    except (ValueError, OSError):
        if reader == "maxwell":
            raise
        rec_obj = load_recording(
            recording_path,
            reader=reader,
            reader_kwargs=rk,
        )
        has_continuous = int(rec_obj.get_num_frames()) > 0 and int(rec_obj.get_num_channels()) > 0
        cfg_hpf = lfp_cfg.get("hardware_hpf_hz")
        hpf_hz = float(cfg_hpf) if cfg_hpf is not None else None
        return hpf_hz, (not has_continuous), has_continuous


def _audit_lfp_global_cmr(
    h5_path: Path,
    lfp_cfg: dict,
    recording,
    events: pd.DataFrame,
    selected_recording_id: str,
    *,
    channel_qc: pd.DataFrame | None,
    mua_rates: pd.DataFrame | None,
    pulses_df: pd.DataFrame | None,
    bad_intervals: pd.DataFrame | None,
    max_duration_s: float | None,
) -> dict[str, object] | None:
    """Audit whether global CMR cancels coherent low-frequency synchrony across electrodes."""
    from .. import cli as _cli_mod
    from ..intervals import bad_for_recording as _bfr_lfp

    ref_scope = str(lfp_cfg.get("reference_scope", "global")).strip().lower()
    ref_op = str(lfp_cfg.get("reference", "") or "").strip().lower()
    if ref_scope != "global" or ref_op in {"", "none"} or recording.get_num_channels() < 2:
        return None
    unref = _cli_mod.build_lfp_recording(
        h5_path,
        {**lfp_cfg, "reference": "none", "reference_scope": "none"},
        channel_qc=channel_qc,
        mua_rates=mua_rates,
        pulses=pulses_df,
        recording_id=str(selected_recording_id),
        bad_intervals=bad_intervals,
    )
    if max_duration_s is not None:
        unref_stop = min(
            unref.get_num_frames(),
            int(round(float(max_duration_s) * unref.sampling_frequency)),
        )
        unref = unref.frame_slice(start_frame=0, end_frame=unref_stop)

    rec_bad_lfp = _bfr_lfp(bad_intervals, str(selected_recording_id))
    unref_fs = float(unref.sampling_frequency)
    unref_dur = unref.get_num_frames() / unref_fs if unref_fs > 0 else 0.0
    sample_win: tuple[float, float] | None = None
    for ev_row in events.itertuples(index=False):
        wins = valid_analysis_windows(
            max(0.0, float(ev_row.start_s)),
            min(unref_dur, float(ev_row.stop_s)),
            rec_bad_lfp,
            chunk_s=10.0,
            min_window_s=min(2.0, unref_dur),
        )
        if wins:
            sample_win = (wins[0][0], min(wins[0][1], wins[0][0] + 10.0))
            break
    if sample_win is None and unref_dur > 0:
        sample_win = (0.0, min(10.0, unref_dur))
    if sample_win is None:
        return None
    s_f = max(0, int(round(sample_win[0] * unref_fs)))
    e_f = min(unref.get_num_frames(), int(round(sample_win[1] * unref_fs)))
    if e_f - s_f < 2:
        return None
    return audit_global_cmr_synchrony_cancellation(_get_lfp_traces(unref, s_f, e_f))


def _load_or_build_lfp_cache(
    recording,
    output_dir: Path,
    lfp_cfg: dict,
    cfg: dict,
    *,
    h5_path: Path,
    selected_recording_id: str,
    max_duration_s: float | None,
    resolved_qc_path: Path | None,
    bad_intervals_path: Path | None,
    pulses_sibling_path: Path | None,
    mua_rates_path: Path | None,
    channel_qc: pd.DataFrame | None,
):
    """Optionally materialize or reuse a fingerprinted binary cache of processed LFP traces."""
    cache_cfg = lfp_cfg.get("cache_processed_recording", {})
    if not bool(cache_cfg.get("enabled", False)):
        return recording

    import shutil as _shutil

    import spikeinterface as si

    from ..io import split_recording_paths
    from ..provenance import config_fingerprint

    raw_cache_folder = safe_name(
        str(cache_cfg.get("folder_name", "processed_recording_cache")),
        "lfp.cache_processed_recording.folder_name",
    )
    out_resolved = output_dir.resolve()
    cache_dir = output_dir / raw_cache_folder
    if cache_dir.is_symlink():
        raise ValueError(f"Refusing to use symlinked LFP cache directory: {cache_dir}")
    cache_resolved = cache_dir.resolve()
    if cache_resolved == out_resolved or not cache_resolved.is_relative_to(out_resolved):
        raise ValueError(f"LFP cache directory {cache_dir} escapes output_dir {output_dir}")
    cache_descriptor = cache_dir / "si_folder.json"
    cache_fp_path = cache_dir / "cache_fingerprint.json"
    expected_cache_fp = {
        "recording_id": str(selected_recording_id),
        "max_duration_s": float(max_duration_s) if max_duration_s is not None else None,
        "h5_inputs": [input_fingerprint(p) for p in split_recording_paths(h5_path)],
        "channel_qc": input_fingerprint(resolved_qc_path) if resolved_qc_path else None,
        "bad_intervals": input_fingerprint(bad_intervals_path) if bad_intervals_path else None,
        "pulses": input_fingerprint(pulses_sibling_path) if pulses_sibling_path else None,
        "mua_rates": input_fingerprint(mua_rates_path) if mua_rates_path else None,
        "config_fingerprint": config_fingerprint("lfp", cfg),
    }
    cache_valid = False
    if cache_descriptor.exists() and cache_fp_path.is_file():
        try:
            cache_valid = json.loads(cache_fp_path.read_text(encoding="utf-8")) == expected_cache_fp
        except (OSError, json.JSONDecodeError):
            cache_valid = False
    if cache_valid:
        recording = si.load(cache_dir)
        if channel_qc is not None:
            requested = channel_qc.loc[channel_qc["is_good"], "channel_id"].astype(str).tolist()
            available = {str(item): item for item in recording.channel_ids}
            selected = [available[item] for item in requested if item in available]
            if not selected:
                raise ValueError("No QC-passing channels match the processed LFP cache")
            recording = recording.select_channels(selected)
        return recording

    if cache_dir.exists():
        if cache_dir.is_symlink():
            raise ValueError(f"Refusing to remove symlinked LFP cache directory: {cache_dir}")
        cache_resolved_rm = cache_dir.resolve()
        if cache_resolved_rm == out_resolved or not cache_resolved_rm.is_relative_to(out_resolved):
            raise ValueError(f"LFP cache directory {cache_dir} escapes output_dir {output_dir}")
        _shutil.rmtree(cache_dir)
    recording = recording.save(
        folder=cache_dir,
        format="binary",
        dtype=str(cache_cfg.get("dtype", "float32")),
        n_jobs=int(cache_cfg.get("n_jobs", 8)),
        chunk_duration=str(cache_cfg.get("chunk_duration", "10s")),
        progress_bar=True,
        verbose=True,
    )
    _save_json(cache_fp_path, expected_cache_fp)
    return recording


def lfp_command(
    h5_path: Annotated[Path, typer.Option("--recording", callback=_validate_recording_option)],
    events_path: Annotated[Path, typer.Option("--events", exists=True, readable=True)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    channel_qc_path: Annotated[Path | None, typer.Option("--channel-qc", exists=True, readable=True)] = None,
    bad_intervals_path: Annotated[
        Path | None, typer.Option("--bad-intervals", exists=True, readable=True)
    ] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    recording_id: Annotated[str | None, typer.Option("--recording-id")] = None,
    max_duration_s: Annotated[
        float | None, typer.Option(help="Smoke test only: analyze the initial N seconds.")
    ] = None,
) -> None:
    """Compute LFP PSD/band power/timecourse/spectrogram on an eligible recording."""
    from scipy import fft as scipy_fft

    from .. import cli as _cli_mod

    _check_events_binding(bad_intervals_path, events_path)
    cfg = load_config(config)
    lfp_cfg = _stage_config(cfg, "lfp")
    selected_recording_id = recording_id or _default_recording_id(h5_path)
    hpf_hz, spike_only, has_continuous = _cli_mod._inspect_lfp_eligibility_inputs(h5_path, cfg, lfp_cfg)
    verdict = assess_lfp_eligibility(hpf_hz, spike_only, has_continuous, lfp_cfg)
    output_dir = _mkdir(output_dir)
    _save_json(output_dir / "lfp_eligibility.json", verdict)
    if not verdict["eligible"] and bool(lfp_cfg.get("enforce_eligibility", True)):
        write_run_manifest(
            run_manifest_path(output_dir),
            command="lfp",
            metadata_inputs={"events": events_path},
            inputs=[h5_path, events_path],
            config=cfg,
            extra={"eligibility": verdict, "computed": False},
        )
        typer.echo(
            f"LFP refused: {verdict['status']} — {verdict['reason']} "
            f"Permitted: {verdict['permitted_outputs']}"
        )
        return

    events = read_table(events_path)
    events = events.loc[events["recording_id"].astype(str) == str(selected_recording_id)]
    if events.empty:
        raise typer.BadParameter(f"No event rows for {selected_recording_id}")
    resolved_qc_path = _resolve_effective_channel_qc_path(
        channel_qc_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    channel_qc = pd.read_parquet(resolved_qc_path) if resolved_qc_path else None
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    mua_rates_path, pulses_sibling_path = _resolve_lfp_siblings(
        channel_qc_path=channel_qc_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    mua_rates = pd.read_parquet(mua_rates_path) if mua_rates_path else None
    pulses_df = read_table(pulses_sibling_path) if pulses_sibling_path else None

    recording = _cli_mod.build_lfp_recording(
        h5_path,
        lfp_cfg,
        channel_qc=channel_qc,
        mua_rates=mua_rates,
        pulses=pulses_df,
        recording_id=str(selected_recording_id),
        bad_intervals=bad_intervals,
    )
    if max_duration_s is not None:
        stop = min(
            recording.get_num_frames(),
            int(round(float(max_duration_s) * recording.sampling_frequency)),
        )
        recording = recording.frame_slice(start_frame=0, end_frame=stop)

    global_cmr_audit = _audit_lfp_global_cmr(
        h5_path,
        lfp_cfg,
        recording,
        events,
        str(selected_recording_id),
        channel_qc=channel_qc,
        mua_rates=mua_rates,
        pulses_df=pulses_df,
        bad_intervals=bad_intervals,
        max_duration_s=max_duration_s,
    )
    recording = _load_or_build_lfp_cache(
        recording,
        output_dir,
        lfp_cfg,
        cfg,
        h5_path=h5_path,
        selected_recording_id=str(selected_recording_id),
        max_duration_s=max_duration_s,
        resolved_qc_path=resolved_qc_path,
        bad_intervals_path=bad_intervals_path,
        pulses_sibling_path=pulses_sibling_path,
        mua_rates_path=mua_rates_path,
        channel_qc=channel_qc,
    )

    from ..lfp import ExactWindowCache

    window_cache_mib = int(lfp_cfg.get("exact_window_cache_mib", 640))
    if window_cache_mib > 0:
        recording = ExactWindowCache(recording, window_cache_mib * 1024**2)
    output_class = "standard_lfp" if verdict["eligible"] else "300hz_hpf_residual"
    with scipy_fft.set_workers(int(lfp_cfg.get("fft_workers", 1))):
        channel_band_power, condition_psd, summary = compute_condition_psd(
            recording,
            events,
            lfp_cfg,
            bad_intervals=bad_intervals,
            recording_id=selected_recording_id,
            output_class=output_class,
            hardware_hpf_hz=hpf_hz,
        )
        timecourse = compute_band_timecourse(
            recording,
            events,
            lfp_cfg,
            bad_intervals=bad_intervals,
            recording_id=selected_recording_id,
            output_class=output_class,
        )
        coherence = compute_lfp_coherence(
            recording,
            events,
            lfp_cfg,
            bad_intervals=bad_intervals,
            recording_id=selected_recording_id,
            output_class=output_class,
        )
        spectrogram = compute_lfp_spectrogram(
            recording,
            lfp_cfg,
            max_duration_s=lfp_cfg.get("spectrogram", {}).get("max_duration_s"),
            bad_intervals=bad_intervals,
            recording_id=selected_recording_id,
            channel_qc_applied=channel_qc is not None,
            output_class=output_class,
        )

    summary.update(
        {
            "eligibility": verdict,
            "exact_window_cache_hits": getattr(recording, "hits", 0),
            "output_class": output_class,
            "computed": True,
            "bad_intervals_applied": bad_intervals is not None,
            "hard_mask_candidate_reasons": cfg.get("artifact_scan", {}).get(
                "hard_mask_candidate_reasons", []
            ),
            "candidate_policy": "Only supplied bad intervals exclude windows; other candidate bins remain in spectra.",
        }
    )
    if global_cmr_audit is not None:
        summary["global_cmr_audit"] = global_cmr_audit
    channel_band_power.to_parquet(output_dir / "lfp_channel_band_power.parquet", index=False)
    condition_psd.to_parquet(output_dir / "lfp_condition_psd.parquet", index=False)
    timecourse.to_parquet(output_dir / "lfp_band_power_timecourse.parquet", index=False)
    coherence_path = output_dir / "lfp_coherence.parquet"
    if not coherence.empty:
        coherence.to_parquet(coherence_path, index=False)
    elif coherence_path.exists():
        coherence_path.unlink(missing_ok=True)
    np.savez(output_dir / "lfp_spectrogram.npz", **spectrogram)
    _save_json(output_dir / "lfp_summary.json", summary)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="lfp",
        metadata_inputs={"events": events_path},
        inputs=[h5_path, events_path]
        + ([resolved_qc_path] if resolved_qc_path else [])
        + ([bad_intervals_path] if bad_intervals_path else [])
        + ([mua_rates_path] if mua_rates_path else [])
        + ([pulses_sibling_path] if pulses_sibling_path else []),
        config=cfg,
        extra=summary,
    )
    typer.echo(
        f"LFP complete ({output_class}): {len(channel_band_power)} channel-condition rows, "
        f"{condition_psd['event_id'].nunique() if not condition_psd.empty else 0} conditions"
    )


def _eligible_lfp_recording(
    command: str,
    h5_path: Path,
    events_path: Path,
    output_dir: Path,
    cfg: dict,
    recording_id: str,
    channel_qc_path: Path | None,
    max_duration_s: float | None,
    bad_intervals_path: Path | None = None,
):
    """Run the LFP eligibility gate and build the LFP recording for a coupling stage."""
    from .. import cli as _cli_mod

    lfp_cfg = _stage_config(cfg, "lfp")
    hpf_hz, spike_only, has_continuous = _cli_mod._inspect_lfp_eligibility_inputs(h5_path, cfg, lfp_cfg)
    verdict = assess_lfp_eligibility(hpf_hz, spike_only, has_continuous, lfp_cfg)
    _save_json(output_dir / "lfp_eligibility.json", verdict)
    if not verdict["eligible"] and bool(lfp_cfg.get("enforce_eligibility", True)):
        write_run_manifest(
            run_manifest_path(output_dir),
            command=command,
            metadata_inputs={"events": events_path},
            inputs=[h5_path, events_path],
            config=cfg,
            extra={"eligibility": verdict, "computed": False},
        )
        typer.echo(f"{command} refused: {verdict['status']} — {verdict['reason']}")
        return None
    events = read_table(events_path)
    events = events.loc[events["recording_id"].astype(str) == str(recording_id)]
    if events.empty:
        raise typer.BadParameter(f"No event rows for {recording_id}")
    resolved_qc_path = _resolve_effective_channel_qc_path(
        channel_qc_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    channel_qc = pd.read_parquet(resolved_qc_path) if resolved_qc_path else None
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    mua_rates_path, pulses_sibling_path = _resolve_lfp_siblings(
        channel_qc_path=channel_qc_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    mua_rates = pd.read_parquet(mua_rates_path) if mua_rates_path else None
    pulses_df = read_table(pulses_sibling_path) if pulses_sibling_path else None
    recording = _cli_mod.build_lfp_recording(
        h5_path,
        lfp_cfg,
        channel_qc=channel_qc,
        mua_rates=mua_rates,
        pulses=pulses_df,
        recording_id=str(recording_id),
        bad_intervals=bad_intervals,
    )
    if max_duration_s is not None:
        stop = min(
            recording.get_num_frames(),
            int(round(float(max_duration_s) * recording.sampling_frequency)),
        )
        recording = recording.frame_slice(start_frame=0, end_frame=stop)
    output_class = "standard_lfp" if verdict["eligible"] else "300hz_hpf_residual"
    resolved_paths = {
        "channel_qc": resolved_qc_path,
        "mua_rates": mua_rates_path,
        "pulses": pulses_sibling_path,
    }
    return recording, events, channel_qc, lfp_cfg, verdict, output_class, resolved_paths


def lfp_pac_command(
    h5_path: Annotated[Path, typer.Option("--recording", callback=_validate_recording_option)],
    events_path: Annotated[Path, typer.Option("--events", exists=True, readable=True)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    channel_qc_path: Annotated[Path | None, typer.Option("--channel-qc", exists=True, readable=True)] = None,
    bad_intervals_path: Annotated[
        Path | None, typer.Option("--bad-intervals", exists=True, readable=True)
    ] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    recording_id: Annotated[str | None, typer.Option("--recording-id")] = None,
    max_duration_s: Annotated[
        float | None, typer.Option(help="Smoke test only: analyze the initial N seconds.")
    ] = None,
) -> None:
    """Phase-amplitude coupling (Tort MI, phase profile, preferred phase) per condition."""
    from ..lfp_coupling import compute_pac, plot_pac_profiles

    _check_events_binding(bad_intervals_path, events_path)
    cfg = load_config(config)
    selected_recording_id = recording_id or _default_recording_id(h5_path)
    output_dir = _mkdir(output_dir)
    prepared = _eligible_lfp_recording(
        "lfp-pac",
        h5_path,
        events_path,
        output_dir,
        cfg,
        selected_recording_id,
        channel_qc_path,
        max_duration_s,
        bad_intervals_path=bad_intervals_path,
    )
    if prepared is None:
        return
    recording, events, _, lfp_cfg, verdict, output_class, resolved_paths = prepared
    bad_intervals = read_table(bad_intervals_path) if bad_intervals_path else None
    pulses_pac_df = (
        read_table(resolved_paths["pulses"])
        if resolved_paths.get("pulses") and Path(resolved_paths["pulses"]).is_file()
        else None
    )
    try:
        pac, profiles, summary_table, summary = compute_pac(
            recording,
            events,
            lfp_cfg,
            cfg.get("lfp_pac", {}),
            bad_intervals=bad_intervals,
            recording_id=selected_recording_id,
            output_class=output_class,
            pulses=pulses_pac_df,
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    _write_table_pair(output_dir, "lfp_pac_channel", pac)
    profiles.to_parquet(output_dir / "lfp_pac_phase_profile.parquet", index=False)
    _write_table_pair(output_dir, "lfp_pac_condition_summary", summary_table)
    figures_dir = _mkdir(output_dir / "figures")
    drew = plot_pac_profiles(profiles, pac, figures_dir / "lfp_pac_phase_profile.png")
    summary.update({"eligibility": verdict, "output_class": output_class, "computed": True, "figure_written": drew})
    _save_json(output_dir / "lfp_pac_summary.json", summary)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="lfp-pac",
        metadata_inputs={"events": events_path},
        inputs=[h5_path, events_path]
        + ([resolved_paths["channel_qc"]] if resolved_paths["channel_qc"] else [])
        + ([bad_intervals_path] if bad_intervals_path else [])
        + ([resolved_paths["mua_rates"]] if resolved_paths["mua_rates"] else [])
        + ([resolved_paths["pulses"]] if resolved_paths["pulses"] else []),
        config=cfg,
        extra=summary,
    )
    typer.echo(
        f"PAC complete ({output_class}): {int(pac['estimable'].sum()) if len(pac) else 0} "
        "estimable channel/band-pair/condition rows"
    )


def spike_field_command(
    h5_path: Annotated[Path, typer.Option("--recording", callback=_validate_recording_option)],
    events_path: Annotated[Path, typer.Option("--events", exists=True, readable=True)],
    spikes_path: Annotated[
        Path,
        typer.Option(
            "--spikes",
            exists=True,
            readable=True,
            help="sorted_unit_spikes.parquet from unit-features (manually reviewed units).",
        ),
    ],
    waveform_features_path: Annotated[
        Path,
        typer.Option(
            "--waveform-features",
            exists=True,
            readable=True,
            help="unit_waveform_features.parquet (main-channel position of each unit).",
        ),
    ],
    channel_qc_path: Annotated[
        Path,
        typer.Option("--channel-qc", exists=True, readable=True, help="channel_qc.parquet (electrode geometry)."),
    ],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    bad_intervals_path: Annotated[
        Path | None, typer.Option("--bad-intervals", exists=True, readable=True)
    ] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    recording_id: Annotated[str | None, typer.Option("--recording-id")] = None,
    max_duration_s: Annotated[
        float | None, typer.Option(help="Smoke test only: analyze the initial N seconds.")
    ] = None,
) -> None:
    """Spike-LFP phase locking (PPC, preferred phase, Rayleigh, surrogate null) per condition."""
    from ..lfp_coupling import assign_lfp_channels, compute_spike_field, plot_spike_field_summary

    _check_events_binding(bad_intervals_path, events_path)
    cfg = load_config(config)
    selected_recording_id = recording_id or _default_recording_id(h5_path)
    output_dir = _mkdir(output_dir)
    prepared = _eligible_lfp_recording(
        "spike-field",
        h5_path,
        events_path,
        output_dir,
        cfg,
        selected_recording_id,
        channel_qc_path,
        max_duration_s,
        bad_intervals_path=bad_intervals_path,
    )
    if prepared is None:
        return
    recording, events, channel_qc, lfp_cfg, verdict, output_class, resolved_paths = prepared
    spike_field_cfg = cfg.get("spike_field", {})
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    spikes = pd.read_parquet(spikes_path)
    unit_locations = pd.read_parquet(waveform_features_path)
    required = {"unit_id", "main_channel_x_um", "main_channel_y_um"}
    if not required.issubset(unit_locations.columns):
        raise typer.BadParameter(
            f"{waveform_features_path} lacks {sorted(required - set(unit_locations.columns))}"
        )
    if "recording_id" in unit_locations.columns:
        unit_locations = unit_locations.loc[
            unit_locations["recording_id"].astype(str) == str(selected_recording_id)
        ]
    if not {"x_um", "y_um"}.issubset(channel_qc.columns):
        raise typer.BadParameter(f"{channel_qc_path} carries no x_um/y_um electrode geometry")
    lfp_channel_ids = {str(item) for item in recording.channel_ids}
    geometry = channel_qc.loc[channel_qc["channel_id"].astype(str).isin(lfp_channel_ids)]
    unit_channels = assign_lfp_channels(
        unit_locations,
        geometry,
        min_distance_um=float(spike_field_cfg.get("min_field_distance_um", 100.0)),
        max_distance_um=float(spike_field_cfg.get("max_field_distance_um", 300.0)),
    )
    pulses_sf_df = None
    if resolved_paths.get("pulses") and Path(resolved_paths["pulses"]).is_file():
        pulses_sf_df = read_table(resolved_paths["pulses"])
    try:
        units, histograms, summary_table, summary = compute_spike_field(
            recording,
            spikes,
            events,
            unit_channels,
            lfp_cfg,
            spike_field_cfg,
            bad_intervals=bad_intervals,
            recording_id=selected_recording_id,
            output_class=output_class,
            pulses=pulses_sf_df,
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    _write_table_pair(output_dir, "spike_field_unit_band", units)
    histograms.to_parquet(output_dir / "spike_field_phase_histogram.parquet", index=False)
    _write_table_pair(output_dir, "spike_field_condition_summary", summary_table)
    unit_channels.to_parquet(output_dir / "spike_field_unit_channels.parquet", index=False)
    figures_dir = _mkdir(output_dir / "figures")
    drew = plot_spike_field_summary(units, figures_dir / "spike_field_summary.png")
    summary.update({"eligibility": verdict, "output_class": output_class, "computed": True, "figure_written": drew})
    _save_json(output_dir / "spike_field_summary.json", summary)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="spike-field",
        metadata_inputs={"events": events_path},
        inputs=[h5_path, events_path, spikes_path, waveform_features_path]
        + ([resolved_paths["channel_qc"]] if resolved_paths["channel_qc"] else [])
        + ([bad_intervals_path] if bad_intervals_path else [])
        + ([resolved_paths["mua_rates"]] if resolved_paths["mua_rates"] else [])
        + ([resolved_paths["pulses"]] if resolved_paths["pulses"] else []),
        config=cfg,
        extra=summary,
    )
    typer.echo(
        f"Spike-field complete ({output_class}): "
        f"{int(units['estimable'].sum()) if len(units) else 0} estimable unit/band/condition rows"
    )
