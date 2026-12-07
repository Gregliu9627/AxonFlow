"""Full-recording drift, Z-axis slice-coupling, and MUA rundown diagnostics.

Long ex-vivo HD-MEA brain-slice recordings (1-2 hours) frequently exhibit a
progressive decline in vendor online MUA. Confusing measurement/coupling drift
with biological suppression corrupts wash-in/washout pharmacology conclusions.
This module disentangles four distinct mechanisms on artifact-free windows:

1. ``Z_AXIS_COUPLING_DECAY``: Tissue-to-CMOS distance increases by a few microns
   (gentle slice lifting/edema). Action-potential amplitudes shrink across the
   array (~15-35%) while waveform width stays constant, causing spikes to slip
   below fixed 5-sigma/6-sigma thresholds much faster than 4-sigma thresholds.
2. ``THRESHOLD_NOISE_DRIFT``: Background thermal/perfusion MAD shifts (>25%) so
   a threshold locked at t=0 diverges from adaptive SNR detection.
3. ``XY_MECHANICAL_SHIFT``: Planar center-of-mass jumps (>15 um, ~1 electrode
   pitch on MaxOne), e.g. from perfusion surges.
4. ``TRUE_ACTIVITY_RUNDOWN_OR_MODULATION``: Spike amplitudes and background MAD
   stay stable while firing rates decline across all thresholds (-4/-5/-6 sigma).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from .intervals import bad_for_recording, mask_times_to_intervals, subtract_bad_intervals, total_interval_duration
from .io import load_recording, recording_channel_table


def _bandpass_cmr_traces(
    raw: np.ndarray,
    fs: float,
    freq_min_hz: float = 300.0,
    freq_max_hz: float = 6000.0,
    apply_filter: bool = True,
    apply_cmr: bool = True,
) -> np.ndarray:
    """Zero-phase AP bandpass + global common-median reference on a 2D block."""
    work = np.asarray(raw, dtype=np.float32)
    work = work - np.median(work, axis=0, keepdims=True)
    if apply_filter and len(work) > 32 and freq_max_hz < fs / 2.0:
        sos = butter(3, [freq_min_hz / (fs / 2.0), freq_max_hz / (fs / 2.0)], btype="bandpass", output="sos")
        padlen = min(len(work) - 1, 3 * (2 * len(sos) + 1))
        work = sosfiltfilt(sos, work, axis=0, padlen=padlen).astype(np.float32, copy=False)
    if apply_cmr and work.shape[1] >= 4:
        work = work - np.median(work, axis=1, keepdims=True)
    return work


def _detect_negative_peaks_per_channel(
    traces: np.ndarray,
    fs: float,
    thresholds: np.ndarray,
    refractory_ms: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-channel counts and pooled peak magnitudes/half-widths below -thresholds."""
    n_samples, n_channels = traces.shape
    counts = np.zeros(n_channels, dtype=np.int64)
    refractory_frames = max(1, int(round(refractory_ms * fs / 1000.0)))
    amplitudes: list[float] = []
    half_widths_ms: list[float] = []

    if n_samples < 5:
        return counts, np.empty(0, dtype=float), np.empty(0, dtype=float)

    for ch in range(n_channels):
        thr = float(thresholds[ch])
        if not np.isfinite(thr) or thr <= 0:
            continue
        x = traces[:, ch]
        # Local minima strictly below -thr
        below = np.flatnonzero(
            (x[1:-1] <= -thr) & (x[1:-1] <= x[:-2]) & (x[1:-1] < x[2:])
        ) + 1
        if len(below) == 0:
            continue
        kept: list[int] = []
        last = -refractory_frames - 1
        for idx in below:
            if idx - last >= refractory_frames:
                kept.append(int(idx))
                last = int(idx)
            elif x[idx] < x[kept[-1]]:
                kept[-1] = int(idx)
                last = int(idx)
        counts[ch] = len(kept)
        # Sample up to 64 peaks per channel/window for robust amplitude & width tracking
        step = max(1, len(kept) // 64)
        for pk in kept[::step]:
            amp = float(-x[pk])
            amplitudes.append(amp)
            half_level = -0.5 * amp
            # Sub-sample linear interpolation of negative half-width
            left = pk
            while left > 0 and x[left] < half_level:
                left -= 1
            if x[left] >= half_level and left < pk:
                denom_l = float(x[left] - x[left + 1])
                t_left = left + (float(x[left]) - half_level) / denom_l if denom_l != 0 else float(left)
            else:
                continue
            right = pk
            while right < n_samples - 1 and x[right] < half_level:
                right += 1
            if x[right] >= half_level and right > pk:
                denom_r = float(x[right] - x[right - 1])
                t_right = right - (float(x[right]) - half_level) / denom_r if denom_r != 0 else float(right)
            else:
                continue
            hw_ms = (t_right - t_left) * 1000.0 / fs
            if 0.05 <= hw_ms <= 2.5:
                half_widths_ms.append(hw_ms)

    return counts, np.asarray(amplitudes, dtype=float), np.asarray(half_widths_ms, dtype=float)


def classify_drift_verdict(
    window_table: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify the dominant drift/rundown mechanism from windowed audit trajectories."""
    cfg = dict(config or {})
    valid = window_table.loc[window_table["estimable"]].reset_index(drop=True)
    if len(valid) < 2:
        return {
            "primary_status": "INSUFFICIENT_WINDOWS",
            "flags": [],
            "n_estimable_windows": int(len(valid)),
            "interpretation": "Fewer than two clean windows available for longitudinal drift assessment.",
        }

    n_edge = max(1, min(3, len(valid) // 3 or 1))
    early = valid.iloc[:n_edge]
    late = valid.iloc[-n_edge:]

    def _safe_ratio(col: str) -> float:
        e_val = float(early[col].median())
        l_val = float(late[col].median())
        if not np.isfinite(e_val) or e_val <= 0 or not np.isfinite(l_val):
            return float("nan")
        return l_val / e_val

    rate5_ratio = _safe_ratio("offline_mua_fixed_5sigma_hz")
    rate4_ratio = _safe_ratio("offline_mua_fixed_4sigma_hz")
    rate6_ratio = _safe_ratio("offline_mua_fixed_6sigma_hz")
    adaptive5_ratio = _safe_ratio("offline_mua_adaptive_5sigma_hz")
    mad_ratio = _safe_ratio("background_mad_median")
    amp_p90_ratio = _safe_ratio("spike_amp_p90")
    amp_p50_ratio = _safe_ratio("spike_amp_p50")
    width_ratio = _safe_ratio("spike_half_width_ms_p50")
    vendor_ratio = _safe_ratio("vendor_mua_hz") if "vendor_mua_hz" in valid.columns and valid["vendor_mua_hz"].notna().any() else float("nan")

    max_xy_shift = float(valid["xy_shift_from_ref_um"].max()) if "xy_shift_from_ref_um" in valid.columns and valid["xy_shift_from_ref_um"].notna().any() else 0.0

    # Correlation between time-varying amplitude and fixed-5sigma MUA
    both_finite = valid[["spike_amp_p90", "offline_mua_fixed_5sigma_hz"]].dropna()
    if len(both_finite) >= 3 and both_finite["spike_amp_p90"].std() > 0 and both_finite["offline_mua_fixed_5sigma_hz"].std() > 0:
        amp_rate_corr = float(
            np.corrcoef(both_finite["spike_amp_p90"], both_finite["offline_mua_fixed_5sigma_hz"])[0, 1]
        )
    else:
        amp_rate_corr = float("nan")

    mua_drop_thresh = float(cfg.get("mua_decline_ratio_warn", 0.70))
    amp_drop_thresh = float(cfg.get("amplitude_decay_ratio_warn", 0.86))
    mad_shift_tol = float(cfg.get("mad_drift_tolerance", 0.25))
    xy_warn_um = float(cfg.get("xy_shift_warn_um", 15.0))

    effective_mua_ratio = vendor_ratio if np.isfinite(vendor_ratio) else rate5_ratio
    mua_declined = np.isfinite(effective_mua_ratio) and (effective_mua_ratio <= mua_drop_thresh or (np.isfinite(rate5_ratio) and rate5_ratio <= mua_drop_thresh))
    amp_decayed = (np.isfinite(amp_p90_ratio) and amp_p90_ratio <= amp_drop_thresh) or (
        np.isfinite(amp_p50_ratio) and amp_p50_ratio <= amp_drop_thresh
    )
    width_stable = (not np.isfinite(width_ratio)) or (0.75 <= width_ratio <= 1.25)
    threshold_steepening = (
        np.isfinite(rate4_ratio)
        and np.isfinite(rate6_ratio)
        and rate6_ratio > 0
        and (rate4_ratio / max(rate6_ratio, 1e-6) >= 1.20)
    ) or (np.isfinite(rate4_ratio) and np.isfinite(rate5_ratio) and (rate4_ratio - rate5_ratio >= 0.12))

    flags: list[str] = []
    if np.isfinite(max_xy_shift) and max_xy_shift >= xy_warn_um:
        flags.append("XY_MECHANICAL_SHIFT")
    if np.isfinite(mad_ratio) and abs(mad_ratio - 1.0) >= mad_shift_tol:
        flags.append("THRESHOLD_NOISE_DRIFT")
    if mua_declined and amp_decayed and width_stable and (threshold_steepening or (np.isfinite(amp_rate_corr) and amp_rate_corr >= 0.55)):
        flags.append("Z_AXIS_COUPLING_DECAY")
    elif mua_declined and not amp_decayed:
        flags.append("TRUE_ACTIVITY_RUNDOWN_OR_MODULATION")
    elif mua_declined:
        flags.append("MIXED_AMPLITUDE_AND_ACTIVITY_DECLINE")

    if "Z_AXIS_COUPLING_DECAY" in flags:
        primary = "Z_AXIS_COUPLING_DECAY"
        msg = (
            "Overall MUA declined alongside a proportional spike-amplitude attenuation while "
            "waveform half-width stayed stable and lower thresholds retained more spikes — "
            "characteristic of slice-to-electrode Z-axis coupling relaxation rather than pure neural silencing."
        )
    elif "XY_MECHANICAL_SHIFT" in flags:
        primary = "XY_MECHANICAL_SHIFT"
        msg = f"Activity center-of-mass shifted by {max_xy_shift:.1f} um (>= {xy_warn_um:.1f} um threshold)."
    elif "THRESHOLD_NOISE_DRIFT" in flags:
        primary = "THRESHOLD_NOISE_DRIFT"
        msg = f"Background noise MAD shifted to {mad_ratio:.2f}x of initial reference, biasing fixed online thresholds."
    elif "TRUE_ACTIVITY_RUNDOWN_OR_MODULATION" in flags:
        primary = "TRUE_ACTIVITY_RUNDOWN_OR_MODULATION"
        msg = (
            "MUA declined across all thresholds while spike amplitudes and background noise remained "
            "stable — consistent with genuine firing reduction (physiological rundown or drug action); "
            "apply baseline-washout detrending or time-matched vehicle controls."
        )
    elif flags:
        primary = flags[0]
        msg = f"Detected longitudinal drift flags: {', '.join(flags)}."
    else:
        primary = "STABLE"
        msg = "Background MAD, spike amplitudes, spatial centroid, and multi-threshold MUA are longitudinally stable."

    return {
        "primary_status": primary,
        "flags": flags,
        "n_estimable_windows": int(len(valid)),
        "late_to_early_fixed_4sigma_ratio": rate4_ratio,
        "late_to_early_fixed_5sigma_ratio": rate5_ratio,
        "late_to_early_fixed_6sigma_ratio": rate6_ratio,
        "late_to_early_adaptive_5sigma_ratio": adaptive5_ratio,
        "late_to_early_vendor_mua_ratio": vendor_ratio,
        "late_to_early_background_mad_ratio": mad_ratio,
        "late_to_early_spike_amp_p90_ratio": amp_p90_ratio,
        "late_to_early_spike_amp_p50_ratio": amp_p50_ratio,
        "late_to_early_half_width_ratio": width_ratio,
        "amplitude_vs_rate5_correlation": amp_rate_corr,
        "max_xy_shift_um": max_xy_shift,
        "interpretation": msg,
    }


def audit_recording_drift(
    recording_or_path: Any,
    channel_qc: pd.DataFrame | None = None,
    config: dict[str, Any] | None = None,
    *,
    bad_intervals: pd.DataFrame | None = None,
    vendor_spikes: pd.DataFrame | None = None,
    events: pd.DataFrame | None = None,
    recording_id: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run windowed drift, coupling, and multi-threshold MUA audit over a recording."""
    cfg = dict(config or {})
    if isinstance(recording_or_path, (str, Path)):
        h5_path = Path(recording_or_path)
        rec_id = str(recording_id or h5_path.stem)
        recording = load_recording(
            h5_path,
            reader=str(cfg.get("reader", "auto")),
            reader_kwargs=cfg.get("reader_kwargs"),
        )
    else:
        recording = recording_or_path
        rec_id = str(recording_id or "recording")

    fs = float(recording.sampling_frequency)
    n_frames = int(recording.get_num_frames())
    duration_s = n_frames / fs

    available = {str(ch): ch for ch in recording.channel_ids}
    if channel_qc is not None and not channel_qc.empty:
        qc = channel_qc.copy()
        qc["channel_id"] = qc["channel_id"].astype(str)
        good_qc = qc.loc[qc["is_good"] & qc["channel_id"].isin(available)].copy()
        if good_qc.empty:
            raise ValueError("No QC-passing channels available for drift audit")
        good_qc = good_qc.sort_values(["channel_id"]).reset_index(drop=True)
        max_ch = int(cfg.get("max_audit_channels", 128))
        if len(good_qc) > max_ch:
            idx = np.linspace(0, len(good_qc) - 1, max_ch, dtype=int)
            good_qc = good_qc.iloc[idx].drop_duplicates("channel_id").reset_index(drop=True)
        selected_ids = [available[ch] for ch in good_qc["channel_id"]]
        recording = recording.select_channels(selected_ids)
        coords_x = good_qc["x_um"].to_numpy(float) if "x_um" in good_qc else np.full(len(selected_ids), np.nan)
        coords_y = good_qc["y_um"].to_numpy(float) if "y_um" in good_qc else np.full(len(selected_ids), np.nan)
    else:
        mapping = recording_channel_table(recording)
        coords_x = mapping["x_um"].to_numpy(float)
        coords_y = mapping["y_um"].to_numpy(float)

    n_channels = int(recording.get_num_channels())
    window_s = float(cfg.get("window_s", 60.0))
    min_valid_s = float(cfg.get("min_valid_window_s", min(10.0, window_s * 0.5)))
    sample_cap_s = float(cfg.get("max_sampled_seconds_per_window", min(window_s, 15.0)))
    apply_filter = bool(cfg.get("apply_ap_bandpass", True))
    apply_cmr = bool(cfg.get("apply_cmr", True))
    freq_min = float(cfg.get("freq_min_hz", 300.0))
    freq_max = float(cfg.get("freq_max_hz", min(6000.0, fs * 0.45)))

    rec_bad = bad_for_recording(bad_intervals, rec_id)
    edges = np.arange(0.0, duration_s, window_s)
    if len(edges) == 0 or edges[-1] < duration_s:
        edges = np.append(edges, duration_s)

    vendor_times: np.ndarray | None = None
    if vendor_spikes is not None and not vendor_spikes.empty and "time_s" in vendor_spikes.columns:
        vs = vendor_spikes
        if "recording_id" in vs.columns:
            vs = vs.loc[vs["recording_id"].astype(str) == rec_id]
        if "channel_is_good" in vs.columns:
            vs = vs.loc[vs["channel_is_good"].astype(bool)]
        if "time_is_good" in vs.columns:
            vs = vs.loc[vs["time_is_good"].astype(bool)]
        vendor_times = vs["time_s"].to_numpy(float)

    # Determine baseline stop time if declared in events, else use first reference windows
    baseline_stop_s: float | None = None
    if events is not None and not events.empty:
        ev = events
        if "recording_id" in ev.columns:
            ev = ev.loc[ev["recording_id"].astype(str) == rec_id]
        if not ev.empty:
            base_rows = ev.loc[
                ev.get("phase", ev["condition"]).astype(str).str.lower().str.startswith("baseline")
            ]
            if not base_rows.empty:
                baseline_stop_s = float(base_rows["stop_s"].max())

    # First pass: read clean sub-blocks per window & compute per-window noise MAD
    window_records: list[dict[str, Any]] = []
    cached_blocks: list[np.ndarray | None] = []
    window_mads: list[np.ndarray | None] = []

    for w_idx in range(len(edges) - 1):
        w_start = float(edges[w_idx])
        w_stop = float(edges[w_idx + 1])
        clean_spans = subtract_bad_intervals(w_start, w_stop, rec_bad)
        valid_dur = total_interval_duration(clean_spans)
        if valid_dur < min_valid_s:
            window_records.append(
                {
                    "recording_id": rec_id,
                    "window_index": w_idx,
                    "start_s": w_start,
                    "stop_s": w_stop,
                    "center_s": 0.5 * (w_start + w_stop),
                    "valid_duration_s": valid_dur,
                    "analyzed_duration_s": 0.0,
                    "estimable": False,
                }
            )
            cached_blocks.append(None)
            window_mads.append(None)
            continue

        # Read up to sample_cap_s across clean spans in this window
        parts: list[np.ndarray] = []
        collected_frames = 0
        target_frames = max(64, int(round(sample_cap_s * fs)))
        for sp_s, sp_e in clean_spans:
            if collected_frames >= target_frames:
                break
            f0 = max(0, int(round(sp_s * fs)))
            f1 = min(n_frames, int(round(sp_e * fs)))
            take = min(f1 - f0, target_frames - collected_frames)
            if take >= 32:
                raw_chunk = recording.get_traces(start_frame=f0, end_frame=f0 + take, return_in_uV=False)
                proc = _bandpass_cmr_traces(
                    raw_chunk,
                    fs=fs,
                    freq_min_hz=freq_min,
                    freq_max_hz=freq_max,
                    apply_filter=apply_filter,
                    apply_cmr=apply_cmr,
                )
                parts.append(proc)
                collected_frames += take

        if not parts or collected_frames < 32:
            window_records.append(
                {
                    "recording_id": rec_id,
                    "window_index": w_idx,
                    "start_s": w_start,
                    "stop_s": w_stop,
                    "center_s": 0.5 * (w_start + w_stop),
                    "valid_duration_s": valid_dur,
                    "analyzed_duration_s": 0.0,
                    "estimable": False,
                }
            )
            cached_blocks.append(None)
            window_mads.append(None)
            continue

        block = np.concatenate(parts, axis=0)
        med = np.median(block, axis=0)
        mad = 1.4826 * np.median(np.abs(block - med[None, :]), axis=0)
        mad = np.where(np.isfinite(mad) & (mad > 0), mad, np.nanmedian(mad[mad > 0]) if np.any(mad > 0) else 1.0)
        cached_blocks.append(block)
        window_mads.append(mad)
        window_records.append(
            {
                "recording_id": rec_id,
                "window_index": w_idx,
                "start_s": w_start,
                "stop_s": w_stop,
                "center_s": 0.5 * (w_start + w_stop),
                "valid_duration_s": valid_dur,
                "analyzed_duration_s": len(block) / fs,
                "estimable": True,
            }
        )

    # Establish reference baseline per-channel sigma
    ref_mads: list[np.ndarray] = []
    for rec_row, mad in zip(window_records, window_mads):
        if mad is None:
            continue
        if baseline_stop_s is not None and float(rec_row["stop_s"]) <= baseline_stop_s + 1e-6:
            ref_mads.append(mad)
    if not ref_mads:
        n_ref = int(cfg.get("reference_windows", 2))
        ref_mads = [m for m in window_mads if m is not None][: max(1, n_ref)]
    baseline_sigma = np.median(np.stack(ref_mads, axis=0), axis=0) if ref_mads else np.ones(n_channels, dtype=float)
    ref_mad_scalar = float(np.median(baseline_sigma))

    ref_amp_p90: float | None = None
    ref_xy: tuple[float, float] | None = None
    has_geometry = bool(np.isfinite(coords_x).all() and np.isfinite(coords_y).all())

    for rec_row, block, mad in zip(window_records, cached_blocks, window_mads):
        if not rec_row["estimable"] or block is None or mad is None:
            for col in (
                "background_mad_median",
                "background_mad_ratio_to_ref",
                "offline_mua_fixed_4sigma_hz",
                "offline_mua_fixed_5sigma_hz",
                "offline_mua_fixed_6sigma_hz",
                "offline_mua_adaptive_5sigma_hz",
                "vendor_mua_hz",
                "spike_amp_p50",
                "spike_amp_p90",
                "spike_amp_ratio_to_ref",
                "spike_half_width_ms_p50",
                "x_com_um",
                "y_com_um",
                "xy_shift_from_ref_um",
            ):
                rec_row[col] = np.nan
            continue

        analyzed_s = float(rec_row["analyzed_duration_s"])
        c4, amps4, widths4 = _detect_negative_peaks_per_channel(block, fs, 4.0 * baseline_sigma)
        c5, _, _ = _detect_negative_peaks_per_channel(block, fs, 5.0 * baseline_sigma)
        c6, _, _ = _detect_negative_peaks_per_channel(block, fs, 6.0 * baseline_sigma)
        c5_adap, _, _ = _detect_negative_peaks_per_channel(block, fs, 5.0 * mad)

        mad_med = float(np.median(mad))
        rec_row["background_mad_median"] = mad_med
        rec_row["background_mad_ratio_to_ref"] = mad_med / ref_mad_scalar if ref_mad_scalar > 0 else np.nan
        rec_row["offline_mua_fixed_4sigma_hz"] = float(np.mean(c4 / analyzed_s))
        rec_row["offline_mua_fixed_5sigma_hz"] = float(np.mean(c5 / analyzed_s))
        rec_row["offline_mua_fixed_6sigma_hz"] = float(np.mean(c6 / analyzed_s))
        rec_row["offline_mua_adaptive_5sigma_hz"] = float(np.mean(c5_adap / analyzed_s))

        if vendor_times is not None:
            clean_spans = subtract_bad_intervals(float(rec_row["start_s"]), float(rec_row["stop_s"]), rec_bad)
            in_win = mask_times_to_intervals(vendor_times, clean_spans)
            rec_row["vendor_mua_hz"] = float(np.count_nonzero(in_win)) / max(1, n_channels) / float(rec_row["valid_duration_s"])
        else:
            rec_row["vendor_mua_hz"] = np.nan

        if len(amps4) >= 3:
            p50 = float(np.quantile(amps4, 0.50))
            p90 = float(np.quantile(amps4, 0.90))
            if ref_amp_p90 is None and p90 > 0:
                ref_amp_p90 = p90
            rec_row["spike_amp_p50"] = p50
            rec_row["spike_amp_p90"] = p90
            rec_row["spike_amp_ratio_to_ref"] = p90 / ref_amp_p90 if ref_amp_p90 else np.nan
        else:
            rec_row["spike_amp_p50"] = np.nan
            rec_row["spike_amp_p90"] = np.nan
            rec_row["spike_amp_ratio_to_ref"] = np.nan

        rec_row["spike_half_width_ms_p50"] = float(np.median(widths4)) if len(widths4) >= 3 else np.nan

        total_c4 = float(np.sum(c4))
        if has_geometry and total_c4 > 0:
            x_com = float(np.sum(c4 * coords_x) / total_c4)
            y_com = float(np.sum(c4 * coords_y) / total_c4)
            if ref_xy is None:
                ref_xy = (x_com, y_com)
            shift = float(np.hypot(x_com - ref_xy[0], y_com - ref_xy[1]))
            rec_row["x_com_um"] = x_com
            rec_row["y_com_um"] = y_com
            rec_row["xy_shift_from_ref_um"] = shift
        else:
            rec_row["x_com_um"] = np.nan
            rec_row["y_com_um"] = np.nan
            rec_row["xy_shift_from_ref_um"] = np.nan

    window_df = pd.DataFrame(window_records)
    verdict = classify_drift_verdict(window_df, cfg)
    summary = {
        "recording_id": rec_id,
        "duration_s": duration_s,
        "n_audited_channels": n_channels,
        "window_s": window_s,
        "n_total_windows": len(window_df),
        **verdict,
    }
    return window_df, summary
