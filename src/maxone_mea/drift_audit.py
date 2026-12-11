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
    if apply_filter and len(work) > 32:
        nyq = float(fs) / 2.0
        if nyq <= float(freq_min_hz) * 1.1:
            raise ValueError(
                f"AP bandpass high-pass {freq_min_hz} Hz is too close to Nyquist {nyq} Hz (fs={fs} Hz)"
            )
        eff_high = min(float(freq_max_hz), 0.96 * nyq)
        sos = butter(3, [float(freq_min_hz) / nyq, eff_high / nyq], btype="bandpass", output="sos")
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[list[float]]]:
    """Return per-channel counts, pooled magnitudes/half-widths, and per-channel amplitudes."""
    n_samples, n_channels = traces.shape
    counts = np.zeros(n_channels, dtype=np.int64)
    refractory_frames = max(1, int(round(refractory_ms * fs / 1000.0)))
    amplitudes: list[float] = []
    half_widths_ms: list[float] = []
    ch_amplitudes: list[list[float]] = [[] for _ in range(n_channels)]

    if n_samples < 5:
        return counts, np.empty(0, dtype=float), np.empty(0, dtype=float), ch_amplitudes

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
            ch_amplitudes[ch].append(amp)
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

    return counts, np.asarray(amplitudes, dtype=float), np.asarray(half_widths_ms, dtype=float), ch_amplitudes


def _detect_peaks_in_parts(
    parts: list[np.ndarray],
    fs: float,
    thresholds: np.ndarray,
    refractory_ms: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run single-pass negative-peak detection independently per contiguous sub-span."""
    n_channels = int(parts[0].shape[1]) if parts else len(thresholds)
    total_counts = np.zeros(n_channels, dtype=np.int64)
    all_amps: list[np.ndarray] = []
    all_widths: list[np.ndarray] = []
    ch_amp_lists: list[list[float]] = [[] for _ in range(n_channels)]

    for proc in parts:
        c_part, a_part, w_part, ch_part = _detect_negative_peaks_per_channel(
            proc, fs, thresholds, refractory_ms=refractory_ms
        )
        total_counts += c_part
        if len(a_part):
            all_amps.append(a_part)
        if len(w_part):
            all_widths.append(w_part)
        for ch in range(n_channels):
            if ch_part[ch]:
                ch_amp_lists[ch].extend(ch_part[ch])

    pooled_amps = np.concatenate(all_amps) if all_amps else np.empty(0, dtype=float)
    pooled_widths = np.concatenate(all_widths) if all_widths else np.empty(0, dtype=float)
    ch_medians = np.asarray(
        [float(np.median(vals)) for vals in ch_amp_lists if len(vals) >= 1],
        dtype=float,
    )
    return total_counts, pooled_amps, pooled_widths, ch_medians


def classify_drift_verdict(
    window_table: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    events: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Classify the dominant drift/rundown mechanism from windowed audit trajectories."""
    cfg = dict(config or {})
    valid_all = window_table.loc[window_table["estimable"]].reset_index(drop=True)
    if len(valid_all) < 2:
        return {
            "primary_status": "INSUFFICIENT_WINDOWS",
            "flags": [],
            "n_estimable_windows": int(len(valid_all)),
            "n_challenge_windows_excluded": 0,
            "interpretation": "Fewer than two clean windows available for longitudinal drift assessment.",
        }

    n_chal_excluded = 0
    valid = valid_all
    if "is_depolarizing_challenge" in valid_all.columns:
        non_chal = valid_all.loc[
            ~valid_all["is_depolarizing_challenge"].fillna(False).astype(bool)
        ].reset_index(drop=True)
        if len(non_chal) >= 2:
            n_chal_excluded = int(len(valid_all) - len(non_chal))
            valid = non_chal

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
    amp5_p90_ratio = (
        _safe_ratio("spike_amp_5sigma_p90")
        if "spike_amp_5sigma_p90" in valid.columns and valid["spike_amp_5sigma_p90"].notna().any()
        else float("nan")
    )
    amp5_p50_ratio = (
        _safe_ratio("spike_amp_5sigma_p50")
        if "spike_amp_5sigma_p50" in valid.columns and valid["spike_amp_5sigma_p50"].notna().any()
        else float("nan")
    )
    width_ratio = _safe_ratio("spike_half_width_ms_p50")
    vendor_ratio = _safe_ratio("vendor_mua_hz") if "vendor_mua_hz" in valid.columns and valid["vendor_mua_hz"].notna().any() else float("nan")

    xy_vals = (
        valid["xy_shift_from_ref_um"].dropna()
        if "xy_shift_from_ref_um" in valid.columns
        else pd.Series(dtype=float)
    )
    max_xy_shift = float(xy_vals.max()) if not xy_vals.empty else 0.0
    late_xy_median = (
        float(late["xy_shift_from_ref_um"].median())
        if "xy_shift_from_ref_um" in late.columns and late["xy_shift_from_ref_um"].notna().any()
        else 0.0
    )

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
    # Equal-channel-weight corroboration: prevent selective silencing of a few
    # high-firing large-amplitude units from masquerading as Z-axis array lifting.
    if amp_decayed and "spike_amp_channel_median" in early.columns and "spike_amp_channel_median" in late.columns:
        ch_med_early = float(early["spike_amp_channel_median"].median())
        ch_med_late = float(late["spike_amp_channel_median"].median())
        if np.isfinite(ch_med_early) and ch_med_early > 0 and np.isfinite(ch_med_late):
            ch_med_ratio = ch_med_late / ch_med_early
            if ch_med_ratio > amp_drop_thresh and (not np.isfinite(amp5_p50_ratio) or amp5_p50_ratio > amp_drop_thresh):
                amp_decayed = False
    # Guard against -4sigma Gaussian noise-tail dilution during pharmacological silencing:
    # when late 5sigma firing collapses relative to 4sigma thermal-noise crossings, verify
    # whether genuine >=5sigma spikes actually shrank or whether the recording was silenced.
    late_rate4 = float(late["offline_mua_fixed_4sigma_hz"].median())
    late_rate5 = float(late["offline_mua_fixed_5sigma_hz"].median())
    late_rate6 = float(late["offline_mua_fixed_6sigma_hz"].median())
    early_mad = float(early["background_mad_median"].median())
    early_amp_p90 = float(early["spike_amp_p90"].median())
    early_snr_p90 = (
        early_amp_p90 / early_mad
        if (np.isfinite(early_mad) and early_mad > 0 and np.isfinite(early_amp_p90))
        else float("nan")
    )
    if (
        amp_decayed
        and np.isfinite(late_rate4)
        and np.isfinite(late_rate5)
        and late_rate5 < 0.25 * max(late_rate4, 1e-9)
    ):
        amp5_stable = (
            np.isfinite(amp5_p90_ratio)
            and amp5_p90_ratio > amp_drop_thresh
            and (not np.isfinite(amp5_p50_ratio) or amp5_p50_ratio > amp_drop_thresh)
        )
        near_complete_silencing = (
            late_rate5 <= 0.05
            and (not np.isfinite(late_rate6) or late_rate6 <= 0.01)
            and np.isfinite(early_snr_p90)
            and early_snr_p90 >= 7.5
        )
        if amp5_stable or near_complete_silencing:
            amp_decayed = False

    width_stable = (not np.isfinite(width_ratio)) or (0.75 <= width_ratio <= 1.25)
    threshold_steepening = (
        np.isfinite(rate4_ratio)
        and np.isfinite(rate6_ratio)
        and rate6_ratio > 0
        and (rate4_ratio / max(rate6_ratio, 1e-6) >= 1.20)
    ) or (np.isfinite(rate4_ratio) and np.isfinite(rate5_ratio) and (rate4_ratio - rate5_ratio >= 0.12))

    n_xy_exceed = int((xy_vals >= xy_warn_um).sum()) if not xy_vals.empty else 0
    xy_sustained = (
        (len(xy_vals) <= 3 and max_xy_shift >= xy_warn_um)
        or n_xy_exceed >= 2
        or (np.isfinite(late_xy_median) and late_xy_median >= xy_warn_um)
    )

    flags: list[str] = []
    if np.isfinite(max_xy_shift) and max_xy_shift >= xy_warn_um and xy_sustained:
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

    pharm_no_washout = False
    if events is not None and not events.empty:
        ph_vals = (
            events["phase"].astype(str).str.strip().str.lower().tolist()
            if "phase" in events.columns
            else events.get("condition", pd.Series(dtype=str)).astype(str).str.strip().str.lower().tolist()
        )
        role_vals = (
            events["role"].astype(str).str.strip().str.lower().tolist()
            if "role" in events.columns
            else [""] * len(ph_vals)
        )
        import re

        _washout_re = re.compile(r"(?:^|[^a-z])(?:washout|wash_out|wash-out|recovery|recov)(?:$|[^a-z])")
        _baseline_re = re.compile(r"(?:^|[^a-z])(?:baseline|pre|control|acsf)(?:$|[^a-z])")
        _chal_re = re.compile(r"(?:^|[^a-z])(?:high_k|highk|kcl|4-ap|4ap|challenge|viability)(?:$|[^a-z])")
        has_washout = any(
            (
                r in {"washout", "recovery"}
                or (not r and bool(_washout_re.search(p)))
                or (r not in {"baseline", "treatment", "drug", "dose", "blocker", "intervention"} and bool(_washout_re.search(p)))
            )
            for p, r in zip(ph_vals, role_vals, strict=True)
        )
        has_treatment = any(
            (
                r in {"treatment", "drug", "dose", "blocker", "intervention", "pretreatment_blocker"}
                or (
                    r not in {"baseline", "washout", "recovery", "challenge_depolarizing", "viability"}
                    and bool(p)
                    and not _baseline_re.search(p)
                    and not _washout_re.search(p)
                    and not _chal_re.search(p)
                )
            )
            for p, r in zip(ph_vals, role_vals, strict=True)
        )
        pharm_no_washout = bool(has_treatment and not has_washout)

    return {
        "primary_status": primary,
        "flags": flags,
        "n_estimable_windows": int(len(valid_all)),
        "n_challenge_windows_excluded": int(n_chal_excluded),
        "pharmacology_confound_no_washout": pharm_no_washout,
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
    pulses: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run windowed drift, coupling, and multi-threshold MUA audit over a recording."""
    from .io import split_recording_paths

    cfg = dict(config or {})
    if isinstance(recording_or_path, (str, Path)):
        parts = split_recording_paths(recording_or_path)
        rec_id = str(recording_id or parts[0].stem)
        recording = load_recording(
            recording_or_path,
            reader=str(cfg.get("reader", "auto")),
            reader_kwargs=cfg.get("reader_kwargs"),
        )
    else:
        recording = recording_or_path
        rec_id = str(recording_id or "recording")

    brief_pulse_spans: list[tuple[float, float]] = []
    macro_bad_intervals = bad_intervals
    if pulses is not None and not pulses.empty:
        from .intervals import pulse_blank_intervals
        from .stim_blanking import wrap_stimulus_blanking_recording

        recording = wrap_stimulus_blanking_recording(recording, pulses, rec_id, cfg)
        pulse_bad = pulse_blank_intervals(pulses, rec_id)
        if not pulse_bad.empty:
            merged_pb = bad_for_recording(pulse_bad, rec_id)
            is_macro_pb = (merged_pb["stop_s"] - merged_pb["start_s"]) > 0.025
            brief_pb = merged_pb.loc[~is_macro_pb]
            brief_pulse_spans = [(float(r.start_s), float(r.stop_s)) for r in brief_pb.itertuples(index=False)]
            macro_pb = merged_pb.loc[is_macro_pb].assign(recording_id=rec_id)
            if not macro_pb.empty:
                macro_bad_intervals = (
                    pd.concat([bad_intervals, macro_pb], ignore_index=True)
                    if (bad_intervals is not None and not bad_intervals.empty)
                    else macro_pb
                )
            if bad_intervals is not None and not bad_intervals.empty:
                bad_intervals = pd.concat([bad_intervals, pulse_bad], ignore_index=True)
            else:
                bad_intervals = pulse_bad

    fs = float(recording.sampling_frequency)
    n_frames = int(recording.get_num_frames())
    duration_s = n_frames / fs

    available = {str(ch): ch for ch in recording.channel_ids}
    total_good_channels = len(available)
    if channel_qc is not None and not channel_qc.empty:
        qc = channel_qc.copy()
        qc["channel_id"] = qc["channel_id"].astype(str)
        good_qc = qc.loc[qc["is_good"] & qc["channel_id"].isin(available)].copy()
        if good_qc.empty:
            raise ValueError("No QC-passing channels available for drift audit")
        total_good_channels = int(len(good_qc))
        if (
            "x_um" in good_qc.columns
            and "y_um" in good_qc.columns
            and np.isfinite(pd.to_numeric(good_qc["x_um"], errors="coerce")).all()
            and np.isfinite(pd.to_numeric(good_qc["y_um"], errors="coerce")).all()
        ):
            good_qc = good_qc.sort_values(["x_um", "y_um", "channel_id"]).reset_index(drop=True)
        else:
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
    audited_channel_set = {str(ch) for ch in recording.channel_ids}
    window_s = float(cfg.get("window_s", 60.0))
    min_valid_s = float(cfg.get("min_valid_window_s", min(10.0, window_s * 0.5)))
    sample_cap_s = float(cfg.get("max_sampled_seconds_per_window", min(window_s, 15.0)))
    if duration_s > 600.0:
        max_audit_windows = max(4, int(cfg.get("max_audit_windows", 28)))
        if bool(cfg.get("adaptive_long_recording_windows", True)) and duration_s > max_audit_windows * window_s:
            window_s = max(window_s, float(np.ceil((duration_s / max_audit_windows) / 60.0) * 60.0))
        max_total_sampled_s = float(cfg.get("max_total_sampled_seconds", 14.0))
        est_windows = max(1, int(np.ceil(duration_s / window_s)))
        if np.isfinite(max_total_sampled_s) and max_total_sampled_s > 0:
            sample_cap_s = min(sample_cap_s, max(0.5, max_total_sampled_s / est_windows))
    apply_filter = bool(cfg.get("apply_ap_bandpass", True))
    apply_cmr = bool(cfg.get("apply_cmr", True))
    freq_min = float(cfg.get("freq_min_hz", 300.0))
    freq_max = float(cfg.get("freq_max_hz", min(6000.0, fs * 0.45)))

    rec_bad = bad_for_recording(bad_intervals, rec_id)
    rec_macro_bad = bad_for_recording(macro_bad_intervals, rec_id)
    edges = np.arange(0.0, duration_s, window_s)
    if len(edges) == 0 or edges[-1] < duration_s:
        edges = np.append(edges, duration_s)

    vendor_times: np.ndarray | None = None
    vendor_denom_channels = max(1, n_channels)
    if vendor_spikes is not None and not vendor_spikes.empty and "time_s" in vendor_spikes.columns:
        vs = vendor_spikes
        if "recording_id" in vs.columns:
            vs = vs.loc[vs["recording_id"].astype(str) == rec_id]
        if "channel_is_good" in vs.columns:
            vs = vs.loc[vs["channel_is_good"].fillna(False).astype(bool)]
        if "time_is_good" in vs.columns:
            vs = vs.loc[vs["time_is_good"].fillna(False).astype(bool)]
        if "channel_id" in vs.columns:
            vs = vs.loc[vs["channel_id"].astype(str).isin(audited_channel_set)]
            vendor_denom_channels = max(1, n_channels)
        else:
            vendor_denom_channels = max(1, total_good_channels)
        vendor_times = vs["time_s"].to_numpy(float)

    # Resolve baseline and depolarizing challenge spans from declared events.
    baseline_spans: list[tuple[float, float]] = []
    challenge_spans: list[tuple[float, float]] = []
    if events is not None and not events.empty:
        ev = events
        if "recording_id" in ev.columns:
            ev = ev.loc[ev["recording_id"].astype(str) == rec_id]
        if not ev.empty:
            role_col = (
                ev["role"].astype(str).str.lower()
                if "role" in ev.columns
                else pd.Series("", index=ev.index)
            )
            phase_col = (
                ev["phase"].astype(str).str.lower()
                if "phase" in ev.columns
                else ev["condition"].astype(str).str.lower()
            )
            cond_col = (
                ev["condition"].astype(str).str.lower()
                if "condition" in ev.columns
                else phase_col
            )
            is_base = role_col.eq("baseline") | phase_col.str.startswith("baseline")
            for row in ev.loc[is_base].itertuples(index=False):
                baseline_spans.append((float(row.start_s), float(row.stop_s)))
            chal_keywords = (
                "challenge_depolarizing",
                "viability_positive_control",
                "high_k",
                "highk",
                "kcl",
                "4-ap",
                "4ap",
            )
            is_chal = (
                role_col.isin({"challenge_depolarizing", "viability_positive_control"})
                | phase_col.map(lambda s: any(tok in s for tok in chal_keywords))
                | cond_col.map(lambda s: any(tok in s for tok in chal_keywords))
            ) & ~role_col.eq("baseline")
            for row in ev.loc[is_chal].itertuples(index=False):
                challenge_spans.append((float(row.start_s), float(row.stop_s)))

    def _window_overlaps_spans(w_start: float, w_stop: float, spans: list[tuple[float, float]]) -> bool:
        if not spans or w_stop <= w_start:
            return False
        overlap = sum(
            max(0.0, min(w_stop, s_e) - max(w_start, s_s)) for s_s, s_e in spans
        )
        return overlap >= 0.5 * (w_stop - w_start)

    def _read_window_parts(w_start: float, w_stop: float) -> tuple[list[np.ndarray], float, int]:
        clean_spans = subtract_bad_intervals(w_start, w_stop, rec_bad)
        valid_dur = total_interval_duration(clean_spans)
        if valid_dur < min_valid_s:
            return [], valid_dur, 0
        # Filter contiguous macro-clean spans (with 30 ms margin) rather than shattering
        # traces across 1.7 ms stimulus micro-blanks (already bridged by StimulusBlankingRecording),
        # then slice out brief_pulse_spans after filtering so IIR edge ringing never corrupts peaks.
        macro_spans = subtract_bad_intervals(w_start, w_stop, rec_macro_bad)
        parts: list[np.ndarray] = []
        collected_frames = 0
        target_frames = max(64, int(round(sample_cap_s * fs)))
        span_frames = [
            (
                max(0, int(round(sp_s * fs))),
                min(n_frames, int(round(sp_e * fs))),
            )
            for sp_s, sp_e in macro_spans
        ]
        span_frames = [(f0, f1) for f0, f1 in span_frames if f1 - f0 >= 32]
        total_avail = sum(f1 - f0 for f0, f1 in span_frames)
        if total_avail <= target_frames:
            sub_ranges: list[tuple[int, int, int, int]] = [(f0, f1, f0, f1) for f0, f1 in span_frames]
        else:
            # Sample evenly strided sub-chunks across clean_spans so bursty or
            # non-stationary windows are not biased solely toward their leading edge.
            # When sample_cap_s <= 2.0 s (adaptive long-recording budget), read one
            # centered contiguous slice per window to avoid 4x HDF5 gzip seek overhead.
            n_sub = 1 if sample_cap_s <= 2.0 else max(1, min(4, int(round(sample_cap_s / 3.0)) or 1))
            per_sub = max(64, target_frames // n_sub)
            sub_ranges = []
            # Map n_sub evenly spaced virtual offsets across [0, total_avail - per_sub]
            max_off = max(0, total_avail - per_sub)
            offsets = (
                np.linspace(0, max_off, n_sub, dtype=int)
                if n_sub > 1 and max_off > 0
                else np.array([max_off // 2 if n_sub == 1 and max_off > 0 else 0], dtype=int)
            )
            for off in offsets:
                rem_off = int(off)
                need = min(per_sub, target_frames - sum(b - a for a, b, _, _ in sub_ranges))
                if need < 32:
                    break
                for f0, f1 in span_frames:
                    seg_len = f1 - f0
                    if rem_off >= seg_len:
                        rem_off -= seg_len
                        continue
                    s0 = f0 + rem_off
                    take = min(f1 - s0, need)
                    if take >= 32:
                        sub_ranges.append((s0, s0 + take, f0, f1))
                        need -= take
                    rem_off = 0
                    if need < 32:
                        break
        margin_f = max(0, int(round(0.030 * fs)))
        for f0, f1, span_f0, span_f1 in sub_ranges:
            take = f1 - f0
            if take >= 32:
                r0 = max(span_f0, f0 - margin_f)
                r1 = min(span_f1, f1 + margin_f)
                raw_chunk = recording.get_traces(start_frame=r0, end_frame=r1, return_in_uV=False)
                proc_full = _bandpass_cmr_traces(
                    raw_chunk,
                    fs=fs,
                    freq_min_hz=freq_min,
                    freq_max_hz=freq_max,
                    apply_filter=apply_filter,
                    apply_cmr=apply_cmr,
                )
                proc = proc_full[f0 - r0 : f1 - r0]
                if brief_pulse_spans:
                    km = np.ones(len(proc), dtype=bool)
                    for ps, pe in brief_pulse_spans:
                        pf0 = int(np.floor(ps * fs))
                        pf1 = int(np.ceil(pe * fs))
                        if pf1 <= f0:
                            continue
                        if pf0 >= f1:
                            break
                        lo = max(0, pf0 - f0)
                        hi = min(len(proc), pf1 - f0)
                        if hi > lo:
                            km[lo:hi] = False
                    edges = np.flatnonzero(np.diff(np.concatenate(([False], km, [False]))))
                    for seg_s, seg_e in zip(edges[0::2], edges[1::2], strict=True):
                        if seg_e - seg_s >= 32:
                            sub_proc = proc[seg_s:seg_e]
                            parts.append(sub_proc)
                            collected_frames += len(sub_proc)
                elif len(proc) >= 32:
                    parts.append(proc)
                    collected_frames += len(proc)
        return parts, valid_dur, collected_frames

    def _parts_mad(parts: list[np.ndarray]) -> np.ndarray:
        block = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
        med = np.median(block, axis=0)
        mad = 1.4826 * np.median(np.abs(block - med[None, :]), axis=0)
        fallback = float(np.nanmedian(mad[mad > 0])) if np.any(mad > 0) else 1.0
        return np.where(np.isfinite(mad) & (mad > 0), mad, fallback)

    # Pass 1 (O(1) memory): read ONLY baseline / initial reference windows to establish baseline_sigma.
    n_ref = max(1, int(cfg.get("reference_windows", 2)))
    ref_mads: list[np.ndarray] = []
    if baseline_spans:
        for w_idx in range(len(edges) - 1):
            w_start, w_stop = float(edges[w_idx]), float(edges[w_idx + 1])
            if not _window_overlaps_spans(w_start, w_stop, baseline_spans):
                continue
            parts, _, collected = _read_window_parts(w_start, w_stop)
            if parts and collected >= 32:
                ref_mads.append(_parts_mad(parts))
    if not ref_mads:
        for w_idx in range(len(edges) - 1):
            w_start, w_stop = float(edges[w_idx]), float(edges[w_idx + 1])
            parts, _, collected = _read_window_parts(w_start, w_stop)
            if parts and collected >= 32:
                ref_mads.append(_parts_mad(parts))
                if len(ref_mads) >= n_ref:
                    break
    baseline_sigma = np.median(np.stack(ref_mads, axis=0), axis=0) if ref_mads else np.ones(n_channels, dtype=float)
    ref_mad_scalar = float(np.median(baseline_sigma))

    # Pass 2 (streaming O(1) memory): evaluate one window at a time, per contiguous sub-span.
    window_records: list[dict[str, Any]] = []
    ref_amp_p90: float | None = None
    ref_xy: tuple[float, float] | None = None
    has_geometry = bool(np.isfinite(coords_x).all() and np.isfinite(coords_y).all())

    for w_idx in range(len(edges) - 1):
        w_start = float(edges[w_idx])
        w_stop = float(edges[w_idx + 1])
        is_chal_win = _window_overlaps_spans(w_start, w_stop, challenge_spans)
        parts, valid_dur, collected_frames = _read_window_parts(w_start, w_stop)
        rec_row: dict[str, Any] = {
            "recording_id": rec_id,
            "window_index": w_idx,
            "start_s": w_start,
            "stop_s": w_stop,
            "center_s": 0.5 * (w_start + w_stop),
            "valid_duration_s": valid_dur,
            "analyzed_duration_s": collected_frames / fs if parts and collected_frames >= 32 else 0.0,
            "estimable": bool(parts and collected_frames >= 32),
            "is_depolarizing_challenge": bool(is_chal_win),
        }
        if not rec_row["estimable"]:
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
                "spike_amp_5sigma_p50",
                "spike_amp_5sigma_p90",
                "spike_amp_channel_median",
                "spike_amp_ratio_to_ref",
                "spike_half_width_ms_p50",
                "x_com_um",
                "y_com_um",
                "xy_shift_from_ref_um",
            ):
                rec_row[col] = np.nan
            window_records.append(rec_row)
            continue

        mad = _parts_mad(parts)
        analyzed_s = float(rec_row["analyzed_duration_s"])
        c4, amps4, widths4, ch_amp_meds4 = _detect_peaks_in_parts(parts, fs, 4.0 * baseline_sigma)
        c5, amps5, _, _ = _detect_peaks_in_parts(parts, fs, 5.0 * baseline_sigma)
        c6, _, _, _ = _detect_peaks_in_parts(parts, fs, 6.0 * baseline_sigma)
        c5_adap, _, _, _ = _detect_peaks_in_parts(parts, fs, 5.0 * mad)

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
            rec_row["vendor_mua_hz"] = float(np.count_nonzero(in_win)) / vendor_denom_channels / float(rec_row["valid_duration_s"])
        else:
            rec_row["vendor_mua_hz"] = np.nan

        rec_row["spike_amp_channel_median"] = float(np.median(ch_amp_meds4)) if len(ch_amp_meds4) >= 1 else np.nan
        if len(amps4) >= 3:
            p50 = float(np.quantile(amps4, 0.50))
            p90 = float(np.quantile(amps4, 0.90))
            if ref_amp_p90 is None and p90 > 0 and not is_chal_win:
                ref_amp_p90 = p90
            rec_row["spike_amp_p50"] = p50
            rec_row["spike_amp_p90"] = p90
            rec_row["spike_amp_ratio_to_ref"] = p90 / ref_amp_p90 if ref_amp_p90 else np.nan
        else:
            rec_row["spike_amp_p50"] = np.nan
            rec_row["spike_amp_p90"] = np.nan
            rec_row["spike_amp_ratio_to_ref"] = np.nan
        if len(amps5) >= 3:
            rec_row["spike_amp_5sigma_p50"] = float(np.quantile(amps5, 0.50))
            rec_row["spike_amp_5sigma_p90"] = float(np.quantile(amps5, 0.90))
        else:
            rec_row["spike_amp_5sigma_p50"] = np.nan
            rec_row["spike_amp_5sigma_p90"] = np.nan

        rec_row["spike_half_width_ms_p50"] = float(np.median(widths4)) if len(widths4) >= 3 else np.nan

        min_xy_spikes = int(cfg.get("min_xy_com_spikes", 20))
        total_c5 = float(np.sum(c5))
        if has_geometry and total_c5 >= min_xy_spikes:
            x_com = float(np.sum(c5 * coords_x) / total_c5)
            y_com = float(np.sum(c5 * coords_y) / total_c5)
            if ref_xy is None and not is_chal_win:
                ref_xy = (x_com, y_com)
            shift = float(np.hypot(x_com - ref_xy[0], y_com - ref_xy[1])) if ref_xy is not None else np.nan
            rec_row["x_com_um"] = x_com
            rec_row["y_com_um"] = y_com
            rec_row["xy_shift_from_ref_um"] = shift
        else:
            rec_row["x_com_um"] = np.nan
            rec_row["y_com_um"] = np.nan
            rec_row["xy_shift_from_ref_um"] = np.nan
        window_records.append(rec_row)

    window_df = pd.DataFrame(window_records)
    rec_events_for_verdict = (
        events.loc[events["recording_id"].astype(str) == rec_id]
        if (events is not None and not events.empty and "recording_id" in events.columns)
        else events
    )
    verdict = classify_drift_verdict(window_df, cfg, events=rec_events_for_verdict)
    summary = {
        "recording_id": rec_id,
        "duration_s": duration_s,
        "n_audited_channels": n_channels,
        "window_s": window_s,
        "n_total_windows": len(window_df),
        **verdict,
    }
    return window_df, summary
