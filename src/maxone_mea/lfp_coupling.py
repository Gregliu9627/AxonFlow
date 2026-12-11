"""Phase-resolved LFP coupling: phase-amplitude coupling and spike-field locking.

Both analyses read the phase of a slow band, so they are only defined on a
recording that passes the LFP eligibility gate (continuous stream, low hardware
high-pass). On a 300 Hz-HPF acquisition the slow band is attenuated and
phase-distorted at the amplifier and no offline step restores it; the CLI
commands therefore run the same gate as ``lfp`` and write nothing but the
eligibility report on such a file.

* Phase-amplitude coupling: Tort et al. (2010) modulation index from the
  amplitude-by-phase profile, with the profile itself, its preferred phase and
  a circular-shift surrogate null.
* Spike-field locking: pairwise phase consistency (Vinck et al. 2010), mean
  resultant length, preferred phase, a Rayleigh screen, the phase histogram, a
  circular-shift surrogate null and an equal-spike-count PPC across conditions.

Estimates are pooled over the bad-interval-free windows of each reviewed event
and never bridge a masked gap; every filtered window is trimmed at both ends.

Phase convention (``PHASE_CONVENTION``): the phase is the Hilbert angle of the
band-passed referenced LFP, so 0 deg is the peak of the band-passed trace and
180 deg its trough. Polarity and reference define what "peak" means.

Channels and units are not biological replicates. The per-channel and per-unit
tables are descriptive; group claims need one value per experimental unit.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy import signal

from .intervals import (
    bad_for_recording,
    normalize_id_series,
    normalize_id_str,
    pulse_blank_intervals,
    subtract_bad_intervals,
)
from .lfp import _get_traces, valid_analysis_windows

PHASE_CONVENTION = (
    "Instantaneous phase is the Hilbert angle of the band-passed referenced LFP: "
    "0 deg = peak of the band-passed trace, 180 deg = trough; phase increases "
    "through the falling flank. Table angles are degrees in [0, 360). Polarity "
    "and reference define the peak, so preferred phases are comparable only "
    "across channels sharing both."
)


# --------------------------------------------------------------------------- #
# Primitives
# --------------------------------------------------------------------------- #
def wrap_deg(angle_rad: float | np.ndarray) -> float | np.ndarray:
    """Radians -> degrees in [0, 360)."""
    return np.mod(np.degrees(angle_rad), 360.0)


def _enclosing_clean_span(
    window_start: float,
    window_stop: float,
    clean_spans: list[tuple[float, float]],
) -> tuple[float, float]:
    for s, e in clean_spans:
        if s - 1e-6 <= window_start and window_stop <= e + 1e-6:
            return s, e
    return window_start, window_stop


def _validate_band_in_lfp_passband(
    band_name: str,
    low_hz: float,
    high_hz: float,
    lfp_config: dict[str, Any],
) -> None:
    lfp_lo = lfp_config.get("freq_min_hz")
    lfp_hi = lfp_config.get("freq_max_hz")
    if lfp_lo is not None and float(low_hz) < float(lfp_lo) - 1e-9:
        raise ValueError(
            f"Band {band_name} [{low_hz}, {high_hz}) Hz extends below lfp.freq_min_hz={lfp_lo} Hz"
        )
    if lfp_hi is not None and float(high_hz) > float(lfp_hi) + 1e-9:
        raise ValueError(
            f"Band {band_name} [{low_hz}, {high_hz}) Hz extends above lfp.freq_max_hz={lfp_hi} Hz"
        )


def band_is_valid(fs: float, low_hz: float, high_hz: float) -> bool:
    return 0.0 < float(low_hz) < float(high_hz) < 0.98 * (float(fs) / 2.0)


def bandpass(traces: np.ndarray, fs: float, low_hz: float, high_hz: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass along axis 0 (samples)."""
    if not band_is_valid(fs, low_hz, high_hz):
        raise ValueError(f"band [{low_hz}, {high_hz}) Hz is not valid at fs={fs} Hz")
    sos = signal.butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, np.asarray(traces, dtype=float), axis=0)


def analytic_phase(traces: np.ndarray, fs: float, low_hz: float, high_hz: float) -> np.ndarray:
    """Instantaneous phase (radians, -pi..pi) of a band-limited trace."""
    return np.angle(signal.hilbert(bandpass(traces, fs, low_hz, high_hz), axis=0))


def analytic_amplitude(traces: np.ndarray, fs: float, low_hz: float, high_hz: float) -> np.ndarray:
    """Instantaneous amplitude envelope of a band-limited trace."""
    return np.abs(signal.hilbert(bandpass(traces, fs, low_hz, high_hz), axis=0))


def phase_bin_centers_deg(n_bins: int = 18) -> np.ndarray:
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    return np.asarray(wrap_deg(0.5 * (edges[:-1] + edges[1:])), dtype=float)


def phase_bin_index(phase: np.ndarray, n_bins: int = 18) -> np.ndarray:
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    wrapped = np.angle(np.exp(1j * np.asarray(phase, dtype=float)))
    return np.clip(np.digitize(wrapped, edges) - 1, 0, n_bins - 1)


def phase_binned_amplitude(phase: np.ndarray, amplitude: np.ndarray, n_bins: int = 18) -> np.ndarray:
    """Mean amplitude in each phase bin (NaN where a bin is empty)."""
    phase_arr = np.asarray(phase, dtype=float)
    amp_arr = np.asarray(amplitude, dtype=float)
    valid = np.isfinite(phase_arr) & np.isfinite(amp_arr)
    if not np.any(valid):
        return np.full(n_bins, np.nan, dtype=float)
    index = phase_bin_index(phase_arr[valid], n_bins)
    sums = np.bincount(index, weights=amp_arr[valid], minlength=n_bins)
    counts = np.bincount(index, minlength=n_bins)
    return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def modulation_index_from_profile(mean_amplitude: np.ndarray) -> float:
    """Tort MI (KL divergence from uniform / ln N) of a phase-binned profile.

    Returns ``NaN`` whenever any phase bin is unobserved (non-finite) so empty
    phase bins are never treated as zero amplitude and turned into fake high MI.
    """
    mean_amplitude = np.asarray(mean_amplitude, dtype=float)
    n_bins = mean_amplitude.size
    if n_bins < 2 or not np.all(np.isfinite(mean_amplitude)):
        return float("nan")
    clipped = np.maximum(mean_amplitude, 0.0)
    total = float(clipped.sum())
    if total <= 0:
        return 0.0
    p = np.clip(clipped / total, 1e-12, None)
    p = p / float(p.sum())
    entropy = -np.sum(p * np.log(p))
    return float((np.log(n_bins) - entropy) / np.log(n_bins))


def modulation_index(phase: np.ndarray, amplitude: np.ndarray, n_bins: int = 18) -> float:
    return modulation_index_from_profile(phase_binned_amplitude(phase, amplitude, n_bins))


def circular_summary(angles_rad: np.ndarray, weights: np.ndarray | None = None) -> dict[str, Any]:
    """Weighted circular mean, resultant length and a second-harmonic bimodality check.

    ``second_harmonic_ratio`` = R(2*phase) / R(phase). Above 1 the distribution
    is better described by two opposite peaks than by one, and the single mean
    angle is not a meaningful preferred phase.
    """
    angles = np.asarray(angles_rad, dtype=float)
    w = np.ones_like(angles) if weights is None else np.asarray(weights, dtype=float)
    valid = np.isfinite(angles) & np.isfinite(w) & (w >= 0)
    angles, w = angles[valid], w[valid]
    out: dict[str, Any] = {
        "mean_phase_deg": np.nan,
        "resultant_length": np.nan,
        "second_harmonic_ratio": np.nan,
        "bimodal": False,
        "n": int(angles.size),
    }
    if angles.size == 0 or w.sum() <= 0:
        return out
    z1 = np.sum(w * np.exp(1j * angles)) / w.sum()
    z2 = np.sum(w * np.exp(2j * angles)) / w.sum()
    r1, r2 = float(np.abs(z1)), float(np.abs(z2))
    out["mean_phase_deg"] = float(wrap_deg(np.angle(z1)))
    out["resultant_length"] = r1
    out["second_harmonic_ratio"] = float(r2 / r1) if r1 > 0 else np.inf
    out["bimodal"] = bool(r2 > r1)
    return out


def preferred_phase_from_profile(mean_amplitude: np.ndarray) -> dict[str, Any]:
    """Amplitude-weighted preferred phase of a phase-binned amplitude profile."""
    mean_amplitude = np.asarray(mean_amplitude, dtype=float)
    n_bins = mean_amplitude.size
    centers_deg = phase_bin_centers_deg(n_bins)
    summary = circular_summary(
        np.radians(centers_deg), np.where(np.isfinite(mean_amplitude), mean_amplitude, 0.0)
    )
    out: dict[str, Any] = {
        "preferred_phase_deg": summary["mean_phase_deg"],
        "preferred_phase_resultant_length": summary["resultant_length"],
        "second_harmonic_ratio": summary["second_harmonic_ratio"],
        "bimodal": summary["bimodal"],
        "peak_bin_center_deg": np.nan,
        "profile_modulation_depth": np.nan,
    }
    if np.isfinite(mean_amplitude).any() and np.nanmax(mean_amplitude) > 0:
        out["peak_bin_center_deg"] = float(centers_deg[int(np.nanargmax(mean_amplitude))])
        mean_value = float(np.nanmean(mean_amplitude))
        if mean_value > 0:
            out["profile_modulation_depth"] = float(
                (np.nanmax(mean_amplitude) - np.nanmin(mean_amplitude)) / mean_value
            )
    return out


def phase_histogram(angles_rad: np.ndarray, n_bins: int = 18) -> np.ndarray:
    """Spike counts per phase bin, same binning as the PAC profile."""
    angles = np.asarray(angles_rad, dtype=float)
    angles = angles[np.isfinite(angles)]
    counts, _ = np.histogram(np.angle(np.exp(1j * angles)), bins=np.linspace(-np.pi, np.pi, n_bins + 1))
    return counts.astype(int)


def rayleigh_test(angles_rad: np.ndarray) -> dict[str, float]:
    """Rayleigh test for circular non-uniformity (Zar 1999 approximation).

    Spikes within bursts are not independent, so this is a descriptive screen;
    the surrogate PPC is the primary test.
    """
    angles = np.asarray(angles_rad, dtype=float)
    angles = angles[np.isfinite(angles)]
    n = angles.size
    if n < 2:
        return {"n": int(n), "z": np.nan, "p": np.nan}
    r = float(np.abs(np.mean(np.exp(1j * angles))))
    z = n * r * r
    p = np.exp(np.sqrt(1 + 4 * n + 4 * (n * n - (n * r) ** 2)) - (1 + 2 * n))
    return {"n": int(n), "z": float(z), "p": float(min(1.0, p))}


def ppc_from_resultant(resultant: complex | np.ndarray, n: int) -> float | np.ndarray:
    """Bias-free PPC (Vinck et al. 2010) from the sum of unit phase vectors."""
    if n < 2:
        return np.nan if np.isscalar(resultant) else np.full(np.shape(resultant), np.nan)
    return (np.abs(resultant) ** 2 - n) / (n * (n - 1))


def pairwise_phase_consistency(phases: np.ndarray) -> float:
    phases = np.asarray(phases, dtype=float)
    phases = phases[np.isfinite(phases)]
    return float(ppc_from_resultant(np.sum(np.exp(1j * phases)), phases.size))


def equal_count_ppc(
    phase_sets: Mapping[str, np.ndarray],
    *,
    n_resamples: int = 50,
    min_spikes: int = 50,
    rng: np.random.Generator | None = None,
) -> dict[str, dict[str, float]]:
    """PPC/MRL of several spike-phase sets after subsampling each to the same count.

    PPC is unbiased in expectation, but its variance and the MRL's upward bias
    both depend on N. Conditions with very different spike counts (baseline vs
    drug) are therefore re-estimated at the smallest count across conditions,
    averaged over ``n_resamples`` without-replacement draws.
    """
    rng = rng or np.random.default_rng(0)
    cleaned = {
        key: np.asarray(values, dtype=float)[np.isfinite(np.asarray(values, dtype=float))]
        for key, values in phase_sets.items()
    }
    n_equal = int(min((values.size for values in cleaned.values()), default=0))
    out: dict[str, dict[str, float]] = {}
    for key, phases in cleaned.items():
        if n_equal < max(2, int(min_spikes)):
            out[key] = {"ppc_equal_n": np.nan, "mrl_equal_n": np.nan, "n_spikes_equal_n": n_equal}
            continue
        ppcs = np.empty(n_resamples)
        mrls = np.empty(n_resamples)
        for index in range(n_resamples):
            draw = rng.choice(phases, size=n_equal, replace=False)
            ppcs[index] = pairwise_phase_consistency(draw)
            mrls[index] = float(np.abs(np.mean(np.exp(1j * draw))))
        out[key] = {
            "ppc_equal_n": float(np.mean(ppcs)),
            "mrl_equal_n": float(np.mean(mrls)),
            "n_spikes_equal_n": n_equal,
        }
    return out


def _surrogate_summary(observed: float, null: np.ndarray) -> dict[str, float]:
    null = np.asarray(null, dtype=float)
    null = null[np.isfinite(null)]
    if null.size == 0 or not np.isfinite(observed):
        return {"surrogate_mean": np.nan, "surrogate_sd": np.nan, "surrogate_z": np.nan,
                "surrogate_p": np.nan, "n_surrogates": int(null.size)}
    sd = float(np.std(null, ddof=1)) if null.size > 1 else np.nan
    return {
        "surrogate_mean": float(np.mean(null)),
        "surrogate_sd": sd,
        "surrogate_z": float((observed - np.mean(null)) / sd) if sd and sd > 0 else np.nan,
        "surrogate_p": float((1 + np.sum(null >= observed)) / (1 + null.size)),
        "n_surrogates": int(null.size),
    }


def _named_bands(raw: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
    return {str(name): (float(edges[0]), float(edges[1])) for name, edges in raw.items()}


def _event_windows(
    event,
    recording_bad: pd.DataFrame,
    chunk_s: float,
    min_window_s: float,
    max_windows: int | None,
    recording_duration_s: float | None = None,
) -> list[tuple[float, float]]:
    start_s = float(event.start_s)
    stop_s = float(event.stop_s)
    if recording_duration_s is not None:
        start_s = max(0.0, min(start_s, float(recording_duration_s)))
        stop_s = max(0.0, min(stop_s, float(recording_duration_s)))
    if stop_s <= start_s:
        return []
    windows = valid_analysis_windows(
        start_s, stop_s, recording_bad, chunk_s, min_window_s
    )
    if max_windows and len(windows) > max_windows:
        # Evenly spaced through the event, so a long phase is sampled across
        # its whole duration instead of only at its start.
        picks = np.unique(np.linspace(0, len(windows) - 1, int(max_windows)).round().astype(int))
        windows = [windows[index] for index in picks]
    return windows


def _event_condition(event) -> str:
    return str(getattr(event, "condition", getattr(event, "phase", event.event_id)))


# --------------------------------------------------------------------------- #
# Phase-amplitude coupling
# --------------------------------------------------------------------------- #
PAC_COLUMNS = [
    "recording_id", "event_id", "condition", "channel_id", "phase_band", "amplitude_band",
    "modulation_index", "surrogate_mean", "surrogate_sd", "surrogate_z", "surrogate_p",
    "n_surrogates", "preferred_phase_deg", "preferred_phase_resultant_length",
    "second_harmonic_ratio", "bimodal", "peak_bin_center_deg", "profile_modulation_depth",
    "n_windows", "analyzed_s", "estimable", "output_class",
]
PAC_PROFILE_COLUMNS = [
    "recording_id", "event_id", "condition", "channel_id", "phase_band", "amplitude_band",
    "phase_bin_center_deg", "mean_amplitude", "normalized_amplitude", "output_class",
]


def compute_pac(
    recording,
    events: pd.DataFrame,
    lfp_config: dict[str, Any],
    pac_config: dict[str, Any],
    bad_intervals: pd.DataFrame | None = None,
    recording_id: str | None = None,
    *,
    output_class: str,
    pulses: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Tort modulation index per event, channel and (phase band, amplitude band).

    Returns ``(pac, profiles, summary_table, summary)``. The amplitude-by-phase
    profile is accumulated over every valid window of the event and the MI is
    formed once from the pooled profile. The null circularly shifts the
    amplitude envelope inside each window (10-90 % of the window), which keeps
    both signals' spectra and destroys only their alignment.

    Channels are an evenly indexed subset of the extractor's channel list (an
    ordering, not a geometry) and are not replicates: ``summary_table`` reports
    the channel median per event as a recording-level descriptor.
    """
    fs = float(recording.sampling_frequency)
    recording_id = recording_id or "recording"
    phase_bands = _named_bands(pac_config.get("phase_bands", {"delta": [1, 4], "theta": [4, 8]}))
    amplitude_bands = _named_bands(
        pac_config.get("amplitude_bands", {"low_gamma": [30, 80], "high_gamma": [80, 150]})
    )
    n_bins = int(pac_config.get("n_phase_bins", 18))
    n_surrogates = int(pac_config.get("n_surrogates", 100))
    edge_trim_s = float(pac_config.get("edge_trim_s", 2.0))
    chunk_s = float(pac_config.get("window_s", lfp_config.get("psd_chunk_s", 60.0)))
    min_window_s = float(pac_config.get("min_window_s", 20.0))
    min_total_s = float(pac_config.get("min_total_s", 60.0))
    max_windows = pac_config.get("max_windows_per_event", 20)
    channel_count = int(pac_config.get("channel_count", 32))
    rng = np.random.default_rng(int(pac_config.get("random_seed", 20260715)))

    for name, (low, high) in {**phase_bands, **amplitude_bands}.items():
        if not band_is_valid(fs, low, high):
            raise ValueError(f"PAC band {name} [{low}, {high}) Hz is not valid at fs={fs} Hz")
        _validate_band_in_lfp_passband(name, low, high, lfp_config)
    allow_narrow_amp = bool(pac_config.get("allow_narrow_amplitude_band", False))
    for phase_name, (_, phase_high) in phase_bands.items():
        for amplitude_name, (amplitude_low, amplitude_high) in amplitude_bands.items():
            if amplitude_low < phase_high:
                raise ValueError(
                    f"PAC amplitude band {amplitude_name} starts below the top of phase "
                    f"band {phase_name}; the bands must not overlap"
                )
            amp_bw = float(amplitude_high) - float(amplitude_low)
            min_sideband_bw = 2.0 * float(phase_high)
            if not allow_narrow_amp and amp_bw < min_sideband_bw - 1e-9:
                raise ValueError(
                    f"PAC amplitude band {amplitude_name} [{amplitude_low}, {amplitude_high}) Hz "
                    f"(bandwidth {amp_bw:g} Hz) is narrower than 2 * f_phase_high "
                    f"({min_sideband_bw:g} Hz for phase band {phase_name}) and cannot pass "
                    "the modulation sidebands (Aru et al. 2015). Widen the amplitude band "
                    "or set allow_narrow_amplitude_band=true to override."
                )
    if edge_trim_s < 0.0:
        raise ValueError("lfp_pac.edge_trim_s must be non-negative")
    if min_window_s <= 2 * edge_trim_s:
        raise ValueError("lfp_pac.min_window_s must exceed twice lfp_pac.edge_trim_s")

    all_ids = [str(item) for item in recording.channel_ids]
    subset = sorted(
        {int(index) for index in np.linspace(0, len(all_ids) - 1, min(channel_count, len(all_ids)), dtype=int)}
    )
    subset_ids = [all_ids[index] for index in subset]
    n_channels = len(subset)
    # Build per-channel local mask groups so a single noisy channel's local mask
    # does not discard clean 20 s PAC windows on unaffected channels.
    shared_bad = bad_for_recording(bad_intervals, recording_id, ())
    affected_local: set[str] = set()
    if bad_intervals is not None and "channel_id" in bad_intervals.columns:
        loc_rows = bad_intervals.dropna(subset=["channel_id"])
        if "recording_id" in loc_rows.columns:
            loc_rows = loc_rows.loc[
                normalize_id_series(loc_rows["recording_id"]) == normalize_id_str(recording_id)
            ]
        affected_local = set(normalize_id_series(loc_rows["channel_id"])) - {""}
    mask_group_map: dict[tuple[tuple[float, float], ...], list[int]] = {}
    for ch_pos, ch_id in enumerate(subset_ids):
        ch_mask = (
            bad_for_recording(bad_intervals, recording_id, (ch_id,))
            if normalize_id_str(ch_id) in affected_local
            else shared_bad
        )
        key = tuple(ch_mask.itertuples(index=False, name=None))
        mask_group_map.setdefault(key, []).append(ch_pos)
    mask_groups: list[tuple[pd.DataFrame, list[int]]] = [
        (pd.DataFrame(spans, columns=["start_s", "stop_s"]), cols)
        for spans, cols in mask_group_map.items()
    ]
    # Brief stimulus pulse blanks (<25 ms) are masked AFTER continuous Hilbert filtering
    # instead of shattering 20 s LFP windows; wider merged pulse trains split windows.
    pulse_bad = pulse_blank_intervals(pulses, recording_id)
    merged_pulse_bad = (
        bad_for_recording(pulse_bad, recording_id)
        if not pulse_bad.empty
        else pd.DataFrame(columns=["start_s", "stop_s"])
    )
    brief_pulse_spans: list[tuple[float, float]] = []
    macro_pulse_bad = pd.DataFrame(columns=["recording_id", "start_s", "stop_s"])
    if not merged_pulse_bad.empty:
        is_macro = (merged_pulse_bad["stop_s"] - merged_pulse_bad["start_s"]) > 0.025
        if bool(is_macro.any()):
            macro_pulse_bad = merged_pulse_bad.loc[is_macro].assign(recording_id=recording_id)
        brief_df = merged_pulse_bad.loc[~is_macro]
        brief_pulse_spans = [(float(r.start_s), float(r.stop_s)) for r in brief_df.itertuples(index=False)]

    n_frames = recording.get_num_frames()
    trim = int(round(edge_trim_s * fs))
    centers = phase_bin_centers_deg(n_bins)
    pairs = [(p, a) for p in phase_bands for a in amplitude_bands]

    pac_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []
    events_for_rec = events
    if "recording_id" in events.columns and recording_id != "recording":
        matched_ev = events.loc[
            normalize_id_series(events["recording_id"]) == normalize_id_str(recording_id)
        ]
        if not matched_ev.empty:
            events_for_rec = matched_ev
    for event in events_for_rec.itertuples(index=False):
        condition = _event_condition(event)
        amp_sum = {pair: np.zeros((n_channels, n_bins)) for pair in pairs}
        count = {phase: np.zeros((n_channels, n_bins)) for phase in phase_bands}
        null_sum = {pair: np.zeros((n_surrogates, n_channels, n_bins)) for pair in pairs}
        analyzed_s_by_ch = np.zeros(n_channels, dtype=float)
        n_windows_by_ch = np.zeros(n_channels, dtype=int)
        for group_bad, group_ch_positions in mask_groups:
            eff_bad = group_bad
            if not macro_pulse_bad.empty:
                parts_b = [macro_pulse_bad]
                if not eff_bad.empty:
                    parts_b.append(eff_bad.assign(recording_id=recording_id))
                eff_bad = bad_for_recording(pd.concat(parts_b, ignore_index=True), recording_id)
            windows = _event_windows(
                event,
                eff_bad,
                chunk_s,
                min_window_s,
                max_windows,
                recording_duration_s=n_frames / fs,
            )
            ev_lo = max(0.0, float(event.start_s))
            ev_hi = min(n_frames / fs, float(event.stop_s))
            clean_spans = subtract_bad_intervals(ev_lo, ev_hi, eff_bad) if ev_hi > ev_lo else []
            group_rec_cols = [subset[pos] for pos in group_ch_positions]
            for window_start, window_stop in windows:
                start_frame = max(0, int(round(window_start * fs)))
                stop_frame = min(n_frames, int(round(window_stop * fs)))
                span_s, span_e = _enclosing_clean_span(window_start, window_stop, clean_spans)
                span_start_f = max(0, int(round(span_s * fs)))
                span_stop_f = min(n_frames, int(round(span_e * fs)))
                pad_left = min(trim, max(0, start_frame - span_start_f))
                pad_right = min(trim, max(0, span_stop_f - stop_frame))
                read_start = start_frame - pad_left
                read_stop = stop_frame + pad_right
                if read_stop - read_start <= 2 * trim + 32:
                    continue
                traces = _get_traces(recording, read_start, read_stop)[:, group_rec_cols]
                n_kept_raw = traces.shape[0] - 2 * trim
                kept_mask = np.ones(n_kept_raw, dtype=bool)
                if brief_pulse_spans:
                    k_start = read_start + trim
                    k_stop = read_stop - trim
                    for ps, pe in brief_pulse_spans:
                        pf0 = int(np.floor(ps * fs))
                        pf1 = int(np.ceil(pe * fs))
                        if pf1 <= k_start:
                            continue
                        if pf0 >= k_stop:
                            break
                        lo = max(0, pf0 - k_start)
                        hi = min(n_kept_raw, pf1 - k_start)
                        if hi > lo:
                            kept_mask[lo:hi] = False
                n_kept = int(np.count_nonzero(kept_mask))
                if n_kept <= 32:
                    continue
                trim_slice = slice(trim, -trim if trim > 0 else None)
                phase_vals = {
                    phase: analytic_phase(traces, fs, low, high)[trim_slice][kept_mask]
                    for phase, (low, high) in phase_bands.items()
                }
                bin_index = {
                    phase: phase_bin_index(vals, n_bins)
                    for phase, vals in phase_vals.items()
                }
                amplitudes = {
                    amplitude: analytic_amplitude(traces, fs, low, high)[trim_slice][kept_mask]
                    for amplitude, (low, high) in amplitude_bands.items()
                }
                low_shift = max(1, int(round(0.1 * n_kept)))
                high_shift = max(low_shift + 1, int(round(0.9 * n_kept)))
                shifts_by_ch = rng.integers(
                    low_shift, high_shift, size=(len(group_ch_positions), n_surrogates)
                )
                for local_idx, channel in enumerate(group_ch_positions):
                    if not np.isfinite(traces[:, local_idx]).all():
                        continue
                    if any(not np.isfinite(phase_vals[p][:, local_idx]).all() for p in phase_bands):
                        continue
                    if any(not np.isfinite(amplitudes[a][:, local_idx]).all() for a in amplitude_bands):
                        continue
                    ch_shifts = shifts_by_ch[local_idx]
                    for phase in phase_bands:
                        index = bin_index[phase][:, local_idx]
                        count[phase][channel] += np.bincount(index, minlength=n_bins)
                        for amplitude in amplitude_bands:
                            values = amplitudes[amplitude][:, local_idx]
                            amp_sum[(phase, amplitude)][channel] += np.bincount(
                                index, weights=values, minlength=n_bins
                            )
                            for surrogate, shift in enumerate(ch_shifts):
                                null_sum[(phase, amplitude)][surrogate, channel] += np.bincount(
                                    index, weights=np.roll(values, int(shift)), minlength=n_bins
                                )
                    analyzed_s_by_ch[channel] += n_kept / fs
                    n_windows_by_ch[channel] += 1
        for phase, amplitude in pairs:
            for channel in range(n_channels):
                counts = count[phase][channel]
                ch_analyzed_s = float(analyzed_s_by_ch[channel])
                ch_n_windows = int(n_windows_by_ch[channel])
                ch_estimable = ch_analyzed_s >= min_total_s
                base = {
                    "recording_id": recording_id,
                    "event_id": event.event_id,
                    "condition": condition,
                    "channel_id": subset_ids[channel],
                    "phase_band": phase,
                    "amplitude_band": amplitude,
                    "output_class": output_class,
                }
                if not ch_estimable or not np.all(counts > 0):
                    pac_rows.append(
                        {**base, "modulation_index": np.nan, "n_windows": ch_n_windows,
                         "analyzed_s": ch_analyzed_s, "estimable": False, "bimodal": False,
                         "n_surrogates": 0}
                    )
                    continue
                profile = amp_sum[(phase, amplitude)][channel] / counts
                observed = modulation_index_from_profile(profile)
                null = np.array(
                    [
                        modulation_index_from_profile(null_sum[(phase, amplitude)][s, channel] / counts)
                        for s in range(n_surrogates)
                    ]
                )
                pac_rows.append(
                    {
                        **base,
                        "modulation_index": observed,
                        **_surrogate_summary(observed, null),
                        **preferred_phase_from_profile(profile),
                        "n_windows": ch_n_windows,
                        "analyzed_s": ch_analyzed_s,
                        "estimable": True,
                    }
                )
                total_prof = float(profile.sum())
                normalized = (
                    profile / total_prof
                    if np.isfinite(total_prof) and total_prof > 0.0
                    else np.full_like(profile, np.nan, dtype=float)
                )
                profile_rows.extend(
                    {
                        **base,
                        "phase_bin_center_deg": float(centers[bin_number]),
                        "mean_amplitude": float(profile[bin_number]),
                        "normalized_amplitude": float(normalized[bin_number]),
                    }
                    for bin_number in range(n_bins)
                )
    pac = pd.DataFrame(pac_rows).reindex(columns=PAC_COLUMNS)
    profiles = pd.DataFrame(profile_rows).reindex(columns=PAC_PROFILE_COLUMNS)
    summary_table = _pac_summary_table(pac)
    summary = {
        "recording_id": recording_id,
        "sampling_frequency_hz": fs,
        "phase_bands": phase_bands,
        "amplitude_bands": amplitude_bands,
        "n_phase_bins": n_bins,
        "n_surrogates": n_surrogates,
        "surrogate": "circular shift of the amplitude envelope within each window (10-90%)",
        "channels": subset_ids,
        "channel_selection": "evenly indexed subset of the channel list; not replicates",
        "edge_trim_s": edge_trim_s,
        "phase_convention": PHASE_CONVENTION,
        "n_estimable_rows": int(pac["estimable"].sum()) if not pac.empty else 0,
        "interpretation_boundary": (
            "Per-channel values are descriptive. A non-sinusoidal slow wave produces "
            "harmonics that register as PAC; read the phase profile and the PSD "
            "before interpreting an MI as coupling between two oscillators."
        ),
    }
    return pac, profiles, summary_table, summary


def _pac_summary_table(pac: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "recording_id", "event_id", "condition", "phase_band", "amplitude_band", "n_channels",
        "median_modulation_index", "median_surrogate_z", "fraction_channels_p_lt_0_05",
        "circular_mean_preferred_phase_deg", "preferred_phase_concentration", "output_class",
    ]
    estimable = pac.loc[pac["estimable"].astype(bool)] if not pac.empty else pac
    if estimable.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    keys = ["recording_id", "event_id", "condition", "phase_band", "amplitude_band", "output_class"]
    for key, group in estimable.groupby(keys, sort=False):
        angles = circular_summary(np.radians(group["preferred_phase_deg"].to_numpy(dtype=float)))
        rows.append(
            {
                **dict(zip(keys, key)),
                "n_channels": int(len(group)),
                "median_modulation_index": float(group["modulation_index"].median()),
                "median_surrogate_z": float(group["surrogate_z"].median()),
                "fraction_channels_p_lt_0_05": float((group["surrogate_p"] < 0.05).mean()),
                "circular_mean_preferred_phase_deg": angles["mean_phase_deg"],
                "preferred_phase_concentration": angles["resultant_length"],
            }
        )
    return pd.DataFrame(rows).reindex(columns=columns)


# --------------------------------------------------------------------------- #
# Spike-field locking
# --------------------------------------------------------------------------- #
SPIKE_FIELD_COLUMNS = [
    "recording_id", "event_id", "condition", "unit_id", "lfp_channel_id",
    "lfp_channel_distance_um", "band", "n_spikes", "ppc", "mean_resultant_length",
    "mean_phase_deg", "second_harmonic_ratio", "bimodal", "rayleigh_z", "rayleigh_p",
    "surrogate_mean", "surrogate_sd", "surrogate_z", "surrogate_p", "n_surrogates",
    "ppc_equal_n", "mrl_equal_n", "n_spikes_equal_n", "estimable", "not_estimable_reason",
    "output_class",
]
SPIKE_FIELD_HISTOGRAM_COLUMNS = [
    "recording_id", "event_id", "condition", "unit_id", "band", "phase_bin_center_deg",
    "spike_count", "spike_fraction", "output_class",
]


def assign_lfp_channels(
    unit_locations: pd.DataFrame,
    channel_geometry: pd.DataFrame,
    *,
    min_distance_um: float,
    max_distance_um: float,
) -> pd.DataFrame:
    """Pick one field channel per unit, away from the unit's own electrode.

    A spike leaks into the low-pass signal of the electrode that recorded it,
    which manufactures locking at every band. The field phase is therefore read
    from the nearest channel at least ``min_distance_um`` from the unit's main
    channel, and a unit with no channel inside ``max_distance_um`` is left
    unassigned rather than paired with a distant, unrelated field.
    """
    geometry = channel_geometry.dropna(subset=["x_um", "y_um"]).copy()
    geometry["channel_id"] = geometry["channel_id"].astype(str)
    xy = geometry[["x_um", "y_um"]].to_numpy(dtype=float)
    rows = []
    for unit in unit_locations.itertuples(index=False):
        position = np.array([float(unit.main_channel_x_um), float(unit.main_channel_y_um)])
        chosen, distance = None, np.nan
        if len(xy) and np.all(np.isfinite(position)):
            distances = np.hypot(xy[:, 0] - position[0], xy[:, 1] - position[1])
            allowed = np.flatnonzero((distances >= min_distance_um) & (distances <= max_distance_um))
            if allowed.size:
                best = allowed[np.argmin(distances[allowed])]
                chosen, distance = geometry["channel_id"].iloc[best], float(distances[best])
        rows.append(
            {"unit_id": str(unit.unit_id), "lfp_channel_id": chosen, "lfp_channel_distance_um": distance}
        )
    return pd.DataFrame(rows, columns=["unit_id", "lfp_channel_id", "lfp_channel_distance_um"])


def compute_spike_field(
    recording,
    spikes: pd.DataFrame,
    events: pd.DataFrame,
    unit_channels: pd.DataFrame,
    lfp_config: dict[str, Any],
    spike_field_config: dict[str, Any],
    bad_intervals: pd.DataFrame | None = None,
    recording_id: str | None = None,
    *,
    output_class: str,
    pulses: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Spike-LFP phase locking per event, unit and band.

    ``unit_channels`` comes from :func:`assign_lfp_channels`. Spike phases are
    pooled over the valid windows of an event. The null circularly shifts the
    phase series against the spike train inside each window (10-90 % of the
    window), preserving each unit's firing statistics and the field's rhythm.
    ``ppc_equal_n`` re-estimates each unit's PPC at its smallest spike count
    across events, the comparison to use between conditions whose firing rates
    differ. Returns ``(units, histograms, summary_table, summary)``.
    """
    fs = float(recording.sampling_frequency)
    recording_id = recording_id or "recording"
    bands = _named_bands(spike_field_config.get("bands", lfp_config.get("bands", {})))
    if not bands:
        raise ValueError("spike_field.bands (or lfp.bands) must declare at least one band")
    for name, (low, high) in bands.items():
        if not band_is_valid(fs, low, high):
            raise ValueError(f"spike-field band {name} [{low}, {high}) Hz is not valid at fs={fs} Hz")
        _validate_band_in_lfp_passband(name, low, high, lfp_config)
    n_bins = int(spike_field_config.get("n_phase_bins", 18))
    n_surrogates = int(spike_field_config.get("n_surrogates", 200))
    min_spikes = int(spike_field_config.get("min_spikes", 50))
    edge_trim_s = float(spike_field_config.get("edge_trim_s", 2.0))
    chunk_s = float(spike_field_config.get("window_s", lfp_config.get("psd_chunk_s", 60.0)))
    min_window_s = float(spike_field_config.get("min_window_s", 20.0))
    max_windows = spike_field_config.get("max_windows_per_event")
    equal_n_resamples = int(spike_field_config.get("equal_n_resamples", 50))
    rng = np.random.default_rng(int(spike_field_config.get("random_seed", 20260715)))
    if edge_trim_s < 0.0:
        raise ValueError("spike_field.edge_trim_s must be non-negative")
    if min_window_s <= 2 * edge_trim_s:
        raise ValueError("spike_field.min_window_s must exceed twice spike_field.edge_trim_s")

    spikes = spikes.copy()
    if "recording_id" in spikes.columns:
        spikes = spikes.loc[
            normalize_id_series(spikes["recording_id"]) == normalize_id_str(recording_id)
        ]
    if "time_is_good" in spikes.columns:
        spikes = spikes.loc[spikes["time_is_good"].astype(bool)]
    spikes["unit_id"] = normalize_id_series(spikes["unit_id"])
    spike_times = {
        unit: np.sort(group["time_s"].to_numpy(dtype=float))
        for unit, group in spikes.groupby("unit_id", sort=False)
    }

    all_ids = [normalize_id_str(item) for item in recording.channel_ids]
    column_of = {channel: index for index, channel in enumerate(all_ids)}
    assignment = unit_channels.copy()
    assignment["unit_id"] = normalize_id_series(assignment["unit_id"])
    assignment["lfp_channel_id"] = normalize_id_series(assignment["lfp_channel_id"])
    assignment = assignment.loc[assignment["unit_id"].isin(spike_times)]
    usable = assignment.loc[assignment["lfp_channel_id"].isin(column_of)]
    unit_channel = dict(zip(usable["unit_id"], usable["lfp_channel_id"]))
    unit_distance = dict(zip(assignment["unit_id"], assignment["lfp_channel_distance_um"]))
    needed_channels = sorted(set(unit_channel.values()), key=column_of.get)
    needed_columns = [column_of[channel] for channel in needed_channels]

    shared_bad = bad_for_recording(bad_intervals, recording_id, ())
    affected_local: set[str] = set()
    if bad_intervals is not None and "channel_id" in bad_intervals.columns:
        loc_rows = bad_intervals.dropna(subset=["channel_id"])
        if "recording_id" in loc_rows.columns:
            loc_rows = loc_rows.loc[
                normalize_id_series(loc_rows["recording_id"]) == normalize_id_str(recording_id)
            ]
        affected_local = set(normalize_id_series(loc_rows["channel_id"])) - {""}
    mask_group_map: dict[tuple[tuple[float, float], ...], list[str]] = {}
    for ch_id in needed_channels:
        ch_mask = (
            bad_for_recording(bad_intervals, recording_id, (ch_id,))
            if normalize_id_str(ch_id) in affected_local
            else shared_bad
        )
        key = tuple(ch_mask.itertuples(index=False, name=None))
        mask_group_map.setdefault(key, []).append(ch_id)
    mask_groups: list[tuple[pd.DataFrame, list[str]]] = [
        (pd.DataFrame(spans, columns=["start_s", "stop_s"]), chs)
        for spans, chs in mask_group_map.items()
    ]
    pulse_bad = pulse_blank_intervals(pulses, recording_id)
    merged_pulse_bad = (
        bad_for_recording(pulse_bad, recording_id)
        if not pulse_bad.empty
        else pd.DataFrame(columns=["start_s", "stop_s"])
    )
    brief_pulse_spans: list[tuple[float, float]] = []
    macro_pulse_bad = pd.DataFrame(columns=["recording_id", "start_s", "stop_s"])
    if not merged_pulse_bad.empty:
        is_macro = (merged_pulse_bad["stop_s"] - merged_pulse_bad["start_s"]) > 0.025
        if bool(is_macro.any()):
            macro_pulse_bad = merged_pulse_bad.loc[is_macro].assign(recording_id=recording_id)
        brief_df = merged_pulse_bad.loc[~is_macro]
        brief_pulse_spans = [(float(r.start_s), float(r.stop_s)) for r in brief_df.itertuples(index=False)]

    n_frames = recording.get_num_frames()
    trim = int(round(edge_trim_s * fs))
    centers = phase_bin_centers_deg(n_bins)

    # phases[(event_id, unit, band)] -> list of arrays; null[...] -> complex sums
    phases: dict[tuple[Any, str, str], list[np.ndarray]] = {}
    null_resultant: dict[tuple[Any, str, str], np.ndarray] = {}
    event_meta: dict[Any, str] = {}
    events_for_rec = events
    if "recording_id" in events.columns and recording_id != "recording":
        matched_ev = events.loc[
            normalize_id_series(events["recording_id"]) == normalize_id_str(recording_id)
        ]
        if not matched_ev.empty:
            events_for_rec = matched_ev
    for event in events_for_rec.itertuples(index=False):
        event_meta[event.event_id] = _event_condition(event)
        if not needed_columns:
            continue
        for group_bad, group_ch_ids in mask_groups:
            eff_bad = group_bad
            if not macro_pulse_bad.empty:
                parts_b = [macro_pulse_bad]
                if not eff_bad.empty:
                    parts_b.append(eff_bad.assign(recording_id=recording_id))
                eff_bad = bad_for_recording(pd.concat(parts_b, ignore_index=True), recording_id)
            group_ch_set = set(group_ch_ids)
            group_units = [(u, ch) for u, ch in unit_channel.items() if ch in group_ch_set]
            if not group_units:
                continue
            group_rec_cols = [column_of[ch] for ch in group_ch_ids]
            group_local_col = {ch: idx for idx, ch in enumerate(group_ch_ids)}
            ev_lo = max(0.0, float(event.start_s))
            ev_hi = min(n_frames / fs, float(event.stop_s))
            clean_spans = subtract_bad_intervals(ev_lo, ev_hi, eff_bad) if ev_hi > ev_lo else []
            for window_start, window_stop in _event_windows(
                event,
                eff_bad,
                chunk_s,
                min_window_s,
                max_windows,
                recording_duration_s=n_frames / fs,
            ):
                start_frame = max(0, int(round(window_start * fs)))
                stop_frame = min(n_frames, int(round(window_stop * fs)))
                span_s, span_e = _enclosing_clean_span(window_start, window_stop, clean_spans)
                span_start_f = max(0, int(round(span_s * fs)))
                span_stop_f = min(n_frames, int(round(span_e * fs)))
                pad_left = min(trim, max(0, start_frame - span_start_f))
                pad_right = min(trim, max(0, span_stop_f - stop_frame))
                read_start = start_frame - pad_left
                read_stop = stop_frame + pad_right
                n_kept_raw = read_stop - read_start - 2 * trim
                if n_kept_raw <= 32:
                    continue
                traces = _get_traces(recording, read_start, read_stop)[:, group_rec_cols]
                first_s = (read_start + trim) / fs
                last_s = (read_stop - trim) / fs
                kept_mask = np.ones(n_kept_raw, dtype=bool)
                if brief_pulse_spans:
                    k_start = read_start + trim
                    k_stop = read_stop - trim
                    for ps, pe in brief_pulse_spans:
                        pf0 = int(np.floor(ps * fs))
                        pf1 = int(np.ceil(pe * fs))
                        if pf1 <= k_start:
                            continue
                        if pf0 >= k_stop:
                            break
                        lo = max(0, pf0 - k_start)
                        hi = min(n_kept_raw, pf1 - k_start)
                        if hi > lo:
                            kept_mask[lo:hi] = False
                n_kept = int(np.count_nonzero(kept_mask))
                if n_kept <= 32:
                    continue
                low_shift = max(1, int(round(0.1 * n_kept)))
                high_shift = max(low_shift + 1, int(round(0.9 * n_kept)))
                unit_shifts = (
                    {
                        u: rng.integers(low_shift, high_shift, size=n_surrogates)
                        for u, _ in group_units
                    }
                    if n_surrogates
                    else {}
                )
                trim_slice = slice(trim, -trim if trim > 0 else None)
                kept_index_map = np.full(n_kept_raw, -1, dtype=np.int64)
                kept_index_map[kept_mask] = np.arange(n_kept, dtype=np.int64)
                for band, (low, high) in bands.items():
                    band_phase = analytic_phase(traces, fs, low, high)[trim_slice][kept_mask]
                    for unit, channel in group_units:
                        times = spike_times[unit]
                        inside = times[np.searchsorted(times, first_s) : np.searchsorted(times, last_s)]
                        if inside.size == 0:
                            continue
                        raw_frames = np.clip(
                            np.round(inside * fs).astype(int) - (read_start + trim), 0, n_kept_raw - 1
                        )
                        mapped_frames = kept_index_map[raw_frames]
                        mapped_frames = mapped_frames[mapped_frames >= 0]
                        if mapped_frames.size == 0:
                            continue
                        series = band_phase[:, group_local_col[channel]]
                        if not np.isfinite(series).all():
                            continue
                        key = (event.event_id, unit, band)
                        phases.setdefault(key, []).append(series[mapped_frames])
                        if n_surrogates:
                            u_shifts = unit_shifts[unit]
                            shifted = series[(mapped_frames[None, :] + u_shifts[:, None]) % n_kept]
                            null_resultant[key] = null_resultant.get(
                                key, np.zeros(n_surrogates, dtype=complex)
                            ) + np.exp(1j * shifted).sum(axis=1)

    unit_rows: list[dict[str, Any]] = []
    histogram_rows: list[dict[str, Any]] = []
    pooled: dict[tuple[str, str], dict[Any, np.ndarray]] = {}
    for event_id, condition in event_meta.items():
        for unit in sorted(spike_times):
            for band in bands:
                base = {
                    "recording_id": recording_id,
                    "event_id": event_id,
                    "condition": condition,
                    "unit_id": unit,
                    "lfp_channel_id": unit_channel.get(unit),
                    "lfp_channel_distance_um": unit_distance.get(unit, np.nan),
                    "band": band,
                    "output_class": output_class,
                }
                key = (event_id, unit, band)
                raw_values = np.concatenate(phases[key]) if key in phases else np.empty(0, dtype=float)
                values = raw_values[np.isfinite(raw_values)]
                reason = ""
                if unit not in unit_channel:
                    reason = "no_field_channel_within_distance_limits"
                elif values.size < min_spikes:
                    reason = f"fewer_than_{min_spikes}_spikes_in_valid_windows"
                if reason:
                    unit_rows.append(
                        {**base, "n_spikes": int(values.size), "estimable": False,
                         "not_estimable_reason": reason, "bimodal": False}
                    )
                    continue
                resultant = np.sum(np.exp(1j * values))
                observed = float(ppc_from_resultant(resultant, values.size))
                circular = circular_summary(values)
                rayleigh = rayleigh_test(values)
                null = (
                    np.asarray(ppc_from_resultant(null_resultant[key], values.size), dtype=float)
                    if key in null_resultant
                    else np.empty(0)
                )
                unit_rows.append(
                    {
                        **base,
                        "n_spikes": int(values.size),
                        "ppc": observed,
                        "mean_resultant_length": circular["resultant_length"],
                        "mean_phase_deg": circular["mean_phase_deg"],
                        "second_harmonic_ratio": circular["second_harmonic_ratio"],
                        "bimodal": circular["bimodal"],
                        "rayleigh_z": rayleigh["z"],
                        "rayleigh_p": rayleigh["p"],
                        **_surrogate_summary(observed, null),
                        "estimable": True,
                        "not_estimable_reason": "",
                    }
                )
                pooled.setdefault((unit, band), {})[event_id] = values
                counts = phase_histogram(values, n_bins)
                total_counts = float(counts.sum())
                histogram_rows.extend(
                    {
                        "recording_id": recording_id,
                        "event_id": event_id,
                        "condition": condition,
                        "unit_id": unit,
                        "band": band,
                        "phase_bin_center_deg": float(centers[bin_number]),
                        "spike_count": int(counts[bin_number]),
                        "spike_fraction": (
                            float(counts[bin_number] / total_counts) if total_counts > 0.0 else np.nan
                        ),
                        "output_class": output_class,
                    }
                    for bin_number in range(n_bins)
                )
    units = pd.DataFrame(unit_rows).reindex(columns=SPIKE_FIELD_COLUMNS)
    # Equal-spike-count PPC across the events in which a unit is estimable.
    if not units.empty:
        equal = {}
        for (unit, band), by_event in pooled.items():
            if len(by_event) < 2:
                continue
            result = equal_count_ppc(
                by_event, n_resamples=equal_n_resamples, min_spikes=min_spikes, rng=rng
            )
            for event_id, values in result.items():
                equal[(event_id, unit, band)] = values
        for column in ("ppc_equal_n", "mrl_equal_n", "n_spikes_equal_n"):
            units[column] = [
                equal.get((row.event_id, row.unit_id, row.band), {}).get(column, np.nan)
                for row in units.itertuples(index=False)
            ]
    histograms = pd.DataFrame(histogram_rows).reindex(columns=SPIKE_FIELD_HISTOGRAM_COLUMNS)
    summary_table = _spike_field_summary_table(units)
    summary = {
        "recording_id": recording_id,
        "sampling_frequency_hz": fs,
        "bands": bands,
        "n_phase_bins": n_bins,
        "n_surrogates": n_surrogates,
        "surrogate": "circular shift of the field phase against the spike train within each window (10-90%)",
        "min_spikes": min_spikes,
        "n_units": int(len(spike_times)),
        "n_units_with_field_channel": int(len(unit_channel)),
        "n_field_channels": int(len(needed_channels)),
        "edge_trim_s": edge_trim_s,
        "phase_convention": PHASE_CONVENTION,
        "interpretation_boundary": (
            "Units are not replicates; the unit table is descriptive. The field is "
            "read off-electrode to avoid spike leakage. Compare conditions with "
            "ppc_equal_n, not with the raw PPC or the mean resultant length."
        ),
    }
    return units, histograms, summary_table, summary


def _spike_field_summary_table(units: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "recording_id", "event_id", "condition", "band", "n_units", "median_ppc",
        "median_ppc_equal_n", "fraction_units_surrogate_p_lt_0_05",
        "circular_mean_preferred_phase_deg", "preferred_phase_concentration", "output_class",
    ]
    estimable = units.loc[units["estimable"].astype(bool)] if not units.empty else units
    if estimable.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    keys = ["recording_id", "event_id", "condition", "band", "output_class"]
    for key, group in estimable.groupby(keys, sort=False):
        angles = circular_summary(np.radians(group["mean_phase_deg"].to_numpy(dtype=float)))
        rows.append(
            {
                **dict(zip(keys, key)),
                "n_units": int(len(group)),
                "median_ppc": float(group["ppc"].median()),
                "median_ppc_equal_n": float(group["ppc_equal_n"].median()),
                "fraction_units_surrogate_p_lt_0_05": float((group["surrogate_p"] < 0.05).mean()),
                "circular_mean_preferred_phase_deg": angles["mean_phase_deg"],
                "preferred_phase_concentration": angles["resultant_length"],
            }
        )
    return pd.DataFrame(rows).reindex(columns=columns)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_pac_profiles(profiles: pd.DataFrame, pac: pd.DataFrame, output_path) -> bool:
    """Channel-median amplitude-by-phase profile per band pair, one line per event."""
    if profiles.empty:
        return False
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pairs = list(profiles.groupby(["phase_band", "amplitude_band"], sort=False).groups)
    figure, axes = plt.subplots(
        1, len(pairs), figsize=(3.4 * len(pairs), 3.0), squeeze=False, sharey=True
    )
    uniform = 1.0 / profiles["phase_bin_center_deg"].nunique()
    has_event_id = "event_id" in profiles.columns and "event_id" in pac.columns
    cond_counts = (
        profiles.drop_duplicates(["event_id", "condition"])["condition"].astype(str).value_counts()
        if has_event_id
        else pd.Series(dtype=int)
    )
    for axis, (phase_band, amplitude_band) in zip(axes[0], pairs):
        subset = profiles.loc[
            (profiles["phase_band"] == phase_band) & (profiles["amplitude_band"] == amplitude_band)
        ]
        if has_event_id:
            for (event_id, condition), group in subset.groupby(["event_id", "condition"], sort=False):
                median = group.groupby("phase_bin_center_deg")["normalized_amplitude"].median()
                mi = pac.loc[
                    (pac["phase_band"] == phase_band)
                    & (pac["amplitude_band"] == amplitude_band)
                    & (pac["event_id"] == event_id),
                    "modulation_index",
                ].median()
                lbl_prefix = (
                    f"{event_id} ({condition})"
                    if int(cond_counts.get(str(condition), 0)) > 1
                    else str(condition)
                )
                axis.plot(
                    median.index,
                    median.to_numpy(),
                    marker="o",
                    ms=3,
                    lw=1.3,
                    label=f"{lbl_prefix} (MI {mi:.2e})",
                )
        else:
            for condition, group in subset.groupby("condition", sort=False):
                median = group.groupby("phase_bin_center_deg")["normalized_amplitude"].median()
                mi = pac.loc[
                    (pac["phase_band"] == phase_band)
                    & (pac["amplitude_band"] == amplitude_band)
                    & (pac["condition"] == condition),
                    "modulation_index",
                ].median()
                axis.plot(
                    median.index,
                    median.to_numpy(),
                    marker="o",
                    ms=3,
                    lw=1.3,
                    label=f"{condition} (MI {mi:.2e})",
                )
        axis.axhline(uniform, color="0.6", lw=0.8, ls="--")
        axis.set_title(f"{phase_band} phase → {amplitude_band} amplitude", fontsize=9)
        axis.set_xlabel("phase (deg; 0 = peak, 180 = trough)", fontsize=8)
        axis.set_xticks([0, 90, 180, 270, 360])
        axis.tick_params(labelsize=7)
        axis.legend(fontsize=6, frameon=False)
    axes[0][0].set_ylabel("normalized amplitude\n(channel median)", fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    return True


def plot_spike_field_summary(units: pd.DataFrame, output_path) -> bool:
    """PPC per band and event (unit distribution) and preferred phases of locked units."""
    estimable = units.loc[units["estimable"].astype(bool)] if not units.empty else units
    if estimable.empty:
        return False
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bands = list(dict.fromkeys(estimable["band"]))
    has_event_id = "event_id" in estimable.columns
    if has_event_id:
        event_pairs = list(dict.fromkeys(zip(estimable["event_id"], estimable["condition"])))
        cond_counts = pd.Series([str(c) for _, c in event_pairs]).value_counts()
        series_specs = [
            (
                ev_id,
                f"{ev_id} ({cond})" if int(cond_counts.get(str(cond), 0)) > 1 else str(cond),
                estimable["event_id"] == ev_id,
            )
            for ev_id, cond in event_pairs
        ]
    else:
        conditions = list(dict.fromkeys(estimable["condition"]))
        series_specs = [(cond, str(cond), estimable["condition"] == cond) for cond in conditions]
    figure = plt.figure(figsize=(max(6.0, 1.5 * len(bands) + 4.5), 3.4))
    left = figure.add_subplot(1, 2, 1)
    width = 0.8 / max(1, len(series_specs))
    for index, (_, label_str, mask) in enumerate(series_specs):
        data = [
            estimable.loc[(estimable["band"] == band) & mask, "ppc"]
            .dropna()
            .to_numpy()
            for band in bands
        ]
        positions = np.arange(len(bands)) + index * width - 0.4 + width / 2
        filled = [(position, values) for position, values in zip(positions, data) if values.size]
        if filled:
            boxes = left.boxplot(
                [values for _, values in filled],
                positions=[position for position, _ in filled],
                widths=width * 0.85,
                patch_artist=True,
                showfliers=False,
            )
            for patch in boxes["boxes"]:
                patch.set_facecolor(f"C{index}")
                patch.set_alpha(0.6)
        left.plot([], [], color=f"C{index}", lw=5, alpha=0.6, label=label_str)
    left.axhline(0, color="0.6", lw=0.8)
    left.set_xticks(np.arange(len(bands)))
    left.set_xticklabels(bands, fontsize=7, rotation=20)
    left.set_ylabel("PPC (units)", fontsize=8)
    left.tick_params(labelsize=7)
    left.legend(fontsize=6, frameon=False)
    right = figure.add_subplot(1, 2, 2, projection="polar")
    locked = estimable.loc[estimable["surrogate_p"] < 0.05]
    edges = np.linspace(0, 2 * np.pi, 19)
    for index, (key_val, _, _) in enumerate(series_specs):
        if has_event_id:
            angles = np.radians(locked.loc[locked["event_id"] == key_val, "mean_phase_deg"].dropna())
        else:
            angles = np.radians(locked.loc[locked["condition"] == key_val, "mean_phase_deg"].dropna())
        if len(angles):
            counts, _ = np.histogram(angles, bins=edges)
            right.bar(edges[:-1], counts, width=np.diff(edges), align="edge",
                      color=f"C{index}", alpha=0.45)
    right.set_title("preferred phase, units with surrogate p < 0.05\n(all bands; 0 = peak)", fontsize=8)
    right.tick_params(labelsize=6)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    return True
