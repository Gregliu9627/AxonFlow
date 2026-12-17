"""LFP branch for continuous, low-hardware-HPF MaxOne recordings.

This module is only scientifically valid for recordings acquired with a low
hardware high-pass filter (the MaxLab "1 Hz" LFP setting) and a stored
continuous voltage stream. A recording acquired with a 300 Hz hardware HPF is
NOT restored by digital low-pass filtering: sub-cutoff amplitude is attenuated
and phase is distorted at acquisition. ``assess_lfp_eligibility`` / the
``enforce_eligibility`` gate refuse standard LFP outputs for such recordings and
point to the residual-only alternatives instead.

Numerical cores (``welch_psd``, ``band_power_from_psd``, ``relative_band_power``,
``assess_lfp_eligibility``, ``valid_analysis_windows``) are pure and depend only
on NumPy/SciPy so they can be unit-tested without SpikeInterface or a sorter.
The recording-building and per-condition drivers import SpikeInterface locally.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from .intervals import (
    bad_for_recording,
    normalize_id_series,
    normalize_id_str,
    subtract_bad_intervals,
    total_interval_duration,
)


# Hard, non-configurable ceiling on the eligibility gate. MaxOne acquisition
# offers a "1 Hz" hardware HPF (the LFP setting) and a "300 Hz" hardware HPF
# (the AP/spike setting): any recording acquired above ~10 Hz has its
# sub-cutoff amplitude attenuated and phase distorted at acquisition, and no
# ``max_hardware_hpf_hz`` config value may relabel it as candidate LFP. A
# configured value above this ceiling is clamped (and the clamp is recorded in
# the verdict), so a 300 Hz-HPF file is ineligible under ANY configuration.
LFP_GATE_HARD_CEILING_HZ = 10.0


# --------------------------------------------------------------------------- #
# Eligibility gate (pure)
# --------------------------------------------------------------------------- #
def assess_lfp_eligibility(
    hardware_hpf_hz: float | None,
    spike_only: bool,
    has_continuous_stream: bool,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Decide whether standard LFP analysis is scientifically valid.

    Returns a status dict; never raises. Use ``require_lfp_eligibility`` to turn
    an ineligible verdict into a hard stop.
    """
    configured_max_hpf = float(config.get("max_hardware_hpf_hz", 5.0))
    max_hpf = min(configured_max_hpf, LFP_GATE_HARD_CEILING_HZ)
    gate_warning = None
    if configured_max_hpf > LFP_GATE_HARD_CEILING_HZ:
        gate_warning = (
            f"Configured max_hardware_hpf_hz {configured_max_hpf:g} Hz exceeds the hard "
            f"ceiling {LFP_GATE_HARD_CEILING_HZ:g} Hz (MaxOne 1 Hz LFP vs 300 Hz AP "
            f"hardware HPF settings); clamped to {max_hpf:g} Hz. A high-HPF acquisition "
            "cannot be made LFP-eligible by configuration."
        )
    gate_provenance = {
        "configured_max_hardware_hpf_hz": configured_max_hpf,
        "effective_max_hardware_hpf_hz": max_hpf,
        "max_hardware_hpf_warning": gate_warning,
    }
    require_continuous = bool(config.get("require_continuous_stream", True))
    if require_continuous and (spike_only or not has_continuous_stream):
        return {
            "status": "not_available",
            "eligible": False,
            "hardware_hpf_hz": hardware_hpf_hz,
            "max_hardware_hpf_hz": max_hpf,
            **gate_provenance,
            "reason": "No usable continuous voltage stream is stored (spike_only or missing raw).",
            "permitted_outputs": [],
        }
    if hardware_hpf_hz is None or not np.isfinite(float(hardware_hpf_hz)):
        return {
            "status": "unknown",
            "eligible": False,
            "hardware_hpf_hz": hardware_hpf_hz,
            "max_hardware_hpf_hz": max_hpf,
            **gate_provenance,
            "reason": "Hardware HPF is unknown; confirm the acquisition setting before LFP analysis.",
            "permitted_outputs": [],
        }
    hpf = float(hardware_hpf_hz)
    if hpf <= max_hpf:
        return {
            "status": "candidate_wideband_for_lfp",
            "eligible": True,
            "hardware_hpf_hz": hpf,
            "max_hardware_hpf_hz": max_hpf,
            **gate_provenance,
            "reason": (
                f"Hardware HPF {hpf:g} Hz <= {max_hpf:g} Hz and a continuous stream is present; "
                "proceed with a reference/artifact-validated LFP branch."
            ),
            "permitted_outputs": [
                "low_frequency_traces",
                "welch_psd",
                "band_power",
                "band_power_timecourse",
                "spectrogram",
                "coherence_after_validation",
            ],
        }
    return {
        "status": "not_valid_for_standard_lfp",
        "eligible": False,
        "hardware_hpf_hz": hpf,
        "max_hardware_hpf_hz": max_hpf,
        **gate_provenance,
        "reason": (
            f"Hardware HPF {hpf:g} Hz exceeds {max_hpf:g} Hz. Sub-cutoff amplitude is attenuated "
            "and phase distorted at acquisition; digital low-pass filtering cannot restore LFP."
        ),
        "permitted_outputs": [
            "300hz_hpf_residual_audit_only",
            "spike_band_power",
            "high_frequency_envelope",
        ],
    }


def require_lfp_eligibility(verdict: dict[str, Any], enforce: bool = True) -> None:
    """Raise when standard LFP work is requested on an ineligible recording."""
    if enforce and not verdict.get("eligible", False):
        raise ValueError(
            "LFP analysis is not eligible for this recording: "
            f"{verdict.get('status')} — {verdict.get('reason')} "
            "Report only "
            f"{verdict.get('permitted_outputs')} (e.g. 300-Hz-HPF residual), not standard LFP bands."
        )


# --------------------------------------------------------------------------- #
# Spectral numerical cores (pure; NumPy/SciPy only)
# --------------------------------------------------------------------------- #
def _resolve_nperseg(fs: float, segment_s: float, n_samples: int) -> int:
    n_samples_int = int(n_samples)
    if n_samples_int <= 0:
        return 0
    nperseg = int(round(float(segment_s) * float(fs)))
    return min(max(16, nperseg), n_samples_int)


def welch_psd(
    traces: np.ndarray,
    fs: float,
    segment_s: float,
    overlap: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD along time (axis 0) for a (time, channel) block.

    Returns ``(freqs, psd)`` where ``psd`` has shape ``(n_freq, n_channel)`` in
    input-units squared per Hz. Detrending is constant (per-segment mean).
    """
    from scipy.signal import welch

    traces = np.asarray(traces, dtype=float)
    if traces.ndim == 1:
        traces = traces[:, None]
    n_samples = traces.shape[0]
    nperseg = _resolve_nperseg(fs, segment_s, n_samples)
    noverlap = int(round(np.clip(float(overlap), 0.0, 0.95) * nperseg))
    freqs, psd = welch(
        traces,
        fs=float(fs),
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
        axis=0,
    )
    return freqs, np.asarray(psd, dtype=float)


def _rectangular_band_integral(
    freqs: np.ndarray, psd: np.ndarray, low: float, high: float
) -> np.ndarray:
    """Rectangular (df * sum) integration of a PSD over half-open ``[low, high)``.

    Rectangular integration over the half-open bin mask makes adjacent bands
    tile exactly: each frequency bin is counted in exactly one band, so
    declared bands sum to the total analysis-band power. (The previous
    trapezoid rule integrated [first bin >= low, last bin < high] and dropped
    ~one df strip at each band boundary, so bands did not tile the total.)
    """
    mask = (freqs >= float(low)) & (freqs < float(high))
    if not mask.any() or len(freqs) < 2:
        shape = () if psd.ndim == 1 else (psd.shape[1],)
        return np.full(shape, np.nan)
    df = float(np.median(np.diff(freqs)))
    return df * psd[mask].sum(axis=0)


def band_power_from_psd(
    freqs: np.ndarray,
    psd: np.ndarray,
    bands: dict[str, Iterable[float]],
) -> dict[str, np.ndarray]:
    """Integrate a PSD over each named band (rectangular, df * sum).

    ``psd`` is ``(n_freq,)`` or ``(n_freq, n_channel)``. Returns one array per
    band with the channel axis preserved. Bands are half-open ``[low, high)``
    and tile exactly: see ``_rectangular_band_integral``.
    """
    freqs = np.asarray(freqs, dtype=float)
    psd = np.asarray(psd, dtype=float)
    return {
        name: _rectangular_band_integral(freqs, psd, float(low), float(high))
        for name, (low, high) in bands.items()
    }


def total_band_power(
    freqs: np.ndarray,
    psd: np.ndarray,
    freq_min: float,
    freq_max: float,
) -> np.ndarray:
    """Integrate PSD over the analysis band, used as the relative-power denominator.

    Uses the same rectangular half-open integration as ``band_power_from_psd``
    so bands that tile ``[freq_min, freq_max)`` sum exactly to this total.
    """
    freqs = np.asarray(freqs, dtype=float)
    psd = np.asarray(psd, dtype=float)
    return _rectangular_band_integral(freqs, psd, float(freq_min), float(freq_max))


def relative_band_power(
    band_powers: dict[str, np.ndarray], total: np.ndarray
) -> dict[str, np.ndarray]:
    """Convert absolute band powers to fractions of total analysis-band power."""
    total = np.asarray(total, dtype=float)
    safe = np.where(np.isfinite(total) & (total > 0), total, np.nan)
    return {name: np.asarray(power, dtype=float) / safe for name, power in band_powers.items()}


def valid_analysis_windows(
    start_s: float,
    stop_s: float,
    bad_intervals: pd.DataFrame | None,
    chunk_s: float,
    min_window_s: float,
) -> list[tuple[float, float]]:
    """Split a condition into bad-interval-free windows no longer than ``chunk_s``.

    Windows shorter than ``min_window_s`` (too short for a stable Welch estimate)
    are dropped. Segments are never bridged across a masked gap, so spectral
    estimates never straddle an artifact.
    """
    windows: list[tuple[float, float]] = []
    for clean_start, clean_stop in subtract_bad_intervals(start_s, stop_s, bad_intervals):
        cursor = float(clean_start)
        while cursor < clean_stop:
            end = min(clean_stop, cursor + float(chunk_s))
            if end - cursor >= float(min_window_s):
                windows.append((cursor, end))
            cursor = end
    return windows


# --------------------------------------------------------------------------- #
# LFP reference selection & pure reference operators
# --------------------------------------------------------------------------- #
def identify_off_tissue_reference_channels(
    channel_qc: pd.DataFrame,
    mua_rates: pd.DataFrame | None = None,
    *,
    explicit_channel_ids: Iterable[str] | None = None,
    min_channels: int = 8,
    max_mua_hz: float = 0.05,
    max_mad_quantile: float = 0.40,
    require_mua: bool = False,
    lfp_rms_by_channel: Mapping[str, float] | pd.Series | None = None,
    max_lfp_rms_quantile: float = 0.50,
) -> dict[str, Any]:
    """Select quiet, QC-passing off-tissue bath electrodes for LFP referencing.

    Subtracting the median of off-tissue bath electrodes removes shared
    perfusion/line/ground noise without subtracting genuine whole-slice
    synchronous LFP oscillations (which global CMR cancels whenever >50% of
    routed electrodes sit inside synchronous tissue).
    """
    if channel_qc is None or channel_qc.empty:
        return {
            "eligible": False,
            "reference_channel_ids": [],
            "selection_source": "no_channel_qc",
            "mua_verified": False,
            "reason": "channel_qc is required to verify off-tissue reference electrodes",
        }
    qc = channel_qc.copy()
    qc["channel_id"] = qc["channel_id"].astype(str)
    good = qc.loc[qc["is_good"]].copy()
    if good.empty:
        return {
            "eligible": False,
            "reference_channel_ids": [],
            "selection_source": "no_good_channels",
            "mua_verified": False,
            "reason": "no QC-passing channels available",
        }

    if explicit_channel_ids is not None:
        wanted = [str(ch) for ch in explicit_channel_ids]
        kept = [ch for ch in wanted if ch in set(good["channel_id"])]
        eligible = len(kept) >= int(min_channels)
        return {
            "eligible": eligible,
            "reference_channel_ids": kept,
            "selection_source": "explicit_config",
            "mua_verified": False,
            "reason": (
                f"Selected {len(kept)} explicit QC-passing reference channels"
                if eligible
                else f"Only {len(kept)} explicit reference channels passed QC (minimum {min_channels})"
            ),
        }

    candidates = good.copy()
    mua_filtered = mua_rates
    if (
        mua_filtered is not None
        and not mua_filtered.empty
        and "recording_id" in mua_filtered.columns
        and "recording_id" in good.columns
    ):
        rec_ids = set(good["recording_id"].astype(str).unique())
        if len(rec_ids) == 1:
            only_rec = next(iter(rec_ids))
            mua_filtered = mua_filtered.loc[mua_filtered["recording_id"].astype(str) == only_rec]
    mua_verified = bool(
        mua_filtered is not None
        and not mua_filtered.empty
        and {"channel_id", "firing_rate_hz"} <= set(mua_filtered.columns)
    )
    if mua_verified:
        rate_s = pd.to_numeric(mua_filtered["firing_rate_hz"], errors="coerce")
        max_rate_by_ch = (
            mua_filtered.assign(
                channel_id=mua_filtered["channel_id"].astype(str),
                _rate=rate_s,
            )
            .dropna(subset=["_rate"])
            .groupby("channel_id", observed=True)["_rate"]
            .max()
        )
        candidates["max_mua_hz"] = candidates["channel_id"].map(max_rate_by_ch)
        candidates = candidates.loc[
            candidates["max_mua_hz"].notna() & (candidates["max_mua_hz"] <= float(max_mua_hz))
        ].copy()
    elif require_mua:
        return {
            "eligible": False,
            "reference_channel_ids": [],
            "selection_source": "auto_quiet_bath",
            "mua_verified": False,
            "reason": (
                "off_tissue_require_mua is enabled, but MUA unverified — "
                "no MUA rate table supplied"
            ),
        }

    if "mad_sigma_count" in good.columns and not candidates.empty:
        cutoff = float(good["mad_sigma_count"].quantile(float(max_mad_quantile)))
        candidates = candidates.loc[candidates["mad_sigma_count"] <= cutoff].copy()

    lfp_rms_verified = False
    if lfp_rms_by_channel is not None and not candidates.empty:
        if isinstance(lfp_rms_by_channel, pd.Series):
            rms_map = {str(k): float(v) for k, v in lfp_rms_by_channel.items()}
        else:
            rms_map = {str(k): float(v) for k, v in lfp_rms_by_channel.items()}
        good_lfp_rms = pd.to_numeric(good["channel_id"].map(rms_map), errors="coerce")
        finite_good = good_lfp_rms.dropna()
        if not finite_good.empty:
            lfp_rms_verified = True
            lfp_cutoff = float(finite_good.quantile(float(max_lfp_rms_quantile)))
            cand_lfp_rms = pd.to_numeric(candidates["channel_id"].map(rms_map), errors="coerce")
            candidates = candidates.loc[cand_lfp_rms.notna() & (cand_lfp_rms <= lfp_cutoff)].copy()

    selected_ids = sorted(candidates["channel_id"].astype(str).tolist())
    eligible = len(selected_ids) >= int(min_channels)
    lfp_note = (
        f", LFP-RMS <= p{int(round(max_lfp_rms_quantile * 100))}"
        if lfp_rms_verified
        else ""
    )
    if eligible:
        if mua_verified:
            reason = (
                f"Identified {len(selected_ids)} quiet off-tissue channels "
                f"(MUA <= {max_mua_hz:g} Hz, MAD <= p{int(round(max_mad_quantile * 100))}{lfp_note})"
            )
        else:
            reason = (
                f"Identified {len(selected_ids)} quiet candidate bath channels "
                f"(MAD <= p{int(round(max_mad_quantile * 100))}{lfp_note}; "
                "MUA unverified — no MUA rate table supplied)"
            )
    else:
        suffix = "" if mua_verified else "; MUA unverified — no MUA rate table supplied"
        reason = (
            f"Found only {len(selected_ids)} quiet bath channels "
            f"(minimum {min_channels} required{lfp_note}{suffix})"
        )
    return {
        "eligible": eligible,
        "reference_channel_ids": selected_ids,
        "selection_source": "auto_quiet_bath",
        "mua_verified": mua_verified,
        "lfp_rms_verified": lfp_rms_verified,
        "reason": reason,
    }


def _compute_annulus_ring_indices(
    locations_um: np.ndarray,
    annulus_radius_um: tuple[float, float],
) -> list[np.ndarray]:
    """Precompute local-annulus neighbor column indices once for all channels."""
    locs = np.asarray(locations_um, dtype=float)
    r_in, r_out = float(annulus_radius_um[0]), float(annulus_radius_um[1])
    if not (0 <= r_in < r_out):
        raise ValueError(f"Invalid annulus_radius_um={annulus_radius_um}; expected 0 <= inner < outer")
    dx = locs[:, 0][:, None] - locs[:, 0][None, :]
    dy = locs[:, 1][:, None] - locs[:, 1][None, :]
    dist = np.hypot(dx, dy)
    return [
        np.flatnonzero((dist[ch] >= r_in) & (dist[ch] <= r_out))
        for ch in range(len(locs))
    ]


def apply_lfp_reference_matrix(
    traces: np.ndarray,
    *,
    reference_scope: str = "global",
    operator: str = "median",
    ref_column_indices: np.ndarray | list[int] | None = None,
    locations_um: np.ndarray | None = None,
    annulus_radius_um: tuple[float, float] = (50.0, 250.0),
    ring_indices: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Pure NumPy reference operator supporting `global`, `off_tissue`, `local_annulus`, and `none`."""
    work = np.asarray(traces, dtype=np.float32).copy()
    if work.ndim != 2 or work.shape[1] == 0:
        return work
    scope = str(reference_scope or "global").strip().lower()
    op_name = str(operator or "median").strip().lower()
    if scope in {"none", "unreferenced", ""} or op_name in {"none", ""}:
        return work

    agg = np.median if op_name == "median" else np.mean
    if scope == "global":
        ref = agg(work, axis=1, keepdims=True)
        return work - ref.astype(np.float32)

    if scope == "off_tissue":
        if ref_column_indices is None or len(ref_column_indices) == 0:
            raise ValueError("off_tissue reference requires non-empty ref_column_indices")
        idx = np.asarray(ref_column_indices, dtype=int)
        ref = agg(work[:, idx], axis=1, keepdims=True)
        return work - ref.astype(np.float32)

    if scope in {"local_annulus", "local"}:
        if ring_indices is not None:
            if len(ring_indices) != work.shape[1]:
                raise ValueError("ring_indices length must match channel count")
            rings = ring_indices
        else:
            if locations_um is None or len(locations_um) != work.shape[1]:
                raise ValueError("local_annulus reference requires 2D channel locations_um matching channel count")
            rings = _compute_annulus_ring_indices(locations_um, annulus_radius_um)
        out = work.copy()
        for ch, ring in enumerate(rings):
            if len(ring) > 0:
                out[:, ch] = work[:, ch] - agg(work[:, ring], axis=1).astype(np.float32)
        return out

    raise ValueError(f"Unsupported LFP reference_scope: {reference_scope!r}")


def audit_global_cmr_synchrony_cancellation(traces: np.ndarray) -> dict[str, Any]:
    """Quantify how much array-wide LFP variance is removed by global median referencing."""
    arr = np.asarray(traces, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        return {"global_common_mode_variance_fraction": float("nan"), "synchrony_cancellation_warning": False}
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    total_var = float(np.median(np.var(centered, axis=0)))
    global_med = np.median(centered, axis=1, keepdims=True)
    after_cmr_var = float(np.median(np.var(centered - global_med, axis=0)))
    removed_frac = max(0.0, (total_var - after_cmr_var) / total_var) if total_var > 0 else 0.0
    return {
        "global_common_mode_variance_fraction": float(removed_frac),
        "synchrony_cancellation_warning": bool(removed_frac >= 0.50),
    }


try:
    from spikeinterface.preprocessing.basepreprocessor import (
        BasePreprocessor,
        BasePreprocessorSegment,
    )
    _HAS_SPIKEINTERFACE = True
except ImportError:
    BasePreprocessor = object  # type: ignore[misc,assignment]
    BasePreprocessorSegment = object  # type: ignore[misc,assignment]
    _HAS_SPIKEINTERFACE = False


class CustomLfpReferenceSegment(BasePreprocessorSegment):
    """Chunk-safe SpikeInterface segment for off-tissue or local-annulus LFP referencing."""

    def __init__(
        self,
        parent_recording_segment,
        *,
        reference_scope: str,
        operator: str,
        ref_cols: list[int],
        locations_um: np.ndarray | None,
        annulus_radius_um: tuple[float, float],
        ring_indices: list[np.ndarray] | None = None,
    ) -> None:
        super().__init__(parent_recording_segment)
        self._reference_scope = str(reference_scope)
        self._operator = str(operator)
        self._ref_cols = ref_cols
        self._locations_um = locations_um
        self._annulus_radius_um = annulus_radius_um
        self._ring_indices = ring_indices

    def get_traces(self, start_frame, end_frame, channel_indices):
        start = 0 if start_frame is None else int(start_frame)
        end = self.get_num_samples() if end_frame is None else int(end_frame)
        full = self.parent_recording_segment.get_traces(start, end, slice(None))
        referenced = apply_lfp_reference_matrix(
            full,
            reference_scope=self._reference_scope,
            operator=self._operator,
            ref_column_indices=self._ref_cols,
            locations_um=self._locations_um,
            annulus_radius_um=self._annulus_radius_um,
            ring_indices=self._ring_indices,
        )
        if channel_indices is None or (
            isinstance(channel_indices, slice) and channel_indices == slice(None)
        ):
            return referenced
        return referenced[:, channel_indices]


class CustomLfpReferenceRecording(BasePreprocessor):
    """Top-level multiprocessing-serializable SpikeInterface LFP reference preprocessor."""

    name = "custom_lfp_reference"

    def __init__(
        self,
        recording,
        reference_scope: str,
        operator: str,
        ref_column_indices: list[int] | None = None,
        annulus_radius_um: tuple[float, float] | list[float] = (50.0, 250.0),
    ) -> None:
        if not _HAS_SPIKEINTERFACE:
            raise ImportError(
                "spikeinterface is required to construct CustomLfpReferenceRecording"
            )
        try:
            super().__init__(recording, dtype="float32")
        except TypeError:
            super().__init__(recording)
            self._dtype = np.dtype("float32")
        parent_locs = (
            np.asarray(recording.get_channel_locations(), dtype=float)
            if reference_scope in {"local_annulus", "local"}
            else None
        )
        ref_cols = [int(i) for i in (ref_column_indices or [])]
        annulus_pair = (float(annulus_radius_um[0]), float(annulus_radius_um[1]))
        ring_indices = (
            _compute_annulus_ring_indices(parent_locs, annulus_pair)
            if parent_locs is not None
            else None
        )
        for parent_segment in recording._recording_segments:
            self.add_recording_segment(
                CustomLfpReferenceSegment(
                    parent_segment,
                    reference_scope=str(reference_scope),
                    operator=str(operator),
                    ref_cols=ref_cols,
                    locations_um=parent_locs,
                    annulus_radius_um=annulus_pair,
                    ring_indices=ring_indices,
                )
            )
        self._kwargs = {
            "recording": recording,
            "reference_scope": str(reference_scope),
            "operator": str(operator),
            "ref_column_indices": ref_cols,
            "annulus_radius_um": [annulus_pair[0], annulus_pair[1]],
        }


def _wrap_custom_lfp_reference(
    recording,
    *,
    reference_scope: str,
    operator: str,
    ref_column_indices: list[int] | None = None,
    annulus_radius_um: tuple[float, float] = (50.0, 250.0),
):
    return CustomLfpReferenceRecording(
        recording,
        reference_scope=reference_scope,
        operator=operator,
        ref_column_indices=ref_column_indices,
        annulus_radius_um=annulus_radius_um,
    )


# --------------------------------------------------------------------------- #
# Recording build (SpikeInterface)
# --------------------------------------------------------------------------- #
def build_lfp_recording(
    h5_path,
    config: dict[str, Any],
    channel_qc: pd.DataFrame | None = None,
    mua_rates: pd.DataFrame | None = None,
    pulses: pd.DataFrame | None = None,
    recording_id: str | None = None,
    bad_intervals: pd.DataFrame | None = None,
):
    """Build a lazy bandpass-filtered, referenced, decimated LFP recording.

    Pre-filter narrow stimulus pulse blanking (when ``pulses`` are supplied),
    cosine-tapered bad-interval blanking (when ``bad_intervals`` are supplied),
    and LFP band-pass filtering run BEFORE cross-channel referencing so static
    per-electrode CMOS DC offsets cannot collapse cross-channel median
    referencing onto a single electrode, and rail/pulse transients do not ring
    into neighboring clean windows through the long impulse response of the
    0.5 Hz IIR high-pass filter. Spectral estimators still exclude masked time
    by window selection.
    Supports ``reference_scope`` in ``{'global', 'off_tissue', 'local_annulus', 'none'}``.
    """
    import spikeinterface.preprocessing as spre

    from .io import load_recording, split_recording_paths

    recording = load_recording(
        h5_path,
        reader=str(config.get("reader", "auto")),
        reader_kwargs=config.get("reader_kwargs"),
    )

    if channel_qc is not None:
        good_ids = channel_qc.loc[channel_qc["is_good"], "channel_id"].astype(str).tolist()
        available = {str(item): item for item in recording.channel_ids}
        selected = [available[item] for item in good_ids if item in available]
        if not selected:
            raise ValueError("No QC-passing channels match the recording channel IDs")
        recording = recording.select_channels(selected)

    parts = split_recording_paths(h5_path)
    rec_id = str(recording_id or parts[0].stem)
    # Apply stimulus blanking in native raw ADC count domain BEFORE unsigned_to_signed
    # so rail recovery thresholds (e.g. [0, 1023]) match raw unsigned uint16 traces.
    if pulses is not None and not pulses.empty:
        from .stim_blanking import wrap_stimulus_blanking_recording

        recording = wrap_stimulus_blanking_recording(recording, pulses, rec_id, config)

    was_unsigned = bool(np.issubdtype(np.dtype(recording.dtype), np.unsignedinteger))
    if was_unsigned:
        recording = spre.unsigned_to_signed(recording)

    centered_applied = False
    if was_unsigned:
        recording = spre.center(
            recording,
            mode="median",
            dtype="float32",
            seed=int(config.get("centering_seed", 20260715)),
        )
        centered_applied = True

    if (
        bad_intervals is not None
        and not bad_intervals.empty
        and bool(config.get("silence_artifacts", True))
    ):
        from .preprocessing import (
            resolve_channel_blanking_periods,
            wrap_tapered_blanking_recording,
        )

        rec_bad_present = (
            "recording_id" not in bad_intervals.columns
            or (bad_intervals["recording_id"].astype(str) == rec_id).any()
        )
        if rec_bad_present:
            retained_ids = [str(ch) for ch in recording.channel_ids]
            shared_periods, local_periods = resolve_channel_blanking_periods(
                bad_intervals,
                rec_id,
                retained_ids,
                float(recording.sampling_frequency),
                int(recording.get_num_frames()),
                local_mask_scope=str(config.get("local_mask_scope", "per_channel")),
            )
            if len(shared_periods) or local_periods:
                # Subtract static per-channel DC offset before cosine tapering to zero
                # so blanking a rail/artifact span never creates a DC step into the 0.5 Hz HPF.
                if not centered_applied:
                    recording = spre.center(
                        recording,
                        mode="median",
                        dtype="float32",
                        seed=int(config.get("centering_seed", 20260715)),
                    )
                    centered_applied = True
                recording = wrap_tapered_blanking_recording(
                    recording,
                    shared_periods=shared_periods,
                    local_periods_by_col=local_periods,
                    taper_ms=float(config.get("silence_taper_ms", 20.0)),
                )

    freq_min = float(config["freq_min_hz"])
    freq_max = float(config["freq_max_hz"])
    target_fs = float(config["target_fs_hz"])
    if freq_max >= target_fs / 2:
        raise ValueError(
            f"lfp.freq_max_hz ({freq_max}) must stay below the resampled Nyquist ({target_fs / 2})"
        )
    if freq_max >= recording.sampling_frequency / 2:
        raise ValueError("lfp.freq_max_hz must be below the acquisition Nyquist")
    # Band-pass BEFORE cross-channel referencing so static CMOS per-electrode DC
    # offsets are removed before median/mean subtraction across channels.
    # SpikeInterface's 5 ms default margin is orders of magnitude shorter than
    # the settling time of a sub-hertz high pass, so each independently filtered
    # window would start with an edge transient that inflates delta power (and
    # would show up as periodic seams in the chunked spectrogram).
    from inspect import signature

    margin_ms = float(config.get("filter_margin_ms", 2000.0))
    if not 0 < freq_min < freq_max or not np.isfinite(margin_ms) or margin_ms <= 0:
        raise ValueError("LFP requires 0 < freq_min_hz < freq_max_hz and a positive filter_margin_ms")
    # SI 0.104 guards low cutoffs in its AP-oriented filter. Opt in only
    # here, preserving the explicit LFP padding and SI's margin warnings.
    lfp_options = {}
    if "ignore_low_freq_error" in signature(spre.bandpass_filter).parameters:
        lfp_options["ignore_low_freq_error"] = True
    recording = spre.bandpass_filter(
        recording,
        freq_min=freq_min,
        freq_max=freq_max,
        dtype="float32",
        margin_ms=margin_ms,
        **lfp_options,
    )

    operator = config.get("reference")
    scope = str(config.get("reference_scope", "global")).strip().lower()
    if operator and str(operator).lower() != "none" and scope != "none":
        if scope == "off_tissue":
            lfp_rms_map: dict[str, float] | None = None
            if (
                config.get("off_tissue_reference_channels") is None
                and bool(config.get("off_tissue_filter_by_lfp_rms", True))
                and recording.get_num_frames() >= 16
            ):
                n_total_f = int(recording.get_num_frames())
                rec_fs = float(recording.sampling_frequency)
                chunk_f = min(n_total_f, max(16, int(round(2.0 * rec_fs))))
                shared_bad_lfp = bad_for_recording(bad_intervals, rec_id, ())
                clean_lfp_spans = subtract_bad_intervals(0.0, n_total_f / rec_fs, shared_bad_lfp)
                clean_frame_spans = [
                    (
                        max(0, int(np.ceil(s * rec_fs))),
                        min(n_total_f, int(np.floor(e * rec_fs))),
                    )
                    for s, e in clean_lfp_spans
                ]
                clean_frame_spans = [(a, b) for a, b in clean_frame_spans if b - a >= 16]
                sample_ranges: list[tuple[int, int]] = []
                if clean_frame_spans:
                    n_chunks = 4
                    chosen_idx = np.unique(
                        np.linspace(0, len(clean_frame_spans) - 1, min(n_chunks, len(clean_frame_spans)), dtype=int)
                    )
                    if len(clean_frame_spans) == 1:
                        a, b = clean_frame_spans[0]
                        span_len = b - a
                        c_eff = min(chunk_f, span_len)
                        n_c = 4 if span_len >= 4 * c_eff else 1
                        s_arr = (
                            np.linspace(a, max(a, b - c_eff), n_c, dtype=int)
                            if n_c > 1
                            else np.array([a], dtype=int)
                        )
                        sample_ranges = [(int(sf), int(min(b, sf + c_eff))) for sf in s_arr]
                    else:
                        for idx_s in chosen_idx:
                            a, b = clean_frame_spans[int(idx_s)]
                            mid = (a + b) // 2
                            c_eff = min(chunk_f, b - a)
                            sf = max(a, min(b - c_eff, mid - c_eff // 2))
                            sample_ranges.append((int(sf), int(min(b, sf + c_eff))))
                else:
                    n_chunks = 4 if n_total_f >= 4 * chunk_f else 1
                    starts_f = (
                        np.linspace(0, max(0, n_total_f - chunk_f), n_chunks, dtype=int)
                        if n_chunks > 1
                        else np.array([0], dtype=int)
                    )
                    sample_ranges = [(int(sf), int(min(n_total_f, sf + chunk_f))) for sf in starts_f]
                rms_samples: list[np.ndarray] = []
                for sf, ef in sample_ranges:
                    tr_s = np.asarray(
                        recording.get_traces(
                            start_frame=int(sf),
                            end_frame=int(ef),
                            return_in_uV=False,
                        ),
                        dtype=np.float32,
                    )
                    if len(tr_s) >= 2:
                        tr_c = tr_s - np.median(tr_s, axis=0, keepdims=True)
                        rms_samples.append(np.sqrt(np.mean(tr_c * tr_c, axis=0, dtype=np.float64)))
                if rms_samples:
                    med_rms = np.median(np.stack(rms_samples, axis=0), axis=0)
                    lfp_rms_map = {
                        str(ch): float(val)
                        for ch, val in zip(recording.channel_ids, med_rms, strict=True)
                    }
            verdict = identify_off_tissue_reference_channels(
                channel_qc=channel_qc if channel_qc is not None else pd.DataFrame(),
                mua_rates=mua_rates,
                explicit_channel_ids=config.get("off_tissue_reference_channels"),
                min_channels=int(config.get("off_tissue_min_channels", 8)),
                max_mua_hz=float(config.get("off_tissue_max_mua_hz", 0.05)),
                max_mad_quantile=float(config.get("off_tissue_max_mad_quantile", 0.40)),
                require_mua=bool(config.get("off_tissue_require_mua", False)),
                lfp_rms_by_channel=lfp_rms_map,
                max_lfp_rms_quantile=float(config.get("off_tissue_max_lfp_rms_quantile", 0.50)),
            )
            if not verdict["eligible"]:
                if bool(config.get("off_tissue_fallback_to_global", False)):
                    recording = spre.common_reference(recording, operator=str(operator), reference="global")
                else:
                    raise ValueError(
                        f"off_tissue LFP reference requested, but {verdict['reason']}. "
                        "Provide explicit off_tissue_reference_channels, set off_tissue_fallback_to_global=true, "
                        "or use reference_scope='global' / 'local_annulus'."
                    )
            else:
                ch_to_col = {str(ch): idx for idx, ch in enumerate(recording.channel_ids)}
                ref_cols = [ch_to_col[ch] for ch in verdict["reference_channel_ids"] if ch in ch_to_col]
                recording = _wrap_custom_lfp_reference(
                    recording,
                    reference_scope="off_tissue",
                    operator=str(operator),
                    ref_column_indices=ref_cols,
                )
        elif scope in {"local_annulus", "local"}:
            annulus = tuple(config.get("annulus_radius_um", (50.0, 250.0)))
            recording = _wrap_custom_lfp_reference(
                recording,
                reference_scope="local_annulus",
                operator=str(operator),
                annulus_radius_um=(float(annulus[0]), float(annulus[1])),
            )
        else:
            recording = spre.common_reference(
                recording,
                operator=str(operator),
                reference=scope,
            )

    if target_fs < float(recording.sampling_frequency):
        recording = spre.resample(recording, resample_rate=int(round(target_fs)))
    return recording


class ExactWindowCache:
    """Bounded per-command cache of processed LFP windows.

    Only identical requests are reused. Sub-slicing a longer filtered read
    changes the margins seen by the high-pass filter and resampler.
    """

    def __init__(self, recording, max_bytes: int):
        self.recording = recording
        self.max_bytes = max_bytes
        self.windows: dict[tuple[int, int], np.ndarray] = {}
        self.bytes_used = 0
        self.hits = 0

    def __getattr__(self, name):
        return getattr(self.recording, name)

    def read(self, start: int, stop: int) -> np.ndarray:
        key = (start, stop)
        if key in self.windows:
            self.hits += 1
            self.windows[key] = self.windows.pop(key)
            return self.windows[key]
        data = _get_traces(self.recording, start, stop)
        if data.nbytes <= self.max_bytes:
            while self.bytes_used + data.nbytes > self.max_bytes:
                self.bytes_used -= self.windows.pop(next(iter(self.windows))).nbytes
            data.setflags(write=False)
            self.windows[key] = data
            self.bytes_used += data.nbytes
        return data


def _get_traces(recording, start_frame: int, end_frame: int) -> np.ndarray:
    """Fetch physical-unit traces when the extractor supports it, else native."""
    if isinstance(recording, ExactWindowCache):
        return recording.read(start_frame, end_frame)
    try:
        return np.asarray(
            recording.get_traces(start_frame=start_frame, end_frame=end_frame, return_in_uV=True),
            dtype=float,
        )
    except (TypeError, ValueError):
        return np.asarray(
            recording.get_traces(start_frame=start_frame, end_frame=end_frame),
            dtype=float,
        )


# --------------------------------------------------------------------------- #
# Per-condition PSD and band power (mask-aware)
# --------------------------------------------------------------------------- #
def _bands_below_hardware_hpf(
    bands: dict[str, tuple[float, float]],
    hardware_hpf_hz: float | None,
) -> list[str]:
    if hardware_hpf_hz is None or not np.isfinite(float(hardware_hpf_hz)):
        return []
    hpf = float(hardware_hpf_hz)
    return sorted(str(name) for name, (low, _high) in bands.items() if float(low) < hpf)


def compute_condition_psd(
    recording,
    events,
    config,
    bad_intervals=None,
    recording_id=None,
    *,
    output_class,
    hardware_hpf_hz: float | None = None,
):
    """Channel power uses each electrode's clean time. The array PSD uses common clean time."""
    recording_id = recording_id or "recording"
    eff_hpf = hardware_hpf_hz if hardware_hpf_hz is not None else config.get("hardware_hpf_hz")
    rec_channel_ids = tuple(str(item) for item in recording.channel_ids)
    norm_rec_chs = {normalize_id_str(ch) for ch in rec_channel_ids}
    events_for_rec = events
    if "recording_id" in events.columns and recording_id != "recording":
        matched_ev = events.loc[
            normalize_id_series(events["recording_id"]) == normalize_id_str(recording_id)
        ]
        if not matched_ev.empty:
            events_for_rec = matched_ev
    has_local = False
    if bad_intervals is not None and "channel_id" in bad_intervals:
        local = bad_intervals.dropna(subset=["channel_id"])
        if "recording_id" in local:
            local = local.loc[
                normalize_id_series(local["recording_id"]) == normalize_id_str(recording_id)
            ]
        local = local.loc[normalize_id_series(local["channel_id"]).isin(norm_rec_chs)]
        has_local = not local.empty

    if not has_local:
        union = bad_for_recording(bad_intervals, recording_id, channel_ids=rec_channel_ids)
        channels, spectrum, summary = _condition_psd_shared(
            recording,
            events_for_rec,
            config,
            union,
            recording_id=recording_id,
            output_class=output_class,
            hardware_hpf_hz=eff_hpf,
        )
        summary["channel_power_exposure"] = "shared plus affected electrode masks"
        summary["array_spectrum_exposure"] = "common clean time across analyzed electrodes"
        summary["n_conditions_with_channel_power"] = int(channels.event_id.nunique())
        return channels, spectrum, summary

    # Single-pass monotonic forward scan across all channels so local masks do not
    # trigger O(K) redundant decodes/filtering of the 20 kHz H5 stream.
    fs = float(recording.sampling_frequency)
    freq_min = float(config["freq_min_hz"])
    freq_max = float(config["freq_max_hz"])
    bands = {name: tuple(edges) for name, edges in config["bands"].items()}
    segment_s = float(config.get("welch_segment_s", 4.0))
    overlap = float(config.get("welch_overlap", 0.5))
    chunk_s = float(config.get("psd_chunk_s", 60.0))
    min_window_s = max(segment_s, float(config.get("min_window_s", segment_s)))
    min_frames = max(16, int(round(segment_s * fs)))
    n_frames = int(recording.get_num_frames())
    channel_ids = list(rec_channel_ids)

    union = bad_for_recording(bad_intervals, recording_id, channel_ids=rec_channel_ids)
    shared = bad_for_recording(bad_intervals, recording_id, ())
    affected = set(normalize_id_series(local["channel_id"])) - {""}

    # Group channels with identical bad-interval masks -> (mask_df, col_indices)
    mask_groups: list[tuple[pd.DataFrame, list[int]]] = []
    group_map: dict[tuple[tuple[float, float], ...], list[int]] = {}
    for col_idx, ch_id in enumerate(channel_ids):
        mask = (
            bad_for_recording(bad_intervals, recording_id, (ch_id,))
            if normalize_id_str(ch_id) in affected
            else shared
        )
        key = tuple(mask.itertuples(index=False, name=None))
        group_map.setdefault(key, []).append(col_idx)
    for spans, cols in group_map.items():
        mask_groups.append((pd.DataFrame(spans, columns=["start_s", "stop_s"]), cols))

    channel_rows: list[dict[str, Any]] = []
    psd_rows: list[dict[str, Any]] = []

    for event in events_for_rec.itertuples(index=False):
        ev_start = float(event.start_s)
        ev_stop = float(event.stop_s)

        # Collect frame windows for array-wide union spectrum (id = -1) and each channel group (id = 0..K-1)
        window_targets: dict[tuple[int, int], list[int]] = {}

        def _register_windows(mask_df: pd.DataFrame, target_id: int) -> None:
            for w_start, w_stop in valid_analysis_windows(ev_start, ev_stop, mask_df, chunk_s, min_window_s):
                f0 = max(0, int(round(w_start * fs)))
                f1 = min(n_frames, int(round(w_stop * fs)))
                if f1 - f0 >= min_frames:
                    window_targets.setdefault((f0, f1), []).append(target_id)

        _register_windows(union, -1)
        for g_idx, (mask_df, _) in enumerate(mask_groups):
            _register_windows(mask_df, g_idx)

        if not window_targets:
            continue

        sorted_windows = sorted(window_targets.keys())
        accum_psd: dict[int, np.ndarray] = {}
        accum_weight: dict[int, float] = {}
        freqs_ref: np.ndarray | None = None

        # Monotonic sliding buffer: every frame of `recording` is read at most once.
        buf_start = 0
        buf_end = 0
        buf_traces: np.ndarray | None = None

        for f0, f1 in sorted_windows:
            if buf_traces is None or f0 >= buf_end:
                buf_traces = _get_traces(recording, f0, f1)
                buf_start = f0
                buf_end = f1
            else:
                if f0 > buf_start:
                    buf_traces = buf_traces[f0 - buf_start :]
                    buf_start = f0
                if f1 > buf_end:
                    tail = _get_traces(recording, buf_end, f1)
                    buf_traces = np.concatenate([buf_traces, tail], axis=0)
                    buf_end = f1

            win_traces = buf_traces[: f1 - buf_start]
            frames = float(f1 - f0)
            for target_id in window_targets[(f0, f1)]:
                if target_id == -1:
                    freqs, psd = welch_psd(win_traces, fs, segment_s, overlap)
                else:
                    cols = mask_groups[target_id][1]
                    freqs, psd = welch_psd(win_traces[:, cols], fs, segment_s, overlap)
                freqs_ref = freqs
                if target_id not in accum_psd:
                    accum_psd[target_id] = psd * frames
                    accum_weight[target_id] = frames
                else:
                    accum_psd[target_id] = accum_psd[target_id] + psd * frames
                    accum_weight[target_id] += frames

        if freqs_ref is None:
            continue

        if -1 in accum_psd and accum_weight.get(-1, 0.0) > 0:
            union_psd = accum_psd[-1] / accum_weight[-1]
            union_valid_s = accum_weight[-1] / fs
            median_psd = np.median(union_psd, axis=1)
            band_mask = (freqs_ref >= freq_min) & (freqs_ref < freq_max)
            for frequency, power in zip(freqs_ref[band_mask], median_psd[band_mask], strict=True):
                psd_rows.append(
                    {
                        "recording_id": recording_id,
                        "event_id": event.event_id,
                        "condition": event.condition,
                        "frequency_hz": float(frequency),
                        "median_psd": float(power),
                        "valid_duration_s": union_valid_s,
                        "output_class": output_class,
                    }
                )

        for g_idx, (_, cols) in enumerate(mask_groups):
            if g_idx not in accum_psd or accum_weight.get(g_idx, 0.0) <= 0:
                continue
            g_psd = accum_psd[g_idx] / accum_weight[g_idx]
            g_valid_s = accum_weight[g_idx] / fs
            band_powers = band_power_from_psd(freqs_ref, g_psd, bands)
            total = total_band_power(freqs_ref, g_psd, freq_min, freq_max)
            relative = relative_band_power(band_powers, total)
            for local_pos, col_idx in enumerate(cols):
                row = {
                    "recording_id": recording_id,
                    "event_id": event.event_id,
                    "condition": event.condition,
                    "channel_id": channel_ids[col_idx],
                    "valid_duration_s": g_valid_s,
                    "total_band_power": float(total[local_pos]),
                    "output_class": output_class,
                }
                for name in bands:
                    row[f"{name}_power"] = float(band_powers[name][local_pos])
                    row[f"{name}_relative"] = float(relative[name][local_pos])
                channel_rows.append(row)

    channel_columns = ["recording_id", "event_id", "condition", "channel_id",
                       "valid_duration_s", "total_band_power", "output_class"]
    for name in bands:
        channel_columns += [f"{name}_power", f"{name}_relative"]
    channels = pd.DataFrame(channel_rows, columns=channel_columns)
    spectrum = pd.DataFrame(
        psd_rows,
        columns=["recording_id", "event_id", "condition", "frequency_hz", "median_psd",
                 "valid_duration_s", "output_class"],
    )
    summary = {
        "recording_id": recording_id,
        "sampling_rate_hz": fs,
        "freq_min_hz": freq_min,
        "freq_max_hz": freq_max,
        "welch_segment_s": segment_s,
        "welch_overlap": overlap,
        "bands_hz": {name: list(edges) for name, edges in bands.items()},
        "n_channels": len(channel_ids),
        "n_conditions_with_psd": int(spectrum["event_id"].nunique()) if not spectrum.empty else 0,
        "reference": config.get("reference"),
        "mask_aware": True,
        "units": "input voltage units squared per Hz (physical uV^2/Hz when the extractor reports gain)",
        "output_class": output_class,
        "channel_power_exposure": "shared plus affected electrode masks",
        "array_spectrum_exposure": "common clean time across analyzed electrodes",
        "n_conditions_with_channel_power": int(channels["event_id"].nunique()) if not channels.empty else 0,
        "hardware_hpf_hz": float(eff_hpf) if eff_hpf is not None and np.isfinite(float(eff_hpf)) else None,
        "bands_below_hardware_hpf": _bands_below_hardware_hpf(bands, eff_hpf),
    }
    return channels, spectrum, summary


def _condition_psd_shared(
    recording,
    events: pd.DataFrame,
    config: dict[str, Any],
    bad_intervals: pd.DataFrame | None = None,
    recording_id: str | None = None,
    *,
    output_class: str,
    hardware_hpf_hz: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Welch PSD and declared-band power per condition, averaged over valid windows.

    Returns ``(channel_band_power, condition_psd, summary)``:
    - ``channel_band_power``: one row per recording/event/channel with absolute
      and relative power in each configured band;
    - ``condition_psd``: the channel-median PSD per condition (long-form freq rows);
    - ``summary``: coverage and configuration provenance.

    ``output_class`` is stamped into every output row so residual products (a
    300 Hz-HPF acquisition analyzed with eligibility enforcement off) remain
    distinguishable from standard LFP inside the tables themselves, not only in
    a sidecar JSON. Callers must pass ``"300hz_hpf_residual"`` in that case.
    """
    fs = float(recording.sampling_frequency)
    freq_min = float(config["freq_min_hz"])
    freq_max = float(config["freq_max_hz"])
    bands = {name: tuple(edges) for name, edges in config["bands"].items()}
    segment_s = float(config.get("welch_segment_s", 4.0))
    overlap = float(config.get("welch_overlap", 0.5))
    chunk_s = float(config.get("psd_chunk_s", 60.0))
    min_window_s = max(segment_s, float(config.get("min_window_s", segment_s)))
    recording_id = recording_id or "recording"
    channel_ids = [str(item) for item in recording.channel_ids]
    recording_bad = bad_for_recording(bad_intervals, recording_id, channel_ids=tuple(channel_ids))
    events_for_rec = events
    if "recording_id" in events.columns and recording_id != "recording":
        matched_ev = events.loc[
            normalize_id_series(events["recording_id"]) == normalize_id_str(recording_id)
        ]
        if not matched_ev.empty:
            events_for_rec = matched_ev

    channel_rows: list[dict[str, Any]] = []
    psd_rows: list[dict[str, Any]] = []
    n_frames = recording.get_num_frames()

    for event in events_for_rec.itertuples(index=False):
        windows = valid_analysis_windows(
            float(event.start_s), float(event.stop_s), recording_bad, chunk_s, min_window_s
        )
        psd_sum: np.ndarray | None = None
        weight = 0.0
        freqs: np.ndarray | None = None
        for window_start, window_stop in windows:
            start_frame = max(0, int(round(window_start * fs)))
            stop_frame = min(n_frames, int(round(window_stop * fs)))
            # Compare against the configured segment length, not against a value
            # that has already been clamped to the window: a window one sample
            # short would otherwise get its own frequency grid and break the
            # weighted sum below.
            if stop_frame - start_frame < max(16, int(round(segment_s * fs))):
                continue
            traces = _get_traces(recording, start_frame, stop_frame)
            freqs, psd = welch_psd(traces, fs, segment_s, overlap)
            frames = stop_frame - start_frame
            psd_sum = psd * frames if psd_sum is None else psd_sum + psd * frames
            weight += frames
        if psd_sum is None or freqs is None or weight <= 0:
            continue
        psd = psd_sum / weight  # (n_freq, n_channel)
        band_powers = band_power_from_psd(freqs, psd, bands)
        total = total_band_power(freqs, psd, freq_min, freq_max)
        relative = relative_band_power(band_powers, total)
        valid_duration_s = weight / fs
        for index, channel_id in enumerate(channel_ids):
            row = {
                "recording_id": recording_id,
                "event_id": event.event_id,
                "condition": event.condition,
                "channel_id": channel_id,
                "valid_duration_s": valid_duration_s,
                "total_band_power": float(total[index]),
                "output_class": output_class,
            }
            for name in bands:
                row[f"{name}_power"] = float(band_powers[name][index])
                row[f"{name}_relative"] = float(relative[name][index])
            channel_rows.append(row)
        median_psd = np.median(psd, axis=1)
        band_mask = (freqs >= freq_min) & (freqs < freq_max)
        for frequency, power in zip(freqs[band_mask], median_psd[band_mask], strict=True):
            psd_rows.append(
                {
                    "recording_id": recording_id,
                    "event_id": event.event_id,
                    "condition": event.condition,
                    "frequency_hz": float(frequency),
                    "median_psd": float(power),
                    "valid_duration_s": valid_duration_s,
                    "output_class": output_class,
                }
            )

    channel_columns = ["recording_id", "event_id", "condition", "channel_id",
                       "valid_duration_s", "total_band_power", "output_class"]
    for name in bands:
        channel_columns += [f"{name}_power", f"{name}_relative"]
    channel_band_power = pd.DataFrame(channel_rows, columns=channel_columns)
    condition_psd = pd.DataFrame(
        psd_rows,
        columns=["recording_id", "event_id", "condition", "frequency_hz", "median_psd",
                 "valid_duration_s", "output_class"],
    )
    eff_hpf = hardware_hpf_hz if hardware_hpf_hz is not None else config.get("hardware_hpf_hz")
    summary = {
        "recording_id": recording_id,
        "sampling_rate_hz": fs,
        "freq_min_hz": freq_min,
        "freq_max_hz": freq_max,
        "welch_segment_s": segment_s,
        "welch_overlap": overlap,
        "bands_hz": {name: list(edges) for name, edges in bands.items()},
        "n_channels": len(channel_ids),
        "n_conditions_with_psd": int(channel_band_power["event_id"].nunique()) if not channel_band_power.empty else 0,
        "reference": config.get("reference"),
        "mask_aware": True,
        "units": "input voltage units squared per Hz (physical uV^2/Hz when the extractor reports gain)",
        "output_class": output_class,
        "hardware_hpf_hz": float(eff_hpf) if eff_hpf is not None and np.isfinite(float(eff_hpf)) else None,
        "bands_below_hardware_hpf": _bands_below_hardware_hpf(bands, eff_hpf),
    }
    return channel_band_power, condition_psd, summary


def compute_band_timecourse(
    recording,
    events: pd.DataFrame,
    config: dict[str, Any],
    bad_intervals: pd.DataFrame | None = None,
    recording_id: str | None = None,
    *,
    output_class: str,
) -> pd.DataFrame:
    """Channel-median band power in successive time bins across each condition.

    A bin whose bad-interval-free duration is too short for one Welch segment is
    reported with NaN power rather than a biased estimate. ``output_class`` is
    stamped into every row (pass ``"300hz_hpf_residual"`` for residual products).
    """
    fs = float(recording.sampling_frequency)
    freq_min = float(config["freq_min_hz"])
    freq_max = float(config["freq_max_hz"])
    bands = {name: tuple(edges) for name, edges in config["bands"].items()}
    segment_s = float(config.get("welch_segment_s", 4.0))
    overlap = float(config.get("welch_overlap", 0.5))
    bin_s = float(config.get("timecourse_bin_s", 10.0))
    recording_id = recording_id or "recording"
    rec_channel_ids = tuple(str(item) for item in recording.channel_ids)
    recording_bad = bad_for_recording(bad_intervals, recording_id, channel_ids=rec_channel_ids)
    events_for_rec = events
    if "recording_id" in events.columns and recording_id != "recording":
        matched_ev = events.loc[
            normalize_id_series(events["recording_id"]) == normalize_id_str(recording_id)
        ]
        if not matched_ev.empty:
            events_for_rec = matched_ev
    n_frames = recording.get_num_frames()
    recording_duration_s = n_frames / fs if fs > 0 else 0.0
    min_welch_frames = max(16, int(round(segment_s * fs)))
    rows: list[dict[str, Any]] = []

    for event in events_for_rec.itertuples(index=False):
        ev_start = max(0.0, float(event.start_s))
        ev_stop = min(recording_duration_s, float(event.stop_s))
        if ev_stop <= ev_start:
            continue
        edges = np.arange(ev_start, ev_stop, bin_s)
        edges = np.append(edges, ev_stop) if edges.size == 0 or edges[-1] < ev_stop else edges
        for index in range(len(edges) - 1):
            bin_start = float(edges[index])
            bin_stop = float(edges[index + 1])
            valid = subtract_bad_intervals(bin_start, bin_stop, recording_bad)
            valid_duration = total_interval_duration(valid)
            record = {
                "recording_id": recording_id,
                "event_id": event.event_id,
                "condition": event.condition,
                "bin_start_s": bin_start,
                "bin_stop_s": bin_stop,
                "bin_center_s": (bin_start + bin_stop) / 2,
                "valid_duration_s": valid_duration,
                "output_class": output_class,
            }
            longest = max(valid, key=lambda item: item[1] - item[0], default=None)
            start_frame = 0
            stop_frame = 0
            if longest is not None:
                start_frame = max(0, min(n_frames, int(round(longest[0] * fs))))
                stop_frame = max(start_frame, min(n_frames, int(round(longest[1] * fs))))
            actual_frames = stop_frame - start_frame
            estimable = (
                longest is not None
                and (longest[1] - longest[0]) >= segment_s
                and actual_frames >= min_welch_frames
            )
            # valid_duration_s counts ALL clean time in the bin, but Welch runs
            # only on the longest clean sub-interval clipped to recording frames;
            # analyzed_duration_s reports the exact analyzed frame span.
            record["analyzed_duration_s"] = (
                float(actual_frames / fs) if estimable else np.nan
            )
            if estimable:
                traces = _get_traces(recording, start_frame, stop_frame)
                freqs, psd = welch_psd(traces, fs, segment_s, overlap)
                median_psd = np.median(psd, axis=1)
                band_powers = band_power_from_psd(freqs, median_psd, bands)
                total = float(total_band_power(freqs, median_psd, freq_min, freq_max))
                record["total_band_power"] = total
                for name in bands:
                    power = float(band_powers[name])
                    record[f"{name}_power"] = power
                    record[f"{name}_relative"] = power / total if total > 0 else np.nan
            else:
                record["total_band_power"] = np.nan
                for name in bands:
                    record[f"{name}_power"] = np.nan
                    record[f"{name}_relative"] = np.nan
            rows.append(record)
    columns = ["recording_id", "event_id", "condition", "bin_start_s", "bin_stop_s",
               "bin_center_s", "valid_duration_s", "analyzed_duration_s", "output_class",
               "total_band_power"]
    for name in bands:
        columns += [f"{name}_power", f"{name}_relative"]
    return pd.DataFrame(rows, columns=columns)


def compute_lfp_spectrogram(
    recording,
    config: dict[str, Any],
    max_duration_s: float | None = None,
    bad_intervals: pd.DataFrame | None = None,
    recording_id: str | None = None,
    channel_qc_applied: bool = False,
    *,
    output_class: str,
) -> dict[str, np.ndarray]:
    """Channel-median-POWER spectrogram over a bounded channel subset.

    Per-channel spectrograms are computed first and the median is taken across
    channels in the POWER domain (mirroring the per-channel PSD/band-power
    paths). Taking the cross-channel median of the TRACES first would
    self-cancel: ``build_lfp_recording`` applies a global-median common
    reference by default, so the per-frame median of median-referenced traces
    is ~zero and the resulting spectrogram would show commutator/reference
    residue instead of LFP.

    The channel subset is bounded by ``lfp.spectrogram.max_channels`` (default
    16), taken at even intervals through the good-channel list; the chosen ids
    are recorded in the returned ``channel_ids`` array.

    Returns arrays ``frequencies_hz``, ``times_s`` and ``power`` (freq x time),
    suitable for saving to an ``.npz`` alongside the tabular outputs.

    Columns whose analysis window overlaps a hard-masked interval are set to NaN
    and flagged in ``time_is_masked``: masked saturation and perfusion
    transients must not appear as unannotated broadband stripes when every other
    spectral estimator excludes them.
    """
    from scipy.signal import spectrogram as scipy_spectrogram

    fs = float(recording.sampling_frequency)
    freq_min = float(config["freq_min_hz"])
    freq_max = float(config["freq_max_hz"])
    spec_cfg = config.get("spectrogram", {})
    segment_s = float(spec_cfg.get("segment_s", 2.0))
    overlap = float(spec_cfg.get("overlap", 0.5))
    max_channels = int(spec_cfg.get("max_channels", 16))
    if max_channels < 1:
        raise ValueError("lfp.spectrogram.max_channels must be >= 1")
    n_frames = recording.get_num_frames()
    stop_frame = n_frames
    if max_duration_s is not None:
        stop_frame = min(n_frames, int(round(float(max_duration_s) * fs)))
    all_ids = [str(item) for item in recording.channel_ids]
    subset_size = min(max_channels, len(all_ids))
    subset = sorted(
        {int(index) for index in np.linspace(0, len(all_ids) - 1, subset_size, dtype=int)}
    )
    subset_ids = [all_ids[index] for index in subset]
    # Read the bounded channel subset in bounded chunks.  A whole-recording,
    # all-channel read could materialize many billions of samples, exhausting
    # memory on long, densely routed recordings; the subset block stays small.
    chunk_s = float(config.get("psd_chunk_s", 60.0))
    chunk_frames = max(1, int(round(chunk_s * fs)))
    signal = np.empty((stop_frame, len(subset)), dtype=float)
    for start_frame in range(0, stop_frame, chunk_frames):
        end_frame = min(stop_frame, start_frame + chunk_frames)
        traces = _get_traces(recording, start_frame, end_frame)
        signal[start_frame:end_frame] = traces[:, subset]
    if stop_frame < 16:
        return {
            "frequencies_hz": np.empty(0, dtype=float),
            "times_s": np.empty(0, dtype=float),
            "power": np.empty((0, 0), dtype=float),
            "time_is_masked": np.empty(0, dtype=bool),
            "bad_interval_start_s": np.empty(0, dtype=float),
            "bad_interval_stop_s": np.empty(0, dtype=float),
            "channel_ids": np.asarray(subset_ids, dtype=object),
            "channel_reduction": np.array(
                [
                    "median_power_of_good_channel_subset"
                    if channel_qc_applied
                    else "median_power_of_all_channel_subset"
                ],
                dtype=object,
            ),
            "output_class": np.array([output_class], dtype=object),
        }
    nperseg = _resolve_nperseg(fs, segment_s, signal.shape[0])
    noverlap = min(nperseg - 1, int(round(np.clip(overlap, 0.0, 0.95) * nperseg)))
    frequencies, times, per_channel_power = scipy_spectrogram(
        signal,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
        axis=0,
    )
    # per_channel_power has shape (freq, channel, time); reduce in the power
    # domain so a common-referenced recording keeps its per-channel LFP.
    band_mask = (frequencies >= freq_min) & (frequencies < freq_max)
    power = np.median(per_channel_power[band_mask], axis=1)

    recording_bad = bad_for_recording(
        bad_intervals, recording_id or "recording", channel_ids=tuple(str(ch) for ch in subset_ids)
    )
    half_window_s = 0.5 * nperseg / fs
    time_is_masked = np.zeros(len(times), dtype=bool)
    bad_starts: list[float] = []
    bad_stops: list[float] = []
    for interval in recording_bad.itertuples(index=False):
        start_s = float(interval.start_s)
        stop_s = float(interval.stop_s)
        bad_starts.append(start_s)
        bad_stops.append(stop_s)
        time_is_masked |= (times + half_window_s > start_s) & (
            times - half_window_s < stop_s
        )
    power[:, time_is_masked] = np.nan

    return {
        "frequencies_hz": frequencies[band_mask],
        "times_s": times,
        "power": power,
        "time_is_masked": time_is_masked,
        "bad_interval_start_s": np.asarray(bad_starts, dtype=float),
        "bad_interval_stop_s": np.asarray(bad_stops, dtype=float),
        "channel_ids": np.asarray(subset_ids, dtype=object),
        "channel_reduction": np.array(
            [
                "median_power_of_good_channel_subset"
                if channel_qc_applied
                else "median_power_of_all_channel_subset"
            ],
            dtype=object,
        ),
        # In-product marker mirroring the tabular outputs: residual spectrograms
        # (300 Hz-HPF acquisition, enforcement off) must be self-describing.
        "output_class": np.array([output_class], dtype=object),
    }


def compute_lfp_coherence(
    recording,
    events: pd.DataFrame,
    config: dict[str, Any],
    bad_intervals: pd.DataFrame | None = None,
    recording_id: str | None = None,
    *,
    output_class: str,
) -> pd.DataFrame:
    """Optional magnitude-squared coherence over an evenly indexed channel subset.

    The subset is taken at even intervals through the extractor's channel list,
    which is an ordering, not a geometry: it is not guaranteed to be spatially
    uniform. Pick channels by ``x_um``/``y_um`` yourself when the question needs
    a spatially distributed sample.


    Off unless ``lfp.coherence.enabled`` is true. Cross- and auto-spectra are
    accumulated across the contiguous valid windows of an event (never across
    masked gaps) and coherence is formed once from the pooled spectra. Forming
    coherence per window and averaging the magnitudes would be badly biased:
    magnitude-squared coherence estimated from a single Welch segment is
    identically 1.0 for any pair of signals, so an event fragmented into
    segment-length windows would report perfect coupling everywhere. Events with
    fewer than ``lfp.coherence.min_segments`` pooled segments are reported as
    not estimable rather than estimated from too few segments.
    """
    from itertools import combinations

    from scipy.signal import csd as scipy_csd
    from scipy.signal import welch as scipy_welch

    output_columns = [
        "recording_id",
        "event_id",
        "condition",
        "source",
        "target",
        "band",
        "mean_coherence",
        "n_welch_segments",
        "estimable",
        "output_class",
    ]
    coherence_cfg = config.get("coherence", {})
    if not bool(coherence_cfg.get("enabled", False)):
        return pd.DataFrame(columns=output_columns)
    fs = float(recording.sampling_frequency)
    bands = {name: tuple(edges) for name, edges in config["bands"].items()}
    segment_s = float(coherence_cfg.get("segment_s", config.get("welch_segment_s", 4.0)))
    overlap = float(coherence_cfg.get("overlap", 0.5))
    channel_count = int(coherence_cfg.get("channel_count", 32))
    max_pairs = int(coherence_cfg.get("max_pairs", 2000))
    min_window_s = max(segment_s, float(config.get("min_window_s", segment_s)))
    chunk_s = float(config.get("psd_chunk_s", 60.0))
    recording_id = recording_id or "recording"
    n_frames = recording.get_num_frames()

    all_ids = [str(item) for item in recording.channel_ids]
    indices = np.linspace(0, len(all_ids) - 1, min(channel_count, len(all_ids)), dtype=int)
    subset = sorted(set(int(i) for i in indices))
    subset_ids = [all_ids[i] for i in subset]
    recording_bad = bad_for_recording(bad_intervals, recording_id, channel_ids=tuple(subset_ids))
    events_for_rec = events
    if "recording_id" in events.columns and recording_id != "recording":
        matched_ev = events.loc[
            normalize_id_series(events["recording_id"]) == normalize_id_str(recording_id)
        ]
        if not matched_ev.empty:
            events_for_rec = matched_ev
    pairs = list(combinations(range(len(subset)), 2))
    if len(pairs) > max_pairs:
        raise ValueError(
            f"lfp coherence would need {len(pairs)} pairs; raise lfp.coherence.max_pairs "
            f"or lower channel_count (limit {max_pairs})"
        )

    # One frequency grid for the whole recording so spectra from different
    # windows can be summed.
    nperseg = max(16, int(round(segment_s * fs)))
    noverlap = int(round(np.clip(overlap, 0.0, 0.95) * nperseg))
    step = max(1, nperseg - noverlap)
    min_segments = int(coherence_cfg.get("min_segments", 5))

    rows: list[dict[str, Any]] = []
    for event in events_for_rec.itertuples(index=False):
        windows = valid_analysis_windows(
            float(event.start_s), float(event.stop_s), recording_bad, chunk_s, min_window_s
        )
        auto_sum: dict[int, np.ndarray] = {}
        cross_sum: dict[tuple[int, int], np.ndarray] = {}
        freqs: np.ndarray | None = None
        n_segments = 0
        for window_start, window_stop in windows:
            start_frame = max(0, int(round(window_start * fs)))
            stop_frame = min(n_frames, int(round(window_stop * fs)))
            window_frames = stop_frame - start_frame
            if window_frames < nperseg:
                continue
            window_segments = 1 + (window_frames - nperseg) // step
            traces = _get_traces(recording, start_frame, stop_frame)[:, subset]
            for channel_index in range(len(subset)):
                freqs, pxx = scipy_welch(
                    traces[:, channel_index], fs=fs, nperseg=nperseg, noverlap=noverlap
                )
                auto_sum[channel_index] = (
                    pxx * window_segments
                    if channel_index not in auto_sum
                    else auto_sum[channel_index] + pxx * window_segments
                )
            for a_idx, b_idx in pairs:
                _, pxy = scipy_csd(
                    traces[:, a_idx],
                    traces[:, b_idx],
                    fs=fs,
                    nperseg=nperseg,
                    noverlap=noverlap,
                )
                cross_sum[(a_idx, b_idx)] = (
                    pxy * window_segments
                    if (a_idx, b_idx) not in cross_sum
                    else cross_sum[(a_idx, b_idx)] + pxy * window_segments
                )
            n_segments += window_segments
        if freqs is None or n_segments <= 0:
            continue
        estimable = n_segments >= min_segments
        for a_idx, b_idx in pairs:
            if estimable:
                denominator = auto_sum[a_idx] * auto_sum[b_idx]
                with np.errstate(divide="ignore", invalid="ignore"):
                    coherence = np.where(
                        denominator > 0,
                        np.abs(cross_sum[(a_idx, b_idx)]) ** 2 / denominator,
                        np.nan,
                    )
            else:
                coherence = np.full(len(freqs), np.nan)
            for name, (low, high) in bands.items():
                mask = (freqs >= float(low)) & (freqs < float(high))
                rows.append(
                    {
                        "recording_id": recording_id,
                        "event_id": event.event_id,
                        "condition": event.condition,
                        "source": subset_ids[a_idx],
                        "target": subset_ids[b_idx],
                        "band": name,
                        "mean_coherence": (
                            float(np.mean(coherence[mask])) if mask.any() else np.nan
                        ),
                        "n_welch_segments": int(n_segments),
                        "estimable": bool(estimable),
                        "output_class": output_class,
                    }
                )
    return pd.DataFrame(rows, columns=output_columns)
