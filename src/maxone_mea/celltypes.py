from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd

# scipy is a hard dependency of this package (stats/interp are used across the
# pipeline); importing at module top makes a broken scipy fail loudly instead
# of silently degrading waveform interpolation to linear np.interp.
from scipy.interpolate import CubicSpline

from .clustering import (
    BIMODALITY_COEFFICIENT_REFERENCE,
    cluster_quality,
    fit_partition,
    leave_one_group_out_stability,
    modality_diagnostics_frame,
    partition_metrics,
    partition_subsample_stability,
)

# Backward-compatible aliases: the scientific primitives moved to the shared
# ``clustering`` engine (used by both the W and A views) but stay importable
# from here for existing callers and tests.
_cluster_quality = cluster_quality
_fit_partition = fit_partition
_partition_metrics = partition_metrics
_partition_subsample_stability = partition_subsample_stability
_leave_one_group_out_stability = leave_one_group_out_stability


#: Long-form interpretation contract carried on every exported W-view row.
#:
#: The W view fits ANONYMOUS morphology strata. Naming what the labels are not
#: matters more than naming what they are, because every misreading below is a
#: real one that extracellular waveform clusters have historically invited:
#:
#: - "narrow spike == fast-spiking (FS) interneuron" is an inference about
#:   intrinsic excitability measured with current injection, which no
#:   extracellular template can support;
#: - "narrow == inhibitory / broad == excitatory" fails in both directions
#:   (excitatory neurons with narrow spikes and inhibitory neurons with broad
#:   spikes are both well documented);
#: - transmitter identity (GABAergic vs glutamatergic vs modulatory) is a
#:   molecular fact and is simply not observable in a voltage template.
#:
#: The claim this view CAN make is narrow: units in different strata have
#: different extracellular waveform shapes, measured gain-independently. That
#: is the whole claim, and it is stated on every row rather than once in a
#: README, because a downstream consumer typically reads one parquet file and
#: never sees the prose that qualified it.
WAVEFORM_PHENOTYPE_INTERPRETATION = (
    "anonymous extracellular waveform morphology stratum only. NOT a "
    "fast-spiking (FS) vs regular-spiking (RS) label; NOT an "
    "excitatory vs inhibitory label; NOT transmitter identity "
    "(GABAergic/glutamatergic/modulatory); NOT an intrinsic "
    "current-injection phenotype. Labels are unnamed morphology strata whose "
    "cell-type meaning is undetermined without molecular, optotagged, or "
    "intracellular ground truth."
)

#: One-line form of the same contract, for tables where a paragraph per row is
#: impractical (the per-model sensitivity export has one row per unit per
#: candidate model). Same claim, same prohibitions, fewer bytes.
WAVEFORM_PHENOTYPE_INTERPRETATION_SHORT = (
    "anonymous waveform morphology stratum; not FS/RS, not excitatory/"
    "inhibitory, not transmitter identity, not intrinsic phenotype"
)


@dataclass
class WaveformClusteringResult:
    assignments: pd.DataFrame
    centers: pd.DataFrame
    model_diagnostics: pd.DataFrame
    sensitivity_assignments: pd.DataFrame
    feature_manifest: pd.DataFrame
    pca_explained_variance: pd.DataFrame
    selection_summary: pd.DataFrame
    # Report-only 1-D marginal modality statistics for the primary feature set.
    # Deliberately the LAST field so existing positional construction of the
    # first seven tables keeps working; both construction sites here are
    # keyword-based anyway.
    feature_modality_diagnostics: pd.DataFrame


def _canonical_waveform(
    waveform: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Return baseline-corrected/native and amplitude-normalized waveforms.

    Normalizing before shape-slope calculation prevents electrode distance,
    native gain, and SNR from being folded into a nominally shape-only feature.
    Genuine positive-first waveforms (positive extremum preceding the negative
    trough, or monophasic positive spikes where ``|min| < 0.25 * |max|``) are
    sign-flipped to the trough-first canonical orientation; trough-first
    biphasic spikes whose repolarization overshoot exceeds trough depth are NOT
    flipped upside down. The flip is returned as ``waveform_was_inverted``.
    """
    native = np.asarray(waveform, dtype=float).copy()
    baseline_n = max(1, min(5, len(native) // 5))
    native -= np.median(native[:baseline_n])
    if native.size == 0 or not np.isfinite(native).all():
        return native, np.full_like(native, np.nan), np.nan, False
    idx_min = int(np.argmin(native))
    idx_max = int(np.argmax(native))
    amp_min = abs(float(native[idx_min]))
    amp_max = abs(float(native[idx_max]))
    inverted = bool(amp_max > amp_min and (idx_max < idx_min or amp_min < 0.25 * amp_max))
    if inverted:
        native = -native
    trough_amplitude = float(abs(np.min(native)))
    if not np.isfinite(trough_amplitude) or trough_amplitude <= 0:
        return native, np.full_like(native, np.nan), np.nan, inverted
    return native, native / trough_amplitude, trough_amplitude, inverted


def _interpolated_waveform_shape_features(
    waveform: np.ndarray,
    sampling_rate_hz: float,
    upsample_factor: int = 10,
) -> dict[str, Any]:
    """Measure gain-independent morphology on a cubic-spline time grid.

    The native sample-grid measurements are retained as audit fields elsewhere.
    These interpolation-based values are the clustering features so recordings
    acquired at different AP sampling rates are compared on the same footing.
    """
    empty: dict[str, Any] = {
        "waveform_metric_valid": False,
        "waveform_metric_qc_reason": "empty_or_nonfinite_template",
        "trough_time_ms_upsampled": np.nan,
        "peak_time_ms_upsampled": np.nan,
        "trough_to_peak_ms_upsampled": np.nan,
        "negative_half_width_ms_upsampled": np.nan,
        "peak_to_trough_ratio_upsampled": np.nan,
        "repolarization_slope_normalized_per_ms": np.nan,
    }
    values = np.asarray(waveform, dtype=float)
    if (
        values.size < 5
        or not np.isfinite(values).all()
        or not np.isfinite(sampling_rate_hz)
        or sampling_rate_hz <= 0
        or upsample_factor < 2
    ):
        return empty

    time_ms = np.arange(values.size, dtype=float) * 1000.0 / sampling_rate_hz
    fine_time_ms = np.linspace(
        float(time_ms[0]),
        float(time_ms[-1]),
        (len(time_ms) - 1) * int(upsample_factor) + 1,
    )
    spline = CubicSpline(time_ms, values)
    fine_values = spline(fine_time_ms)

    reasons: list[str] = []
    edge_count = max(2, int(upsample_factor))
    trough_index = int(np.argmin(fine_values))
    if trough_index < edge_count or trough_index >= len(fine_values) - edge_count:
        reasons.append("trough_at_template_edge")

    post_trough = fine_values[trough_index:]
    peak_index = trough_index + int(np.argmax(post_trough))
    if peak_index <= trough_index:
        reasons.append("no_post_trough_peak")
    if peak_index >= len(fine_values) - edge_count:
        reasons.append("post_trough_peak_at_template_edge")

    # Only the pre-spike edge defines baseline. A broad after-potential at the
    # late edge must not compress peak/trough ratios or negative half-width.
    baseline_count = max(3, int(round(0.10 * len(fine_values))))
    baseline = float(np.median(fine_values[:baseline_count]))
    trough = float(fine_values[trough_index])
    peak = float(fine_values[peak_index])
    trough_depth = baseline - trough
    peak_height = peak - baseline
    if not np.isfinite(trough_depth) or trough_depth <= 0:
        reasons.append("no_negative_trough")
    if not np.isfinite(peak_height) or peak_height <= 0:
        reasons.append("no_positive_repolarization_peak")

    trough_to_peak_ms = float(fine_time_ms[peak_index] - fine_time_ms[trough_index])
    if not np.isfinite(trough_to_peak_ms) or trough_to_peak_ms <= 0:
        reasons.append("nonpositive_trough_to_peak")

    negative_half_width_ms = np.nan
    if trough_depth > 0:
        half_level = baseline - 0.5 * trough_depth
        left_candidates = np.flatnonzero(fine_values[:trough_index] >= half_level)
        right_candidates = np.flatnonzero(fine_values[trough_index + 1 :] >= half_level)
        if left_candidates.size and right_candidates.size:
            left_index = int(left_candidates[-1])
            right_index = int(trough_index + 1 + right_candidates[0])
            negative_half_width_ms = float(fine_time_ms[right_index] - fine_time_ms[left_index])
        else:
            reasons.append("half_width_crossing_missing")

    peak_to_trough_ratio = peak_height / trough_depth if trough_depth > 0 else np.nan
    if trough_depth > 0 and peak_index > trough_index:
        # Peak instantaneous rising repolarization rate normalized by trough depth:
        # strictly invariant to linear amplitude scaling yet geometrically distinct
        # from the secant identity (1 + peak_to_trough_ratio) / trough_to_peak_ms.
        rising_deriv = np.asarray(
            spline(fine_time_ms[trough_index : peak_index + 1], 1), dtype=float
        )
        max_rising_slope = float(np.max(rising_deriv)) if rising_deriv.size else np.nan
        normalized_slope = (
            max_rising_slope / trough_depth
            if np.isfinite(max_rising_slope) and max_rising_slope > 0
            else np.nan
        )
    else:
        normalized_slope = np.nan
    if not np.isfinite(peak_to_trough_ratio):
        reasons.append("nonfinite_peak_to_trough_ratio")
    if (
        not np.isfinite(negative_half_width_ms) or negative_half_width_ms <= 0
    ) and "half_width_crossing_missing" not in reasons:
        reasons.append("invalid_half_width")
    if not np.isfinite(normalized_slope):
        reasons.append("invalid_normalized_repolarization_slope")

    return {
        "waveform_metric_valid": not reasons,
        "waveform_metric_qc_reason": ("ok" if not reasons else ";".join(dict.fromkeys(reasons))),
        "trough_time_ms_upsampled": float(fine_time_ms[trough_index]),
        "peak_time_ms_upsampled": float(fine_time_ms[peak_index]),
        "trough_to_peak_ms_upsampled": trough_to_peak_ms,
        "negative_half_width_ms_upsampled": negative_half_width_ms,
        "peak_to_trough_ratio_upsampled": float(peak_to_trough_ratio),
        "repolarization_slope_normalized_per_ms": float(normalized_slope),
    }


def _waveform_shape_features(
    waveform: np.ndarray,
    sampling_rate_hz: float,
    upsample_factor: int = 10,
) -> dict[str, Any]:
    native, normalized, trough_amplitude, inverted = _canonical_waveform(waveform)
    interpolated = _interpolated_waveform_shape_features(native, sampling_rate_hz, upsample_factor)
    if not np.isfinite(normalized).any():
        return {
            "waveform_was_inverted": inverted,
            "trough_amplitude": trough_amplitude,
            "post_trough_peak": np.nan,
            "peak_to_peak_amplitude": np.nan,
            "trough_index": np.nan,
            "post_trough_peak_index": np.nan,
            "trough_to_peak_ms": np.nan,
            "half_width_ms": np.nan,
            "repolarization_slope_per_ms": np.nan,
            "repolarization_slope_native_per_ms": np.nan,
            "waveform_valid": False,
            **interpolated,
        }

    trough_index = int(np.argmin(normalized))
    trough = float(normalized[trough_index])
    post = normalized[trough_index:]
    peak_offset = int(np.argmax(post)) if len(post) else 0
    peak_index = trough_index + peak_offset
    samples_per_ms = sampling_rate_hz / 1000.0
    trough_to_peak_ms = (peak_index - trough_index) / samples_per_ms

    half_level = trough / 2.0
    left_candidates = np.flatnonzero(normalized[: trough_index + 1] >= half_level)
    right_candidates = np.flatnonzero(normalized[trough_index:] >= half_level)
    if len(left_candidates) and len(right_candidates):
        left = int(left_candidates[-1])
        right = trough_index + int(right_candidates[0])
        half_width_ms = (right - left) / samples_per_ms
    else:
        half_width_ms = np.nan

    native_trough = float(native[trough_index])
    native_peak = float(native[peak_index])
    native_slope = (native_peak - native_trough) / trough_to_peak_ms if trough_to_peak_ms > 0 else np.nan
    return {
        "waveform_was_inverted": inverted,
        "trough_amplitude": trough_amplitude,
        "post_trough_peak": native_peak,
        "peak_to_peak_amplitude": native_peak - native_trough,
        "trough_index": trough_index,
        "post_trough_peak_index": peak_index,
        "trough_to_peak_ms": trough_to_peak_ms,
        "half_width_ms": half_width_ms,
        "repolarization_slope_per_ms": interpolated["repolarization_slope_normalized_per_ms"],
        "repolarization_slope_native_per_ms": native_slope,
        "waveform_valid": bool(interpolated["waveform_metric_valid"]),
        **interpolated,
    }


def _pca_normalized_waveform(template_main_channel: np.ndarray) -> np.ndarray:
    """Baseline-corrected, gain-normalized waveform used as the PCA input.

    Dividing by the peak-to-peak amplitude keeps electrode distance and native
    gain out of a nominally shape-only feature block.
    """
    native, _, _, _ = _canonical_waveform(template_main_channel)
    pca_waveform = native - np.median(native[: max(1, min(5, len(native) // 5))])
    scale = float(np.ptp(pca_waveform))
    if np.isfinite(scale) and scale > 0:
        return pca_waveform / scale
    return np.full_like(pca_waveform, np.nan)


def extract_normalized_templates(analyzer) -> pd.DataFrame:
    """Export each unit's main-channel normalized template as a long table.

    ``cluster-waveforms-group`` needs the templates themselves, not the
    per-recording PCA scores, because PCA bases fitted on different recordings
    are not a shared feature space.
    """
    templates = analyzer.get_extension("templates").get_data()
    sampling_rate_hz = float(analyzer.sampling_frequency)
    rows: list[dict[str, Any]] = []
    for unit_index, unit_id in enumerate(analyzer.unit_ids):
        template = np.asarray(templates[unit_index], dtype=float)
        main_index = int(np.argmax(np.ptp(template, axis=0)))
        normalized = _pca_normalized_waveform(template[:, main_index])
        for sample_index, value in enumerate(normalized):
            rows.append(
                {
                    "unit_id": str(unit_id),
                    "sample_index": int(sample_index),
                    "time_ms": float(sample_index) / sampling_rate_hz * 1000.0,
                    "normalized_value": float(value),
                    "sampling_rate_hz": sampling_rate_hz,
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "unit_id",
            "sample_index",
            "time_ms",
            "normalized_value",
            "sampling_rate_hz",
        ],
    )


def waveform_eligible_mask(table: pd.DataFrame, config: dict) -> pd.Series:
    tiers = config.get("assignment_quality_tiers", ["SUA_strict", "SUA_lenient"])
    mask = table["quality_tier"].isin(tiers)
    if config.get("exclude_duplicate_candidates", False) and "duplicate_candidate_exclude" in table:
        mask &= ~table["duplicate_candidate_exclude"].fillna(False).astype(bool)
    if (
        config.get("exclude_positive_inverted_from_somatic_fit", False)
        and "waveform_was_inverted" in table
    ):
        mask &= ~table["waveform_was_inverted"].fillna(False).astype(bool)
    return mask


def waveform_assignment_mask(table: pd.DataFrame, config: dict) -> pd.Series:
    """Quality-tier mask for model prediction (includes duplicate candidates excluded from fit)."""
    tiers = config.get("assignment_quality_tiers", ["SUA_strict", "SUA_lenient"])
    return table["quality_tier"].isin(tiers)


def _subsample_trough_position(values: np.ndarray, coords: np.ndarray | None = None) -> float:
    """Parabolic sub-sample vertex refinement around discrete argmin for jitter-free alignment."""
    idx = int(np.argmin(values))
    if coords is None:
        base = float(idx)
        step_l = step_r = 1.0
    else:
        base = float(coords[idx])
        step_l = float(coords[idx] - coords[idx - 1]) if idx > 0 else 0.0
        step_r = float(coords[idx + 1] - coords[idx]) if idx + 1 < len(values) else 0.0
    if 0 < idx < len(values) - 1:
        y_l = float(values[idx - 1])
        y_0 = float(values[idx])
        y_r = float(values[idx + 1])
        denom = y_l - 2.0 * y_0 + y_r
        if np.isfinite(denom) and denom > 1e-12:
            delta = float(np.clip(0.5 * (y_l - y_r) / denom, -0.5, 0.5))
            scale = step_r if delta >= 0 else step_l
            return base + delta * scale
    return base


def waveform_fit_cohorts(table: pd.DataFrame, config: dict) -> dict[str, pd.Series]:
    assignment_tiers = config.get("assignment_quality_tiers", ["SUA_strict", "SUA_lenient"])
    cohorts = {
        "strict": table["quality_tier"].isin(config.get("primary_fit_quality_tiers", ["SUA_strict"])),
        "all_curated": table["quality_tier"].isin(config.get("fallback_fit_quality_tiers", assignment_tiers)),
    }
    if "quality_tier_enhanced" in table:
        cohorts["high_confidence"] = table["quality_tier_enhanced"].eq("SUA_high_confidence_sensitivity")
    return cohorts


def _raw_compartment_and_propagation_features(
    template: np.ndarray,
    channel_locations: np.ndarray,
    main_index: int,
    sampling_rate_hz: float,
    *,
    inverted: bool,
    half_width_ms: float,
) -> dict[str, Any]:
    """Extract pre-inversion HD-MEA polarity/compartment cues and axonal conduction speed."""
    raw_main = np.asarray(template[:, main_index], dtype=float).copy()
    baseline_n = max(1, min(5, len(raw_main) // 5))
    raw_main -= np.median(raw_main[:baseline_n])
    pre_pos_ratio = np.nan
    compartment = "somatic_negative_trough"
    if raw_main.size >= 5 and np.isfinite(raw_main).all():
        idx_min = int(np.argmin(raw_main))
        trough_mag = abs(float(raw_main[idx_min]))
        if trough_mag > 0:
            pre_seg = raw_main[:idx_min] if idx_min > 0 else np.empty(0, dtype=float)
            post_seg = raw_main[idx_min + 1 :] if idx_min + 1 < raw_main.size else np.empty(0, dtype=float)
            pre_pos = float(np.max(pre_seg)) if pre_seg.size else 0.0
            post_pos = float(np.max(post_seg)) if post_seg.size else 0.0
            pre_pos_ratio = max(0.0, pre_pos) / trough_mag
            post_pos_ratio = max(0.0, post_pos) / trough_mag
            if inverted:
                compartment = "positive_dominant_capacitive_or_return"
            elif (
                pre_pos_ratio >= 0.20
                and post_pos_ratio >= 0.15
                and np.isfinite(half_width_ms)
                and half_width_ms < 0.35
            ):
                compartment = "putative_axonal_triphasic"
    elif inverted:
        compartment = "positive_dominant_capacitive_or_return"

    # Multi-electrode axonal conduction velocity: OLS of distance_um vs trough latency_ms
    # across footprint channels with >= 20% main-channel PTP and >= 35 um spatial span.
    prop_velocity_m_s = np.nan
    prop_r2 = np.nan
    channel_ptp = np.ptp(template, axis=0)
    main_ptp = float(channel_ptp[main_index]) if channel_ptp.size else 0.0
    if (
        main_ptp > 0
        and sampling_rate_hz > 0
        and len(channel_locations) == template.shape[1]
        and template.shape[0] >= 5
    ):
        active_idx = np.flatnonzero(channel_ptp >= 0.20 * main_ptp)
        if active_idx.size >= 3:
            t_ms_coords = np.arange(template.shape[0], dtype=float) * 1000.0 / float(sampling_rate_hz)
            trough_times = []
            valid_chs = []
            for ch_i in active_idx:
                tr = np.asarray(template[:, ch_i], dtype=float)
                tr = tr - np.median(tr[:baseline_n])
                if np.isfinite(tr).all():
                    trough_times.append(_subsample_trough_position(tr, t_ms_coords))
                    valid_chs.append(int(ch_i))
            if len(valid_chs) >= 3:
                t_arr = np.asarray(trough_times, dtype=float)
                origin_pos = int(np.argmin(t_arr))
                origin_ch = valid_chs[origin_pos]
                lat_ms = t_arr - float(t_arr[origin_pos])
                pts = channel_locations[valid_chs]
                dist_um = np.linalg.norm(pts - channel_locations[origin_ch][None, :], axis=1)
                if float(np.max(dist_um)) >= 35.0 and float(np.max(lat_ms)) > 1e-3:
                    var_t = float(np.sum((lat_ms - np.mean(lat_ms)) ** 2))
                    var_d = float(np.sum((dist_um - np.mean(dist_um)) ** 2))
                    if var_t > 1e-12 and var_d > 1e-12:
                        cov_td = float(np.sum((lat_ms - np.mean(lat_ms)) * (dist_um - np.mean(dist_um))))
                        slope_um_per_ms = cov_td / var_t
                        r_val = cov_td / np.sqrt(var_t * var_d)
                        r2_val = float(r_val * r_val)
                        v_m_s = float(slope_um_per_ms / 1000.0)
                        if 0.05 <= v_m_s <= 5.0 and r2_val >= 0.60:
                            prop_velocity_m_s = v_m_s
                            prop_r2 = r2_val
    return {
        "pre_trough_positive_peak_ratio": float(pre_pos_ratio) if np.isfinite(pre_pos_ratio) else np.nan,
        "waveform_compartment_putative": compartment,
        "footprint_propagation_velocity_m_per_s": prop_velocity_m_s,
        "footprint_propagation_r2": prop_r2,
    }


def extract_template_features(
    analyzer,
    *,
    waveform_upsample_factor: int = 10,
    fit_unit_ids: set[str] | None = None,
    exclude_positive_inverted_from_pca_fit: bool = False,
) -> pd.DataFrame:
    """Extract shape, spatial-footprint, and normalized-waveform PCA features."""
    from sklearn.decomposition import PCA

    templates = analyzer.get_extension("templates").get_data()
    locations = analyzer.get_extension("unit_locations").get_data()
    channel_ids = np.asarray(analyzer.channel_ids)
    channel_locations = np.asarray(analyzer.get_channel_locations(), dtype=float)
    analyzer_rec = getattr(analyzer, "recording", None)
    has_scale = bool(
        getattr(analyzer, "return_in_uV", getattr(analyzer, "return_scaled", False))
        and (
            analyzer_rec is None
            or getattr(analyzer_rec, "has_scaleable_traces", lambda: True)()
        )
    )
    amplitude_unit = "uV" if has_scale else "adc_counts"
    rows: list[dict[str, Any]] = []
    normalized_waveforms: list[np.ndarray] = []
    for unit_index, unit_id in enumerate(analyzer.unit_ids):
        template = np.asarray(templates[unit_index], dtype=float)
        channel_ptp = np.ptp(template, axis=0)
        main_index = int(np.argmax(channel_ptp))
        native, _, _, inverted = _canonical_waveform(template[:, main_index])
        normalized_waveforms.append(_pca_normalized_waveform(template[:, main_index]))
        features = _waveform_shape_features(
            template[:, main_index],
            analyzer.sampling_frequency,
            upsample_factor=waveform_upsample_factor,
        )
        features["waveform_polarity"] = (
            "positive_first_inverted" if inverted else "negative_trough_first"
        )
        features.update(
            _raw_compartment_and_propagation_features(
                template,
                channel_locations,
                main_index,
                float(analyzer.sampling_frequency),
                inverted=inverted,
                half_width_ms=float(features.get("half_width_ms", np.nan)),
            )
        )

        distances = np.linalg.norm(channel_locations - channel_locations[main_index][None, :], axis=1)
        main_ptp = float(channel_ptp[main_index])
        spread_thresh = 0.10 * main_ptp
        weights = np.where(channel_ptp >= spread_thresh, np.maximum(channel_ptp, 0.0), 0.0)
        weight_sum = float(weights.sum())
        spatial_spread_um = (
            float(np.sqrt(np.sum(weights * distances**2) / weight_sum)) if weight_sum > 0 else np.nan
        )
        footprint_threshold = 0.2 * main_ptp
        footprint_channel_count_20pct = int(np.sum(channel_ptp >= footprint_threshold))
        rows.append(
            {
                "unit_id": str(unit_id),
                "main_channel_id": str(channel_ids[main_index]),
                "main_channel_x_um": float(channel_locations[main_index, 0]),
                "main_channel_y_um": float(channel_locations[main_index, 1]),
                "unit_x_um": float(locations[unit_index, 0]),
                "unit_y_um": float(locations[unit_index, 1]),
                "spatial_spread_um": spatial_spread_um,
                "footprint_channel_count_20pct": footprint_channel_count_20pct,
                "amplitude_unit": amplitude_unit,
                **features,
            }
        )

    if rows:
        result = pd.DataFrame(rows)
    else:
        result = pd.DataFrame(
            columns=[
                "unit_id",
                "main_channel_id",
                "main_channel_x_um",
                "main_channel_y_um",
                "unit_x_um",
                "unit_y_um",
                "spatial_spread_um",
                "footprint_channel_count_20pct",
                "amplitude_unit",
                "waveform_was_inverted",
                "trough_amplitude",
                "post_trough_peak",
                "peak_to_peak_amplitude",
                "trough_index",
                "post_trough_peak_index",
                "trough_to_peak_ms",
                "half_width_ms",
                "repolarization_slope_per_ms",
                "repolarization_slope_native_per_ms",
                "waveform_valid",
                "waveform_metric_valid",
                "waveform_metric_qc_reason",
                "trough_time_ms_upsampled",
                "peak_time_ms_upsampled",
                "trough_to_peak_ms_upsampled",
                "negative_half_width_ms_upsampled",
                "peak_to_trough_ratio_upsampled",
                "repolarization_slope_normalized_per_ms",
                "waveform_polarity",
                "pre_trough_positive_peak_ratio",
                "waveform_compartment_putative",
                "footprint_propagation_velocity_m_per_s",
                "footprint_propagation_r2",
            ]
        )
    matrix = np.asarray(normalized_waveforms, dtype=float)
    valid = np.isfinite(matrix).all(axis=1) if len(matrix) else np.zeros(0, dtype=bool)
    fit = valid.copy()
    if fit_unit_ids is not None:
        fit &= np.isin(np.asarray(analyzer.unit_ids).astype(str), list(fit_unit_ids))
    if (
        exclude_positive_inverted_from_pca_fit
        and "waveform_was_inverted" in result.columns
        and len(fit)
    ):
        not_inv = ~result["waveform_was_inverted"].fillna(False).to_numpy(bool)
        if int(np.count_nonzero(fit & not_inv)) >= 2:
            fit &= not_inv
    if "waveform_valid" in result.columns and len(fit):
        valid_wf = result["waveform_valid"].fillna(False).to_numpy(bool)
        if int(np.count_nonzero(fit & valid_wf)) >= 2:
            fit &= valid_wf
    max_components = min(5, max(0, int(fit.sum()) - 1), matrix.shape[1] if matrix.ndim == 2 else 0)
    for component in range(1, 6):
        result[f"waveform_pc{component}"] = np.nan
    pca_diagnostics = pd.DataFrame(
        columns=[
            "component",
            "explained_variance_fraction",
            "selected_for_default_clustering",
        ]
    )
    if max_components:
        # Align valid waveforms to their trough sample on the shared interior span before PCA,
        # preventing small spike-time jitter from masquerading as waveform morphology.
        n_samp = matrix.shape[1]
        sample_idx = np.arange(n_samp, dtype=float)
        valid_indices = np.flatnonzero(valid)
        troughs = np.array([_subsample_trough_position(matrix[i]) for i in valid_indices], dtype=float)
        fit_troughs = troughs[fit[valid_indices]]
        left_span = int(np.floor(np.min(fit_troughs))) if len(fit_troughs) else 0
        right_span = int(np.floor(np.min((n_samp - 1) - fit_troughs))) if len(fit_troughs) else 0
        if left_span + right_span >= 4:
            rel_grid = np.arange(-left_span, right_span + 1, dtype=float)
            aligned_valid = np.vstack(
                [
                    np.interp(rel_grid, sample_idx - float(troughs[pos]), matrix[i])
                    for pos, i in enumerate(valid_indices)
                ]
            )
            fit_in_valid = fit[valid_indices]
            use_components = min(max_components, aligned_valid.shape[1])
            pca = PCA(n_components=use_components, random_state=0)
            scores = pca.fit(aligned_valid[fit_in_valid]).transform(aligned_valid)
        else:
            use_components = max_components
            pca = PCA(n_components=use_components, random_state=0)
            scores = pca.fit(matrix[fit]).transform(matrix[valid])
        for component in range(use_components):
            result.loc[valid, f"waveform_pc{component + 1}"] = scores[:, component]
        pca_diagnostics = pd.DataFrame(
            {
                "component": np.arange(1, use_components + 1),
                "explained_variance_fraction": pca.explained_variance_ratio_,
                "n_pca_fit_units": int(fit.sum()),
                "selected_for_default_clustering": (np.arange(1, use_components + 1) <= 3),
            }
        )
    result.attrs["waveform_pca_explained_variance"] = pca_diagnostics
    result.attrs["waveform_upsample_factor"] = int(waveform_upsample_factor)
    return result


WAVEFORM_PCA_COLUMNS = [f"waveform_pc{component}" for component in range(1, 6)]


def pool_waveform_tables(
    tables: list[pd.DataFrame],
    fallback_recording_ids: list[str] | None = None,
    recordings: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Concatenate per-recording waveform tables into one keyed cohort."""
    if not tables:
        raise ValueError("At least one waveform table is required")
    fallback_recording_ids = fallback_recording_ids or [""] * len(tables)
    parts: list[pd.DataFrame] = []
    for index, table in enumerate(tables):
        current = table.copy()
        fallback_id = str(fallback_recording_ids[index])
        if "recording_id" in current and len(current):
            # Keep the table's own per-row recording ids. Rebadging every row
            # with iloc[0] (the old behavior) silently relabeled a
            # pre-concatenated multi-recording table as one recording; if a
            # scalar fallback id was supplied for such a table, the caller's
            # single-recording assumption is provably wrong, so fail loudly.
            current["recording_id"] = current["recording_id"].astype(str)
            distinct = current["recording_id"].unique()
            if fallback_id and len(distinct) > 1:
                raise ValueError(
                    "waveform table "
                    f"{index} contains {len(distinct)} distinct recording_ids "
                    f"({sorted(distinct)}) but a scalar fallback recording_id "
                    f"{fallback_id!r} was supplied; refusing to rebadge a "
                    "pre-concatenated table"
                )
        else:
            current["recording_id"] = fallback_id
        current["source_unit_id"] = current["unit_id"].astype(str)
        current["local_waveform_cluster"] = current.get(
            "waveform_cluster", pd.Series(pd.NA, index=current.index)
        )
        current["unit_id"] = (
            current["recording_id"].astype(str) + "::" + current["source_unit_id"].astype(str)
        )
        parts.append(current)
    combined = pd.concat(parts, ignore_index=True)
    if combined["unit_id"].duplicated().any():
        raise ValueError("recording_id/unit_id keys are not unique across waveform tables")
    if "quality_tier" not in combined:
        raise ValueError("Waveform tables must include quality_tier")
    if recordings is not None and not recordings.empty and "recording_id" in recordings.columns:
        meta_cols = [
            col
            for col in ("subject_id", "animal_id", "donor_id")
            if col in recordings.columns and col not in combined.columns
        ]
        if meta_cols:
            rec_meta = (
                recordings[["recording_id", *meta_cols]]
                .assign(recording_id=recordings["recording_id"].astype(str))
                .drop_duplicates("recording_id")
            )
            combined = combined.merge(rec_meta, on="recording_id", how="left", validate="many_to_one")
    return combined


def refit_pooled_waveform_pca(
    combined: pd.DataFrame,
    templates: pd.DataFrame | None,
    *,
    n_components: int = 5,
    fit_unit_ids: set[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refit one PCA basis on the pooled templates of every recording.

    The per-recording ``waveform_pc*`` columns come from PCA bases fitted
    separately per recording, so their axes may be rotated or sign-flipped
    relative to each other. Concatenating them would let identical waveform
    populations look like a recording-separated bimodality. When no templates
    are available the PCA block is dropped entirely so the caller falls back to
    the scalar morphology feature set rather than clustering incomparable axes.
    """
    from sklearn.decomposition import PCA

    combined = combined.copy()
    if fit_unit_ids is None and "quality_tier" in combined:
        eligible = waveform_eligible_mask(combined, {"exclude_duplicate_candidates": True})
        fit_unit_ids = set(combined.loc[eligible, "unit_id"].astype(str))
    diagnostics_columns = [
        "component",
        "explained_variance_fraction",
        "selected_for_default_clustering",
        "waveform_pca_basis",
    ]
    if templates is None or templates.empty:
        return (
            combined.drop(
                columns=[c for c in WAVEFORM_PCA_COLUMNS if c in combined.columns]
            ),
            pd.DataFrame(columns=diagnostics_columns),
        )

    templates = templates.copy()
    if "unit_key" not in templates:
        templates["unit_key"] = (
            templates["recording_id"].astype(str)
            + "::"
            + templates["unit_id"].astype(str)
        )
    wanted = set(combined["unit_id"].astype(str))
    templates = templates.loc[templates["unit_key"].isin(wanted)]
    if templates.empty:
        return (
            combined.drop(
                columns=[c for c in WAVEFORM_PCA_COLUMNS if c in combined.columns]
            ),
            pd.DataFrame(columns=diagnostics_columns),
        )

    # Partial template coverage would silently strip whole recordings out of the
    # PCA block (their units would look "invalid" downstream). If any recording
    # in the cohort has no templates at all, drop the PCA block for everyone and
    # let the caller fall back to scalar morphology instead.
    if "recording_id" in combined.columns and "recording_id" in templates.columns:
        fit_rows = combined if fit_unit_ids is None else combined.loc[combined["unit_id"].astype(str).isin(fit_unit_ids)]
        cohort_recordings = set(fit_rows["recording_id"].astype(str))
        template_recordings = set(templates["recording_id"].astype(str))
        uncovered = sorted(cohort_recordings - template_recordings)
        if uncovered:
            diagnostics = pd.DataFrame(columns=diagnostics_columns)
            diagnostics.attrs["waveform_pca_dropped_reason"] = (
                "incomplete_recording_coverage:" + ";".join(uncovered)
            )
            return (
                combined.drop(
                    columns=[c for c in WAVEFORM_PCA_COLUMNS if c in combined.columns]
                ),
                diagnostics,
            )

    # Align every template at its trough before regridding. Recordings may cut
    # their snippets with different pre-trough spans; without alignment the
    # pooled PC axes encode that timing offset as if it were a shape difference,
    # which is exactly the recording-separated artifact this refit exists to
    # avoid. The common grid covers the aligned span shared by every unit.
    aligned_parts: list[tuple[str, np.ndarray, np.ndarray]] = []
    for unit_key, part in templates.groupby("unit_key", observed=True):
        part = part.sort_values("time_ms")
        values = part["normalized_value"].to_numpy(float)
        times = part["time_ms"].to_numpy(float)
        if len(values) < 5 or not np.isfinite(values).all() or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            continue
        trough_time = _subsample_trough_position(values, times)
        aligned_parts.append((str(unit_key), times - trough_time, values))
    fit_parts = [part for part in aligned_parts if fit_unit_ids is None or part[0] in fit_unit_ids]
    if "waveform_valid" in combined.columns:
        valid_wf_ids = set(
            combined.loc[combined["waveform_valid"].fillna(False).astype(bool), "unit_id"].astype(str)
        )
        valid_fit_parts = [part for part in fit_parts if part[0] in valid_wf_ids]
        if len(valid_fit_parts) >= 2:
            fit_parts = valid_fit_parts
    if len(fit_parts) < 2:
        return (
            combined.drop(
                columns=[c for c in WAVEFORM_PCA_COLUMNS if c in combined.columns]
            ),
            pd.DataFrame(columns=diagnostics_columns),
        )
    grid_start = max(float(times[0]) for _, times, _ in fit_parts)
    grid_stop = min(float(times[-1]) for _, times, _ in fit_parts)
    finest_step = min(
        float(np.median(np.diff(times))) for _, times, _ in fit_parts
    )
    if (
        not np.isfinite(grid_start)
        or not np.isfinite(grid_stop)
        or not np.isfinite(finest_step)
        or finest_step <= 0
        or grid_stop - grid_start < 4 * finest_step
    ):
        return (
            combined.drop(
                columns=[c for c in WAVEFORM_PCA_COLUMNS if c in combined.columns]
            ),
            pd.DataFrame(columns=diagnostics_columns),
        )
    grid = np.arange(grid_start, grid_stop + 0.5 * finest_step, finest_step)
    grid = grid[grid <= grid_stop + 1e-9]
    grid_span = float(grid[-1] - grid[0])
    # Allow non-fit units whose aligned template covers >= 90% of the fit grid (e.g. 1-sample
    # jitter) to be projected with edge clamping rather than dropped as missing PCA.
    retained_parts: list[tuple[str, np.ndarray, np.ndarray]] = []
    for unit_key, times, values in aligned_parts:
        ov_lo = max(float(times[0]), float(grid[0]))
        ov_hi = min(float(times[-1]), float(grid[-1]))
        if grid_span > 0 and (ov_hi - ov_lo) >= 0.90 * grid_span - 1e-9:
            retained_parts.append((unit_key, times, values))
    aligned_parts = retained_parts

    unit_keys = [unit_key for unit_key, _, _ in aligned_parts]
    curves = [
        np.interp(grid, times, values, left=float(values[0]), right=float(values[-1]))
        for _, times, values in aligned_parts
    ]

    matrix = np.vstack(curves)
    fit_keys = {part[0] for part in fit_parts}
    fit = np.array([key in fit_keys for key in unit_keys])
    max_components = min(n_components, int(fit.sum()) - 1, matrix.shape[1])
    pca = PCA(n_components=max_components, random_state=0)
    scores = pca.fit(matrix[fit]).transform(matrix)
    score_frame = pd.DataFrame(
        scores[:, :max_components],
        columns=WAVEFORM_PCA_COLUMNS[:max_components],
        index=pd.Index(unit_keys, name="unit_id"),
    )
    for column in WAVEFORM_PCA_COLUMNS:
        combined[column] = np.nan
    aligned = score_frame.reindex(combined["unit_id"].astype(str))
    for column in WAVEFORM_PCA_COLUMNS[:max_components]:
        combined[column] = aligned[column].to_numpy()
    diagnostics = pd.DataFrame(
        {
            "component": np.arange(1, max_components + 1),
            "explained_variance_fraction": pca.explained_variance_ratio_,
            "selected_for_default_clustering": np.arange(1, max_components + 1) <= 3,
            "waveform_pca_basis": "pooled_refit",
            "waveform_pca_alignment": "trough_aligned",
            "n_pca_fit_units": int(fit.sum()),
        }
    )
    return combined, diagnostics


def _canonicalize_labels(
    raw_labels: np.ndarray, feature_table: pd.DataFrame
) -> tuple[np.ndarray, dict[int, str]]:
    """Order classes by median width so numeric labels are stable and interpretable."""
    label_table = feature_table.copy()
    label_table["_raw_label"] = raw_labels
    trough_to_peak_column = (
        "trough_to_peak_ms_upsampled" if "trough_to_peak_ms_upsampled" in label_table else "trough_to_peak_ms"
    )
    half_width_column = (
        "negative_half_width_ms_upsampled"
        if "negative_half_width_ms_upsampled" in label_table
        else "half_width_ms"
    )
    centers = (
        label_table.loc[label_table["_raw_label"] >= 0]
        .groupby("_raw_label", observed=True)
        .agg(
            _trough_to_peak_order=(trough_to_peak_column, "median"),
            _half_width_order=(half_width_column, "median"),
        )
        .reset_index()
        .sort_values(["_trough_to_peak_order", "_half_width_order", "_raw_label"])
    )
    mapping = {
        int(raw_label): f"waveform_class_{rank}"
        for rank, raw_label in enumerate(centers["_raw_label"].to_numpy())
    }
    canonical = np.asarray(
        [
            mapping.get(int(label), "waveform_noise") if label >= 0 else "waveform_noise"
            for label in raw_labels
        ],
        dtype=object,
    )
    return canonical, mapping


def _minimum_cluster_size(n_units: int, config: dict[str, Any]) -> int:
    absolute = int(config.get("min_units_per_candidate_cluster", 10))
    fraction = float(config.get("min_cluster_fraction", 0.05))
    return max(absolute, int(np.ceil(fraction * n_units)))


def waveform_feature_weights(
    feature_set_name: str,
    feature_names: list[str],
    config: dict[str, Any],
) -> np.ndarray:
    """Return optional block-balancing weights after per-feature scaling."""
    weights = np.ones(len(feature_names), dtype=float)
    blocks = (
        config.get("feature_set_blocks", {}).get(feature_set_name, {})
        if isinstance(config.get("feature_set_blocks", {}), dict)
        else {}
    )
    for block_columns in blocks.values():
        positions = [
            feature_names.index(str(column)) for column in block_columns if str(column) in feature_names
        ]
        if positions:
            weights[positions] = 1.0 / np.sqrt(len(positions))
    return weights


def _feature_role(feature_name: str) -> str:
    """Classify one clustering feature into its provenance block.

    Shared by the feature manifest and the modality-diagnostics table so the
    two exports cannot drift into disagreeing about what a feature is.
    """
    if feature_name.startswith("waveform_pc"):
        return "gain_normalized_template_pca"
    if feature_name in {"trough_to_peak_ms", "half_width_ms"}:
        return "native_grid_legacy_morphology"
    if feature_name in {"spatial_spread_um", "footprint_channel_count_20pct"}:
        return "hd_mea_spatial_sensitivity"
    return "interpolated_waveform_morphology"


#: Roles that count as a "scalar morphology feature" for modality reporting: a
#: directly measured shape quantity a reader can put on a histogram axis and
#: name (trough-to-peak in ms, half width in ms, ...). Template PCA scores are
#: projections onto a fitted basis and the spatial block describes footprint,
#: not spike shape; both still get reported rows, but neither is what "is the
#: trough-to-peak distribution bimodal?" is asking about.
SCALAR_MORPHOLOGY_FEATURE_ROLES = frozenset(
    {"interpolated_waveform_morphology", "native_grid_legacy_morphology"}
)

#: Plain-language framing carried on every modality-diagnostics row. Repeated
#: per row (not once in a README) for the same reason the phenotype contract is:
#: whoever opens this parquet to check a histogram is exactly the reader at risk
#: of promoting "BC = 0.61" into "there are two cell types".
MODALITY_DIAGNOSTIC_INTERPRETATION = (
    "REPORT-ONLY 1-D marginal statistic; it enters NO acceptance gate. Cluster "
    "structure in this view is decided multivariately against a k=1 GMM null "
    "(dBIC, silhouette, subsample and leave-one-group-out stability, "
    "independent-method consensus), which is a strictly stronger test than any "
    "single-marginal statistic: a real split can be invisible in every 1-D "
    "projection, and a 1-D histogram can look bimodal because of a covariate "
    "the multivariate model absorbs. A bimodality coefficient above the "
    f"reference {float(BIMODALITY_COEFFICIENT_REFERENCE):.4f} (5/9, the "
    "bimodality coefficient of a uniform distribution) is only a heuristic "
    "hint that this marginal MAY be non-unimodal -- it is not a hypothesis "
    "test, has no false-positive rate, and is not evidence for cell classes. "
    "Hartigan's dip is the actual test of unimodality; where dip_statistic is "
    "NaN, read modality_test_status before concluding anything."
)

#: Column order of ``feature_modality_diagnostics``, declared once so the empty
#: (reporting-disabled) frame and the populated frame are the same schema.
MODALITY_DIAGNOSTIC_COLUMNS = [
    "feature_set",
    "feature_name",
    "feature_role",
    "is_scalar_morphology_feature",
    "fit_cohort",
    "model_id",
    "n",
    "n_non_finite_dropped",
    "skewness",
    "excess_kurtosis",
    "bimodality_coefficient",
    "bimodality_coefficient_reference",
    "bimodality_coefficient_exceeds_reference",
    "dip_statistic",
    "dip_p_value",
    "modality_test_status",
    "used_in_acceptance_gate",
    "interpretation",
]


def waveform_feature_modality_diagnostics(
    fit_rows: pd.DataFrame,
    feature_names: list[str],
    *,
    feature_set_name: str,
    fit_cohort: str,
    model_id: str,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Report per-feature 1-D modality diagnostics for the primary feature set.

    ##########################################################################
    # THIS TABLE IS OUTPUT, NOT INPUT. Nothing here gates model acceptance.
    ##########################################################################

    Model selection in the W view is a multivariate k=1-null test: a candidate
    k>1 must beat the best cross-family one-component GMM by dBIC, clear
    separation/size/confidence gates, reproduce under subsampling and
    leave-one-recording-out refits, and agree with an independently fitted
    method. That chain is strictly stronger than a bimodality coefficient or a
    dip computed on one marginal, and the pipeline's answer to "how many
    waveform phenotypes are there?" comes from it alone.

    These numbers exist for a different question. A reader shown a
    trough-to-peak histogram will ask whether THAT marginal is unimodal, and
    the honest answer is a number rather than an eyeball on a figure. Wiring
    the number back into the k decision would swap a strong multivariate test
    for a weak univariate one, so it is never done; ``used_in_acceptance_gate``
    is stamped ``False`` on every row to make that machine-checkable.

    Statistics come from ``clustering.modality_diagnostics_frame`` (one shared
    implementation for the W and A views). The dip is NaN wherever the optional
    ``diptest`` package is absent, with ``modality_test_status`` naming why --
    never a hand-rolled approximation and never a silent zero.

    ``fit_rows`` must already be restricted to the rows the reported model was
    fitted on, so the marginals describe the population the selection actually
    saw rather than the whole assignment cohort.
    """
    # Reporting can be switched off for very large cohorts, but the schema is
    # unconditional: an empty table with the full column set beats a missing
    # file, and the selection summary records the disabled status so the gap is
    # never silent.
    if not bool(config.get("report_feature_modality_diagnostics", True)):
        return pd.DataFrame(columns=MODALITY_DIAGNOSTIC_COLUMNS)

    requested = [str(name) for name in feature_names]
    # Absent columns fail loudly inside the engine wrapper rather than being
    # skipped: a silently dropped feature would tell a reader the diagnostic
    # covered every feature the model clustered on when it did not.
    diagnostics = modality_diagnostics_frame(fit_rows, requested)
    if diagnostics.empty:
        return pd.DataFrame(columns=MODALITY_DIAGNOSTIC_COLUMNS)

    diagnostics = diagnostics.rename(columns={"feature": "feature_name"})
    diagnostics.insert(0, "feature_set", feature_set_name)
    roles = [_feature_role(str(name)) for name in diagnostics["feature_name"]]
    diagnostics.insert(2, "feature_role", roles)
    diagnostics.insert(
        3,
        "is_scalar_morphology_feature",
        [role in SCALAR_MORPHOLOGY_FEATURE_ROLES for role in roles],
    )
    diagnostics.insert(4, "fit_cohort", fit_cohort)
    diagnostics.insert(5, "model_id", model_id)
    diagnostics["used_in_acceptance_gate"] = False
    diagnostics["interpretation"] = MODALITY_DIAGNOSTIC_INTERPRETATION
    return diagnostics.loc[:, MODALITY_DIAGNOSTIC_COLUMNS]


def _count_features_bc_above_reference(diagnostics: pd.DataFrame) -> int:
    """Count scalar morphology marginals whose BC exceeded the 5/9 reference.

    A compact hint for the selection summary ("did ANY marginal even look
    bimodal?"). ``bimodality_coefficient_exceeds_reference`` is nullable (NA
    where BC was undefined), and NA is counted as "not above" rather than being
    propagated, because the summary reports a count of exceedances, not a
    tri-state. The undefined cases stay visible per feature in the diagnostics
    table via ``modality_test_status``.
    """
    if diagnostics.empty or "bimodality_coefficient_exceeds_reference" not in diagnostics:
        return 0
    scalar = diagnostics.loc[diagnostics["is_scalar_morphology_feature"].fillna(False).astype(bool)]
    return int(scalar["bimodality_coefficient_exceeds_reference"].eq(True).sum())


def _modality_selection_summary_fields(
    diagnostics: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Modality context for the one-row selection summary.

    The summary is the table a reader opens first, so it should answer "did any
    marginal even look bimodal?" without them having to join the per-feature
    diagnostics. It answers with a COUNT, not a verdict, and states its own
    gate role in ``modality_diagnostics_gate_role`` so the number can never be
    mistaken for part of the selection rule.

    ``modality_dip_test_status`` is carried up verbatim (deduplicated) because
    a NaN dip column means nothing until a reader knows whether the dip was
    tested and passed or never computed at all.
    """
    reporting_enabled = bool(config.get("report_feature_modality_diagnostics", True))
    statuses = (
        sorted({str(value) for value in diagnostics["modality_test_status"].dropna()})
        if "modality_test_status" in diagnostics and not diagnostics.empty
        else []
    )
    return {
        "n_scalar_morphology_features_assessed": int(
            diagnostics["is_scalar_morphology_feature"].fillna(False).astype(bool).sum()
        )
        if not diagnostics.empty
        else 0,
        "n_features_bc_above_reference": _count_features_bc_above_reference(diagnostics),
        "bimodality_coefficient_reference": float(BIMODALITY_COEFFICIENT_REFERENCE),
        "modality_dip_test_status": (
            ";".join(statuses)
            if statuses
            else ("no_features_assessed" if reporting_enabled else "reporting_disabled_by_config")
        ),
        # Machine-checkable statement that none of the above touched the
        # acceptance decision. Any future gate that reads a modality column
        # would make this row a lie, which is the point of stating it.
        "modality_diagnostics_gate_role": "report_only_never_gated",
    }


def _scaling_fold_transform(
    scaler_factory: Callable[[], Any],
    feature_weights: np.ndarray,
) -> Callable[[np.ndarray], np.ndarray]:
    """Build the per-fold scaling used by the stability audits."""

    def transform(raw: np.ndarray) -> np.ndarray:
        return scaler_factory().fit_transform(raw) * feature_weights

    return transform


def _resolve_stability_group_column(
    table: pd.DataFrame, config: dict[str, Any]
) -> tuple[str | None, list[str]]:
    """Pick the first FULLY annotated stability-group column.

    ``table`` must be restricted to the rows eligible for clustering. A
    partially populated column (e.g. 3 of 40 units annotated) is skipped
    rather than fillna'd, because a fabricated "missing" pseudo-group would
    nominally satisfy the >=2-groups gate and let leave-one-group-out and
    coverage gates pass against a group that does not exist. Returns
    ``(chosen_column_or_None, skipped_columns_with_missing_values)`` so the
    selection summary can disclose every skip.
    """
    configured = config.get(
        "stability_group_columns",
        ["animal_id", "subject_id", "donor_id", "recording_id"],
    )
    skipped: list[str] = []
    for column in configured:
        name = str(column)
        if name not in table or len(table) == 0:
            continue
        if not table[name].notna().any():
            continue
        if table[name].isna().any():
            skipped.append(name)
            continue
        return name, skipped
    return None, skipped


def _feature_sets(table: pd.DataFrame, config: dict[str, Any]) -> dict[str, list[str]]:
    configured = config.get("feature_sets")
    if configured:
        result = {str(name): [str(column) for column in columns] for name, columns in configured.items()}
    else:
        result = {"shape": [str(column) for column in config["features"]]}
    return {
        name: columns
        for name, columns in result.items()
        if columns and all(column in table.columns for column in columns)
    }


def cluster_waveform_features_detailed(
    waveform_features: pd.DataFrame,
    quality_metrics: pd.DataFrame,
    config: dict[str, Any],
) -> WaveformClusteringResult:
    """Fit anonymous waveform phenotypes with an explicit one-cluster null.

    A multi-cluster GMM is primary only when it passes model evidence,
    separation, size, confidence, perturbation stability, optional
    leave-one-recording/subject-out and coverage gates, and agreement with an
    independently fitted K-means, Ward, or HDBSCAN solution. Otherwise the
    valid waveforms remain a single continuum.
    """
    from ._waveform_clustering import cluster_waveform_features_detailed_impl

    return cluster_waveform_features_detailed_impl(waveform_features, quality_metrics, config)


def cluster_waveform_features(
    waveform_features: pd.DataFrame,
    quality_metrics: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backward-compatible wrapper returning assignments and centers."""
    result = cluster_waveform_features_detailed(waveform_features, quality_metrics, config)
    return result.assignments, result.centers
