from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable

import numpy as np
import pandas as pd

# scipy is a hard dependency of this package (stats/interp are used across the
# pipeline); importing at module top makes a broken scipy fail loudly instead
# of silently degrading waveform interpolation to linear np.interp.
from scipy.interpolate import CubicSpline

from .clustering import (
    BIMODALITY_COEFFICIENT_REFERENCE,
    GateThresholds,
    PhenotypeScaler,
    add_scientific_gates,
    annotate_method_consensus,
    best_k1_null_bic,
    cluster_quality,
    confidence_threshold_for_method,
    fit_partition,
    leave_one_group_out_stability,
    modality_diagnostics_frame,
    partition_metrics,
    partition_subsample_stability,
    robustness_selection_key,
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


def extract_template_features(
    analyzer,
    *,
    waveform_upsample_factor: int = 10,
    fit_unit_ids: set[str] | None = None,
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
                "trough_to_peak_ms",
                "half_width_ms",
                "trough_to_peak_ms_upsampled",
                "negative_half_width_ms_upsampled",
                "peak_to_trough_ratio_upsampled",
                "repolarization_slope_per_ms",
                "waveform_valid",
                "waveform_metric_valid",
            ]
        )
    matrix = np.asarray(normalized_waveforms, dtype=float)
    valid = np.isfinite(matrix).all(axis=1) if len(matrix) else np.zeros(0, dtype=bool)
    fit = valid.copy()
    if fit_unit_ids is not None:
        fit &= np.isin(np.asarray(analyzer.unit_ids).astype(str), list(fit_unit_ids))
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
    aligned_parts = [part for part in aligned_parts
                     if part[1][0] <= grid[0] + 1e-9 and part[1][-1] >= grid[-1] - 1e-9]

    unit_keys = [unit_key for unit_key, _, _ in aligned_parts]
    curves = [
        np.interp(grid, times, values) for _, times, values in aligned_parts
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
    from sklearn.mixture import GaussianMixture

    pca_explained_variance = waveform_features.attrs.get(
        "waveform_pca_explained_variance",
        pd.DataFrame(
            columns=[
                "component",
                "explained_variance_fraction",
                "selected_for_default_clustering",
            ]
        ),
    )
    quality_columns = [
        column
        for column in (
            "unit_id",
            "quality_tier",
            "quality_tier_enhanced",
            "duplicate_candidate_exclude",
        )
        if column in quality_metrics.columns
    ]
    table = waveform_features.merge(
        quality_metrics[quality_columns], on="unit_id", how="left", validate="one_to_one"
    )
    table["unit_id"] = table["unit_id"].astype(str)
    fit_eligible_mask = waveform_eligible_mask(table, config)
    assignment_mask = waveform_assignment_mask(table, config)

    feature_sets = _feature_sets(table, config)
    if not feature_sets:
        raise ValueError("No configured waveform feature set is available")
    scaler_name = str(config.get("scaler", "robust")).lower()
    scaler_factory = partial(PhenotypeScaler, scaler_name)
    random_seed = int(config.get("random_seed", 0))
    max_clusters_requested = int(config.get("max_clusters", 6))
    covariance_types = [
        str(value) for value in config.get("gmm_covariance_types", ["full", "tied", "diag", "spherical"])
    ]
    stability_repeats = int(config.get("bootstrap_repeats", 100))
    minimum_assignment_probability = float(config.get("minimum_assignment_probability", 0.80))
    minimum_silhouette = float(config.get("minimum_silhouette", 0.25))
    minimum_bic_improvement = float(config.get("minimum_bic_improvement_vs_k1", 10.0))
    minimum_subsample_ari = float(config.get("minimum_subsample_ari", 0.80))
    minimum_group_stability_ari = float(config.get("minimum_leave_one_group_out_ari", 0.75))
    minimum_method_agreement_ari = float(config.get("minimum_method_agreement_ari", 0.75))
    require_method_consensus = bool(config.get("require_method_consensus", True))
    gate_thresholds = GateThresholds.from_config(config)
    # Resolve on the assignment-eligible rows only: those are the rows any
    # candidate fit can cluster, so "fully non-null" is judged where it is
    # actually used.
    (
        stability_group_column,
        stability_columns_skipped,
    ) = _resolve_stability_group_column(table.loc[fit_eligible_mask], config)

    cohorts = waveform_fit_cohorts(table, config)
    diagnostics: list[dict[str, Any]] = []
    sensitivity_parts: list[pd.DataFrame] = []
    fitted_models: dict[str, tuple[Any, Any, np.ndarray, pd.Index, np.ndarray, list[str]]] = {}
    candidate_partitions: dict[str, tuple[pd.Index, np.ndarray]] = {}

    configured_primary = str(config.get("primary_feature_set", next(iter(feature_sets))))
    primary_feature_order = [
        configured_primary,
        *[str(value) for value in config.get("primary_feature_set_fallbacks", [])],
        *feature_sets,
    ]
    primary_feature_order = list(
        dict.fromkeys(name for name in primary_feature_order if name in feature_sets)
    )

    for feature_set_name, feature_names in feature_sets.items():
        finite = np.isfinite(table[feature_names].to_numpy(float)).all(axis=1)
        for cohort_name, cohort_mask in cohorts.items():
            fit_mask = cohort_mask & finite & fit_eligible_mask
            fit_indices = table.index[fit_mask]
            if cohort_name == "strict":
                minimum_for_two = 2 * _minimum_cluster_size(len(fit_indices), config)
                if len(fit_indices) < minimum_for_two:
                    continue
            if not len(fit_indices):
                continue
            scaler = scaler_factory()
            feature_weights = waveform_feature_weights(feature_set_name, feature_names, config)
            fit_raw_values = table.loc[fit_indices, feature_names].to_numpy(float)
            fit_values = scaler.fit_transform(table.loc[fit_indices, feature_names]) * feature_weights
            fit_fold_transform = _scaling_fold_transform(scaler_factory, feature_weights)
            min_size = _minimum_cluster_size(len(fit_indices), config)
            max_clusters = min(
                max_clusters_requested,
                max(1, len(fit_indices) // max(1, min_size)),
            )
            fit_groups = (
                # The resolver guarantees full annotation on the eligible rows,
                # so no "missing_group" pseudo-group can be fabricated here.
                table.loc[fit_indices, stability_group_column].astype(str).to_numpy()
                if stability_group_column is not None
                else None
            )
            group_gate_applied = bool(fit_groups is not None and len(np.unique(fit_groups)) >= 2)
            # ``full`` is always fitted at k=1 even when the configured grid
            # excludes it: the one-cluster null must be able to express
            # correlated single continua, otherwise a diagonal-only grid can
            # "reject" k=1 on data that is one correlated cluster.
            grid_covariance_types = list(dict.fromkeys([*covariance_types, "full"]))
            for covariance_type in grid_covariance_types:
                component_sweep = (
                    range(1, max_clusters + 1)
                    if covariance_type in covariance_types
                    else range(1, 2)
                )
                for n_components in component_sweep:
                    model_id = f"gmm__{feature_set_name}__{cohort_name}__{covariance_type}__k{n_components}"
                    try:
                        model = GaussianMixture(
                            n_components=n_components,
                            covariance_type=covariance_type,
                            random_state=random_seed,
                            n_init=20,
                            reg_covar=float(config.get("gmm_reg_covar", 1e-6)),
                        ).fit(fit_values)
                        raw_labels = model.predict(fit_values)
                        probabilities = np.max(model.predict_proba(fit_values), axis=1)
                        partition_metrics = _partition_metrics(
                            fit_values,
                            raw_labels,
                            probabilities,
                            confidence_threshold=minimum_assignment_probability,
                            groups=fit_groups,
                        )
                        stability_mean = stability_p10 = np.nan
                        stability_successes = 0
                        if n_components > 1:
                            (
                                stability_mean,
                                stability_p10,
                                stability_successes,
                            ) = _partition_subsample_stability(
                                fit_values,
                                raw_labels,
                                method="gmm",
                                n_clusters=n_components,
                                repeats=stability_repeats,
                                seed=random_seed,
                                covariance_type=covariance_type,
                                min_cluster_size=min_size,
                                hdbscan_min_samples=int(
                                    config.get(
                                        "hdbscan_min_samples",
                                        max(2, min_size // 2),
                                    )
                                ),
                                raw_values=fit_raw_values,
                                fold_transform=fit_fold_transform,
                            )
                        leave_one_group_out_ari = (
                            _leave_one_group_out_stability(
                                fit_values,
                                raw_labels,
                                fit_groups,
                                method="gmm",
                                n_clusters=n_components,
                                seed=random_seed,
                                covariance_type=covariance_type,
                                min_cluster_size=min_size,
                                raw_values=fit_raw_values,
                                fold_transform=fit_fold_transform,
                            )
                            if n_components > 1 and group_gate_applied
                            else np.nan
                        )
                        diagnostics.append(
                            {
                                "model_id": model_id,
                                "method": "gmm",
                                "feature_set": feature_set_name,
                                "fit_cohort": cohort_name,
                                "n_fit_units": len(fit_indices),
                                "n_clusters": n_components,
                                "covariance_type": covariance_type,
                                "bic": float(model.bic(fit_values)),
                                "aic": float(model.aic(fit_values)),
                                "converged": bool(model.converged_),
                                "n_iterations": int(model.n_iter_),
                                "required_minimum_cluster_size": min_size,
                                "bootstrap_ari_mean": stability_mean,
                                "bootstrap_ari_p10": stability_p10,
                                "bootstrap_successes": stability_successes,
                                "subsample_ari_mean": stability_mean,
                                "subsample_ari_p10": stability_p10,
                                "leave_one_group_out_ari": leave_one_group_out_ari,
                                "stability_group_column": stability_group_column,
                                "n_stability_groups": (
                                    len(np.unique(fit_groups)) if fit_groups is not None else 0
                                ),
                                "group_gate_applied": group_gate_applied,
                                **partition_metrics,
                            }
                        )
                        fitted_models[model_id] = (
                            model,
                            scaler,
                            feature_weights,
                            fit_indices,
                            raw_labels,
                            feature_names,
                        )
                        candidate_partitions[model_id] = (
                            fit_indices,
                            raw_labels,
                        )
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        diagnostics.append(
                            {
                                "model_id": model_id,
                                "method": "gmm",
                                "feature_set": feature_set_name,
                                "fit_cohort": cohort_name,
                                "n_fit_units": len(fit_indices),
                                "n_clusters": n_components,
                                "covariance_type": covariance_type,
                                "converged": False,
                                "error": f"{type(exc).__name__}: {exc}",
                                "group_gate_applied": group_gate_applied,
                            }
                        )

    diagnostic_table = pd.DataFrame(diagnostics)
    primary_feature_set: str | None = None
    primary_fit_cohort: str | None = None
    if not diagnostic_table.empty:
        for cohort_name in ("strict", "all_curated", "high_confidence"):
            for feature_set_name in primary_feature_order:
                available = diagnostic_table.loc[
                    diagnostic_table["method"].eq("gmm")
                    & diagnostic_table["feature_set"].eq(feature_set_name)
                    & diagnostic_table["fit_cohort"].eq(cohort_name)
                    & diagnostic_table["converged"].fillna(False)
                    & diagnostic_table["n_clusters"].eq(1)
                ]
                if not available.empty:
                    primary_feature_set = feature_set_name
                    primary_fit_cohort = cohort_name
                    break
            if primary_feature_set is not None:
                break

    feature_manifest_rows: list[dict[str, Any]] = []
    interpolation_backend = (
        f"cubic_spline_{int(waveform_features.attrs.get('waveform_upsample_factor', 10))}x"
    )
    for feature_set_name, feature_names in feature_sets.items():
        for feature_name in feature_names:
            # Shared with the modality-diagnostics table so the two exports
            # cannot disagree about what a given feature is.
            feature_role = _feature_role(feature_name)
            feature_manifest_rows.append(
                {
                    "feature_set": feature_set_name,
                    "feature_name": feature_name,
                    "feature_role": feature_role,
                    # Every clustering feature is gain-invariant, including the
                    # spatial block: ``spatial_spread_um`` uses sum-normalized
                    # channel weights and ``footprint_channel_count_20pct``
                    # thresholds relative to the main-channel amplitude, so a
                    # global gain change cancels in both.
                    "gain_independent": True,
                    "interpolation_backend": interpolation_backend,
                    "raw_amplitude_excluded": True,
                    "configured_primary": feature_set_name == configured_primary,
                    "selected_primary_feature_set": (feature_set_name == primary_feature_set),
                    "block_weight": float(
                        waveform_feature_weights(feature_set_name, feature_names, config)[
                            feature_names.index(feature_name)
                        ]
                    ),
                }
            )
    feature_manifest = pd.DataFrame(feature_manifest_rows)

    if primary_feature_set is None or primary_fit_cohort is None:
        selected_feature_set = primary_feature_order[0]
        selected_features = feature_sets[selected_feature_set]
        valid_assignment = assignment_mask & np.isfinite(table[selected_features].to_numpy(float)).all(axis=1)
        synthetic_model_id = f"gmm__{selected_feature_set}__all_curated__full__k1_insufficient"
        synthetic = pd.DataFrame(
            [
                {
                    "model_id": synthetic_model_id,
                    "method": "gmm",
                    "feature_set": selected_feature_set,
                    "fit_cohort": "all_curated",
                    "n_fit_units": int(valid_assignment.sum()),
                    "n_clusters": 1,
                    "covariance_type": "full",
                    "converged": False,
                    "selected_primary": True,
                    "accepted": False,
                    "selection_reason": "insufficient_units_for_waveform_clustering",
                }
            ]
        )
        diagnostic_table = pd.concat([diagnostic_table, synthetic], ignore_index=True)
        table["waveform_cluster"] = pd.NA
        table["waveform_cluster_model"] = pd.NA
        table["waveform_cluster_probability"] = np.nan
        table["waveform_cluster_assignment_status"] = "not_in_assignment_tier"
        table["waveform_cluster_model_id"] = synthetic_model_id
        table.loc[valid_assignment, "waveform_cluster"] = "waveform_unresolved_insufficient_units"
        table.loc[valid_assignment, "waveform_cluster_model"] = "K1_not_fitted"
        table.loc[valid_assignment, "waveform_cluster_assignment_status"] = (
            "insufficient_units_for_clustering"
        )
        invalid_assignment = assignment_mask & ~valid_assignment
        table.loc[invalid_assignment, "waveform_cluster"] = "waveform_invalid"
        table.loc[invalid_assignment, "waveform_cluster_model"] = "not_fitted"
        table.loc[invalid_assignment, "waveform_cluster_assignment_status"] = (
            "invalid_morphology_not_clustered"
        )
        # The contract columns are not conditional on a model having been fitted:
        # a consumer reading this table sees ``waveform_unresolved_*`` labels and
        # must be told, on the same row, what those are not.
        table["waveform_phenotype_interpretation"] = WAVEFORM_PHENOTYPE_INTERPRETATION
        table["waveform_phenotype_interpretation_short"] = WAVEFORM_PHENOTYPE_INTERPRETATION_SHORT
        modality_diagnostics = waveform_feature_modality_diagnostics(
            table.loc[valid_assignment],
            selected_features,
            feature_set_name=selected_feature_set,
            fit_cohort="all_curated",
            model_id=synthetic_model_id,
            config=config,
        )
        selection_summary = pd.DataFrame(
            [
                {
                    "outcome": "insufficient_units",
                    "selection_reason": "insufficient_units_for_waveform_clustering",
                    "selected_model_id": synthetic_model_id,
                    "selected_method": "none",
                    "selected_k": 1,
                    "selected_feature_set": selected_feature_set,
                    "selected_fit_cohort": "all_curated",
                    "stability_group_column": stability_group_column,
                    "stability_group_column_skipped_missing_values": (
                        ";".join(stability_columns_skipped)
                    ),
                    "gate_statistics_scope": "in_sample_grid_maximum",
                    "n_candidates_evaluated": int(len(diagnostic_table)),
                    **_modality_selection_summary_fields(modality_diagnostics, config),
                }
            ]
        )
        return WaveformClusteringResult(
            assignments=table,
            centers=pd.DataFrame(),
            model_diagnostics=diagnostic_table,
            sensitivity_assignments=pd.DataFrame(
                columns=[
                    "model_id",
                    "unit_id",
                    "waveform_cluster",
                    "assignment_probability",
                    # Same contract columns as the populated table, so the
                    # parquet schema does not change with the outcome.
                    "waveform_phenotype_interpretation",
                    "waveform_phenotype_interpretation_short",
                ]
            ),
            feature_manifest=feature_manifest,
            pca_explained_variance=pca_explained_variance,
            selection_summary=selection_summary,
            feature_modality_diagnostics=modality_diagnostics,
        )

    primary_grid = (
        diagnostic_table["method"].eq("gmm")
        & diagnostic_table["feature_set"].eq(primary_feature_set)
        & diagnostic_table["fit_cohort"].eq(primary_fit_cohort)
        & diagnostic_table["converged"].fillna(False)
    )
    best_features = feature_sets[primary_feature_set]
    finite_primary = np.isfinite(table[best_features].to_numpy(float)).all(axis=1)
    alt_mask = cohorts[primary_fit_cohort] & finite_primary & fit_eligible_mask
    alt_indices = table.index[alt_mask]
    alt_scaler = scaler_factory()
    alt_weights = waveform_feature_weights(primary_feature_set, best_features, config)
    alt_raw_values = table.loc[alt_indices, best_features].to_numpy(float)
    alt_values = alt_scaler.fit_transform(table.loc[alt_indices, best_features]) * alt_weights
    alt_fold_transform = _scaling_fold_transform(scaler_factory, alt_weights)

    # The k=1 null is the BEST one-component model across covariance families
    # (always including ``full``), enforced by the shared engine primitive so
    # both phenotype views apply one contract. Comparing each family only
    # against its own k=1 lets a diagonal k=2 "beat" a diagonal k=1 on data
    # that a full-covariance single cluster explains better than either.
    # ``alt_values`` is exactly the primary grid's fit matrix (identical mask
    # and deterministic scaler), and k=1 GMM fits are deterministic, so this
    # reproduces the grid's own k=1 BICs and family choice.
    diagnostic_table["bic_improvement_vs_k1"] = np.nan
    diagnostic_table["null_bic"] = np.nan
    diagnostic_table["null_bic_covariance_type"] = pd.NA
    gmm_reg = float(config.get("gmm_reg_covar", 1e-6))
    for (fset_name, cohort_name), grp_idx in diagnostic_table.groupby(
        ["feature_set", "fit_cohort"], sort=False, observed=True
    ).groups.items():
        if fset_name == primary_feature_set and cohort_name == primary_fit_cohort:
            mat = alt_values
        else:
            f_cols = feature_sets.get(str(fset_name))
            c_mask = cohorts.get(str(cohort_name))
            if not f_cols or c_mask is None:
                continue
            finite_m = np.isfinite(table[f_cols].to_numpy(float)).all(axis=1)
            sub_mask = c_mask & finite_m & fit_eligible_mask
            sub_idx = table.index[sub_mask]
            if len(sub_idx) < 2:
                continue
            sub_scaler = scaler_factory()
            sub_weights = waveform_feature_weights(str(fset_name), f_cols, config)
            mat = sub_scaler.fit_transform(table.loc[sub_idx, f_cols]) * sub_weights
        n_bic, n_fam, _ = best_k1_null_bic(
            mat,
            covariance_types=covariance_types,
            seed=random_seed,
            gmm_reg_covar=gmm_reg,
            gmm_n_init=20,
        )
        if np.isfinite(n_bic):
            sub_target = (
                diagnostic_table.index.isin(grp_idx)
                & diagnostic_table["method"].eq("gmm")
                & diagnostic_table["bic"].notna()
            )
            diagnostic_table.loc[sub_target, "bic_improvement_vs_k1"] = (
                n_bic - diagnostic_table.loc[sub_target, "bic"]
            )
            diagnostic_table.loc[sub_target, "null_bic"] = n_bic
            diagnostic_table.loc[sub_target, "null_bic_covariance_type"] = n_fam

    diagnostic_table = add_scientific_gates(diagnostic_table, gate_thresholds)
    min_size = _minimum_cluster_size(len(alt_indices), config)
    max_alt_k = min(
        max_clusters_requested,
        max(1, len(alt_indices) // max(1, min_size)),
    )
    alt_groups = (
        table.loc[alt_indices, stability_group_column].astype(str).to_numpy()
        if stability_group_column is not None
        else None
    )
    alt_group_gate = bool(alt_groups is not None and len(np.unique(alt_groups)) >= 2)
    alternative_rows: list[dict[str, Any]] = []
    hdbscan_min_samples = int(config.get("hdbscan_min_samples", max(2, min_size // 2)))

    for method in ("kmeans", "ward"):
        for k in range(2, max_alt_k + 1):
            model_id = f"{method}__{primary_feature_set}__{primary_fit_cohort}__k{k}"
            labels, confidence = _fit_partition(
                alt_values,
                method=method,
                n_clusters=k,
                seed=random_seed,
                min_cluster_size=min_size,
                hdbscan_min_samples=hdbscan_min_samples,
            )
            (
                stability_mean,
                stability_p10,
                stability_successes,
            ) = _partition_subsample_stability(
                alt_values,
                labels,
                method=method,
                n_clusters=k,
                repeats=stability_repeats,
                seed=random_seed,
                min_cluster_size=min_size,
                hdbscan_min_samples=hdbscan_min_samples,
                raw_values=alt_raw_values,
                fold_transform=alt_fold_transform,
            )
            leave_one_group_out_ari = (
                _leave_one_group_out_stability(
                    alt_values,
                    labels,
                    alt_groups,
                    method=method,
                    n_clusters=k,
                    seed=random_seed,
                    min_cluster_size=min_size,
                    hdbscan_min_samples=hdbscan_min_samples,
                    raw_values=alt_raw_values,
                    fold_transform=alt_fold_transform,
                )
                if alt_group_gate
                else np.nan
            )
            alternative_rows.append(
                {
                    "model_id": model_id,
                    "method": method,
                    "feature_set": primary_feature_set,
                    "fit_cohort": primary_fit_cohort,
                    "n_fit_units": len(alt_indices),
                    "n_clusters": k,
                    "covariance_type": pd.NA,
                    "bic": np.nan,
                    "aic": np.nan,
                    "bic_improvement_vs_k1": np.nan,
                    "converged": True,
                    "required_minimum_cluster_size": min_size,
                    "bootstrap_ari_mean": stability_mean,
                    "bootstrap_ari_p10": stability_p10,
                    "bootstrap_successes": stability_successes,
                    "subsample_ari_mean": stability_mean,
                    "subsample_ari_p10": stability_p10,
                    "leave_one_group_out_ari": leave_one_group_out_ari,
                    "stability_group_column": stability_group_column,
                    "n_stability_groups": (len(np.unique(alt_groups)) if alt_groups is not None else 0),
                    "group_gate_applied": alt_group_gate,
                    # K-means/Ward confidences are remapped silhouettes, not
                    # posteriors; hold them to the silhouette gate instead of
                    # silently demanding silhouette >= 2*p - 1.
                    **_partition_metrics(
                        alt_values,
                        labels,
                        confidence,
                        confidence_threshold=confidence_threshold_for_method(
                            method,
                            minimum_assignment_probability=minimum_assignment_probability,
                            minimum_silhouette=minimum_silhouette,
                        ),
                        groups=alt_groups,
                    ),
                }
            )
            candidate_partitions[model_id] = (alt_indices, labels)
            canonical, _ = _canonicalize_labels(labels, table.loc[alt_indices])
            sensitivity_parts.append(
                pd.DataFrame(
                    {
                        "model_id": model_id,
                        "unit_id": table.loc[alt_indices, "unit_id"].to_numpy(),
                        "waveform_cluster": canonical,
                        "assignment_probability": confidence,
                    }
                )
            )

    if bool(config.get("run_hdbscan", True)) and len(alt_indices) >= 2 * min_size:
        for density_min_size in sorted({min_size, max(min_size + 1, 2 * min_size)}):
            model_id = f"hdbscan__{primary_feature_set}__{primary_fit_cohort}__min{density_min_size}"
            labels, confidence = _fit_partition(
                alt_values,
                method="hdbscan",
                n_clusters=None,
                seed=random_seed,
                min_cluster_size=density_min_size,
                hdbscan_min_samples=hdbscan_min_samples,
            )
            (
                stability_mean,
                stability_p10,
                stability_successes,
            ) = _partition_subsample_stability(
                alt_values,
                labels,
                method="hdbscan",
                n_clusters=None,
                repeats=stability_repeats,
                seed=random_seed,
                min_cluster_size=density_min_size,
                hdbscan_min_samples=hdbscan_min_samples,
                raw_values=alt_raw_values,
                fold_transform=alt_fold_transform,
            )
            leave_one_group_out_ari = (
                _leave_one_group_out_stability(
                    alt_values,
                    labels,
                    alt_groups,
                    method="hdbscan",
                    n_clusters=None,
                    seed=random_seed,
                    min_cluster_size=density_min_size,
                    hdbscan_min_samples=hdbscan_min_samples,
                    raw_values=alt_raw_values,
                    fold_transform=alt_fold_transform,
                )
                if alt_group_gate
                else np.nan
            )
            n_density_clusters = int(len(np.unique(labels[labels >= 0])))
            alternative_rows.append(
                {
                    "model_id": model_id,
                    "method": "hdbscan",
                    "feature_set": primary_feature_set,
                    "fit_cohort": primary_fit_cohort,
                    "n_fit_units": len(alt_indices),
                    "n_clusters": n_density_clusters,
                    "covariance_type": pd.NA,
                    "bic": np.nan,
                    "aic": np.nan,
                    "bic_improvement_vs_k1": np.nan,
                    "converged": True,
                    "required_minimum_cluster_size": density_min_size,
                    "bootstrap_ari_mean": stability_mean,
                    "bootstrap_ari_p10": stability_p10,
                    "bootstrap_successes": stability_successes,
                    "subsample_ari_mean": stability_mean,
                    "subsample_ari_p10": stability_p10,
                    "leave_one_group_out_ari": leave_one_group_out_ari,
                    "stability_group_column": stability_group_column,
                    "n_stability_groups": (len(np.unique(alt_groups)) if alt_groups is not None else 0),
                    "group_gate_applied": alt_group_gate,
                    **_partition_metrics(
                        alt_values,
                        labels,
                        confidence,
                        confidence_threshold=minimum_assignment_probability,
                        groups=alt_groups,
                    ),
                }
            )
            candidate_partitions[model_id] = (alt_indices, labels)
            canonical, _ = _canonicalize_labels(labels, table.loc[alt_indices])
            sensitivity_parts.append(
                pd.DataFrame(
                    {
                        "model_id": model_id,
                        "unit_id": table.loc[alt_indices, "unit_id"].to_numpy(),
                        "waveform_cluster": canonical,
                        "assignment_probability": confidence,
                    }
                )
            )

    if alternative_rows:
        alternatives = add_scientific_gates(pd.DataFrame(alternative_rows), gate_thresholds)
        diagnostic_table = pd.concat([diagnostic_table, alternatives], ignore_index=True, sort=False)

    # Consensus partners must be a different method on the same fitted rows
    # with the SAME realized number of clusters (a k=3 solution must not borrow
    # agreement from a k=2 partner).
    diagnostic_table = annotate_method_consensus(
        diagnostic_table,
        candidate_partitions,
        gate_thresholds,
        eligible_mask=(
            diagnostic_table["feature_set"].eq(primary_feature_set)
            & diagnostic_table["fit_cohort"].eq(primary_fit_cohort)
        ),
    )

    primary_grid = (
        diagnostic_table["method"].eq("gmm")
        & diagnostic_table["feature_set"].eq(primary_feature_set)
        & diagnostic_table["fit_cohort"].eq(primary_fit_cohort)
        & diagnostic_table["converged"].fillna(False)
    )
    accepted_primary = diagnostic_table.loc[
        primary_grid & diagnostic_table["n_clusters"].gt(1) & diagnostic_table["accepted"].fillna(False)
    ].copy()

    if accepted_primary.empty:
        null_candidates = diagnostic_table.loc[
            primary_grid & diagnostic_table["n_clusters"].eq(1)
        ].sort_values(["bic", "covariance_type"])
        best_row = null_candidates.iloc[0]
        gated_multi = diagnostic_table.loc[
            primary_grid
            & diagnostic_table["n_clusters"].gt(1)
            & diagnostic_table["accepted_without_method_consensus"].fillna(False)
        ]
        if not gated_multi.empty and require_method_consensus:
            # Distinguish an actually scored partner comparison that came in
            # below the ARI gate (real disagreement) from the fallback where
            # NO independent-method partner qualified for scoring at all
            # (its own gates failed): the latter says nothing about
            # agreement, and a same-k partner may even have agreed highly.
            partner_scored = (
                gated_multi["consensus_partner_status"]
                .eq("independent_partner_agreement_scored")
                .fillna(False)
                if "consensus_partner_status" in gated_multi
                else pd.Series(False, index=gated_multi.index)
            )
            selection_reason = (
                "single_waveform_continuum_independent_method_disagreement"
                if partner_scored.any()
                else (
                    "single_waveform_continuum_"
                    "no_qualified_independent_method_partner"
                )
            )
        else:
            selection_reason = (
                "single_waveform_continuum_no_multicluster_candidate_passed_all_gates"
            )
        selection_outcome = "single_waveform_continuum"
    else:
        best_index = max(
            accepted_primary.index,
            key=lambda index: robustness_selection_key(
                accepted_primary.loc[index], gate_thresholds
            ),
        )
        best_row = diagnostic_table.loc[best_index]
        selection_reason = "multicluster_gmm_passed_all_gates_and_independent_method_consensus"
        selection_outcome = "stable_multicluster_waveform_phenotype"

    best_model_id = str(best_row["model_id"])
    (
        best_model,
        best_scaler,
        best_weights,
        # The rows this model was actually fitted on. Kept (rather than
        # discarded) so the reported feature marginals describe the population
        # the selection saw, not the wider assignment cohort.
        best_fit_indices,
        best_fit_labels,
        best_features,
    ) = fitted_models[best_model_id]
    selected_k = int(best_row["n_clusters"])
    diagnostic_table["selected_primary"] = diagnostic_table["model_id"].eq(best_model_id)
    diagnostic_table["selection_reason"] = selection_reason
    diagnostic_table["delta_bic_within_primary_grid"] = np.nan
    same_grid = (
        diagnostic_table["method"].eq("gmm")
        & diagnostic_table["feature_set"].eq(primary_feature_set)
        & diagnostic_table["fit_cohort"].eq(primary_fit_cohort)
        & diagnostic_table["bic"].notna()
    )
    diagnostic_table.loc[same_grid, "delta_bic_within_primary_grid"] = diagnostic_table.loc[
        same_grid, "bic"
    ] - float(best_row["bic"])

    valid_assignment = assignment_mask & np.isfinite(table[best_features].to_numpy(float)).all(axis=1)
    valid_indices = table.index[valid_assignment]
    valid_values = best_scaler.transform(table.loc[valid_indices, best_features]) * best_weights
    raw_all = best_model.predict(valid_values)
    probabilities = np.max(best_model.predict_proba(valid_values), axis=1)
    _, mapping = _canonicalize_labels(best_fit_labels, table.loc[best_fit_indices])
    canonical_all = np.array([mapping.get(int(label), "waveform_unmapped") for label in raw_all])

    table["waveform_cluster"] = pd.NA
    table["waveform_cluster_model"] = pd.NA
    table["waveform_cluster_probability"] = np.nan
    table["waveform_cluster_assignment_status"] = "not_in_assignment_tier"
    table["waveform_cluster_model_id"] = best_model_id
    if selected_k == 1:
        table.loc[valid_indices, "waveform_cluster_model"] = "K1_null"
        table.loc[valid_indices, "waveform_cluster"] = "single_waveform_continuum"
        table.loc[valid_indices, "waveform_cluster_probability"] = 1.0
        table.loc[valid_indices, "waveform_cluster_assignment_status"] = "single_waveform_continuum"
    else:
        table.loc[valid_indices, "waveform_cluster_model"] = canonical_all
        table.loc[valid_indices, "waveform_cluster"] = canonical_all
        table.loc[valid_indices, "waveform_cluster_probability"] = probabilities
        confident = probabilities >= minimum_assignment_probability
        table.loc[valid_indices, "waveform_cluster_assignment_status"] = np.where(
            confident, "assigned", "ambiguous"
        )
        ambiguous_indices = valid_indices[~confident]
        table.loc[ambiguous_indices, "waveform_cluster"] = "waveform_ambiguous"

    invalid_assignment = assignment_mask & ~valid_assignment
    # Units whose scalar morphology is fine but whose template-PCA scores are
    # missing were not measured badly — their templates were unavailable. Give
    # them a distinct status instead of mislabeling them invalid morphology.
    pca_feature_names = [name for name in best_features if name.startswith("waveform_pc")]
    if pca_feature_names:
        morphology_names = [name for name in best_features if not name.startswith("waveform_pc")]
        morphology_ok = (
            np.isfinite(table[morphology_names].to_numpy(float)).all(axis=1)
            if morphology_names
            else pd.Series(True, index=table.index).to_numpy()
        )
        missing_pca = (
            invalid_assignment
            & morphology_ok
            & ~np.isfinite(table[pca_feature_names].to_numpy(float)).all(axis=1)
        )
        table.loc[missing_pca, "waveform_cluster"] = "waveform_missing_template_pca"
        table.loc[missing_pca, "waveform_cluster_model"] = "not_fitted"
        table.loc[missing_pca, "waveform_cluster_assignment_status"] = (
            "missing_template_pca_not_clustered"
        )
        invalid_assignment = invalid_assignment & ~missing_pca
    table.loc[invalid_assignment, "waveform_cluster"] = "waveform_invalid"
    table.loc[invalid_assignment, "waveform_cluster_model"] = "not_fitted"
    table.loc[invalid_assignment, "waveform_cluster_assignment_status"] = "invalid_morphology_not_clustered"
    # Interpretation contract on EVERY assignment row (see the module-level
    # constants for why the prohibitions are enumerated rather than summarized).
    table["waveform_phenotype_interpretation"] = WAVEFORM_PHENOTYPE_INTERPRETATION
    table["waveform_phenotype_interpretation_short"] = WAVEFORM_PHENOTYPE_INTERPRETATION_SHORT

    center_rows: list[dict[str, Any]] = []
    center_labels = ["single_waveform_continuum"] if selected_k == 1 else sorted(set(canonical_all))
    for canonical_label in center_labels:
        if selected_k == 1:
            members = table.loc[valid_indices]
        else:
            members = table.loc[
                valid_indices[table.loc[valid_indices, "waveform_cluster_model"].eq(canonical_label)]
            ]
        center_rows.append(
            {
                "waveform_cluster": canonical_label,
                "n_units": len(members),
                "n_strict": int((members["quality_tier"] == "SUA_strict").sum()),
                "n_lenient": int((members["quality_tier"] == "SUA_lenient").sum()),
                "n_ambiguous": int(members["waveform_cluster_assignment_status"].eq("ambiguous").sum()),
                **{f"median_{name}": float(members[name].median()) for name in best_features},
                "interpretation": (
                    "single_continuum_null"
                    if selected_k == 1
                    else "anonymous_extracellular_waveform_phenotype"
                ),
                "canonical_order": ("median_interpolated_trough_to_peak_then_half_width_narrow_to_broad"),
                "model_id": best_model_id,
            }
        )

    # Save every fitted GMM assignment for k/covariance/cohort sensitivity.
    for model_id, (
        model,
        scaler,
        weights,
        fit_indices,
        _,
        feature_names,
    ) in fitted_models.items():
        model_values = scaler.transform(table.loc[fit_indices, feature_names]) * weights
        raw = model.predict(model_values)
        canonical, _ = _canonicalize_labels(raw, table.loc[fit_indices])
        if int(model.n_components) == 1:
            canonical[:] = "single_waveform_continuum"
        sensitivity_parts.append(
            pd.DataFrame(
                {
                    "model_id": model_id,
                    "unit_id": table.loc[fit_indices, "unit_id"].to_numpy(),
                    "waveform_cluster": canonical,
                    "assignment_probability": np.max(model.predict_proba(model_values), axis=1),
                }
            )
        )

    sensitivity = (
        pd.concat(sensitivity_parts, ignore_index=True)
        if sensitivity_parts
        else pd.DataFrame(
            columns=[
                "model_id",
                "unit_id",
                "waveform_cluster",
                "assignment_probability",
                "waveform_phenotype_interpretation",
                "waveform_phenotype_interpretation_short",
            ]
        )
    )
    # The sensitivity export is the table most likely to be read in isolation
    # (someone checking "what would k=3 have looked like?") and the one where a
    # stray ``waveform_class_2`` is most likely to be mistaken for a cell type.
    # It carries the same contract as the assignments, never a weaker one.
    sensitivity["waveform_phenotype_interpretation"] = WAVEFORM_PHENOTYPE_INTERPRETATION
    sensitivity["waveform_phenotype_interpretation_short"] = WAVEFORM_PHENOTYPE_INTERPRETATION_SHORT

    # Report-only marginal modality for the feature set the selected model
    # (accepted multi-cluster OR the k=1 null) actually used, on that model's
    # own fit rows. See ``waveform_feature_modality_diagnostics``: these numbers
    # answer a figure-reading question and enter no gate above.
    modality_diagnostics = waveform_feature_modality_diagnostics(
        table.loc[best_fit_indices],
        best_features,
        feature_set_name=primary_feature_set,
        fit_cohort=primary_fit_cohort,
        model_id=best_model_id,
        config=config,
    )
    selection_summary = pd.DataFrame(
        [
            {
                "outcome": selection_outcome,
                "selection_reason": selection_reason,
                "selected_model_id": best_model_id,
                "selected_method": "gmm",
                "selected_k": selected_k,
                "selected_feature_set": primary_feature_set,
                "selected_fit_cohort": primary_fit_cohort,
                "n_fit_units": int(best_row["n_fit_units"]),
                "stability_group_column": stability_group_column,
                "stability_group_column_skipped_missing_values": (
                    ";".join(stability_columns_skipped)
                ),
                # Winner's-curse disclosure: gate statistics are in-sample and
                # the primary model is the maximum over this candidate grid,
                # so they are optimistic relative to held-out data.
                "gate_statistics_scope": "in_sample_grid_maximum",
                "n_candidates_evaluated": int(len(diagnostic_table)),
                "group_gate_applied": bool(best_row.get("group_gate_applied", False)),
                "silhouette": float(best_row.get("silhouette", np.nan)),
                "bic_improvement_vs_k1": float(best_row.get("bic_improvement_vs_k1", np.nan)),
                "subsample_ari_mean": float(best_row.get("subsample_ari_mean", np.nan)),
                "leave_one_group_out_ari": float(best_row.get("leave_one_group_out_ari", np.nan)),
                "method_agreement_ari": float(best_row.get("method_agreement_ari", np.nan)),
                "minimum_silhouette_required": minimum_silhouette,
                "minimum_bic_improvement_required": minimum_bic_improvement,
                "minimum_subsample_ari_required": minimum_subsample_ari,
                "minimum_leave_one_group_out_ari_required": (minimum_group_stability_ari),
                "minimum_method_agreement_ari_required": (minimum_method_agreement_ari),
                "method_consensus_required": require_method_consensus,
                # Modality context only. ``n_features_bc_above_reference``
                # hints at whether any single marginal looked bimodal; the
                # selection above was decided without reading it.
                **_modality_selection_summary_fields(modality_diagnostics, config),
            }
        ]
    )
    return WaveformClusteringResult(
        assignments=table,
        centers=pd.DataFrame(center_rows),
        model_diagnostics=diagnostic_table,
        sensitivity_assignments=sensitivity,
        feature_manifest=feature_manifest,
        pca_explained_variance=pca_explained_variance,
        selection_summary=selection_summary,
        feature_modality_diagnostics=modality_diagnostics,
    )


def cluster_waveform_features(
    waveform_features: pd.DataFrame,
    quality_metrics: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backward-compatible wrapper returning assignments and centers."""
    result = cluster_waveform_features_detailed(waveform_features, quality_metrics, config)
    return result.assignments, result.centers
