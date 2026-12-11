from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.special import digamma
from scipy.stats import f as f_dist


PATTERN_LABELS = {
    "treatment_suppressed_recovered": "Treatment↓ / returned near baseline",
    "treatment_suppressed_partial_recovery": "Treatment↓ / partial or overshoot recovery",
    "treatment_suppressed_persistent": "Treatment↓ / persistent vs baseline",
    "stable_mixed": "Stable / mixed",
    "treatment_activated_reversed": "Treatment↑ / returned near baseline",
    "treatment_activated_partial_reversal": "Treatment↑ / partial or overshoot reversal",
    "treatment_activated_persistent": "Treatment↑ / persistent vs baseline",
    "recovery_recruited": "Recovery recruitment",
    "recovery_suppressed": "Recovery suppression",
    "baseline_silent": "Baseline-silent / no supported recruitment",
    "baseline_silent_treatment_recruited": "Baseline-silent / treatment recruited",
    "uncertain_response": "Threshold crossed but uncertainty includes no change",
    "insufficient_data": "Insufficient phase spike count",
}

PATTERN_ORDER = list(PATTERN_LABELS)


def _posterior_log2_rate_ratio(
    reference_counts: np.ndarray,
    reference_duration_s: np.ndarray,
    comparison_counts: np.ndarray,
    comparison_duration_s: np.ndarray,
    credible_interval_level: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Jeffreys-prior Gamma-Poisson log2 rate-ratio posterior mean and F-distribution CI."""
    reference_shape = np.asarray(reference_counts, dtype=float) + 0.5
    comparison_shape = np.asarray(comparison_counts, dtype=float) + 0.5
    reference_duration = np.asarray(reference_duration_s, dtype=float)
    comparison_duration = np.asarray(comparison_duration_s, dtype=float)
    log2 = np.log(2.0)
    valid = (
        np.isfinite(reference_duration)
        & np.isfinite(comparison_duration)
        & (reference_duration > 0)
        & (comparison_duration > 0)
    )
    mean = np.full(len(reference_shape), np.nan)
    low = np.full(len(reference_shape), np.nan)
    high = np.full(len(reference_shape), np.nan)
    if np.any(valid):
        a_ref = reference_shape[valid]
        a_cmp = comparison_shape[valid]
        t_ref = reference_duration[valid]
        t_cmp = comparison_duration[valid]
        mean[valid] = (
            digamma(a_cmp) - np.log(t_cmp) - digamma(a_ref) + np.log(t_ref)
        ) / log2
        alpha = 1.0 - float(credible_interval_level)
        # Under independent Gamma(a_cmp, rate=t_cmp) and Gamma(a_ref, rate=t_ref),
        # lambda_cmp / lambda_ref ~ ((a_cmp / t_cmp) / (a_ref / t_ref)) * F(2*a_cmp, 2*a_ref).
        scale_ratio = (a_cmp / t_cmp) / (a_ref / t_ref)
        low[valid] = np.log2(scale_ratio * f_dist.ppf(alpha / 2.0, 2.0 * a_cmp, 2.0 * a_ref))
        high[valid] = np.log2(scale_ratio * f_dist.ppf(1.0 - alpha / 2.0, 2.0 * a_cmp, 2.0 * a_ref))
    return mean, low, high


def classify_activity_patterns(
    features: pd.DataFrame,
    assignments: pd.DataFrame,
    events: pd.DataFrame,
    *,
    baseline_phase: str,
    treatment_phase: str,
    recovery_phase: str,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Classify response patterns with explicit baseline and uncertainty checks.

    ``unit_id`` is only unique within a recording. When a ``recording_id``
    column is present it joins every groupby/merge key and is carried through
    the output; a multi-recording table whose partner table lacks
    ``recording_id`` fails loudly instead of silently pooling different
    neurons that share a bare ``unit_id``.
    """
    features = features.copy()
    assignments = assignments.copy()
    features["unit_id"] = features["unit_id"].astype(str)
    assignments["unit_id"] = assignments["unit_id"].astype(str)
    features_has_recording = "recording_id" in features.columns
    assignments_has_recording = "recording_id" in assignments.columns
    if features_has_recording:
        features["recording_id"] = features["recording_id"].astype(str)
    if assignments_has_recording:
        assignments["recording_id"] = assignments["recording_id"].astype(str)
    if features_has_recording and assignments_has_recording:
        key_columns = ["recording_id", "unit_id"]
    else:
        key_columns = ["unit_id"]
        n_recordings = max(
            features["recording_id"].nunique() if features_has_recording else 0,
            (
                assignments["recording_id"].nunique()
                if assignments_has_recording
                else 0
            ),
        )
        if n_recordings > 1:
            raise ValueError(
                "features/assignments tables span "
                f"{n_recordings} recording_ids but the partner table lacks a "
                "recording_id column; keying on bare unit_id would silently "
                "pool different neurons across recordings"
            )
    optional_cols = [
        col
        for col in ("waveform_cluster", "cluster_label", "quality_tier")
        if col in assignments.columns
    ]
    assignment_columns = key_columns + optional_cols
    merged_base = features.merge(
        assignments[assignment_columns],
        on=key_columns,
        how="inner",
        validate="many_to_one",
    )
    events_norm = events.copy()
    if "phase" not in events_norm.columns:
        if "condition" in events_norm.columns:
            events_norm["phase"] = events_norm["condition"].astype(str)
        else:
            raise ValueError("events table must contain 'phase' or 'condition'")
    events_norm["event_id"] = events_norm["event_id"].astype(str)
    merged_base = merged_base.copy()
    merged_base["event_id"] = merged_base["event_id"].astype(str)
    if "recording_id" in merged_base.columns and "recording_id" in events_norm.columns:
        phase_lookup = (
            events_norm[["recording_id", "event_id", "phase"]]
            .assign(recording_id=events_norm["recording_id"].astype(str))
            .drop_duplicates(["recording_id", "event_id"])
            .rename(columns={"phase": "_event_phase"})
        )
        table = merged_base.merge(
            phase_lookup,
            on=["recording_id", "event_id"],
            how="left",
            validate="many_to_one",
        )
    else:
        phase_lookup = (
            events_norm[["event_id", "phase"]]
            .drop_duplicates("event_id")
            .rename(columns={"phase": "_event_phase"})
        )
        table = merged_base.merge(
            phase_lookup, on="event_id", how="left", validate="many_to_one"
        )
    if "phase" in table.columns:
        table["phase"] = table["phase"].where(table["phase"].notna(), table["_event_phase"])
        table = table.drop(columns=["_event_phase"])
    else:
        table = table.rename(columns={"_event_phase": "phase"})
    phase_rates = (
        table.groupby(key_columns + ["phase"], observed=True)
        .agg(
            n_spikes=("n_spikes", "sum"),
            valid_duration_s=("valid_duration_s", "sum"),
        )
        .reset_index()
    )
    phase_rates["firing_rate_hz"] = np.divide(
        phase_rates["n_spikes"],
        phase_rates["valid_duration_s"],
        out=np.full(len(phase_rates), np.nan),
        where=phase_rates["valid_duration_s"].to_numpy(float) > 0,
    )

    result = assignments[assignment_columns].copy()
    if "recording_id" not in result.columns and features_has_recording:
        # Single recording (multi-recording without shared keys raised above):
        # carry the identifier through the output.
        rec_val = features["recording_id"].iloc[0] if not features.empty else pd.Series(dtype="object")
        result.insert(0, "recording_id", rec_val)
    rate_floor_hz = float(config.get("rate_floor_hz", 0.001))
    role_map = (
        (baseline_phase, "baseline"),
        (treatment_phase, "treatment"),
        (recovery_phase, "recovery"),
    )
    for phase, short in role_map:
        current = phase_rates.loc[
            phase_rates["phase"] == phase,
            key_columns + ["firing_rate_hz", "n_spikes", "valid_duration_s"],
        ].rename(
            columns={
                "firing_rate_hz": f"{short}_rate_hz",
                "n_spikes": f"{short}_n_spikes",
                "valid_duration_s": f"{short}_valid_duration_s",
            }
        )
        result = result.merge(
            current, on=key_columns, how="left", validate="many_to_one"
        )
        obs_dur = pd.to_numeric(result[f"{short}_valid_duration_s"], errors="coerce")
        raw_n = pd.to_numeric(result[f"{short}_n_spikes"], errors="coerce")
        if obs_dur.notna().all():
            result[f"{short}_n_spikes"] = raw_n.fillna(0).astype(int)
        else:
            result[f"{short}_n_spikes"] = np.where(obs_dur.notna(), raw_n.fillna(0.0), np.nan)
        raw_rate = pd.to_numeric(result[f"{short}_rate_hz"], errors="coerce")
        result[f"{short}_regularized_rate_hz"] = np.where(
            obs_dur.notna() & (obs_dur > 0.0) & raw_rate.notna(),
            raw_rate + rate_floor_hz,
            np.nan,
        )

    comparisons = (
        ("baseline", "treatment", "treatment_vs_baseline"),
        ("treatment", "recovery", "recovery_vs_treatment"),
        ("baseline", "recovery", "recovery_vs_baseline"),
    )
    credible_level = float(config.get("credible_interval_level", 0.95))
    for reference, comparison, name in comparisons:
        result[f"{name}_log2fc"] = np.log2(
            result[f"{comparison}_regularized_rate_hz"]
            / result[f"{reference}_regularized_rate_hz"]
        )
        mean, low, high = _posterior_log2_rate_ratio(
            np.nan_to_num(result[f"{reference}_n_spikes"].to_numpy(float), nan=0.0),
            result[f"{reference}_valid_duration_s"].to_numpy(float),
            np.nan_to_num(result[f"{comparison}_n_spikes"].to_numpy(float), nan=0.0),
            result[f"{comparison}_valid_duration_s"].to_numpy(float),
            credible_level,
        )
        result[f"{name}_posterior_mean_log2fc"] = mean
        result[f"{name}_credible_low_log2fc"] = low
        result[f"{name}_credible_high_log2fc"] = high

    threshold = float(config.get("response_threshold_abs_log2fc", 0.5))
    recovery_tolerance = float(
        config.get("recovery_tolerance_abs_log2fc", threshold)
    )
    require_credible = bool(config.get("require_credible_direction", True))
    treatment = result["treatment_vs_baseline_log2fc"]
    recovery_vs_treatment = result["recovery_vs_treatment_log2fc"]
    recovery_vs_baseline = result["recovery_vs_baseline_log2fc"]
    treatment_supported_down = (
        result["treatment_vs_baseline_credible_high_log2fc"] < 0
    )
    treatment_supported_up = (
        result["treatment_vs_baseline_credible_low_log2fc"] > 0
    )
    recovery_supported_down = (
        result["recovery_vs_baseline_credible_high_log2fc"] < 0
    )
    recovery_supported_up = (
        result["recovery_vs_baseline_credible_low_log2fc"] > 0
    )
    if not require_credible:
        treatment_supported_down = pd.Series(True, index=result.index)
        treatment_supported_up = pd.Series(True, index=result.index)
        recovery_supported_down = pd.Series(True, index=result.index)
        recovery_supported_up = pd.Series(True, index=result.index)

    pattern = np.full(len(result), "stable_mixed", dtype=object)
    baseline_silent = result["baseline_n_spikes"] <= int(
        config.get("baseline_silent_spike_max", 4)
    )
    insufficient = (
        result[
            ["baseline_n_spikes", "treatment_n_spikes", "recovery_n_spikes"]
        ].sum(axis=1)
        < int(config.get("minimum_total_phase_spikes", 15))
    ) | result[
        [
            "baseline_valid_duration_s",
            "treatment_valid_duration_s",
            "recovery_valid_duration_s",
        ]
    ].isna().any(axis=1) | (
        result[
            [
                "baseline_valid_duration_s",
                "treatment_valid_duration_s",
                "recovery_valid_duration_s",
            ]
        ]
        <= 0
    ).any(axis=1)

    treatment_down = (treatment <= -threshold) & treatment_supported_down
    treatment_up = (treatment >= threshold) & treatment_supported_up
    treatment_stable = treatment.abs() < threshold
    threshold_crossed_unsupported = (
        ((treatment <= -threshold) & ~treatment_supported_down)
        | ((treatment >= threshold) & ~treatment_supported_up)
        | (treatment_stable & (recovery_vs_baseline >= threshold) & ~recovery_supported_up)
        | (treatment_stable & (recovery_vs_baseline <= -threshold) & ~recovery_supported_down)
    )
    recovered_near_baseline = recovery_vs_baseline.abs() <= recovery_tolerance

    pattern[
        treatment_down & recovered_near_baseline
    ] = "treatment_suppressed_recovered"
    pattern[
        treatment_down
        & (recovery_vs_baseline < -recovery_tolerance)
        & recovery_supported_down
    ] = "treatment_suppressed_persistent"
    pattern[
        treatment_down
        & ~recovered_near_baseline
        & ~(
            (recovery_vs_baseline < -recovery_tolerance)
            & recovery_supported_down
        )
    ] = "treatment_suppressed_partial_recovery"

    pattern[
        treatment_up & recovered_near_baseline
    ] = "treatment_activated_reversed"
    pattern[
        treatment_up
        & (recovery_vs_baseline > recovery_tolerance)
        & recovery_supported_up
    ] = "treatment_activated_persistent"
    pattern[
        treatment_up
        & ~recovered_near_baseline
        & ~(
            (recovery_vs_baseline > recovery_tolerance)
            & recovery_supported_up
        )
    ] = "treatment_activated_partial_reversal"

    pattern[
        treatment_stable
        & (recovery_vs_baseline >= threshold)
        & recovery_supported_up
    ] = "recovery_recruited"
    pattern[
        treatment_stable
        & (recovery_vs_baseline <= -threshold)
        & recovery_supported_down
    ] = "recovery_suppressed"

    pattern[threshold_crossed_unsupported] = "uncertain_response"
    recruited_from_silent = (
        baseline_silent
        & (treatment >= threshold)
        & treatment_supported_up
    )
    credibly_suppressed = treatment_down | (
        treatment_stable & (recovery_vs_baseline <= -threshold) & recovery_supported_down
    )
    pattern[
        baseline_silent
        & (pattern != "recovery_recruited")
        & ~credibly_suppressed
    ] = "baseline_silent"
    pattern[recruited_from_silent] = "baseline_silent_treatment_recruited"
    pattern[insufficient] = "insufficient_data"

    result["activity_pattern"] = pattern
    result["activity_pattern_label"] = result["activity_pattern"].map(PATTERN_LABELS)
    result["response_threshold_abs_log2fc"] = threshold
    result["response_threshold_fold"] = 2**threshold
    result["recovery_tolerance_abs_log2fc"] = recovery_tolerance
    result["rate_floor_hz"] = rate_floor_hz
    result["credible_interval_level"] = credible_level
    result["credible_direction_required"] = require_credible
    result["baseline_silent"] = baseline_silent
    result["insufficient_data"] = insufficient
    result["recovery_vs_treatment_direction"] = np.select(
        [
            recovery_vs_treatment <= -threshold,
            recovery_vs_treatment >= threshold,
        ],
        ["down", "up"],
        default="stable",
    )
    return result


def activity_pattern_sensitivity(
    features: pd.DataFrame,
    assignments: pd.DataFrame,
    events: pd.DataFrame,
    *,
    baseline_phase: str,
    treatment_phase: str,
    recovery_phase: str,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Reclassify every unit over the declared threshold/rate-floor grid.

    The recovery tolerance stays at its configured value while the response
    threshold varies (overwriting it with the varied threshold meant no grid
    cell reproduced the primary analysis whenever tolerance != threshold),
    and the grid always contains the primary (configured) cell.
    """
    rows: list[pd.DataFrame] = []
    primary_threshold = float(config.get("response_threshold_abs_log2fc", 0.5))
    primary_rate_floor = float(config.get("rate_floor_hz", 0.001))
    configured_tolerance = float(
        config.get("recovery_tolerance_abs_log2fc", primary_threshold)
    )
    thresholds = [
        float(value)
        for value in config.get(
            "sensitivity_thresholds_abs_log2fc", [primary_threshold]
        )
    ]
    rate_floors = [
        float(value)
        for value in config.get(
            "sensitivity_rate_floors_hz", [primary_rate_floor]
        )
    ]
    if not any(np.isclose(value, primary_threshold) for value in thresholds):
        thresholds.append(primary_threshold)
    if not any(np.isclose(value, primary_rate_floor) for value in rate_floors):
        rate_floors.append(primary_rate_floor)
    export_columns = [
        "recording_id",
        "unit_id",
        "activity_pattern",
        "treatment_vs_baseline_log2fc",
        "recovery_vs_treatment_log2fc",
        "recovery_vs_baseline_log2fc",
        # The credible intervals justify each grid cell's supported/unsupported
        # calls; dropping them from the export made the sensitivity table
        # unauditable.
        *[
            f"{comparison}_{suffix}"
            for comparison in (
                "treatment_vs_baseline",
                "recovery_vs_treatment",
                "recovery_vs_baseline",
            )
            for suffix in (
                "posterior_mean_log2fc",
                "credible_low_log2fc",
                "credible_high_log2fc",
            )
        ],
    ]
    for threshold in thresholds:
        for rate_floor in rate_floors:
            current_config = dict(config)
            current_config["response_threshold_abs_log2fc"] = float(threshold)
            current_config["recovery_tolerance_abs_log2fc"] = (
                configured_tolerance
            )
            current_config["rate_floor_hz"] = float(rate_floor)
            current = classify_activity_patterns(
                features,
                assignments,
                events,
                baseline_phase=baseline_phase,
                treatment_phase=treatment_phase,
                recovery_phase=recovery_phase,
                config=current_config,
            )
            rows.append(
                current[
                    [
                        column
                        for column in export_columns
                        if column in current.columns
                    ]
                ].assign(
                    sensitivity_threshold_abs_log2fc=float(threshold),
                    sensitivity_rate_floor_hz=float(rate_floor),
                    sensitivity_recovery_tolerance_abs_log2fc=(
                        configured_tolerance
                    ),
                    sensitivity_is_primary_cell=bool(
                        np.isclose(float(threshold), primary_threshold)
                        and np.isclose(float(rate_floor), primary_rate_floor)
                    ),
                )
            )
    return pd.concat(rows, ignore_index=True)
