from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from .intervals import (
    bad_for_recording,
    mask_times_to_intervals,
    normalize_id_series,
    normalize_id_str,
    pulse_blank_intervals,
    subtract_bad_intervals,
    total_interval_duration,
)


def _isi_features(
    times_by_interval: list[np.ndarray],
    burst_isi_s: float,
    min_spikes: int,
    *,
    burst_isi_median_factor: float | None = None,
) -> dict[str, float]:
    total_spikes = sum(len(times) for times in times_by_interval)
    if total_spikes < min_spikes:
        return {
            "isi_median_s": np.nan,
            "isi_cv": np.nan,
            "cv2": np.nan,
            "burst_isi_fraction": np.nan,
        }
    isi_parts = [np.diff(times) for times in times_by_interval if len(times) >= 2]
    if not isi_parts:
        return {
            "isi_median_s": np.nan,
            "isi_cv": np.nan,
            "cv2": np.nan,
            "burst_isi_fraction": np.nan,
        }
    isi = np.concatenate(isi_parts)
    if len(isi) < max(1, int(min_spikes) - 1):
        return {
            "isi_median_s": np.nan,
            "isi_cv": np.nan,
            "cv2": np.nan,
            "burst_isi_fraction": np.nan,
        }
    mean_isi = np.mean(isi)
    # CV2 compares genuinely adjacent ISIs, so pairs are formed inside each
    # clean interval only. Pairing across a masked gap would splice the last ISI
    # before an artifact with the first one after it and inflate CV2 in exactly
    # the recordings that carry the most artifacts.
    # Guard against zero-denominator pairs (duplicated spike timestamps give
    # zero ISIs; two adjacent zero ISIs make 0/0 -> NaN, and one NaN would drag
    # the unit's whole CV2 to NaN and silently drop it from downstream
    # medians). Mirrors the guarded implementation in activity_clusters.py:
    # invalid pairs are excluded, and CV2 is NaN only when no valid pair exists.
    cv2_parts = []
    for part in isi_parts:
        if len(part) < 2:
            continue
        denominator = part[:-1] + part[1:]
        valid = denominator > 0
        if np.any(valid):
            cv2_parts.append(
                2 * np.abs(part[1:][valid] - part[:-1][valid]) / denominator[valid]
            )
    cv2_values = (
        np.concatenate(cv2_parts) if cv2_parts else np.asarray([], dtype=float)
    )
    med_isi = float(np.median(isi))
    eff_burst_isi_s = float(burst_isi_s)
    if burst_isi_median_factor is not None and np.isfinite(med_isi) and med_isi > 0:
        eff_burst_isi_s = min(eff_burst_isi_s, float(burst_isi_median_factor) * med_isi)
    return {
        "isi_median_s": med_isi,
        "isi_cv": (
            float(np.std(isi, ddof=1) / mean_isi)
            if mean_isi > 0 and len(isi) >= 2
            else np.nan
        ),
        "cv2": float(np.mean(cv2_values)) if len(cv2_values) else np.nan,
        "burst_isi_fraction": float(np.mean(isi <= eff_burst_isi_s)),
    }


def unit_condition_features(
    sorting,
    events: pd.DataFrame,
    config: dict[str, Any],
    recording_id: str,
    sorting_duration_s: float | None = None,
    bad_intervals: pd.DataFrame | None = None,
    pulses: pd.DataFrame | None = None,
    unit_channels: Mapping[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-unit, per-event firing and ISI features on artifact-free time.

    Event windows from events.csv are declared endpoints and may extend beyond
    the sorted recording. Every window is clipped to [0, sorting_duration_s]
    before its duration enters a rate denominator (mirroring the clipping the
    filename-parsing path in events.py applies), so a washout declared past the
    recording end no longer deflates its firing rate. Events with zero
    in-recording time are retained with NaN rates and
    ``event_outside_recording=True`` instead of being silently dropped.

    Duration resolution: when ``sorting_duration_s`` is None the true recording
    length is unknown and the declared event endpoints
    (``events["stop_s"].max()``) are trusted as the duration, exactly as
    before — no truncation can be detected in that case, so callers that know
    the recording duration (e.g. from sorting_summary.json) should pass it.
    """
    fs = float(sorting.sampling_frequency)
    analysis_events = events.copy()
    if recording_id is not None and "recording_id" in analysis_events.columns:
        matched_ev = analysis_events.loc[
            normalize_id_series(analysis_events["recording_id"]) == normalize_id_str(recording_id)
        ]
        if not matched_ev.empty:
            analysis_events = matched_ev.copy()
    if sorting_duration_s is None:
        sorting_duration_s = float(analysis_events["stop_s"].max()) if not analysis_events.empty else 0.0
    analysis_events["declared_start_s"] = analysis_events["start_s"].astype(float)
    analysis_events["declared_stop_s"] = analysis_events["stop_s"].astype(float)
    analysis_events["start_s"] = analysis_events["declared_start_s"].clip(
        lower=0.0, upper=sorting_duration_s
    )
    analysis_events["stop_s"] = analysis_events["declared_stop_s"].clip(
        lower=0.0, upper=sorting_duration_s
    )
    pulse_bad = pulse_blank_intervals(pulses, recording_id)
    merged_pulse_bad = (
        bad_for_recording(pulse_bad, recording_id)
        if not pulse_bad.empty
        else pd.DataFrame(columns=["start_s", "stop_s"])
    )
    wide_pulses = (
        merged_pulse_bad.loc[
            (merged_pulse_bad["stop_s"] - merged_pulse_bad["start_s"]) > 0.025
        ].assign(recording_id=recording_id)
        if not merged_pulse_bad.empty
        else pd.DataFrame(columns=["recording_id", "start_s", "stop_s"])
    )
    merged_pulse_bad_tagged = (
        merged_pulse_bad.assign(recording_id=recording_id)
        if not merged_pulse_bad.empty
        else pd.DataFrame(columns=["recording_id", "start_s", "stop_s"])
    )

    _bad_pair_cache: dict[str | None, tuple[pd.DataFrame, pd.DataFrame]] = {}

    def _bad_tables_for_channel(ch_key: str | None) -> tuple[pd.DataFrame, pd.DataFrame]:
        if ch_key in _bad_pair_cache:
            return _bad_pair_cache[ch_key]
        if ch_key is not None:
            base_macro = bad_for_recording(bad_intervals, recording_id, channel_ids=(ch_key,))
        else:
            base_macro = bad_for_recording(bad_intervals, recording_id)
        if not merged_pulse_bad_tagged.empty:
            bad_parts = [merged_pulse_bad_tagged]
            if not base_macro.empty:
                bad_parts.append(base_macro.assign(recording_id=recording_id))
            full_bad = bad_for_recording(pd.concat(bad_parts, ignore_index=True), recording_id)
            if not wide_pulses.empty:
                macro_parts = [wide_pulses]
                if not base_macro.empty:
                    macro_parts.append(base_macro.assign(recording_id=recording_id))
                macro_bad = bad_for_recording(pd.concat(macro_parts, ignore_index=True), recording_id)
            else:
                macro_bad = base_macro
        else:
            full_bad = base_macro
            macro_bad = base_macro
        _bad_pair_cache[ch_key] = (full_bad, macro_bad)
        return full_bad, macro_bad

    _event_interval_cache: dict[tuple[str | None, int], tuple[list[tuple[float, float]], list[tuple[float, float]], float]] = {}
    _full_clean_cache: dict[str | None, list[tuple[float, float]]] = {}
    event_records = list(analysis_events.itertuples(index=False))

    norm_unit_channels: dict[str, str] = {}
    if unit_channels is not None:
        for k, raw_ch in unit_channels.items():
            if raw_ch is None or pd.isna(raw_ch):
                continue
            if isinstance(raw_ch, (float, np.floating)) and np.isfinite(float(raw_ch)) and float(raw_ch).is_integer():
                ch_text = str(int(float(raw_ch)))
            else:
                ch_text = str(raw_ch).strip()
                if ch_text.endswith(".0") and ch_text[:-2].lstrip("-").isdigit():
                    ch_text = ch_text[:-2]
            if ch_text and ch_text.lower() not in {"nan", "none"}:
                norm_unit_channels[str(k)] = ch_text

    from .sorting import extract_spike_frames_by_unit

    frames_by_uid = extract_spike_frames_by_unit(sorting)
    feature_rows: list[dict[str, Any]] = []
    spike_rows: list[dict[str, Any]] = []
    for unit_id in sorting.unit_ids:
        uid_str = str(unit_id)
        ch_key: str | None = norm_unit_channels.get(uid_str)
        unit_bad, unit_bad_macro = _bad_tables_for_channel(ch_key)
        all_frames = frames_by_uid.get(uid_str, np.empty(0, dtype=np.int64))
        all_times = all_frames.astype(float) / fs
        for ev_idx, event in enumerate(event_records):
            declared_duration = max(0.0, float(event.declared_stop_s - event.declared_start_s))
            in_recording_duration = max(0.0, float(event.stop_s - event.start_s))
            # A degenerate clipped window (event entirely beyond the recording
            # end) yields no clean intervals, so duration == 0 and the rate is
            # NaN rather than a fake 0.0 "complete suppression".
            cache_key = (ch_key, ev_idx)
            if cache_key not in _event_interval_cache:
                c_ivs = subtract_bad_intervals(event.start_s, event.stop_s, unit_bad)
                i_ivs = subtract_bad_intervals(event.start_s, event.stop_s, unit_bad_macro)
                _event_interval_cache[cache_key] = (c_ivs, i_ivs, total_interval_duration(c_ivs))
            clean_intervals, isi_intervals, duration = _event_interval_cache[cache_key]
            clean_mask = mask_times_to_intervals(all_times, clean_intervals)
            times = all_times[clean_mask]
            times_by_interval = [
                times[(times >= start_s) & (times < stop_s)] for start_s, stop_s in isi_intervals
            ]
            raw_med_fac = config.get("burst_isi_median_factor")
            features = _isi_features(
                times_by_interval,
                burst_isi_s=float(config["burst_isi_s"]),
                min_spikes=int(config["min_spikes_for_isi"]),
                burst_isi_median_factor=(float(raw_med_fac) if raw_med_fac is not None else None),
            )
            feature_rows.append(
                {
                    "recording_id": recording_id,
                    "unit_id": uid_str,
                    "event_id": event.event_id,
                    "condition": event.condition,
                    "start_s": event.start_s,
                    "stop_s": event.stop_s,
                    "declared_start_s": float(event.declared_start_s),
                    "declared_stop_s": float(event.declared_stop_s),
                    "declared_duration_s": declared_duration,
                    "in_recording_duration_s": in_recording_duration,
                    "event_outside_recording": bool(in_recording_duration <= 0.0),
                    "valid_duration_s": duration,
                    "excluded_duration_s": in_recording_duration - duration,
                    "n_valid_intervals": len(clean_intervals),
                    "n_spikes": len(times),
                    "firing_rate_hz": len(times) / duration if duration > 0 else np.nan,
                    **features,
                }
            )
        if ch_key not in _full_clean_cache:
            _full_clean_cache[ch_key] = subtract_bad_intervals(0.0, sorting_duration_s, unit_bad)
        spike_is_good = mask_times_to_intervals(all_times, _full_clean_cache[ch_key])
        if norm_unit_channels:
            spike_rows.extend(
                {
                    "recording_id": recording_id,
                    "unit_id": uid_str,
                    "main_channel_id": ch_key,
                    "frame_no_relative": int(frame),
                    "time_s": float(time),
                    "sorting_duration_s": sorting_duration_s,
                    "time_is_good": bool(is_good),
                }
                for frame, time, is_good in zip(all_frames, all_times, spike_is_good, strict=True)
            )
        else:
            spike_rows.extend(
                {
                    "recording_id": recording_id,
                    "unit_id": uid_str,
                    "frame_no_relative": int(frame),
                    "time_s": float(time),
                    "sorting_duration_s": sorting_duration_s,
                    "time_is_good": bool(is_good),
                }
                for frame, time, is_good in zip(all_frames, all_times, spike_is_good, strict=True)
            )
    feature_columns = [
        "recording_id", "unit_id", "event_id", "condition", "start_s", "stop_s",
        "declared_start_s", "declared_stop_s", "declared_duration_s", "in_recording_duration_s",
        "event_outside_recording", "valid_duration_s", "excluded_duration_s", "n_valid_intervals",
        "n_spikes", "firing_rate_hz", "isi_median_s", "isi_cv", "cv2", "burst_isi_fraction",
    ]
    # Zero curated units (e.g. every candidate manually excluded) is a valid outcome:
    # emit schema-stable, explicitly typed empty tables rather than failing the recording
    # or producing object-dtype numeric columns that break downstream pandas concat/dtype gates.
    if feature_rows:
        features_df = pd.DataFrame(feature_rows)
    else:
        feat_str_cols = {"recording_id", "unit_id", "event_id", "condition"}
        feat_int_cols = {"n_valid_intervals", "n_spikes"}
        feat_bool_cols = {"event_outside_recording"}
        features_df = pd.DataFrame(
            {
                col: pd.Series(
                    dtype=(
                        "object"
                        if col in feat_str_cols
                        else ("int64" if col in feat_int_cols else ("bool" if col in feat_bool_cols else "float64"))
                    )
                )
                for col in feature_columns
            }
        )
    if spike_rows:
        spikes_df = pd.DataFrame(spike_rows)
    else:
        empty_spike_cols: dict[str, pd.Series] = {
            "recording_id": pd.Series(dtype="object"),
            "unit_id": pd.Series(dtype="object"),
        }
        if norm_unit_channels:
            empty_spike_cols["main_channel_id"] = pd.Series(dtype="object")
        empty_spike_cols.update(
            {
                "frame_no_relative": pd.Series(dtype="int64"),
                "time_s": pd.Series(dtype="float64"),
                "sorting_duration_s": pd.Series(dtype="float64"),
                "time_is_good": pd.Series(dtype="bool"),
            }
        )
        spikes_df = pd.DataFrame(empty_spike_cols)
    return features_df, spikes_df


def assign_quality_tiers(metrics: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Assign transparent primary and enhanced-sensitivity quality tiers.

    The primary tiers are intentionally compact.
    The enhanced tier uses stability/isolation metrics when they were computed;
    missing enhanced metrics never silently pass.

    When postprocessing added valid-time companion columns
    (``isi_violations_ratio_valid_time``, ``snr_valid_noise``,
    ``presence_ratio_valid_time``) the gates consume those instead of the
    full-duration originals, so artifact-masked (zeroed) time cannot bias the
    tiers.  ``tier_metric_basis`` records per unit whether any corrected column
    was consumed (``valid_time``) or only the originals (``full_duration``).
    """
    result = metrics.copy()
    tiers: list[str] = []
    reasons: list[str] = []
    strict_pass: list[bool] = []
    lenient_pass: list[bool] = []
    corrected_used: list[set[str]] = []
    for _, row in result.iterrows():
        strict_fail, strict_corrected = _rule_failures(row, config.get("strict", {}))
        lenient_fail, lenient_corrected = _rule_failures(row, config.get("lenient", {}))
        if not strict_fail:
            tier = "SUA_strict"
            reason = ""
        elif not lenient_fail:
            tier = "SUA_lenient"
            reason = ";".join(strict_fail)
        else:
            tier = "multi_unit_or_noise"
            reason = ";".join(lenient_fail)
        tiers.append(tier)
        reasons.append(reason)
        strict_pass.append(not strict_fail)
        lenient_pass.append(not lenient_fail)
        corrected_used.append(set(strict_corrected) | set(lenient_corrected))
    result["quality_tier"] = tiers
    result["quality_tier_reason"] = reasons
    result["passes_sua_strict"] = strict_pass
    result["passes_sua_lenient"] = lenient_pass

    enhanced_rules = config.get("enhanced_strict", {})
    enhanced_tiers: list[str] = []
    enhanced_reasons: list[str] = []
    if enhanced_rules:
        for position, (_, row) in enumerate(result.iterrows()):
            failures, enhanced_corrected = _rule_failures(row, enhanced_rules)
            enhanced_tiers.append(
                "SUA_high_confidence_sensitivity"
                if not failures
                else "not_high_confidence"
            )
            enhanced_reasons.append(";".join(failures))
            corrected_used[position].update(enhanced_corrected)
    else:
        enhanced_tiers = ["not_configured"] * len(result)
        enhanced_reasons = ["enhanced_strict_not_configured"] * len(result)
    result["quality_tier_enhanced"] = enhanced_tiers
    result["quality_tier_enhanced_reason"] = enhanced_reasons
    basis_labels: list[str] = []
    ref_col_set = set(_CHALLENGE_PROTECTED_METRIC_COLUMNS.values())
    for pos, used_cols in enumerate(corrected_used):
        if used_cols & ref_col_set:
            basis_labels.append("challenge_protected_valid_time")
        elif used_cols:
            basis_labels.append("valid_time")
        else:
            basis_labels.append("full_duration")
    result["tier_metric_basis"] = basis_labels
    return result


_CHALLENGE_PROTECTED_METRIC_COLUMNS = {
    "presence_ratio": "presence_ratio_reference_span",
    "amplitude_cv_range": "amplitude_cv_range_reference_span",
    "amplitude_cutoff": "amplitude_cutoff_reference_span",
}

# Valid-time companions computed by postprocessing when a bad-interval mask is
# known.  When present (and finite) they are preferred over the full-duration
# originals; absent columns fall back to the originals so older tables keep
# working unchanged.
_VALID_TIME_METRIC_COLUMNS = {
    "isi_violations_ratio": "isi_violations_ratio_valid_time",
    "snr": "snr_valid_noise",
    "presence_ratio": "presence_ratio_valid_time",
}


def _resolve_metric_column(row: pd.Series, column: str) -> tuple[str, bool]:
    protected = _CHALLENGE_PROTECTED_METRIC_COLUMNS.get(column)
    if protected is not None and protected in row.index and pd.notna(row[protected]):
        return protected, True
    preferred = _VALID_TIME_METRIC_COLUMNS.get(column)
    if preferred is not None and preferred in row.index:
        if pd.notna(row[preferred]):
            return preferred, True
        if column == "presence_ratio":
            tot_dur = row.get("total_duration_s", np.nan)
            mask_frac = row.get("masked_fraction", 0.0)
            short_unmasked = (
                pd.notna(tot_dur)
                and float(tot_dur) < 60.0
                and (pd.isna(mask_frac) or float(mask_frac) < 0.5)
                and column in row.index
                and pd.notna(row[column])
            )
            if not short_unmasked:
                return preferred, True
    return column, False


def _rule_failures(
    row: pd.Series, rules: dict[str, float]
) -> tuple[list[str], list[str]]:
    """Evaluate curation rules; returns (failures, corrected columns used)."""
    mapping = {
        "num_spikes_min": ("num_spikes", lambda value, threshold: value >= threshold),
        "snr_min": ("snr", lambda value, threshold: value >= threshold),
        "presence_ratio_min": ("presence_ratio", lambda value, threshold: value >= threshold),
        "isi_violations_ratio_max": (
            "isi_violations_ratio",
            lambda value, threshold: value <= threshold,
        ),
        "rp_contamination_max": (
            "rp_contamination",
            lambda value, threshold: value <= threshold,
        ),
        "sliding_rp_violation_max": (
            "sliding_rp_violation",
            lambda value, threshold: value <= threshold,
        ),
        "amplitude_cutoff_max": ("amplitude_cutoff", lambda value, threshold: value <= threshold),
        "amplitude_cv_range_max": (
            "amplitude_cv_range",
            lambda value, threshold: value <= threshold,
        ),
        "drift_ptp_max": ("drift_ptp", lambda value, threshold: value <= threshold),
        "isolation_distance_min": (
            "isolation_distance",
            lambda value, threshold: value >= threshold,
        ),
        "l_ratio_max": ("l_ratio", lambda value, threshold: value <= threshold),
        "d_prime_min": ("d_prime", lambda value, threshold: value >= threshold),
        "nn_hit_rate_min": ("nn_hit_rate", lambda value, threshold: value >= threshold),
        "nn_miss_rate_max": ("nn_miss_rate", lambda value, threshold: value <= threshold),
        "silhouette_min": ("silhouette", lambda value, threshold: value >= threshold),
        "noise_cutoff_max": ("noise_cutoff", lambda value, threshold: value <= threshold),
    }
    failures: list[str] = []
    corrected_columns: list[str] = []
    for rule_name, threshold in rules.items():
        if rule_name not in mapping:
            raise ValueError(f"Unknown curation rule: {rule_name}")
        column, predicate = mapping[rule_name]
        column, is_corrected = _resolve_metric_column(row, column)
        if is_corrected:
            corrected_columns.append(column)
        if column not in row.index or pd.isna(row[column]):
            failures.append(f"missing:{column}")
        elif not predicate(float(row[column]), float(threshold)):
            failures.append(f"fail:{column}")
    return failures, corrected_columns
