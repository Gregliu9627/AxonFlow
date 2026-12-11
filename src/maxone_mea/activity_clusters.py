from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Callable

import numpy as np
import pandas as pd

from .clustering import (
    GateThresholds,
    add_scientific_gates,
    annotate_method_consensus,
    best_k1_null_bic,
    confidence_threshold_for_method,
    fit_partition as _fit_partition,
    leave_one_group_out_stability as _leave_one_group_out_stability,
    partition_metrics as _partition_metrics,
    partition_subsample_stability as _partition_subsample_stability,
    robustness_selection_key,
    standardize,
)
from .intervals import (
    bad_for_recording,
    mask_times_to_intervals,
    pulse_blank_intervals,
    subtract_bad_intervals,
    total_interval_duration,
)


ACTIVITY_BLOCKS: dict[str, list[str]] = {
    "activity_level": ["log1p_firing_rate_hz"],
    "isi_dynamics": [
        "isi_cv",
        "isi_cv2",
        "isi_lv",
        "pause_fraction_gt_3x_median_isi",
    ],
    "burst_dynamics": [
        "log1p_burst_rate_per_min",
        "fraction_spikes_in_bursts",
        "log1p_mean_burst_duration_ms",
        "log1p_mean_spikes_per_burst",
    ],
    "autocorrelogram": [
        "acg_log_short_to_long_ratio",
        "acg_short_pair_fraction",
    ],
}
ACTIVITY_FEATURES = [
    feature for block in ACTIVITY_BLOCKS.values() for feature in block
]

#: Identity of the scaler applied inside :func:`blocked_activity_transform`,
#: recorded in the feature manifest so a reader of the parquet outputs can tell
#: WHICH robust scaling produced the fitted coordinates. This is
#: ``clustering.standardize`` (median/IQR with leverage clipped to +/-8), the
#: same definition the waveform (W) view uses; an unbounded RobustScaler here
#: would let a single extreme unit dominate a Ward/K-means A-view partition
#: while the W view stayed clipped.
ACTIVITY_SCALER_NAME = "median_iqr_clipped_8"


@dataclass
class ActivityClusteringResult:
    assignments: pd.DataFrame
    centers: pd.DataFrame
    model_diagnostics: pd.DataFrame
    feature_manifest: pd.DataFrame
    exclusions: pd.DataFrame
    selection_summary: pd.DataFrame


@dataclass
class ActivityFeatureMatrix:
    """The fitted-coordinate bundle produced from ONE frame of A-view rows.

    Returned by :func:`build_activity_feature_matrix`. ``matrix`` is scaled
    using only the rows in ``kept``, so building it from a subset frame (one
    waveform stratum, for a nested level-2 taxonomy) re-standardizes WITHIN
    that subset rather than reusing whole-cohort medians.
    """

    matrix: np.ndarray
    kept: pd.DataFrame
    exclusions: pd.DataFrame
    feature_manifest: pd.DataFrame


@dataclass
class ActivityPartitionFit:
    """Outcome of the candidate grid + gate evaluation + selection.

    ``selected_model_id is None`` means no candidate was estimable at all; the
    caller must emit its own not-clustered result rather than inventing a
    phenotype. ``require_method_consensus`` records whether cross-method
    agreement GATED acceptance or was only reported as an advisory diagnostic.
    """

    diagnostics: pd.DataFrame
    partitions: dict[str, np.ndarray]
    confidences: dict[str, np.ndarray]
    selected_model_id: str | None
    selected: pd.Series | None
    outcome: str
    selection_reason: str
    minimum_cluster_size: int
    max_k: int
    confidence_threshold: float
    stability_group_column: str | None
    stability_group_columns_skipped: list[str]
    require_method_consensus: bool
    gate_thresholds: GateThresholds


def _finite_or_zero(value: Any) -> float:
    """Dense clustering encoding for a conditional-on-bursting statistic.

    The REPORTED burst means are conditional on the unit having burst at all,
    so they are NaN for a non-bursting unit (see
    :func:`_gap_safe_train_features`). A clustering feature matrix cannot carry
    NaN, and dropping every non-bursting unit would delete a real tonic
    phenotype from the A view, so the derived ``log1p_*`` features encode
    "no bursts" as the finite point ``log1p(0) = 0``. That substitution happens
    ONLY here, through an explicitly named helper, so the difference between
    "measured zero-length bursts" (impossible) and "no bursts to condition on"
    (common) stays visible in the code and in the reported columns.
    """
    numeric = float(value)
    return numeric if np.isfinite(numeric) else 0.0


def _baseline_clean_intervals(
    events: pd.DataFrame,
    *,
    recording_id: str,
    baseline_label: str,
    label_column: str,
    bad_intervals: pd.DataFrame | None,
    pulses: pd.DataFrame | None = None,
    pulse_blank_before_ms: float = 0.2,
    pulse_blank_after_ms: float = 1.5,
    macro_pulses_only: bool = False,
    channel_ids: tuple[str, ...] | None = (),
) -> list[tuple[float, float]]:
    if label_column not in events:
        raise ValueError(f"events table lacks baseline label column {label_column!r}")
    selected = events.loc[
        events["recording_id"].astype(str).eq(str(recording_id))
        & events[label_column].astype(str).eq(str(baseline_label))
    ]
    recording_bad = bad_for_recording(bad_intervals, recording_id, channel_ids=channel_ids)
    pulse_bad = pulse_blank_intervals(
        pulses,
        recording_id,
        default_before_ms=pulse_blank_before_ms,
        default_after_ms=pulse_blank_after_ms,
    )
    if not pulse_bad.empty:
        merged_pulse = bad_for_recording(pulse_bad, recording_id)
        if macro_pulses_only:
            merged_pulse = merged_pulse.loc[
                (merged_pulse["stop_s"] - merged_pulse["start_s"]) > 0.025
            ]
        if not merged_pulse.empty:
            parts = [merged_pulse.assign(recording_id=recording_id)]
            if not recording_bad.empty:
                parts.append(recording_bad.assign(recording_id=recording_id))
            recording_bad = bad_for_recording(pd.concat(parts, ignore_index=True), recording_id)
    intervals: list[tuple[float, float]] = []
    for event in selected.sort_values(["start_s", "stop_s"]).itertuples(index=False):
        intervals.extend(
            subtract_bad_intervals(
                float(event.start_s),
                float(event.stop_s),
                recording_bad,
            )
        )
    return intervals


def _gap_safe_train_features(
    spike_times: np.ndarray,
    intervals: list[tuple[float, float]],
    *,
    burst_isi_s: float,
    min_burst_spikes: int,
    min_acg_pairs: int = 1,
    valid_duration_s: float | None = None,
    burst_isi_median_factor: float | None = None,
) -> dict[str, float | int]:
    segments = [
        np.sort(spike_times[(spike_times >= start) & (spike_times < stop)])
        for start, stop in intervals
    ]
    clean_n_spikes = int(sum(len(seg) for seg in segments))
    isi_parts = [np.diff(seg) for seg in segments if len(seg) >= 2]
    all_isi_pre = np.concatenate(isi_parts) if isi_parts else np.asarray([], dtype=float)
    eff_burst_isi_s = float(burst_isi_s)
    if (
        burst_isi_median_factor is not None
        and len(all_isi_pre)
        and np.isfinite(np.median(all_isi_pre))
        and float(np.median(all_isi_pre)) > 0
    ):
        eff_burst_isi_s = min(eff_burst_isi_s, float(burst_isi_median_factor) * float(np.median(all_isi_pre)))
    isi_parts = []
    cv2_parts: list[np.ndarray] = []
    lv_parts: list[np.ndarray] = []
    burst_durations: list[float] = []
    burst_sizes: list[int] = []
    short_pairs = 0
    long_pairs = 0
    acg_pairs = 0

    for segment in segments:
        isi = np.diff(segment)
        if len(isi):
            isi_parts.append(isi)
        if len(isi) >= 2:
            denominator = isi[:-1] + isi[1:]
            valid = denominator > 0
            if np.any(valid):
                cv2_parts.append(
                    2.0
                    * np.abs(isi[:-1][valid] - isi[1:][valid])
                    / denominator[valid]
                )
                lv_parts.append(
                    3.0
                    * np.square(isi[:-1][valid] - isi[1:][valid])
                    / np.square(denominator[valid])
                )

        short_isi = isi <= eff_burst_isi_s
        run_start: int | None = None
        for index, active in enumerate(np.r_[short_isi, False]):
            if active and run_start is None:
                run_start = index
            elif not active and run_start is not None:
                spike_start = run_start
                spike_stop = index + 1
                size = spike_stop - spike_start
                if size >= min_burst_spikes:
                    burst_sizes.append(size)
                    burst_durations.append(
                        float(segment[spike_stop - 1] - segment[spike_start])
                    )
                run_start = None

        for index, spike_time in enumerate(segment[:-1]):
            stop = int(
                np.searchsorted(segment, spike_time + 0.100, side="right")
            )
            lag = segment[index + 1 : stop] - spike_time
            lag = lag[(lag >= 0.002) & (lag <= 0.100)]
            if not len(lag):
                continue
            acg_pairs += int(len(lag))
            short_pairs += int(np.sum(lag < 0.020))
            long_pairs += int(np.sum(lag >= 0.040))

    isi = np.concatenate(isi_parts) if isi_parts else np.asarray([], dtype=float)
    cv2 = np.concatenate(cv2_parts) if cv2_parts else np.asarray([], dtype=float)
    lv = np.concatenate(lv_parts) if lv_parts else np.asarray([], dtype=float)
    median_isi = float(np.median(isi)) if len(isi) else np.nan
    duration = (
        float(valid_duration_s)
        if valid_duration_s is not None
        else total_interval_duration(intervals)
    )
    spikes_in_bursts = int(sum(burst_sizes))
    # Scale Laplace pseudocounts proportionally to window widths (0.018 s vs 0.060 s)
    # so zero-count sparse units yield a neutral 1:1 baseline ratio (log2 = 0.0).
    short_density = (short_pairs + 0.15) / (0.018 * max(duration, 1e-12))
    long_density = (long_pairs + 0.50) / (0.060 * max(duration, 1e-12))
    return {
        "n_isi_activity": int(len(isi)),
        "n_isi_pairs_cv2": int(len(cv2)),
        "isi_cv": (
            float(np.std(isi, ddof=1) / np.mean(isi))
            if len(isi) >= 2 and float(np.mean(isi)) > 0
            else np.nan
        ),
        "isi_cv2": float(np.mean(cv2)) if len(cv2) else np.nan,
        "isi_lv": float(np.mean(lv)) if len(lv) else np.nan,
        "pause_fraction_gt_3x_median_isi": (
            float(np.mean(isi > 3.0 * median_isi))
            if len(isi) and median_isi > 0
            else np.nan
        ),
        "n_bursts": int(len(burst_sizes)),
        "burst_rate_per_min": (
            float(len(burst_sizes) / duration * 60.0) if duration > 0 else np.nan
        ),
        "fraction_spikes_in_bursts": (
            float(spikes_in_bursts / clean_n_spikes)
            if clean_n_spikes > 0
            else np.nan
        ),
        # Conditional-on-bursting means: these are averages OVER THE BURSTS a
        # unit actually produced, so they are undefined when it produced none.
        # Reporting 0.0 would assert "bursts of zero length / zero spikes" for
        # every tonic unit and drag any across-unit mean or group contrast
        # toward zero in proportion to the non-bursting fraction - which is
        # itself condition-dependent in a pharmacology design, so the bias
        # would masquerade as a drug effect. They are NaN here; the dense
        # clustering encoding is applied explicitly, and only, when the
        # ``log1p_*`` features are derived (see :func:`_finite_or_zero`).
        "mean_burst_duration_ms": (
            float(np.mean(burst_durations) * 1000.0)
            if burst_durations
            else np.nan
        ),
        "mean_spikes_per_burst": (
            float(np.mean(burst_sizes)) if burst_sizes else np.nan
        ),
        "acg_pair_count_2_100ms": int(acg_pairs),
        "acg_short_pair_count_2_20ms": int(short_pairs),
        "acg_long_pair_count_40_100ms": int(long_pairs),
        # The Jeffreys half-count keeps sparse-but-active trains defined, but a
        # unit with fewer than ``min_acg_pairs`` pairs in the 2-100 ms window
        # has no measured autocorrelogram: reporting only the smoothing
        # constants there would collapse every such unit onto the fixed
        # burst-side point (ratio = log((0.5/0.018)/(0.5/0.060)) = +1.204,
        # fraction = 0.5), fabricating a zero-variance pseudo-phenotype that
        # trivially passes stability gates. Those units report NaN and are
        # excluded explicitly by the feature-matrix build instead.
        "acg_log_short_to_long_ratio": (
            float(np.log(short_density / long_density))
            if len(spike_times) and acg_pairs >= max(1, int(min_acg_pairs))
            else np.nan
        ),
        "acg_short_pair_fraction": (
            float((short_pairs + (0.018 / 0.098)) / (acg_pairs + 1.0))
            if clean_n_spikes > 0 and acg_pairs >= max(1, int(min_acg_pairs))
            else np.nan
        ),
    }


def _clean_time_coordinates(
    spike_times: np.ndarray,
    intervals: list[tuple[float, float]],
) -> np.ndarray:
    coordinates: list[np.ndarray] = []
    offset = 0.0
    for start, stop in intervals:
        current = spike_times[
            (spike_times >= start) & (spike_times < stop)
        ]
        if len(current):
            coordinates.append(offset + current - start)
        offset += stop - start
    return (
        np.concatenate(coordinates)
        if coordinates
        else np.asarray([], dtype=float)
    )


def _baseline_stationarity(
    spike_times: np.ndarray,
    intervals: list[tuple[float, float]],
    *,
    n_windows: int,
    rate_floor_hz: float,
) -> dict[str, float | int | str]:
    duration = total_interval_duration(intervals)
    if duration <= 0 or n_windows < 2:
        return {
            "baseline_stationarity_n_windows": 0,
            "baseline_rate_window_cv": np.nan,
            "baseline_rate_first_last_abs_log2fc": np.nan,
            "baseline_stationarity_status": "not_estimable",
        }
    clean_time = _clean_time_coordinates(spike_times, intervals)
    edges = np.linspace(0.0, duration, n_windows + 1)
    counts = np.histogram(clean_time, bins=edges)[0]
    widths = np.diff(edges)
    rates = counts / widths
    mean_rate = float(np.mean(rates))
    rate_cv = (
        float(np.std(rates, ddof=1) / mean_rate)
        if mean_rate > 0 and len(rates) >= 2
        else np.nan
    )
    first_last = float(
        abs(
            np.log2(
                (rates[-1] + rate_floor_hz)
                / (rates[0] + rate_floor_hz)
            )
        )
    )
    return {
        "baseline_stationarity_n_windows": int(n_windows),
        "baseline_rate_window_cv": rate_cv,
        "baseline_rate_first_last_abs_log2fc": first_last,
        "baseline_stationarity_status": "audited_not_used_for_clustering",
    }


def compute_baseline_activity_features(
    spikes: pd.DataFrame,
    events: pd.DataFrame,
    *,
    baseline_label: str,
    label_column: str = "phase",
    bad_intervals: pd.DataFrame | None = None,
    config: dict[str, Any] | None = None,
    curated_units: pd.DataFrame | None = None,
    pulses: pd.DataFrame | None = None,
    pulse_blank_before_ms: float = 0.2,
    pulse_blank_after_ms: float = 1.5,
    unit_channels: Mapping[tuple[str, str] | str, str] | None = None,
) -> pd.DataFrame:
    """Compute group-blind activity features from declared baseline only.

    The unit universe defaults to the units observed in the spike table, so a
    curated unit that fired ZERO spikes in the whole recording is invisible
    here (absent rather than excluded-with-reason). Pass ``curated_units``
    (columns ``recording_id``/``unit_id``) to widen the universe to the full
    curated list: zero-spike units then get a feature row with
    ``baseline_n_spikes = 0`` and are excluded downstream with the explicit
    reason ``no_baseline_spikes``.

    Reporting convention for conditional statistics: ``mean_burst_duration_ms``
    and ``mean_spikes_per_burst`` are averages over the bursts a unit actually
    produced and are NaN when it produced none. Any caller that needs a dense
    numeric encoding must fill that gap explicitly and say so - inside this
    module only the ``log1p_*`` clustering features do, at ``log1p(0)``.
    """
    config = dict(config or {})
    required_spikes = {"recording_id", "unit_id", "time_s"}
    missing = sorted(required_spikes - set(spikes))
    if missing:
        raise ValueError(f"spike table is missing: {missing}")
    required_events = {"recording_id", "start_s", "stop_s", label_column}
    missing = sorted(required_events - set(events))
    if missing:
        raise ValueError(f"event table is missing: {missing}")
    unit_universe = (
        spikes[["recording_id", "unit_id"]]
        .drop_duplicates()
        .astype({"recording_id": str, "unit_id": str})
    )
    if curated_units is not None:
        missing = sorted({"recording_id", "unit_id"} - set(curated_units))
        if missing:
            raise ValueError(f"curated unit table is missing: {missing}")
        unit_universe = (
            pd.concat(
                [
                    unit_universe,
                    curated_units[["recording_id", "unit_id"]].astype(
                        {"recording_id": str, "unit_id": str}
                    ),
                ],
                ignore_index=True,
            )
            .drop_duplicates()
            .reset_index(drop=True)
        )
    spike_table = spikes.copy()
    spike_table["recording_id"] = spike_table["recording_id"].astype(str)
    spike_table["unit_id"] = spike_table["unit_id"].astype(str)
    event_table = events.copy()
    event_table["recording_id"] = event_table["recording_id"].astype(str)
    if "sorting_duration_s" in spike_table:
        durations = (
            spike_table.groupby("recording_id", observed=True)[
                "sorting_duration_s"
            ]
            .first()
            .apply(pd.to_numeric, errors="coerce")
        )
        event_table["_sorting_duration_s"] = event_table[
            "recording_id"
        ].map(durations)
        event_table["stop_s"] = np.minimum(
            pd.to_numeric(event_table["stop_s"], errors="coerce"),
            event_table["_sorting_duration_s"].fillna(np.inf),
        )
        event_table = event_table.loc[
            pd.to_numeric(event_table["start_s"], errors="coerce")
            < event_table["stop_s"]
        ].drop(columns="_sorting_duration_s")
    has_time_is_good = "time_is_good" in spike_table
    if has_time_is_good:
        spike_table = spike_table.loc[
            spike_table["time_is_good"].fillna(False)
        ]
    inferred_unit_ch: dict[tuple[str, str], str] = {}
    if unit_channels is not None:
        for k_u, v_ch in unit_channels.items():
            if isinstance(k_u, tuple) and len(k_u) == 2:
                inferred_unit_ch[(str(k_u[0]), str(k_u[1]))] = str(v_ch)
            else:
                inferred_unit_ch[("", str(k_u))] = str(v_ch)
    elif curated_units is not None:
        for ch_col in ("extremum_channel_id", "main_channel_id", "channel_id"):
            if ch_col in curated_units.columns:
                for row_cu in curated_units[["recording_id", "unit_id", ch_col]].dropna().itertuples(index=False):
                    inferred_unit_ch[(str(row_cu[0]), str(row_cu[1]))] = str(row_cu[2])
                break
    burst_isi_s = float(config.get("burst_isi_s", 0.1))
    raw_med_fac = config.get("burst_isi_median_factor")
    burst_isi_median_factor = float(raw_med_fac) if raw_med_fac is not None else None
    min_burst_spikes = int(config.get("min_burst_spikes", 3))
    min_acg_pairs = int(config.get("min_acg_pairs", 1))
    stationarity_windows = int(config.get("baseline_stationarity_windows", 4))
    rate_floor_hz = float(config.get("rate_floor_hz", 1e-3))
    rows: list[dict[str, Any]] = []
    for recording_id, recording_units in unit_universe.groupby(
        "recording_id", observed=True
    ):
        rec_key = str(recording_id)
        # Units with resolved home channels use exact per-channel intervals below; units
        # without channel provenance retain the conservative recording mask union.
        default_ch_scope: tuple[str, ...] | None = None
        shared_rate_intervals = _baseline_clean_intervals(
            event_table,
            recording_id=rec_key,
            baseline_label=baseline_label,
            label_column=label_column,
            bad_intervals=bad_intervals,
            pulses=pulses,
            pulse_blank_before_ms=pulse_blank_before_ms,
            pulse_blank_after_ms=pulse_blank_after_ms,
            macro_pulses_only=False,
            channel_ids=default_ch_scope,
        )
        shared_isi_intervals = _baseline_clean_intervals(
            event_table,
            recording_id=rec_key,
            baseline_label=baseline_label,
            label_column=label_column,
            bad_intervals=bad_intervals,
            pulses=pulses,
            pulse_blank_before_ms=pulse_blank_before_ms,
            pulse_blank_after_ms=pulse_blank_after_ms,
            macro_pulses_only=True,
            channel_ids=default_ch_scope,
        )
        _ch_iv_cache: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] = {}
        recording_spikes = spike_table.loc[
            spike_table["recording_id"].eq(rec_key)
        ]
        for unit_id in recording_units["unit_id"].astype(str):
            u_ch = inferred_unit_ch.get((rec_key, unit_id)) or inferred_unit_ch.get(("", unit_id))
            if u_ch is not None:
                if u_ch not in _ch_iv_cache:
                    _ch_iv_cache[u_ch] = (
                        _baseline_clean_intervals(
                            event_table,
                            recording_id=rec_key,
                            baseline_label=baseline_label,
                            label_column=label_column,
                            bad_intervals=bad_intervals,
                            pulses=pulses,
                            pulse_blank_before_ms=pulse_blank_before_ms,
                            pulse_blank_after_ms=pulse_blank_after_ms,
                            macro_pulses_only=False,
                            channel_ids=(u_ch,),
                        ),
                        _baseline_clean_intervals(
                            event_table,
                            recording_id=rec_key,
                            baseline_label=baseline_label,
                            label_column=label_column,
                            bad_intervals=bad_intervals,
                            pulses=pulses,
                            pulse_blank_before_ms=pulse_blank_before_ms,
                            pulse_blank_after_ms=pulse_blank_after_ms,
                            macro_pulses_only=True,
                            channel_ids=(u_ch,),
                        ),
                    )
                rate_intervals, isi_intervals = _ch_iv_cache[u_ch]
            else:
                rate_intervals, isi_intervals = shared_rate_intervals, shared_isi_intervals
            duration = total_interval_duration(rate_intervals)
            all_times = recording_spikes.loc[
                recording_spikes["unit_id"].eq(unit_id), "time_s"
            ].to_numpy(float)
            keep = mask_times_to_intervals(all_times, rate_intervals)
            times = np.sort(all_times[keep])
            train = _gap_safe_train_features(
                times,
                isi_intervals,
                burst_isi_s=burst_isi_s,
                min_burst_spikes=min_burst_spikes,
                min_acg_pairs=min_acg_pairs,
                valid_duration_s=duration,
                burst_isi_median_factor=burst_isi_median_factor,
            )
            firing_rate = (
                float(len(times) / duration) if duration > 0 else np.nan
            )
            row: dict[str, Any] = {
                "recording_id": str(recording_id),
                "unit_id": unit_id,
                "unit_key": f"{recording_id}::{unit_id}",
                "baseline_label": str(baseline_label),
                "baseline_scope": "declared_baseline_only",
                "baseline_valid_duration_s": duration,
                "baseline_n_clean_intervals": int(len(rate_intervals)),
                "baseline_n_spikes": int(len(times)),
                "firing_rate_hz": firing_rate,
                **train,
                **_baseline_stationarity(
                    times,
                    rate_intervals,
                    n_windows=stationarity_windows,
                    rate_floor_hz=rate_floor_hz,
                ),
            }
            row["log1p_firing_rate_hz"] = (
                float(np.log1p(firing_rate))
                if np.isfinite(firing_rate) and firing_rate >= 0
                else np.nan
            )
            # The clustering encoding of the burst block. ``_finite_or_zero``
            # is the ONLY place a missing conditional-on-bursting statistic is
            # turned into a number: a non-bursting unit sits at the finite
            # origin of the burst block instead of being dropped from the fit.
            # ``burst_rate_per_min`` is NaN only when the clean baseline has
            # zero duration, and such units are excluded by the duration gate
            # regardless; routing it through the same helper keeps that
            # substitution explicit rather than an accident of ``max(0.0, nan)``
            # (which silently returns 0.0 depending on argument order).
            row["log1p_burst_rate_per_min"] = float(
                np.log1p(max(0.0, _finite_or_zero(row["burst_rate_per_min"])))
            )
            row["log1p_mean_burst_duration_ms"] = float(
                np.log1p(
                    max(0.0, _finite_or_zero(row["mean_burst_duration_ms"]))
                )
            )
            row["log1p_mean_spikes_per_burst"] = float(
                np.log1p(
                    max(0.0, _finite_or_zero(row["mean_spikes_per_burst"]))
                )
            )
            rows.append(row)
    return pd.DataFrame(rows)


def _stability_group_column(
    table: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[str | None, list[str]]:
    """Pick the first FULLY annotated stability-group column.

    A partially populated column (e.g. 3 of 40 units annotated) must not be
    used: filling the gaps would fabricate a "missing" pseudo-group that
    nominally satisfies the >=2-groups gate and lets leave-one-group-out and
    coverage gates pass against a group that does not exist. Such columns are
    skipped and reported so the selection summary can disclose the skip.
    Returns ``(chosen_column_or_None, skipped_columns_with_missing_values)``.
    """
    skipped: list[str] = []
    for column in config.get(
        "stability_group_columns",
        ["subject_id", "experimental_unit_id", "recording_id"],
    ):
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


def blocked_activity_transform() -> Callable[[np.ndarray], np.ndarray]:
    """Per-block leverage-clipped robust scaling with equal block weighting.

    Scaling is ``clustering.standardize`` (median/IQR, then clipped to +/-8),
    the canonical definition shared with the waveform (W) view. A bare
    ``RobustScaler`` is unbounded, so one extreme unit - a single hyperactive
    or artifact-driven train - can carry enough leverage to define a whole
    Ward/K-means A-view partition on its own, while the same unit would be
    clipped in the W view. The two views must apply ONE scaling contract or
    their phenotypes are not comparable.

    Each block is then multiplied by ``1 / sqrt(len(block))`` so the four
    blocks contribute equal total variance regardless of how many features
    each happens to contain (the squared weights sum to 1.0 per block).

    Returned as a factory so the stability audits can refit the scaler inside
    each fold instead of reusing statistics fitted on the held-out rows. The
    fold transform and the primary transform MUST be the same function, or the
    stability audit measures a differently-scaled problem than the one that was
    selected. Input columns must be ordered as ``ACTIVITY_FEATURES``.
    """
    block_positions = {
        block: [ACTIVITY_FEATURES.index(str(column)) for column in columns]
        for block, columns in ACTIVITY_BLOCKS.items()
    }

    def transform(raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, dtype=float)
        matrices = []
        for positions in block_positions.values():
            weight = 1.0 / np.sqrt(len(positions))
            matrices.append(standardize(raw[:, positions]) * weight)
        if not matrices:
            return np.empty((len(raw), 0), dtype=float)
        return np.column_stack(matrices)

    return transform


def activity_feature_manifest(n_units_scaled: int) -> pd.DataFrame:
    """Declare the A-view feature blocks, weights, scaler and leakage flags.

    ``n_units_scaled`` is the number of rows the scaler was fitted on, so a
    manifest written for one waveform stratum discloses that its coordinates
    were standardized within that stratum and not on the whole cohort.
    """
    manifest_rows: list[dict[str, Any]] = []
    for block, columns in ACTIVITY_BLOCKS.items():
        manifest_rows.extend(
            {
                "feature": column,
                "feature_block": block,
                "block_weight_per_feature": 1.0 / np.sqrt(len(columns)),
                "n_features_in_block": int(len(columns)),
                # The scaler identity travels with the features: a reader of
                # the parquet must not have to guess whether extreme leverage
                # was clipped.
                "scaler": ACTIVITY_SCALER_NAME,
                "scaler_fit_n_units": int(n_units_scaled),
                "phase_scope": "declared_baseline_only",
                "group_label_used": False,
                "treatment_or_washout_features_used": False,
                "waveform_feature_used": False,
            }
            for column in columns
        )
    return pd.DataFrame(manifest_rows)


def build_activity_feature_matrix(
    features: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> ActivityFeatureMatrix:
    """Assemble the A-view fitted coordinates from an arbitrary row set.

    Applies eligibility gates, then block assembly + within-call
    standardization + block weighting + the feature manifest. Nothing here
    depends on the frame being the FULL cohort: passing the rows of a single
    waveform stratum yields coordinates standardized within that stratum,
    which is what a nested level-2 taxonomy needs (whole-cohort medians would
    place a whole stratum off-center and make its internal structure look like
    a shift rather than a split).
    """
    config = dict(config or {})
    table = features.copy()
    for column in ACTIVITY_FEATURES:
        if column not in table:
            raise ValueError(f"baseline activity feature table lacks {column}")
        table[column] = pd.to_numeric(table[column], errors="coerce")
    min_spikes = int(config.get("min_baseline_spikes", 100))
    min_pairs = int(config.get("min_gap_safe_isi_pairs", 50))
    min_acg_pairs = int(config.get("min_acg_pairs", 1))
    # The finiteness mask is evaluated on ACTIVITY_FEATURES, which contains the
    # dense ``log1p_mean_burst_duration_ms`` / ``log1p_mean_spikes_per_burst``
    # encodings and NEVER the raw ``mean_burst_duration_ms`` /
    # ``mean_spikes_per_burst`` columns. That is deliberate: a non-bursting
    # unit reports NaN in the raw conditional-on-bursting columns but is a real
    # tonic phenotype and MUST stay eligible for the fit. Referencing the raw
    # columns here would silently delete every tonic unit from the A view.
    finite = np.isfinite(table[ACTIVITY_FEATURES].to_numpy(float)).all(axis=1)
    # Units with too few pairs in the 2-100 ms ACG window report NaN ACG
    # features (they would otherwise collapse onto a fixed Jeffreys-prior
    # point and fabricate a degenerate pseudo-phenotype); name that exclusion
    # explicitly instead of hiding it inside "nonfinite_activity_feature".
    insufficient_acg = (
        pd.to_numeric(
            table["acg_pair_count_2_100ms"], errors="coerce"
        ).lt(min_acg_pairs)
        if "acg_pair_count_2_100ms" in table
        else pd.Series(False, index=table.index)
    )
    eligible = (
        table["baseline_n_spikes"].ge(min_spikes)
        & table["n_isi_pairs_cv2"].ge(min_pairs)
        & table["baseline_valid_duration_s"].gt(0)
        & ~insufficient_acg
        & finite
    )
    table["baseline_activity_qc_reason"] = np.select(
        [
            table["baseline_valid_duration_s"].le(0),
            table["baseline_n_spikes"].le(0),
            table["baseline_n_spikes"].lt(min_spikes),
            table["n_isi_pairs_cv2"].lt(min_pairs),
            insufficient_acg,
            ~finite,
        ],
        [
            "no_declared_clean_baseline",
            "no_baseline_spikes",
            "too_few_baseline_spikes",
            "too_few_gap_safe_isi_pairs",
            "insufficient_acg_pairs",
            "nonfinite_activity_feature",
        ],
        default="eligible",
    )
    kept = table.loc[eligible].copy()
    matrix = (
        blocked_activity_transform()(kept[ACTIVITY_FEATURES].to_numpy(float))
        if len(kept)
        else np.empty((len(kept), len(ACTIVITY_FEATURES)), dtype=float)
    )
    exclusion_columns = [
        "recording_id",
        "unit_id",
        "unit_key",
        "baseline_activity_qc_reason",
        "baseline_valid_duration_s",
        "baseline_n_spikes",
        "n_isi_pairs_cv2",
    ]
    if "acg_pair_count_2_100ms" in table:
        exclusion_columns.append("acg_pair_count_2_100ms")
    exclusions = table.loc[~eligible, exclusion_columns].copy()
    return ActivityFeatureMatrix(
        matrix=matrix,
        kept=kept,
        exclusions=exclusions,
        feature_manifest=activity_feature_manifest(len(kept)),
    )


def _activity_matrix(
    features: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[
    np.ndarray,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Tuple-shaped adapter over :func:`build_activity_feature_matrix`."""
    built = build_activity_feature_matrix(features, config)
    return built.matrix, built.kept, built.exclusions, built.feature_manifest


def _insufficient_activity_result(
    merged: pd.DataFrame,
    diagnostics: pd.DataFrame,
    feature_manifest: pd.DataFrame,
    exclusions: pd.DataFrame,
    reason: str,
    stability_columns_skipped: list[str] | None = None,
    method_consensus_required: bool = True,
) -> ActivityClusteringResult:
    """Return the not-clustered outcome without inventing a phenotype."""
    assignments = merged.copy()
    assignments["baseline_activity_cluster"] = "activity_invalid"
    assignments["baseline_activity_assignment_status"] = (
        "insufficient_activity_data_not_clustered"
    )
    return ActivityClusteringResult(
        assignments=assignments,
        centers=pd.DataFrame(),
        model_diagnostics=diagnostics,
        feature_manifest=feature_manifest,
        exclusions=exclusions,
        selection_summary=pd.DataFrame(
            [
                {
                    "outcome": "insufficient_units",
                    "selected_k": 1,
                    "selected_method": "none",
                    "selection_reason": reason,
                    "phase_scope": "declared_baseline_only",
                    "group_labels_used": False,
                    "gate_statistics_scope": "in_sample_grid_maximum",
                    "n_candidates_evaluated": int(len(diagnostics)),
                    "method_consensus_required": bool(
                        method_consensus_required
                    ),
                    "stability_group_column_skipped_missing_values": (
                        ";".join(stability_columns_skipped or [])
                    ),
                }
            ]
        ),
    )


def fit_activity_partition_grid(
    matrix: np.ndarray,
    kept: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    min_cluster_size: int | None = None,
    require_method_consensus: bool | None = None,
) -> ActivityPartitionFit:
    """Fit the candidate grid, evaluate the shared gates, and select a winner.

    Separated from :func:`cluster_baseline_activity` so a nested (level-2)
    taxonomy can fit the SAME contract inside one waveform stratum without
    copying the grid. Both keyword overrides default to ``None`` = "behave
    exactly as the configured full-cohort fit", so the top-level entry point is
    unchanged.

    ``min_cluster_size`` injects the minimum candidate cluster size verbatim
    (a level-2 caller must scale it to the stratum's own n; deriving it from
    the whole-cohort config inside a small stratum would forbid every split).

    ``require_method_consensus`` demotes cross-method agreement from a gate to
    an advisory diagnostic when ``False``. Within a stratum n is small and a
    second method routinely disagrees for reasons of sample size alone, so
    gating there would force-split or force-collapse the level-2 partition;
    the agreement ARI, the partner model id and the partner status are still
    computed and reported, and ``method_consensus_required`` in the returned
    diagnostics records which regime was applied.
    """
    from sklearn.mixture import GaussianMixture

    config = dict(config or {})
    if min_cluster_size is not None and int(min_cluster_size) < 2:
        raise ValueError(
            "min_cluster_size must be at least 2 to define a cluster; got "
            f"{min_cluster_size!r}"
        )
    seed = int(config.get("random_seed", 0))
    min_size = (
        int(min_cluster_size)
        if min_cluster_size is not None
        else max(
            int(config.get("min_units_per_candidate_cluster", 10)),
            int(
                np.ceil(
                    float(config.get("min_cluster_fraction", 0.05))
                    * len(kept)
                )
            ),
        )
    )
    max_k = min(
        int(config.get("max_clusters", 5)),
        max(1, len(kept) // max(1, min_size)),
    )
    confidence_threshold = float(
        config.get("minimum_assignment_probability", 0.80)
    )
    stability_repeats = int(config.get("bootstrap_repeats", 100))
    stability_raw_values = kept[ACTIVITY_FEATURES].to_numpy(float)
    stability_fold_transform = blocked_activity_transform()
    stability_column, stability_columns_skipped = _stability_group_column(
        kept, config
    )
    groups = (
        # The resolver guarantees the chosen column is fully non-null on the
        # clustered rows, so no fillna pseudo-group can be fabricated here.
        kept[stability_column].astype(str).to_numpy()
        if stability_column is not None
        else None
    )
    group_gate = bool(groups is not None and len(np.unique(groups)) >= 2)
    covariance_types = [
        str(item)
        for item in config.get("gmm_covariance_types", ["diag"])
    ]
    candidates: list[dict[str, Any]] = []
    partitions: dict[str, np.ndarray] = {}
    confidences: dict[str, np.ndarray] = {}
    models: dict[str, Any] = {}

    # ``full`` is always fitted at k=1 even when the configured candidate grid
    # excludes it: the one-cluster null must be able to express correlated
    # single continua (the A-view rate/burst features are strongly correlated),
    # otherwise a diagonal-only grid can "reject" k=1 on data that is one
    # correlated cluster.
    grid_covariance_types = list(dict.fromkeys([*covariance_types, "full"]))
    gmm_reg_covar = float(config.get("gmm_reg_covar", 1e-6))
    if len(kept) >= 2:
        for covariance in grid_covariance_types:
            component_sweep = (
                range(1, max_k + 1)
                if covariance in covariance_types
                else range(1, 2)
            )
            for k in component_sweep:
                model_id = f"gmm__{covariance}__k{k}"
                try:
                    model = GaussianMixture(
                        n_components=k,
                        covariance_type=covariance,
                        random_state=seed,
                        n_init=20,
                        reg_covar=gmm_reg_covar,
                    ).fit(matrix)
                    if not getattr(model, "converged_", True):
                        continue
                    labels = model.predict(matrix)
                    confidence = np.max(model.predict_proba(matrix), axis=1)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                stability_mean = group_stability = np.nan
                stability_successes = 0
                if k > 1:
                    (
                        stability_mean,
                        _,
                        stability_successes,
                    ) = _partition_subsample_stability(
                        matrix,
                        labels,
                        method="gmm",
                        n_clusters=k,
                        repeats=stability_repeats,
                        seed=seed,
                        covariance_type=covariance,
                        min_cluster_size=min_size,
                        raw_values=stability_raw_values,
                        fold_transform=stability_fold_transform,
                        gmm_reg_covar=gmm_reg_covar,
                    )
                    group_stability = (
                        _leave_one_group_out_stability(
                            matrix,
                            labels,
                            groups,
                            method="gmm",
                            n_clusters=k,
                            seed=seed,
                            covariance_type=covariance,
                            min_cluster_size=min_size,
                            raw_values=stability_raw_values,
                            fold_transform=stability_fold_transform,
                            gmm_reg_covar=gmm_reg_covar,
                        )
                        if group_gate
                        else np.nan
                    )
                metrics = _partition_metrics(
                    matrix,
                    labels,
                    confidence,
                    confidence_threshold=confidence_threshold,
                    groups=groups,
                    expected_k=k,
                )
                candidates.append(
                    {
                        "model_id": model_id,
                        "method": "gmm",
                        "covariance_type": covariance,
                        "n_clusters": k,
                        "bic": float(model.bic(matrix)),
                        "aic": float(model.aic(matrix)),
                        "subsample_ari_mean": stability_mean,
                        "subsample_successes": stability_successes,
                        "leave_one_group_out_ari": group_stability,
                        "stability_group_column": stability_column,
                        "group_gate_applied": group_gate,
                        **metrics,
                    }
                )
                partitions[model_id] = labels
                confidences[model_id] = confidence
                models[model_id] = model

    for method in ("kmeans", "ward"):
        for k in range(2, max_k + 1):
            model_id = f"{method}__k{k}"
            try:
                labels, confidence = _fit_partition(
                    matrix,
                    method=method,
                    n_clusters=k,
                    seed=seed,
                    min_cluster_size=min_size,
                )
            except (ValueError, np.linalg.LinAlgError):
                continue
            stability, _, successes = _partition_subsample_stability(
                matrix,
                labels,
                method=method,
                n_clusters=k,
                repeats=stability_repeats,
                seed=seed,
                min_cluster_size=min_size,
                raw_values=stability_raw_values,
                fold_transform=stability_fold_transform,
            )
            group_stability = (
                _leave_one_group_out_stability(
                    matrix,
                    labels,
                    groups,
                    method=method,
                    n_clusters=k,
                    seed=seed,
                    min_cluster_size=min_size,
                    raw_values=stability_raw_values,
                    fold_transform=stability_fold_transform,
                )
                if group_gate
                else np.nan
            )
            candidates.append(
                {
                    "model_id": model_id,
                    "method": method,
                    "covariance_type": pd.NA,
                    "n_clusters": k,
                    "bic": np.nan,
                    "aic": np.nan,
                    "subsample_ari_mean": stability,
                    "subsample_successes": successes,
                    "leave_one_group_out_ari": group_stability,
                    "stability_group_column": stability_column,
                    "group_gate_applied": group_gate,
                    # K-means/Ward confidences are remapped silhouettes, not
                    # posteriors; hold them to the silhouette gate instead of
                    # silently demanding silhouette >= 2*p - 1.
                    **_partition_metrics(
                        matrix,
                        labels,
                        confidence,
                        confidence_threshold=confidence_threshold_for_method(
                            method,
                            minimum_assignment_probability=confidence_threshold,
                            minimum_silhouette=float(
                                config.get("minimum_silhouette", 0.25)
                            ),
                        ),
                        groups=groups,
                        expected_k=k,
                    ),
                }
            )
            partitions[model_id] = labels
            confidences[model_id] = confidence

    if (
        bool(config.get("run_hdbscan", True))
        and len(kept) >= 2 * min_size
    ):
        for density_size in sorted({min_size, 2 * min_size}):
            model_id = f"hdbscan__min{density_size}"
            labels, confidence = _fit_partition(
                matrix,
                method="hdbscan",
                n_clusters=None,
                seed=seed,
                min_cluster_size=density_size,
                hdbscan_min_samples=int(
                    config.get("hdbscan_min_samples", 5)
                ),
            )
            k = int(len(np.unique(labels[labels >= 0])))
            stability, _, successes = _partition_subsample_stability(
                matrix,
                labels,
                method="hdbscan",
                n_clusters=None,
                repeats=stability_repeats,
                seed=seed,
                min_cluster_size=density_size,
                hdbscan_min_samples=int(
                    config.get("hdbscan_min_samples", 5)
                ),
                raw_values=stability_raw_values,
                fold_transform=stability_fold_transform,
            )
            group_stability = (
                _leave_one_group_out_stability(
                    matrix,
                    labels,
                    groups,
                    method="hdbscan",
                    n_clusters=None,
                    seed=seed,
                    min_cluster_size=density_size,
                    hdbscan_min_samples=int(
                        config.get("hdbscan_min_samples", 5)
                    ),
                    raw_values=stability_raw_values,
                    fold_transform=stability_fold_transform,
                )
                if group_gate
                else np.nan
            )
            candidates.append(
                {
                    "model_id": model_id,
                    "method": "hdbscan",
                    "covariance_type": pd.NA,
                    "n_clusters": k,
                    "bic": np.nan,
                    "aic": np.nan,
                    "subsample_ari_mean": stability,
                    "subsample_successes": successes,
                    "leave_one_group_out_ari": group_stability,
                    "stability_group_column": stability_column,
                    "group_gate_applied": group_gate,
                    **_partition_metrics(
                        matrix,
                        labels,
                        confidence,
                        confidence_threshold=confidence_threshold,
                        groups=groups,
                    ),
                }
            )
            partitions[model_id] = labels
            confidences[model_id] = confidence

    gate_thresholds = GateThresholds.from_config(config)
    if require_method_consensus is not None:
        # Explicit caller override beats the config default; the flag is echoed
        # into the diagnostics below so the audit trail never has to guess
        # whether consensus gated this fit.
        gate_thresholds = replace(
            gate_thresholds,
            require_method_consensus=bool(require_method_consensus),
        )

    diagnostics = pd.DataFrame(candidates)
    if diagnostics.empty:
        return ActivityPartitionFit(
            diagnostics=diagnostics,
            partitions=partitions,
            confidences=confidences,
            selected_model_id=None,
            selected=None,
            outcome="insufficient_units",
            selection_reason="no_estimable_activity_model",
            minimum_cluster_size=min_size,
            max_k=max_k,
            confidence_threshold=confidence_threshold,
            stability_group_column=stability_column,
            stability_group_columns_skipped=stability_columns_skipped,
            require_method_consensus=gate_thresholds.require_method_consensus,
            gate_thresholds=gate_thresholds,
        )

    # The k=1 null is the BEST one-component model across covariance families
    # (always including ``full``): a candidate must beat a null that can
    # express correlated single continua. The shared engine primitive
    # enforces that contract in one place for both phenotype views; k=1 GMM
    # fits are deterministic, so this reproduces the grid's own k=1 BICs.
    diagnostics["bic_improvement_vs_k1"] = np.nan
    diagnostics["null_bic"] = np.nan
    diagnostics["null_bic_covariance_type"] = pd.NA
    best_null_bic, best_null_family, _ = best_k1_null_bic(
        matrix,
        covariance_types=covariance_types,
        seed=seed,
        gmm_reg_covar=float(config.get("gmm_reg_covar", 1e-6)),
        gmm_n_init=20,
    )
    if np.isfinite(best_null_bic):
        target = diagnostics["method"].eq("gmm") & diagnostics["bic"].notna()
        diagnostics.loc[target, "bic_improvement_vs_k1"] = (
            best_null_bic - diagnostics.loc[target, "bic"]
        )
        diagnostics.loc[target, "null_bic"] = best_null_bic
        diagnostics.loc[target, "null_bic_covariance_type"] = best_null_family
    diagnostics["required_minimum_cluster_size"] = min_size
    diagnostics = add_scientific_gates(
        diagnostics,
        gate_thresholds,
        stability_success_column="subsample_successes",
    )
    # Consensus partners must be a different method with the SAME realized
    # number of clusters; every activity candidate is fitted on the same rows.
    diagnostics = annotate_method_consensus(
        diagnostics,
        {model_id: (0, labels) for model_id, labels in partitions.items()},
        gate_thresholds,
    )
    # Advisory-vs-gating disclosure: ``method_agreement_ari`` is populated
    # either way, so without this column a reader cannot tell whether a
    # low-agreement candidate was rejected or merely annotated.
    diagnostics["method_consensus_required"] = bool(
        gate_thresholds.require_method_consensus
    )

    accepted = diagnostics.loc[
        diagnostics["method"].eq("gmm")
        & diagnostics["accepted"]
    ]
    if accepted.empty:
        null = diagnostics.loc[
            diagnostics["method"].eq("gmm")
            & diagnostics["n_clusters"].eq(1)
        ].sort_values(["bic", "covariance_type"])
        if null.empty:
            # Every GMM fit failed, so there is no k=1 null to fall back on.
            return ActivityPartitionFit(
                diagnostics=diagnostics,
                partitions=partitions,
                confidences=confidences,
                selected_model_id=None,
                selected=None,
                outcome="insufficient_units",
                selection_reason="no_estimable_gmm_null_model",
                minimum_cluster_size=min_size,
                max_k=max_k,
                confidence_threshold=confidence_threshold,
                stability_group_column=stability_column,
                stability_group_columns_skipped=stability_columns_skipped,
                require_method_consensus=(
                    gate_thresholds.require_method_consensus
                ),
                gate_thresholds=gate_thresholds,
            )
        best = null.iloc[0]
        outcome = "single_activity_continuum"
        reason = "no_multicluster_candidate_passed_all_gates"
    else:
        best_index = max(
            accepted.index,
            key=lambda index: robustness_selection_key(
                diagnostics.loc[index], gate_thresholds
            ),
        )
        best = diagnostics.loc[best_index]
        outcome = "stable_multicluster_baseline_activity_phenotype"
        reason = "group_blind_multicluster_passed_all_gates"

    best_model_id = str(best["model_id"])
    diagnostics["selected_primary"] = diagnostics["model_id"].eq(best_model_id)
    return ActivityPartitionFit(
        diagnostics=diagnostics,
        partitions=partitions,
        confidences=confidences,
        selected_model_id=best_model_id,
        selected=best,
        outcome=outcome,
        selection_reason=reason,
        minimum_cluster_size=min_size,
        max_k=max_k,
        confidence_threshold=confidence_threshold,
        stability_group_column=stability_column,
        stability_group_columns_skipped=stability_columns_skipped,
        require_method_consensus=gate_thresholds.require_method_consensus,
        gate_thresholds=gate_thresholds,
    )


def activity_cluster_label_map(
    kept: pd.DataFrame,
    labels: np.ndarray,
    *,
    prefix: str = "A",
    order_feature: str = "log1p_firing_rate_hz",
) -> dict[int, str]:
    """Map raw cluster ids to names ordered by median activity level.

    Raw model cluster ids are arbitrary and change with the seed, so they are
    renamed by ascending median ``order_feature``: ``A1`` is always the least
    active cluster. A nested level-2 taxonomy passes its own ``prefix`` so its
    labels can never be confused with the level-1 ``A\\d+`` namespace.
    """
    if order_feature not in kept:
        raise ValueError(
            f"activity table lacks the ordering feature {order_feature!r}"
        )
    raw_labels = np.asarray(labels, dtype=int)
    # Density-method noise (-1) is not a cluster and must not consume a rank,
    # otherwise a partition with noise would be named A2..Ak with no A1. The
    # caller renders unmapped labels as ``activity_noise``.
    assigned = kept.loc[raw_labels >= 0].assign(_raw=raw_labels[raw_labels >= 0])
    sort_cols = [order_feature]
    for tie_col in ("log1p_burst_rate_per_min", "isi_cv", "log1p_acg_short_pair_fraction"):
        if tie_col in assigned.columns and tie_col != order_feature:
            sort_cols.append(tie_col)
    meds = assigned.groupby("_raw")[sort_cols].median().reset_index()
    order = meds.sort_values(sort_cols + ["_raw"], na_position="last")["_raw"].tolist()
    return {int(raw): f"{prefix}{rank + 1}" for rank, raw in enumerate(order)}


def cluster_baseline_activity(
    features: pd.DataFrame,
    recordings: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> ActivityClusteringResult:
    """Fit validated baseline-only activity phenotypes with a k=1 null.

    The full-cohort entry point: feature-matrix construction and the candidate
    grid are delegated to :func:`build_activity_feature_matrix` and
    :func:`fit_activity_partition_grid`, which a nested within-stratum taxonomy
    reuses with its own row subset and gate scaling.
    """
    config = dict(config or {})
    metadata_columns = [
        column
        for column in [
            "recording_id",
            "experimental_unit_id",
            "subject_id",
        ]
        if column in recordings
    ]
    if "recording_id" not in metadata_columns:
        raise ValueError("recordings table lacks recording_id")
    metadata = recordings[metadata_columns].drop_duplicates("recording_id").copy()
    metadata["recording_id"] = metadata["recording_id"].astype(str)
    merged = features.copy()
    merged["recording_id"] = merged["recording_id"].astype(str)
    overlap_meta = [c for c in metadata_columns if c != "recording_id" and c in merged.columns]
    if overlap_meta:
        merged = merged.drop(columns=overlap_meta)
    merged = merged.merge(
        metadata,
        on="recording_id",
        how="left",
        validate="many_to_one",
    )
    built = build_activity_feature_matrix(merged, config)
    matrix = built.matrix
    kept = built.kept
    exclusions = built.exclusions
    feature_manifest = built.feature_manifest
    # No overrides: the full-cohort fit keeps the configured minimum cluster
    # size and the configured consensus regime.
    fit = fit_activity_partition_grid(matrix, kept, config)
    diagnostics = fit.diagnostics
    confidence_threshold = fit.confidence_threshold
    stability_column = fit.stability_group_column
    stability_columns_skipped = fit.stability_group_columns_skipped
    if fit.selected_model_id is None:
        return _insufficient_activity_result(
            merged,
            diagnostics,
            feature_manifest,
            exclusions,
            fit.selection_reason,
            stability_columns_skipped=stability_columns_skipped,
            method_consensus_required=fit.require_method_consensus,
        )

    best = fit.selected
    outcome = fit.outcome
    reason = fit.selection_reason
    best_model_id = str(fit.selected_model_id)
    labels = fit.partitions[best_model_id]
    confidence = fit.confidences[best_model_id]
    if int(best["n_clusters"]) == 1:
        kept["baseline_activity_cluster"] = "single_activity_continuum"
        kept["baseline_activity_cluster_model"] = "K1_null"
        kept["baseline_activity_cluster_probability"] = 1.0
    else:
        label_map = activity_cluster_label_map(kept, labels)
        kept["baseline_activity_cluster_model"] = [
            label_map.get(int(label), "activity_noise")
            if int(label) >= 0
            else "activity_noise"
            for label in labels
        ]
        kept["baseline_activity_cluster_probability"] = confidence
        kept["baseline_activity_cluster"] = kept[
            "baseline_activity_cluster_model"
        ]
        ambiguous = (
            (labels < 0)
            | ~np.isfinite(confidence)
            | (confidence < confidence_threshold)
        )
        kept.loc[
            ambiguous, "baseline_activity_cluster"
        ] = "activity_ambiguous"

    assignment_columns = [
        "unit_key",
        "baseline_activity_cluster",
        "baseline_activity_cluster_model",
        "baseline_activity_cluster_probability",
    ]
    assignments = merged.merge(
        kept[assignment_columns],
        on="unit_key",
        how="left",
        validate="one_to_one",
    )
    assignments["baseline_activity_cluster"] = assignments[
        "baseline_activity_cluster"
    ].fillna("activity_invalid")
    assignments["baseline_activity_cluster_model"] = assignments[
        "baseline_activity_cluster_model"
    ].fillna("not_fitted")
    assignments["baseline_activity_assignment_status"] = np.select(
        [
            assignments["baseline_activity_cluster"].eq("activity_invalid"),
            assignments["baseline_activity_cluster"].eq(
                "activity_ambiguous"
            ),
            assignments["baseline_activity_cluster"].eq(
                "single_activity_continuum"
            ),
        ],
        [
            "insufficient_activity_data_not_clustered",
            "low_confidence_or_density_noise_not_assigned",
            "single_activity_continuum",
        ],
        default="stable_data_driven_baseline_activity_cluster",
    )
    assignments["baseline_activity_phase_scope"] = "declared_baseline_only"
    assignments["group_labels_used_for_clustering"] = False
    accepted_assignments = assignments.loc[
        assignments["baseline_activity_cluster"].str.match(
            r"^A\d+$", na=False
        )
    ]
    centers = (
        accepted_assignments.groupby("baseline_activity_cluster")[
            ACTIVITY_FEATURES
        ]
        .median()
        .reset_index()
        if not accepted_assignments.empty
        else pd.DataFrame()
    )
    feature_manifest["selected_k"] = int(best["n_clusters"])
    selection_summary = pd.DataFrame(
        [
            {
                "outcome": outcome,
                "selection_reason": reason,
                "selected_model_id": best_model_id,
                "selected_method": str(best["method"]),
                "selected_k": int(best["n_clusters"]),
                "selected_covariance_type": best["covariance_type"],
                "n_units_total": int(len(assignments)),
                "n_units_eligible": int(len(kept)),
                "n_units_accepted": int(len(accepted_assignments)),
                "stability_group_column": stability_column,
                "stability_group_column_skipped_missing_values": (
                    ";".join(stability_columns_skipped)
                ),
                # Winner's-curse disclosure: every gate statistic below was
                # computed in-sample and the primary model is the maximum over
                # this candidate grid, so reported gate statistics are
                # optimistic relative to held-out data.
                "gate_statistics_scope": "in_sample_grid_maximum",
                "n_candidates_evaluated": int(len(diagnostics)),
                "required_minimum_cluster_size": int(
                    fit.minimum_cluster_size
                ),
                # Whether cross-method agreement GATED acceptance here or was
                # only reported. The full-cohort view gates by default; a
                # nested within-stratum fit demotes it to advisory.
                "method_consensus_required": bool(
                    fit.require_method_consensus
                ),
                "feature_scaler": ACTIVITY_SCALER_NAME,
                "phase_scope": "declared_baseline_only",
                "group_labels_used": False,
                "treatment_or_washout_features_used": False,
                "waveform_feature_used": False,
                "stationarity_metrics_used_for_clustering": False,
            }
        ]
    )
    return ActivityClusteringResult(
        assignments=assignments,
        centers=centers,
        model_diagnostics=diagnostics,
        feature_manifest=feature_manifest,
        exclusions=exclusions,
        selection_summary=selection_summary,
    )
