#!/usr/bin/env python3
"""Exploratory short-latency treatment-associated functional-coupling / disinhibition screen."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.ndimage import convolve1d
from scipy.stats import poisson, wilcoxon

PIPELINE_SRC = Path(__file__).resolve().parents[2]
if (PIPELINE_SRC / "maxone_mea" / "__init__.py").is_file() and str(PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(PIPELINE_SRC))

from maxone_mea.bundled_workflows.events_windows import (  # noqa: E402
    analysis_window_table,
    load_events,
    matched_duration_windows,
    phase_windows as role_phase_windows,
    resolve_role_windows,
    split_half_windows,
)
from maxone_mea.bundled_workflows.layout_cli import (  # noqa: E402
    UNCONFIGURED,
    parse_layout_args,
    require_current_detailed_analysis,
    workflow_config,
)
from maxone_mea.contracts import read_table  # noqa: E402
from maxone_mea.intervals import (  # noqa: E402
    bad_for_recording,
    normalize_id_str,
    pulse_blank_intervals,
    subtract_bad_intervals,
    total_interval_duration,
)
from maxone_mea.paths import AUTOMATIC_METRICS_NAME, CURATED_METRICS_NAME, RUN_MANIFEST_NAME  # noqa: E402
from maxone_mea.provenance import write_run_manifest  # noqa: E402

# Directories are resolved through maxone_mea.paths by configure(); nothing
# here builds a directory name or reads its location from the environment.
DERIV = UNCONFIGURED
REC_NAME = ""
SORTER_NAME = ""
METADATA_DIR = QC_DIR = ARTIFACTS_DIR = VENDOR_MUA_DIR = UNCONFIGURED
SORTING_DIR = SUA_DIR = FEATURES_DIR = NETWORK_DIR = UNCONFIGURED
DETAILED_DIR = GROUP_WAVEFORM_DIR = EVENTS_PATH = UNCONFIGURED
OUTPUT_DIR = UNCONFIGURED


def configure(layout) -> None:
    """Bind this script to one recording under one sorter."""
    global DERIV, REC_NAME, SORTER_NAME, METADATA_DIR, QC_DIR, ARTIFACTS_DIR
    global VENDOR_MUA_DIR, SORTING_DIR, SUA_DIR, FEATURES_DIR, NETWORK_DIR
    global DETAILED_DIR, GROUP_WAVEFORM_DIR, EVENTS_PATH
    EVENTS_PATH = layout.events
    DERIV = layout.derivatives
    REC_NAME = layout.recording
    SORTER_NAME = layout.sorter
    METADATA_DIR = layout.metadata
    QC_DIR = layout.qc
    ARTIFACTS_DIR = layout.artifacts
    VENDOR_MUA_DIR = layout.vendor_mua
    SORTING_DIR = layout.sorting
    SUA_DIR = layout.sua
    FEATURES_DIR = layout.features
    NETWORK_DIR = layout.network
    DETAILED_DIR = layout.sua_detailed
    GROUP_WAVEFORM_DIR = layout.group("waveform_clustering")
    global OUTPUT_DIR
    OUTPUT_DIR = layout.functional_coupling


BIN_S = 0.001
MAX_LAG_S = 0.050
CAUSAL_START_S = 0.002
CAUSAL_STOP_S = 0.010
MIN_DISTANCE_UM = 35.0
MAX_DISTANCE_UM = 300.0
MIN_THEORETICAL_BASELINE_COUNT = 2.0
MIN_SMOOTHED_BASELINE_COUNT = 3.0
NOMINAL_INHIBITORY_Z = -1.64

# All analysis windows are derived at runtime from the reviewed events table
# (metadata/events.csv) in main() via events_windows.py: full phases from the
# resolved baseline/drug/washout events, split halves and matched-duration
# windows arithmetically from those phase intervals. Nothing here is a literal
# second from any specific recording.
PHASE_WINDOWS: dict[str, tuple[float, float]] = {}
SPLIT_WINDOWS: dict[str, tuple[float, float]] = {}
MATCHED_WINDOWS: dict[str, tuple[float, float]] = {}
# Resolved baseline event id (used to select baseline condition features).
BASELINE_EVENT_ID = ""
SUPPRESSED_PATTERNS = {
    "treatment_suppressed_recovered",
    "treatment_suppressed_partial_recovery",
    "treatment_suppressed_persistent",
}
ACTIVATED_PATTERNS = {
    "treatment_activated_reversed",
    "treatment_activated_partial_reversal",
    "treatment_activated_persistent",
}


def write_table(frame: pd.DataFrame, name: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OUTPUT_DIR / f"{name}.parquet", index=False)
    frame.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)


@njit(cache=True)
def sparse_ccg(
    source: np.ndarray,
    target: np.ndarray,
    start_s: float,
    stop_s: float,
    max_lag_s: float = MAX_LAG_S,
    bin_s: float = BIN_S,
) -> np.ndarray:
    source = source[(source >= start_s) & (source < stop_s)]
    target = target[(target >= start_s) & (target < stop_s)]
    n_bins = int(round(2 * max_lag_s / bin_s))
    counts = np.zeros(n_bins, dtype=np.int64)
    for source_time in source:
        left = np.searchsorted(target, source_time - max_lag_s)
        right = np.searchsorted(target, source_time + max_lag_s)
        for target_index in range(left, right):
            lag = target[target_index] - source_time
            bin_index = int(np.floor((lag + max_lag_s) / bin_s))
            if 0 <= bin_index < n_bins:
                counts[bin_index] += 1
    return counts


LAG_CENTERS_S = np.arange(-MAX_LAG_S + BIN_S / 2, MAX_LAG_S, BIN_S)
EXT_HALF_KERNEL_S = 0.060
EXT_MAX_LAG_S = MAX_LAG_S + EXT_HALF_KERNEL_S
EXT_LAG_CENTERS_S = np.arange(-EXT_MAX_LAG_S + BIN_S / 2, EXT_MAX_LAG_S, BIN_S)
EXT_CENTER_SLICE = slice(
    int(round(EXT_HALF_KERNEL_S / BIN_S)),
    int(round(EXT_HALF_KERNEL_S / BIN_S)) + len(LAG_CENTERS_S),
)
CAUSAL_MASK = (LAG_CENTERS_S >= CAUSAL_START_S) & (
    LAG_CENTERS_S < CAUSAL_STOP_S
)
ANTI_CAUSAL_MASK = (LAG_CENTERS_S <= -CAUSAL_START_S) & (
    LAG_CENTERS_S > -CAUSAL_STOP_S
)
KERNEL_X = np.arange(-60, 61)
HOLLOW_KERNEL = np.exp(-0.5 * (KERNEL_X / 15.0) ** 2)
HOLLOW_KERNEL[np.abs(KERNEL_X) <= 10] = 0
HOLLOW_KERNEL /= HOLLOW_KERNEL.sum()


def _lag_overlap_exposure(
    clean_intervals: list[tuple[float, float]] | None,
    lag_centers_s: np.ndarray,
) -> np.ndarray:
    """Effective observation duration sum_m max(0, |I_m| - |tau|) per lag bin."""
    if not clean_intervals:
        return np.ones(len(lag_centers_s), dtype=float)
    lengths = np.asarray([max(0.0, float(right_s) - float(left_s)) for left_s, right_s in clean_intervals], dtype=float)
    abs_lags = np.abs(lag_centers_s)
    return np.maximum(0.0, lengths[:, None] - abs_lags[None, :]).sum(axis=0)


def ccg_expected(
    counts: np.ndarray,
    *,
    clean_intervals: list[tuple[float, float]] | None = None,
) -> np.ndarray:
    """Hollow-Gaussian predictor without edge-bin repetition or fragmentation roll-off."""
    arr = np.asarray(counts, dtype=float)
    if len(arr) == len(EXT_LAG_CENTERS_S):
        exp_ext = _lag_overlap_exposure(clean_intervals, EXT_LAG_CENTERS_S)
        valid_exp = exp_ext > 1e-9
        rate = np.where(valid_exp, arr / np.where(valid_exp, exp_ext, 1.0), 0.0)
        num = convolve1d(rate, HOLLOW_KERNEL, mode="constant", cval=0.0)
        den = convolve1d(valid_exp.astype(float), HOLLOW_KERNEL, mode="constant", cval=0.0)
        pred_rate = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
        return (pred_rate * exp_ext)[EXT_CENTER_SLICE]
    exp_short = _lag_overlap_exposure(clean_intervals, LAG_CENTERS_S[: len(arr)])
    valid_exp = exp_short > 1e-9
    rate = np.where(valid_exp, arr / np.where(valid_exp, exp_short, 1.0), 0.0)
    num = convolve1d(rate, HOLLOW_KERNEL, mode="constant", cval=0.0)
    den = convolve1d(valid_exp.astype(float), HOLLOW_KERNEL, mode="constant", cval=0.0)
    pred_rate = np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)
    return pred_rate * exp_short


def ccg_metrics(
    counts: np.ndarray,
    *,
    expected_override: np.ndarray | None = None,
    clean_intervals: list[tuple[float, float]] | None = None,
) -> dict[str, float]:
    if len(counts) == len(EXT_LAG_CENTERS_S):
        expected = (
            expected_override
            if expected_override is not None
            else ccg_expected(counts, clean_intervals=clean_intervals)
        )
        counts_center = counts[EXT_CENTER_SLICE]
    else:
        counts_center = counts
        expected = (
            expected_override
            if expected_override is not None
            else ccg_expected(counts_center, clean_intervals=clean_intervals)
        )
    observed_causal = int(counts_center[CAUSAL_MASK].sum())
    expected_causal = float(expected[CAUSAL_MASK].sum())
    observed_anti = int(counts_center[ANTI_CAUSAL_MASK].sum())
    expected_anti = float(expected[ANTI_CAUSAL_MASK].sum())
    causal_estimable = observed_causal > 0 or expected_causal >= 0.5
    anti_estimable = observed_anti > 0 or expected_anti >= 0.5
    return {
        "causal_observed": observed_causal,
        "causal_expected": expected_causal,
        "causal_z": (
            float((observed_causal - expected_causal) / np.sqrt(max(expected_causal, 1e-12)))
            if causal_estimable
            else np.nan
        ),
        "causal_log2_ratio": (
            float(np.log2((observed_causal + 0.5) / (expected_causal + 0.5)))
            if causal_estimable
            else np.nan
        ),
        "causal_inhibitory_p": (
            float(poisson.cdf(observed_causal, expected_causal))
            if causal_estimable
            else np.nan
        ),
        "causal_excitatory_p": (
            float(poisson.sf(observed_causal - 1, expected_causal))
            if causal_estimable
            else np.nan
        ),
        "anti_causal_observed": observed_anti,
        "anti_causal_expected": expected_anti,
        "anti_causal_z": (
            float((observed_anti - expected_anti) / np.sqrt(max(expected_anti, 1e-12)))
            if anti_estimable
            else np.nan
        ),
        "anti_causal_log2_ratio": (
            float(np.log2((observed_anti + 0.5) / (expected_anti + 0.5)))
            if anti_estimable
            else np.nan
        ),
    }


def benjamini_hochberg(values: pd.Series) -> pd.Series:
    # NaN p-values must be excluded before the minimum.accumulate step: a NaN
    # anywhere in the ranked array would propagate to EVERY q-value through the
    # cumulative minimum. NaN p maps to NaN q; only finite p-values enter the
    # ranking (with m = number of finite tests).
    p = values.to_numpy(float)
    result = np.full(len(p), np.nan)
    finite = np.isfinite(p)
    if finite.any():
        finite_p = p[finite]
        order = np.argsort(finite_p)
        ranked = finite_p[order]
        adjusted = ranked * len(finite_p) / np.arange(1, len(finite_p) + 1)
        adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
        finite_result = np.empty_like(adjusted)
        finite_result[order] = np.clip(adjusted, 0, 1)
        result[finite] = finite_result
    return pd.Series(result, index=values.index)


def build_pair_universe(
    metadata: pd.DataFrame,
    feature_table: pd.DataFrame,
    baseline_event_id: str,
) -> pd.DataFrame:
    if metadata.empty:
        return pd.DataFrame()
    baseline = feature_table.loc[
        feature_table["event_id"].astype(str) == str(baseline_event_id)
    ].set_index("unit_id")
    if baseline.empty:
        raise SystemExit(
            "unit_condition_features has no rows for the resolved baseline event "
            f"{baseline_event_id!r}"
        )
    # Metadata without a slice_side column means the whole array is one side.
    if "slice_side" in metadata.columns:
        grouped = metadata.groupby("slice_side", observed=True)
    else:
        grouped = [("full_array", metadata)]
    rows: list[dict[str, object]] = []
    for side, group in grouped:
        group = group.reset_index(drop=True)
        coordinates = group[["unit_x_um", "unit_y_um"]].to_numpy(float)
        distances = np.sqrt(
            ((coordinates[:, None, :] - coordinates[None, :, :]) ** 2).sum(axis=2)
        )
        base_aligned = baseline.reindex(group["unit_id"])
        source_spikes = pd.to_numeric(base_aligned["n_spikes"], errors="coerce").to_numpy(float)
        target_rate = pd.to_numeric(base_aligned["firing_rate_hz"], errors="coerce").to_numpy(float)
        theoretical = (
            source_spikes[:, None]
            * target_rate[None, :]
            * (CAUSAL_STOP_S - CAUSAL_START_S)
        )
        source_indices, target_indices = np.where(
            (distances >= MIN_DISTANCE_UM)
            & (distances <= MAX_DISTANCE_UM)
            & (theoretical >= MIN_THEORETICAL_BASELINE_COUNT)
        )
        for source_index, target_index in zip(source_indices, target_indices):
            source = group.iloc[source_index]
            target = group.iloc[target_index]
            rows.append(
                {
                    "source_unit_id": source["unit_id"],
                    "target_unit_id": target["unit_id"],
                    "slice_side": side,
                    "distance_um": float(distances[source_index, target_index]),
                    "baseline_theoretical_causal_count": float(
                        theoretical[source_index, target_index]
                    ),
                    "source_activity_pattern": source["activity_pattern"],
                    "source_activity_pattern_label": source[
                        "activity_pattern_label"
                    ],
                    "target_activity_pattern": target["activity_pattern"],
                    "target_activity_pattern_label": target[
                        "activity_pattern_label"
                    ],
                    "source_waveform_cluster": source["waveform_cluster"],
                    "source_cluster_label": source["cluster_label"],
                    "target_waveform_cluster": target["waveform_cluster"],
                    "target_cluster_label": target["cluster_label"],
                    "source_trough_to_peak_ms": source["trough_to_peak_ms"],
                    "target_trough_to_peak_ms": target["trough_to_peak_ms"],
                    "source_x_um": source["unit_x_um"],
                    "source_y_um": source["unit_y_um"],
                    "target_x_um": target["unit_x_um"],
                    "target_y_um": target["unit_y_um"],
                    "is_disinhibition_motif_pair": (
                        source["activity_pattern"] in SUPPRESSED_PATTERNS
                        and target["activity_pattern"] in ACTIVATED_PATTERNS
                    ),
                }
            )
    return pd.DataFrame(rows)


def add_unit_phase_rates(
    pairs: pd.DataFrame, assignments: pd.DataFrame
) -> pd.DataFrame:
    columns = [
        "unit_id",
        "baseline_rate_hz",
        "treatment_rate_hz",
        "recovery_rate_hz",
        "treatment_vs_baseline_log2fc",
        "recovery_vs_treatment_log2fc",
    ]
    source = assignments[columns].rename(
        columns={column: f"source_{column}" for column in columns if column != "unit_id"}
    )
    target = assignments[columns].rename(
        columns={column: f"target_{column}" for column in columns if column != "unit_id"}
    )
    table = pairs.merge(
        source,
        left_on="source_unit_id",
        right_on="unit_id",
        how="left",
        validate="many_to_one",
    ).drop(columns="unit_id")
    table = table.merge(
        target,
        left_on="target_unit_id",
        right_on="unit_id",
        how="left",
        validate="many_to_one",
    ).drop(columns="unit_id")
    return table


def _merge_bad_with_pulses(
    bad_df: pd.DataFrame, pulse_bad: pd.DataFrame | None
) -> pd.DataFrame:
    if pulse_bad is None or pulse_bad.empty:
        return bad_df
    parts = [pulse_bad]
    if not bad_df.empty:
        parts.append(bad_df.assign(recording_id=REC_NAME))
    return bad_for_recording(pd.concat(parts, ignore_index=True), REC_NAME)


def compute_pair_metrics(
    pairs: pd.DataFrame,
    spikes_by_unit: dict[str, np.ndarray],
    bad_intervals: pd.DataFrame | None = None,
    *,
    unit_channels: dict[str, str] | None = None,
    pulse_bad: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows: list[dict[str, object]] = []
    motif_ccg_rows: list[dict[str, object]] = []
    all_windows = {**PHASE_WINDOWS, **SPLIT_WINDOWS, **MATCHED_WINDOWS}
    use_pair_local = (
        bad_intervals is not None
        and not bad_intervals.empty
        and "channel_id" in bad_intervals.columns
        and bool(bad_intervals["channel_id"].notna().any())
        and bool(unit_channels)
    )
    default_bad = _merge_bad_with_pulses(bad_for_recording(bad_intervals, REC_NAME), pulse_bad)
    default_segments = {
        name: subtract_bad_intervals(left, right, default_bad)
        for name, (left, right) in all_windows.items()
    }
    pair_seg_cache: dict[tuple[str, ...], dict[str, list[tuple[float, float]]]] = {}
    for pair in pairs.itertuples(index=False):
        source = spikes_by_unit.get(pair.source_unit_id, np.empty(0, dtype=float))
        target = spikes_by_unit.get(pair.target_unit_id, np.empty(0, dtype=float))
        if use_pair_local and unit_channels is not None:
            ch_src = unit_channels.get(str(pair.source_unit_id))
            ch_tgt = unit_channels.get(str(pair.target_unit_id))
            pair_chs = tuple(sorted({ch for ch in (ch_src, ch_tgt) if ch}))
            if pair_chs not in pair_seg_cache:
                pair_bad = _merge_bad_with_pulses(
                    bad_for_recording(bad_intervals, REC_NAME, channel_ids=pair_chs),
                    pulse_bad,
                )
                pair_seg_cache[pair_chs] = {
                    name: subtract_bad_intervals(left, right, pair_bad)
                    for name, (left, right) in all_windows.items()
                }
            segments = pair_seg_cache[pair_chs]
        else:
            segments = default_segments
        row: dict[str, object] = {
            column: getattr(pair, column) for column in pairs.columns
        }
        phase_curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for window_name, clean in segments.items():
            ext_counts = np.zeros(len(EXT_LAG_CENTERS_S), dtype=np.int64)
            for left, right in clean:
                # searchsorted slices keep the work proportional to clean spikes.
                a, b = np.searchsorted(source, [left, right])
                c, d = np.searchsorted(target, [left, right])
                ext_counts += sparse_ccg(
                    source[a:b], target[c:d], left, right, max_lag_s=EXT_MAX_LAG_S
                )
            counts = ext_counts[EXT_CENTER_SLICE]
            expected = (
                ccg_expected(ext_counts, clean_intervals=clean)
                if clean
                else np.zeros(len(LAG_CENTERS_S))
            )
            row[f"{window_name}_valid_duration_s"] = total_interval_duration(clean)
            metrics = ccg_metrics(counts, expected_override=expected)
            for key, value in metrics.items():
                row[f"{window_name}_{key}"] = value if clean else np.nan
            if clean and window_name in PHASE_WINDOWS:
                phase_curves[window_name] = (counts, expected)
        metric_rows.append(row)
        if pair.is_disinhibition_motif_pair:
            for phase, (counts, expected) in phase_curves.items():
                for lag_s, observed, predicted in zip(
                    LAG_CENTERS_S, counts, expected
                ):
                    motif_ccg_rows.append(
                        {
                            "source_unit_id": pair.source_unit_id,
                            "target_unit_id": pair.target_unit_id,
                            "slice_side": pair.slice_side,
                            "source_activity_pattern": pair.source_activity_pattern,
                            "target_activity_pattern": pair.target_activity_pattern,
                            "source_waveform_cluster": pair.source_waveform_cluster,
                            "target_waveform_cluster": pair.target_waveform_cluster,
                            "distance_um": pair.distance_um,
                            "phase": phase,
                            "lag_ms": 1000 * lag_s,
                            "observed_count": int(observed),
                            "hollow_gaussian_expected_count": float(predicted),
                        }
                    )
    return pd.DataFrame(metric_rows), pd.DataFrame(motif_ccg_rows)


def classify_edges(table: pd.DataFrame) -> pd.DataFrame:
    table = table.copy()
    table["baseline_inhibitory_q_all"] = benjamini_hochberg(
        table["baseline_causal_inhibitory_p"]
    )
    table["baseline_excitatory_q_all"] = benjamini_hochberg(
        table["baseline_causal_excitatory_p"]
    )
    motif = table["is_disinhibition_motif_pair"]
    table["baseline_inhibitory_q_motif"] = np.nan
    if motif.any():
        table.loc[motif, "baseline_inhibitory_q_motif"] = benjamini_hochberg(
            table.loc[motif, "baseline_causal_inhibitory_p"]
        )
    table["baseline_split_halves_negative"] = (
        (table["baseline_half1_causal_log2_ratio"] < 0)
        & (table["baseline_half2_causal_log2_ratio"] < 0)
    )
    table["baseline_direction_specific"] = table["baseline_anti_causal_z"] > -1
    table["baseline_nominal_negative_edge"] = (
        (table["baseline_causal_expected"] >= MIN_SMOOTHED_BASELINE_COUNT)
        & (table["baseline_causal_z"] <= NOMINAL_INHIBITORY_Z)
        & table["baseline_direction_specific"]
        & table["baseline_split_halves_negative"]
    )
    table["baseline_fdr_negative_edge"] = (
        table["baseline_nominal_negative_edge"]
        & (table["baseline_inhibitory_q_all"] < 0.05)
    )
    table["treatment_minus_baseline_coupling_log2"] = (
        table["treatment_causal_log2_ratio"] - table["baseline_causal_log2_ratio"]
    )
    table["matched_treatment_minus_baseline_coupling_log2"] = (
        table["treatment_matched_causal_log2_ratio"]
        - table["baseline_matched_causal_log2_ratio"]
    )
    table["exploratory_disinhibition_candidate"] = (
        table["is_disinhibition_motif_pair"]
        & table["baseline_nominal_negative_edge"]
        & (table["treatment_causal_expected"] >= MIN_SMOOTHED_BASELINE_COUNT)
        & (table["treatment_minus_baseline_coupling_log2"] > 0.5)
    )
    table["fdr_supported_disinhibition_candidate"] = (
        table["exploratory_disinhibition_candidate"]
        & table["baseline_fdr_negative_edge"]
    )
    return table


def summarize_pattern_network(table: pd.DataFrame) -> pd.DataFrame:
    return (
        table.groupby(
            [
                "source_activity_pattern",
                "source_activity_pattern_label",
                "target_activity_pattern",
                "target_activity_pattern_label",
            ],
            observed=True,
        )
        .agg(
            n_analyzable_directed_pairs=("source_unit_id", "size"),
            median_baseline_coupling_log2=("baseline_causal_log2_ratio", "median"),
            median_treatment_coupling_log2=("treatment_causal_log2_ratio", "median"),
            median_treatment_minus_baseline_coupling_log2=(
                "treatment_minus_baseline_coupling_log2",
                "median",
            ),
            fraction_baseline_nominal_negative=(
                "baseline_nominal_negative_edge",
                "mean",
            ),
            n_baseline_nominal_negative=("baseline_nominal_negative_edge", "sum"),
            n_baseline_fdr_negative=("baseline_fdr_negative_edge", "sum"),
            n_exploratory_disinhibition_candidates=(
                "exploratory_disinhibition_candidate",
                "sum",
            ),
        )
        .reset_index()
    )


def aggregate_motif_ccg(ccg: pd.DataFrame) -> pd.DataFrame:
    if ccg.empty:
        # No motif pairs: return an empty but fully-typed table so downstream
        # writers and plots see a stable schema instead of a traceback.
        return pd.DataFrame(
            columns=[
                "phase",
                "lag_ms",
                "n_pairs",
                "summed_observed_count",
                "summed_expected_count",
                "observed_over_expected",
                "log2_observed_over_expected",
            ]
        )
    return (
        ccg.groupby(["phase", "lag_ms"], observed=True)
        .agg(
            n_pairs=("source_unit_id", "size"),
            summed_observed_count=("observed_count", "sum"),
            summed_expected_count=("hollow_gaussian_expected_count", "sum"),
        )
        .reset_index()
        .assign(
            observed_over_expected=lambda x: (
                x["summed_observed_count"] + 0.5
            )
            / (x["summed_expected_count"] + 0.5),
            log2_observed_over_expected=lambda x: np.log2(
                x["observed_over_expected"]
            ),
        )
    )


def summarize_disinhibition_motif(
    motif: pd.DataFrame, aggregate: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    motif_eval = motif.copy()
    for phase_name in ("baseline", "treatment", "recovery"):
        exp_col = f"{phase_name}_causal_expected"
        val_col = f"{phase_name}_causal_log2_ratio"
        if exp_col in motif_eval.columns and val_col in motif_eval.columns:
            low_exp = (
                pd.to_numeric(motif_eval[exp_col], errors="coerce").fillna(0.0)
                < MIN_SMOOTHED_BASELINE_COUNT
            )
            motif_eval.loc[low_exp, val_col] = np.nan
    if {"baseline_causal_expected", "treatment_causal_expected"} <= set(motif_eval.columns):
        est_pair = (
            pd.to_numeric(motif_eval["baseline_causal_expected"], errors="coerce").fillna(0.0)
            >= MIN_SMOOTHED_BASELINE_COUNT
        ) & (
            pd.to_numeric(motif_eval["treatment_causal_expected"], errors="coerce").fillna(0.0)
            >= MIN_SMOOTHED_BASELINE_COUNT
        )
        motif_eval.loc[~est_pair, "treatment_minus_baseline_coupling_log2"] = np.nan
        n_estimable_pairs = int(est_pair.sum())
    else:
        n_estimable_pairs = int(motif_eval["treatment_minus_baseline_coupling_log2"].notna().sum())
    source_level = (
        motif_eval.groupby("source_unit_id", observed=True)
        .agg(
            source_waveform_cluster=("source_waveform_cluster", "first"),
            n_target_pairs=("target_unit_id", "size"),
            mean_baseline_coupling_log2=("baseline_causal_log2_ratio", "mean"),
            mean_treatment_coupling_log2=("treatment_causal_log2_ratio", "mean"),
            mean_recovery_coupling_log2=("recovery_causal_log2_ratio", "mean"),
            mean_treatment_minus_baseline_coupling_log2=(
                "treatment_minus_baseline_coupling_log2",
                "mean",
            ),
        )
        .reset_index()
    )
    rng = np.random.default_rng(20260715)
    values = source_level[
        [
            "mean_baseline_coupling_log2",
            "mean_treatment_coupling_log2",
            "mean_recovery_coupling_log2",
            "mean_treatment_minus_baseline_coupling_log2",
        ]
    ].to_numpy(float)
    if len(values):
        means = np.full(4, np.nan, dtype=float)
        lower = np.full(4, np.nan, dtype=float)
        upper = np.full(4, np.nan, dtype=float)
        for col_i in range(values.shape[1]):
            col_vals = values[:, col_i]
            col_vals = col_vals[np.isfinite(col_vals)]
            if len(col_vals):
                draws = col_vals[rng.integers(0, len(col_vals), size=(10_000, len(col_vals)))].mean(axis=1)
                means[col_i] = float(col_vals.mean())
                lower[col_i] = float(np.quantile(draws, 0.025))
                upper[col_i] = float(np.quantile(draws, 0.975))
    else:
        means = np.full(4, np.nan)
        lower = np.full(4, np.nan)
        upper = np.full(4, np.nan)

    aggregate_values: dict[str, float] = {}
    for phase, group in aggregate.groupby("phase", observed=True):
        causal = group.loc[
            (group["lag_ms"] >= 1000 * CAUSAL_START_S)
            & (group["lag_ms"] < 1000 * CAUSAL_STOP_S)
        ]
        observed = float(causal["summed_observed_count"].sum())
        expected = float(causal["summed_expected_count"].sum())
        aggregate_values[f"{phase}_aggregate_causal_observed"] = observed
        aggregate_values[f"{phase}_aggregate_causal_expected"] = expected
        if observed > 0 or expected >= 0.5:
            aggregate_values[f"{phase}_aggregate_observed_over_expected"] = (
                observed + 0.5
            ) / (expected + 0.5)
            aggregate_values[f"{phase}_aggregate_coupling_log2"] = float(
                np.log2((observed + 0.5) / (expected + 0.5))
            )
        else:
            aggregate_values[f"{phase}_aggregate_observed_over_expected"] = np.nan
            aggregate_values[f"{phase}_aggregate_coupling_log2"] = np.nan
    differences = motif_eval["treatment_minus_baseline_coupling_log2"].to_numpy(float)
    differences = differences[np.isfinite(differences)]
    if differences.size and np.any(differences != 0):
        paired_p = float(wilcoxon(differences).pvalue)
    else:
        paired_p = float("nan")
    row = {
        "n_motif_pairs": len(motif),
        "n_estimable_motif_pairs": n_estimable_pairs,
        "n_source_units": motif["source_unit_id"].nunique(),
        "n_target_units": motif["target_unit_id"].nunique(),
        "n_nominal_baseline_negative_pairs": int(
            motif["baseline_nominal_negative_edge"].sum()
        ),
        "n_exploratory_disinhibition_candidates": int(
            motif["exploratory_disinhibition_candidate"].sum()
        ),
        "n_fdr_supported_disinhibition_candidates": int(
            motif["fdr_supported_disinhibition_candidate"].sum()
        ),
        "mean_source_level_baseline_coupling_log2": float(means[0]),
        "mean_source_level_baseline_coupling_log2_ci_low": float(lower[0]),
        "mean_source_level_baseline_coupling_log2_ci_high": float(upper[0]),
        "mean_source_level_treatment_coupling_log2": float(means[1]),
        "mean_source_level_treatment_coupling_log2_ci_low": float(lower[1]),
        "mean_source_level_treatment_coupling_log2_ci_high": float(upper[1]),
        "mean_source_level_recovery_coupling_log2": float(means[2]),
        "mean_source_level_recovery_coupling_log2_ci_low": float(lower[2]),
        "mean_source_level_recovery_coupling_log2_ci_high": float(upper[2]),
        "mean_source_level_treatment_minus_baseline_coupling_log2": float(means[3]),
        "mean_source_level_treatment_minus_baseline_coupling_log2_ci_low": float(
            lower[3]
        ),
        "mean_source_level_treatment_minus_baseline_coupling_log2_ci_high": float(
            upper[3]
        ),
        "pair_level_wilcoxon_treatment_vs_baseline_p_descriptive": paired_p,
        **aggregate_values,
        "analysis_note": (
            f"{len(motif)} suppressed-to-activated motif pair(s) analyzed"
            if len(motif)
            else "No suppressed-to-activated motif pairs; nothing to analyze."
        ),
        "inference_note": (
            "Exploratory within-recording functional coupling; units and pairs are "
            "technical observations nested within the analyzed recording, not independent "
            "biological replicates."
        ),
    }
    waveform_summary = (
        motif_eval.groupby("source_waveform_cluster", observed=True)
        .agg(
            n_pairs=("source_unit_id", "size"),
            n_source_units=("source_unit_id", "nunique"),
            median_baseline_coupling_log2=("baseline_causal_log2_ratio", "median"),
            median_treatment_coupling_log2=("treatment_causal_log2_ratio", "median"),
            median_treatment_minus_baseline_coupling_log2=(
                "treatment_minus_baseline_coupling_log2",
                "median",
            ),
            n_exploratory_candidates=(
                "exploratory_disinhibition_candidate",
                "sum",
            ),
        )
        .reset_index()
    )
    return pd.DataFrame([row]), waveform_summary


def empty_motif_summary(n_curated_sua: int, n_pairs: int, reason: str) -> pd.DataFrame:
    """One-row summary with a stable schema for the nothing-to-analyze case."""
    row: dict[str, object] = {
        "n_motif_pairs": 0,
        "n_estimable_motif_pairs": 0,
        "n_source_units": 0,
        "n_target_units": 0,
        "n_nominal_baseline_negative_pairs": 0,
        "n_exploratory_disinhibition_candidates": 0,
        "n_fdr_supported_disinhibition_candidates": 0,
        "pair_level_wilcoxon_treatment_vs_baseline_p_descriptive": np.nan,
        "analysis_note": reason,
        "inference_note": (
            "Exploratory within-recording functional coupling; units and pairs are "
            "technical observations nested within the analyzed recording, not independent "
            "biological replicates."
        ),
        "n_curated_sua": int(n_curated_sua),
        "n_analyzable_directed_pairs": int(n_pairs),
    }
    for phase in ("baseline", "treatment", "recovery", "treatment_minus_baseline"):
        row[f"mean_source_level_{phase}_coupling_log2"] = np.nan
        row[f"mean_source_level_{phase}_coupling_log2_ci_low"] = np.nan
        row[f"mean_source_level_{phase}_coupling_log2_ci_high"] = np.nan
    return pd.DataFrame([row])


def main() -> int:
    layout = parse_layout_args(__doc__)
    require_current_detailed_analysis(layout)
    pipeline_config = workflow_config(layout)
    configure(layout)
    # Resolve every analysis window from the reviewed events table (same
    # loading/prefix conventions as analyze_sua_detailed); require three
    # distinct baseline/treatment/recovery events or fail loudly.
    events = load_events(EVENTS_PATH, REC_NAME)
    spikes = pd.read_parquet(FEATURES_DIR / "sorted_unit_spikes.parquet")
    sorting_summary_path = SORTING_DIR / "sorting_summary.json"
    sorting_duration_s: float | None = None
    if sorting_summary_path.is_file():
        ss_payload = json.loads(sorting_summary_path.read_text(encoding="utf-8"))
        for dur_key in ("duration_s", "total_duration_s", "sorting_duration_s"):
            raw_dur = ss_payload.get(dur_key)
            if raw_dur is not None:
                try:
                    cand_dur = float(raw_dur)
                    if np.isfinite(cand_dur) and cand_dur > 0:
                        sorting_duration_s = cand_dur
                        break
                except (TypeError, ValueError):
                    pass
    if sorting_duration_s is None and "sorting_duration_s" in spikes.columns and not spikes.empty:
        dur_vals = pd.to_numeric(spikes["sorting_duration_s"], errors="coerce").dropna()
        if not dur_vals.empty and np.isfinite(float(dur_vals.max())) and float(dur_vals.max()) > 0:
            sorting_duration_s = float(dur_vals.max())
    if sorting_duration_s is not None:
        events["start_s"] = pd.to_numeric(events["start_s"], errors="coerce").clip(
            lower=0.0, upper=sorting_duration_s
        )
        events["stop_s"] = pd.to_numeric(events["stop_s"], errors="coerce").clip(
            lower=0.0, upper=sorting_duration_s
        )
    role_windows = resolve_role_windows(events)
    global PHASE_WINDOWS, SPLIT_WINDOWS, MATCHED_WINDOWS, BASELINE_EVENT_ID
    PHASE_WINDOWS = role_phase_windows(role_windows)
    SPLIT_WINDOWS = split_half_windows(role_windows)
    MATCHED_WINDOWS = matched_duration_windows(role_windows)
    BASELINE_EVENT_ID = role_windows["baseline"].event_id
    window_table = analysis_window_table(role_windows)
    bad_path = ARTIFACTS_DIR / "bad_intervals.parquet"
    raw_bad = (
        pd.read_parquet(bad_path)
        if bad_path.is_file()
        else pd.DataFrame(columns=["recording_id", "start_s", "stop_s"])
    )
    pulses_path: Path | None = None
    for cand in (
        ARTIFACTS_DIR.parent / "pulses" / "stim_pulses.parquet",
        ARTIFACTS_DIR / "stim_pulses.parquet",
        DERIV / "metadata" / "pulses.csv",
    ):
        if cand.is_file():
            pulses_path = cand
            break
    pulses_df = read_table(pulses_path) if pulses_path is not None else None
    pulse_bad = pulse_blank_intervals(pulses_df, REC_NAME)
    shared_bad = _merge_bad_with_pulses(bad_for_recording(raw_bad, REC_NAME, channel_ids=()), pulse_bad)
    window_table["valid_duration_s"] = [
        total_interval_duration(subtract_bad_intervals(row.start_s, row.stop_s, shared_bad))
        for row in window_table.itertuples(index=False)
    ]
    write_table(window_table, "phase_windows")
    print(
        "Resolved phase windows from events.csv: "
        + "; ".join(
            f"{window.role}={window.event_id} ({window.phase}) "
            f"[{window.start_s:.1f}, {window.stop_s:.1f}) s"
            for window in role_windows.values()
        )
    )
    assignments = pd.read_parquet(
        DETAILED_DIR / "sua_activity_pattern_assignments.parquet"
    )
    waveforms = pd.read_parquet(
        DETAILED_DIR / "sua_waveform_cluster_assignments.parquet"
    )
    features = pd.read_parquet(
        FEATURES_DIR / "unit_condition_features.parquet"
    )
    for table in [assignments, waveforms, features, spikes]:
        table["unit_id"] = table["unit_id"].astype(str)

    unit_channels: dict[str, str] = {}
    duplicate_excluded_units: set[str] = set()
    ch_candidates = (
        "main_channel_id",
        "extremum_channel_id",
        "channel_id",
        "best_channel",
        "peak_channel_id",
        "max_channel_id",
    )
    wf_feat_path = SUA_DIR / "unit_waveform_features.parquet"
    curated_qm = SUA_DIR / CURATED_METRICS_NAME
    auto_qm = SUA_DIR / AUTOMATIC_METRICS_NAME
    qm_path = curated_qm if curated_qm.is_file() else (auto_qm if auto_qm.is_file() else None)
    qm_df = pd.read_parquet(qm_path) if qm_path is not None else None
    for src_df in (
        pd.read_parquet(wf_feat_path) if wf_feat_path.is_file() else None,
        waveforms,
        qm_df,
    ):
        if src_df is None or src_df.empty or "unit_id" not in src_df.columns:
            continue
        sub_src = src_df
        if "recording_id" in sub_src.columns:
            sub_src = sub_src.loc[sub_src["recording_id"].astype(str) == REC_NAME]
        ch_col = next((c for c in ch_candidates if c in sub_src.columns), None)
        if ch_col is None:
            continue
        for row in sub_src[["unit_id", ch_col]].itertuples(index=False):
            uid = normalize_id_str(row[0])
            cid = normalize_id_str(row[1])
            if uid and cid and uid not in unit_channels:
                unit_channels[uid] = cid
    if qm_df is not None:
        if "recording_id" in qm_df.columns:
            qm_df = qm_df.loc[qm_df["recording_id"].astype(str) == REC_NAME]
        if "unit_id" in qm_df.columns and "duplicate_candidate_exclude" in qm_df.columns:
            dup_flags = qm_df["duplicate_candidate_exclude"].fillna(False).astype(bool)
            flagged = set(qm_df.loc[dup_flags, "unit_id"].astype(str))
            if flagged and not assignments.empty:
                all_ids = set(assignments["unit_id"].astype(str))
                if len(all_ids - flagged) > 0:
                    duplicate_excluded_units = flagged & all_ids
                    assignments = assignments.loc[
                        ~assignments["unit_id"].isin(duplicate_excluded_units)
                    ].copy()

    manifest_inputs = [
        DETAILED_DIR / "sua_activity_pattern_assignments.parquet",
        DETAILED_DIR / "sua_waveform_cluster_assignments.parquet",
        DETAILED_DIR / RUN_MANIFEST_NAME,
        FEATURES_DIR / "unit_condition_features.parquet",
        FEATURES_DIR / "sorted_unit_spikes.parquet",
    ]
    for opt_p in (bad_path, pulses_path, qm_path, sorting_summary_path):
        if opt_p is not None and opt_p.is_file():
            manifest_inputs.append(opt_p)

    metadata = assignments.merge(
        waveforms[
            [
                "unit_id",
                "unit_x_um",
                "unit_y_um",
                "trough_to_peak_ms",
            ]
        ],
        on="unit_id",
        how="left",
        validate="one_to_one",
    )
    pair_universe = build_pair_universe(metadata, features, BASELINE_EVENT_ID)
    if pair_universe.empty:
        # Clean nothing-to-analyze output instead of downstream tracebacks.
        reason = (
            "No analyzable directed pairs after distance/count filters; "
            "nothing to analyze."
        )
        print(reason)
        empty = pd.DataFrame()
        write_table(empty, "sua_functional_coupling_pairs")
        write_table(empty, "sua_disinhibition_motif_ccg_1ms")
        write_table(aggregate_motif_ccg(empty), "sua_disinhibition_motif_aggregate_ccg")
        write_table(empty, "sua_pattern_functional_network_summary")
        write_table(empty, "sua_disinhibition_motif_candidates")
        write_table(
            empty_motif_summary(
                n_curated_sua=int(assignments["unit_id"].nunique()),
                n_pairs=0,
                reason=reason,
            ),
            "sua_disinhibition_motif_summary",
        )
        write_table(empty, "sua_disinhibition_source_waveform_summary")
        write_run_manifest(
            OUTPUT_DIR / RUN_MANIFEST_NAME,
            "functional-coupling",
            manifest_inputs,
            pipeline_config,
            metadata_inputs={"events": EVENTS_PATH},
            extra={
                "recording_id": REC_NAME,
                "n_curated_sua": int(assignments["unit_id"].nunique()),
                "n_duplicate_candidates_excluded": len(duplicate_excluded_units),
                "n_analyzable_directed_pairs": 0,
                "n_motif_pairs": 0,
                "note": reason,
            },
        )
        return 0
    pairs = add_unit_phase_rates(pair_universe, assignments)
    good_spikes = spikes.loc[spikes["time_is_good"]]
    # sparse_ccg relies on np.searchsorted over the target array, which is
    # silently wrong on unsorted input; groupby preserves the parquet row
    # order, which is not guaranteed time-sorted. Sort once per unit here.
    spikes_by_unit = {
        unit_id: np.sort(group["time_s"].to_numpy(float))
        for unit_id, group in good_spikes.groupby("unit_id", observed=True)
    }
    metrics, motif_ccg = compute_pair_metrics(
        pairs,
        spikes_by_unit,
        raw_bad,
        unit_channels=unit_channels or None,
        pulse_bad=pulse_bad,
    )
    metrics = classify_edges(metrics)
    network = summarize_pattern_network(metrics)
    aggregate = aggregate_motif_ccg(motif_ccg)
    candidates = metrics.loc[
        metrics["is_disinhibition_motif_pair"]
    ].sort_values(
        [
            "exploratory_disinhibition_candidate",
            "baseline_causal_z",
        ],
        ascending=[False, True],
    )
    motif_summary, waveform_summary = summarize_disinhibition_motif(
        candidates, aggregate
    )
    # Carry the funnel-stage totals as data so figures never hard-code counts.
    motif_summary["n_curated_sua"] = int(assignments["unit_id"].nunique())
    motif_summary["n_analyzable_directed_pairs"] = int(len(metrics))

    write_table(metrics, "sua_functional_coupling_pairs")
    write_table(motif_ccg, "sua_disinhibition_motif_ccg_1ms")
    write_table(aggregate, "sua_disinhibition_motif_aggregate_ccg")
    write_table(network, "sua_pattern_functional_network_summary")
    write_table(candidates, "sua_disinhibition_motif_candidates")
    write_table(motif_summary, "sua_disinhibition_motif_summary")
    write_table(
        waveform_summary, "sua_disinhibition_source_waveform_summary"
    )
    write_run_manifest(
        OUTPUT_DIR / RUN_MANIFEST_NAME,
        "functional-coupling",
        manifest_inputs,
        pipeline_config,
        metadata_inputs={"events": EVENTS_PATH},
        extra={
            "recording_id": REC_NAME,
            "n_curated_sua": int(assignments["unit_id"].nunique()),
            "n_duplicate_candidates_excluded": len(duplicate_excluded_units),
            "n_analyzable_directed_pairs": int(len(metrics)),
            "n_motif_pairs": int(len(candidates)),
            "n_exploratory_candidates": int(candidates["exploratory_disinhibition_candidate"].sum()),
            "n_fdr_candidates": int(candidates["fdr_supported_disinhibition_candidate"].sum()),
        },
    )
    print(
        f"analyzable directed pairs={len(metrics):,}; motif pairs={len(candidates):,}; "
        f"nominal exploratory candidates={int(candidates.exploratory_disinhibition_candidate.sum())}; "
        f"FDR-supported={int(candidates.fdr_supported_disinhibition_candidate.sum())}"
    )
    columns = [
        "source_unit_id",
        "target_unit_id",
        "slice_side",
        "distance_um",
        "source_waveform_cluster",
        "target_waveform_cluster",
        "baseline_causal_observed",
        "baseline_causal_expected",
        "baseline_causal_z",
        "baseline_inhibitory_q_all",
        "treatment_causal_log2_ratio",
        "treatment_minus_baseline_coupling_log2",
        "exploratory_disinhibition_candidate",
    ]
    print(candidates.head(12)[columns].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
