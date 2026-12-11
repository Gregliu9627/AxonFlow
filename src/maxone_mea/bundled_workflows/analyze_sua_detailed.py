#!/usr/bin/env python3
"""Detailed waveform- and activity-pattern-based SUA analysis.

Generic three-role wash-in/washout analysis: it resolves the baseline, treatment
and recovery phases from the reviewed events table by their ``baseline_`` /
``drug_`` / ``washout_after_`` prefixes, so no drug name, recording name, phase
time, or unit/electrode count is hard-coded. Point it at a derivatives tree and a
recording with --derivatives / --recording-id [--sorter].
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PIPELINE_SRC = Path(__file__).resolve().parents[2]
if (PIPELINE_SRC / "maxone_mea" / "__init__.py").is_file() and str(PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(PIPELINE_SRC))

from maxone_mea.bundled_workflows.layout_cli import UNCONFIGURED, parse_layout_args, workflow_config  # noqa: E402
from maxone_mea.celltypes import _canonical_waveform  # noqa: E402
from maxone_mea.contracts import read_table  # noqa: E402
from maxone_mea.intervals import (  # noqa: E402
    bad_for_recording,
    clean_time_clock,
    mask_times_to_intervals,
    normalize_id_str,
    pulse_blank_intervals,
    subtract_bad_intervals,
)
from maxone_mea.paths import RUN_MANIFEST_NAME  # noqa: E402
from maxone_mea.provenance import (  # noqa: E402
    input_fingerprint,
    read_run_manifest,
    require_current_waveform_group,
    write_run_manifest,
)
from maxone_mea.response_patterns import (  # noqa: E402
    PATTERN_LABELS,
    PATTERN_ORDER,
    activity_pattern_sensitivity,
    classify_activity_patterns as classify_activity_patterns_robust,
)

# Directories are resolved through maxone_mea.paths by configure(); nothing
# here builds a directory name or reads its location from the environment.
DERIV = UNCONFIGURED
REC_NAME = ""
PIPELINE_CONFIG = {}
IGNORE_REVIEW = False
SORTER_NAME = ""
METADATA_DIR = QC_DIR = ARTIFACTS_DIR = VENDOR_MUA_DIR = UNCONFIGURED
SORTING_DIR = SUA_DIR = FEATURES_DIR = NETWORK_DIR = UNCONFIGURED
DETAILED_DIR = GROUP_WAVEFORM_DIR = EVENTS_PATH = UNCONFIGURED
OUT = ANALYZER = UNCONFIGURED


def configure(layout) -> None:
    """Bind this script to one recording under one sorter."""
    global DERIV, REC_NAME, SORTER_NAME, METADATA_DIR, QC_DIR, ARTIFACTS_DIR
    global VENDOR_MUA_DIR, SORTING_DIR, SUA_DIR, FEATURES_DIR, NETWORK_DIR
    global DETAILED_DIR, GROUP_WAVEFORM_DIR, EVENTS_PATH
    global PIPELINE_CONFIG, IGNORE_REVIEW
    PIPELINE_CONFIG = workflow_config(layout)
    IGNORE_REVIEW = layout.ignore_manual_curation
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
    global OUT, ANALYZER
    OUT = layout.sua_detailed
    ANALYZER = layout.sua / "sorting_analyzer"


QUALITY_TIERS = ["SUA_strict", "SUA_lenient"]
# Waveform classes are enumerated from the data at runtime (resolve_clusters).
CLUSTERS: list[str] = []
CLUSTER_LABELS: dict[str, str] = {}
# Phase roles are resolved from the events table at runtime (resolve_phase_roles).
BASELINE_PHASE = "baseline"
TREATMENT_PHASE = "treatment"
RECOVERY_PHASE = "recovery"
TRANSITION_START_S = -300.0
TRANSITION_STOP_S = 900.0
TRANSITION_BIN_S = 10.0
FULL_BIN_S = 60.0
LOG2_RESPONSE_THRESHOLD = 0.5
# Duration-independent additive rate floor (Hz). Adding a fixed *rate* is the
# duration-scaled equivalent of a per-phase count pseudocount, so a unit that is
# near-silent across two phases of very different length no longer registers a
# spurious fold change from the length ratio alone.
RATE_FLOOR_HZ = 0.001
# Sampling rate for the waveform template time axis. Resolved from the sorting
# metadata in main(); the env var / default only apply if that file is absent.
SAMPLING_RATE_HZ = float(os.environ.get("MEA_SAMPLING_RATE_HZ", 20_000.0))
TARGET_TIME_MS = np.round(np.arange(-0.5, 1.8001, 0.05), 10)


def write_table(frame: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OUT / f"{name}.parquet", index=False)
    if len(frame) > 200_000:
        frame.to_csv(OUT / f"{name}.csv.gz", index=False, compression="gzip")
    else:
        frame.to_csv(OUT / f"{name}.csv", index=False)


def bin_valid_duration(start_s: float, stop_s: float, bad: pd.DataFrame) -> float:
    clock = clean_time_clock(bad, REC_NAME)
    return max(0.0, float(clock(stop_s) - clock(start_s)))


def clip_transition_window(
    onset: float,
    rel_start: float,
    rel_stop: float,
    pre_bounds: tuple[float, float],
    post_bounds: tuple[float, float],
    rec_bounds: tuple[float, float],
) -> list[tuple[float, float]]:
    """Clip a transition-relative window to the recording and the joined phases.

    Negative offsets may only draw time from the pre-phase, positive offsets
    only from the post-phase, and both are additionally clipped to the recording
    extent, so a window that leaves the recording or crosses into a third phase
    contributes no time. Returns in-bounds absolute-time segments (may be empty).
    """
    segments: list[tuple[float, float]] = []
    for part_start, part_stop, bounds in (
        (rel_start, min(rel_stop, 0.0), pre_bounds),
        (max(rel_start, 0.0), rel_stop, post_bounds),
    ):
        if part_stop <= part_start:
            continue
        low = max(onset + part_start, float(bounds[0]), float(rec_bounds[0]))
        high = min(onset + part_stop, float(bounds[1]), float(rec_bounds[1]))
        if high > low:
            segments.append((low, high))
    return segments


def transition_mask_window(
    onset: float, bad: pd.DataFrame
) -> tuple[float, float] | None:
    """Locate the artifact pipeline's transition mask around a phase onset.

    Reads the ``condition_transition`` rows of the bad-intervals table and
    merges every such interval that contains (or transitively overlaps a chain
    containing) the onset. Returns absolute ``(start_s, stop_s)`` or ``None``
    when no transition mask covers this onset.
    """
    if bad is None or bad.empty or "reason" not in bad.columns:
        return None
    rows = bad.loc[bad["reason"].astype(str).str.contains("condition_transition", na=False)]
    if rows.empty:
        return None
    intervals = sorted(
        (float(row.start_s), float(row.stop_s)) for row in rows.itertuples(index=False)
    )
    window: tuple[float, float] | None = None
    for start, stop in intervals:
        if start <= onset <= stop:
            window = (
                (start, stop)
                if window is None
                else (min(window[0], start), max(window[1], stop))
            )
    if window is None:
        return None
    changed = True
    while changed:
        changed = False
        for start, stop in intervals:
            if start <= window[1] and stop >= window[0]:
                merged = (min(window[0], start), max(window[1], stop))
                if merged != window:
                    window = merged
                    changed = True
    return window


def _resolve_pulses_path() -> Path | None:
    """Resolve optional stimulus-pulse table matching CanonicalMEABundle precedence."""
    if ARTIFACTS_DIR is UNCONFIGURED:
        return None
    candidates = [
        ARTIFACTS_DIR.parent / "pulses" / "stim_pulses.parquet",
        ARTIFACTS_DIR / "stim_pulses.parquet",
    ]
    if METADATA_DIR is not UNCONFIGURED:
        candidates.append(METADATA_DIR / "pulses.csv")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _pulse_bad_intervals() -> pd.DataFrame:
    """Return merged stimulus pulse blank intervals for the current recording."""
    pulses_path = _resolve_pulses_path()
    if pulses_path is None:
        return pd.DataFrame(columns=["start_s", "stop_s"])
    return pulse_blank_intervals(read_table(pulses_path), REC_NAME)


def _local_and_pulse_bad(bad: pd.DataFrame) -> pd.DataFrame:
    """Return channel-local bad intervals plus stimulus pulse blanks (not shared masks already in time_is_good)."""
    parts: list[pd.DataFrame] = []
    if bad is not None and not bad.empty and "channel_id" in bad.columns:
        local_rows = bad.loc[bad["channel_id"].notna()]
        if not local_rows.empty:
            local_merged = bad_for_recording(local_rows, REC_NAME)
            if not local_merged.empty:
                parts.append(local_merged.assign(recording_id=REC_NAME))
    pulse_bad = _pulse_bad_intervals()
    if not pulse_bad.empty:
        parts.append(pulse_bad)
    if not parts:
        return pd.DataFrame(columns=["start_s", "stop_s"])
    return bad_for_recording(pd.concat(parts, ignore_index=True), REC_NAME)


def _shared_bad_with_pulses(bad: pd.DataFrame) -> pd.DataFrame:
    """Return recording mask union merged with sibling stimulus pulse blanks."""
    shared = bad_for_recording(bad, REC_NAME)
    pulse_bad = _pulse_bad_intervals()
    if pulse_bad.empty:
        return shared
    parts = [pulse_bad]
    if not shared.empty:
        parts.append(shared.assign(recording_id=REC_NAME))
    return bad_for_recording(pd.concat(parts, ignore_index=True), REC_NAME)


def _unit_bad_with_pulses(bad: pd.DataFrame, channel_id: str | None) -> pd.DataFrame:
    """Return shared + unit-channel local masks merged with stimulus pulse blanks."""
    ch_arg: tuple[str, ...] = (str(channel_id),) if (channel_id is not None and str(channel_id).strip() != "") else ()
    unit_bad = bad_for_recording(bad, REC_NAME, channel_ids=ch_arg)
    pulse_bad = _pulse_bad_intervals()
    if pulse_bad.empty:
        return unit_bad
    parts = [pulse_bad]
    if not unit_bad.empty:
        parts.append(unit_bad.assign(recording_id=REC_NAME))
    return bad_for_recording(pd.concat(parts, ignore_index=True), REC_NAME)


def build_bin_template(events: pd.DataFrame, bad: pd.DataFrame) -> pd.DataFrame:
    clock = clean_time_clock(_shared_bad_with_pulses(bad), REC_NAME)
    rows: list[dict[str, object]] = []
    for event in events.itertuples(index=False):
        ev_start = float(event.start_s)
        ev_stop = float(event.stop_s)
        if not (np.isfinite(ev_start) and np.isfinite(ev_stop) and ev_stop > ev_start):
            continue
        edges = np.arange(ev_start, ev_stop, FULL_BIN_S)
        if edges.size == 0 or not np.isclose(edges[0], ev_start):
            edges = np.insert(edges, 0, ev_start)
        if edges[-1] < ev_stop:
            edges = np.append(edges, ev_stop)
        exposures = np.maximum(0.0, np.diff(clock(edges)))
        for index in range(len(edges) - 1):
            start = float(edges[index])
            stop = float(edges[index + 1])
            rows.append(
                {
                    "event_id": event.event_id,
                    "phase": event.phase,
                    "condition": event.condition,
                    "bin_start_s": start,
                    "bin_stop_s": stop,
                    "bin_center_s": (start + stop) / 2,
                    "bin_center_min": (start + stop) / 120,
                    "valid_duration_s": float(exposures[index]),
                    "bin_width_s": stop - start,
                }
            )
    if not rows:
        return pd.DataFrame(
            {
                "event_id": pd.Series(dtype="object"),
                "phase": pd.Series(dtype="object"),
                "condition": pd.Series(dtype="object"),
                "bin_start_s": pd.Series(dtype="float64"),
                "bin_stop_s": pd.Series(dtype="float64"),
                "bin_center_s": pd.Series(dtype="float64"),
                "bin_center_min": pd.Series(dtype="float64"),
                "valid_duration_s": pd.Series(dtype="float64"),
                "bin_width_s": pd.Series(dtype="float64"),
            }
        )
    return pd.DataFrame(rows)


def _tier_mask(frame: pd.DataFrame, tiers: list[str] | tuple[str, ...]) -> pd.Series:
    mask = pd.Series(False, index=frame.index, dtype=bool)
    if "quality_tier" in frame.columns:
        mask |= frame["quality_tier"].isin(tiers)
    if "quality_tier_enhanced" in frame.columns:
        mask |= frame["quality_tier_enhanced"].isin(tiers)
    return mask


def waveform_assignments(waveforms: pd.DataFrame) -> pd.DataFrame:
    result = waveforms.loc[_tier_mask(waveforms, QUALITY_TIERS)].copy()
    result["unit_id"] = result.unit_id.astype(str)
    result["waveform_cluster"] = result["waveform_cluster"].fillna(
        "waveform_unclassified"
    )
    if "waveform_cluster_assignment_status" not in result:
        result["waveform_cluster_assignment_status"] = np.where(
            result["waveform_cluster"].eq("waveform_unclassified"),
            "unclassified_invalid_features",
            "assigned",
        )
    result["cluster_label"] = result.waveform_cluster.map(CLUSTER_LABELS)
    if result.cluster_label.isna().any():
        raise ValueError("Every curated SUA must have a waveform-cluster display label")
    # The curated SUA count is data-dependent, not a constant. Opt in to an exact
    # assertion for a specific verified run via MEA_EXPECTED_SUA; by default the
    # workflow adapts to whatever count the upstream curation produced.
    expected = os.environ.get("MEA_EXPECTED_SUA")
    if expected is not None and len(result) != int(expected):
        raise ValueError(f"Expected {expected} curated SUA, found {len(result)}")
    return result.reset_index(drop=True)


def waveform_cluster_summary(assignments: pd.DataFrame) -> pd.DataFrame:
    return (
        assignments.groupby(["waveform_cluster", "cluster_label"], observed=True)
        .agg(
            n_units=("unit_id", "size"),
            n_strict=("quality_tier", lambda x: int((x == "SUA_strict").sum())),
            n_lenient=("quality_tier", lambda x: int((x == "SUA_lenient").sum())),
            median_cluster_probability=("waveform_cluster_probability", "median"),
            median_trough_to_peak_ms=("trough_to_peak_ms", "median"),
            median_half_width_ms=("half_width_ms", "median"),
            median_repolarization_slope_per_ms=("repolarization_slope_per_ms", "median"),
            median_peak_to_peak_amplitude=("peak_to_peak_amplitude", "median"),
        )
        .reset_index()
    )


def waveform_condition_analysis(
    features: pd.DataFrame, assignments: pd.DataFrame, events: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    table = features.merge(
        assignments[["unit_id", "waveform_cluster", "cluster_label"]],
        on="unit_id",
        how="inner",
        validate="many_to_one",
    ).merge(
        events[["recording_id", "event_id", "phase"]],
        on=["recording_id", "event_id"],
        how="left",
        validate="many_to_one",
    )
    summary = (
        table.groupby(
            ["waveform_cluster", "cluster_label", "event_id", "phase", "condition"],
            observed=True,
        )
        .agg(
            n_units=("unit_id", "nunique"),
            total_spikes=("n_spikes", "sum"),
            valid_duration_s=("valid_duration_s", "first"),
            mean_unit_rate_hz=("firing_rate_hz", "mean"),
            median_unit_rate_hz=("firing_rate_hz", "median"),
            q25_unit_rate_hz=("firing_rate_hz", lambda x: float(x.quantile(0.25))),
            q75_unit_rate_hz=("firing_rate_hz", lambda x: float(x.quantile(0.75))),
            active_unit_fraction=("n_spikes", lambda x: float((x > 0).mean())),
            median_isi_s=("isi_median_s", "median"),
            median_burst_isi_fraction=("burst_isi_fraction", "median"),
        )
        .reset_index()
    )
    rows: list[dict[str, object]] = []
    comparisons = [
        (BASELINE_PHASE, TREATMENT_PHASE),
        (TREATMENT_PHASE, RECOVERY_PHASE),
        (BASELINE_PHASE, RECOVERY_PHASE),
    ]
    for (cluster, label), group in table.groupby(
        ["waveform_cluster", "cluster_label"], observed=True
    ):
        pivot = group.pivot(index="unit_id", columns="phase", values="firing_rate_hz")
        for reference, comparison in comparisons:
            ref = (
                pivot[reference].astype(float)
                if reference in pivot.columns
                else pd.Series(np.nan, index=pivot.index, dtype=float)
            )
            comp = (
                pivot[comparison].astype(float)
                if comparison in pivot.columns
                else pd.Series(np.nan, index=pivot.index, dtype=float)
            )
            delta = comp - ref
            finite_pairs = ref.notna() & comp.notna()
            finite_delta = delta.loc[finite_pairs]
            nonzero = finite_pairs & (ref > 0)
            # Percent change is undefined when the reference central rate is 0 or NaN;
            # report NaN rather than an infinity for near-silent clusters.
            mean_ref = float(ref.mean()) if ref.notna().any() else np.nan
            mean_comp = float(comp.mean()) if comp.notna().any() else np.nan
            median_ref = float(ref.median()) if ref.notna().any() else np.nan
            median_comp = float(comp.median()) if comp.notna().any() else np.nan
            rows.append(
                {
                    "waveform_cluster": cluster,
                    "cluster_label": label,
                    "reference": reference,
                    "comparison": comparison,
                    "n_units": len(pivot),
                    "mean_reference_rate_hz": mean_ref,
                    "mean_comparison_rate_hz": mean_comp,
                    "mean_rate_change_percent": (
                        100 * (mean_comp / mean_ref - 1)
                        if np.isfinite(mean_ref) and mean_ref > 0 and np.isfinite(mean_comp)
                        else np.nan
                    ),
                    "median_rate_change_percent": (
                        100 * (median_comp / median_ref - 1)
                        if np.isfinite(median_ref) and median_ref > 0 and np.isfinite(median_comp)
                        else np.nan
                    ),
                    "mean_paired_delta_hz": float(finite_delta.mean()) if not finite_delta.empty else np.nan,
                    "median_paired_delta_hz": float(finite_delta.median()) if not finite_delta.empty else np.nan,
                    "fraction_decreased": float((finite_delta < 0).mean()) if not finite_delta.empty else np.nan,
                    "fraction_increased": float((finite_delta > 0).mean()) if not finite_delta.empty else np.nan,
                    "median_ratio_nonzero_reference": (
                        float((comp[nonzero] / ref[nonzero]).median()) if nonzero.any() else np.nan
                    ),
                    "n_nonzero_reference": int(nonzero.sum()),
                    "inferential_test_run": False,
                    "inference_note": "Units are nested technical observations; no unit-level inferential p-value.",
                }
            )
    if rows:
        contrasts_df = pd.DataFrame(rows)
    else:
        contrasts_df = pd.DataFrame(
            {
                "waveform_cluster": pd.Series(dtype="object"),
                "cluster_label": pd.Series(dtype="object"),
                "reference": pd.Series(dtype="object"),
                "comparison": pd.Series(dtype="object"),
                "n_units": pd.Series(dtype="int64"),
                "mean_reference_rate_hz": pd.Series(dtype="float64"),
                "mean_comparison_rate_hz": pd.Series(dtype="float64"),
                "mean_rate_change_percent": pd.Series(dtype="float64"),
                "median_rate_change_percent": pd.Series(dtype="float64"),
                "mean_paired_delta_hz": pd.Series(dtype="float64"),
                "median_paired_delta_hz": pd.Series(dtype="float64"),
                "fraction_decreased": pd.Series(dtype="float64"),
                "fraction_increased": pd.Series(dtype="float64"),
                "median_ratio_nonzero_reference": pd.Series(dtype="float64"),
                "n_nonzero_reference": pd.Series(dtype="int64"),
                "inferential_test_run": pd.Series(dtype="bool"),
                "inference_note": pd.Series(dtype="object"),
            }
        )
    return summary, contrasts_df


def waveform_raster_order(
    assignments: pd.DataFrame, features: pd.DataFrame, events: pd.DataFrame
) -> pd.DataFrame:
    baseline_rows = events.loc[events.phase == BASELINE_PHASE, "event_id"]
    baseline_event = baseline_rows.iloc[0] if not baseline_rows.empty else None
    baseline = (
        features.loc[
            features.event_id == baseline_event, ["unit_id", "firing_rate_hz"]
        ].rename(columns={"firing_rate_hz": "baseline_rate_hz"})
        if baseline_event is not None
        else pd.DataFrame(
            {"unit_id": pd.Series(dtype="object"), "baseline_rate_hz": pd.Series(dtype="float64")}
        )
    )
    table = assignments.merge(baseline, on="unit_id", how="left", validate="one_to_one")
    pieces = []
    running = 0
    for cluster in CLUSTERS:
        group = table.loc[table.waveform_cluster == cluster].sort_values(
            ["baseline_rate_hz", "unit_id"], ascending=[False, True]
        )
        group = group.copy()
        group["cluster_raster_row"] = np.arange(len(group), dtype=int)
        group["full_raster_row"] = running + np.arange(len(group), dtype=int)
        running += len(group)
        pieces.append(group)
    if pieces:
        return pd.concat(pieces, ignore_index=True)
    empty = table.iloc[0:0].copy()
    empty["cluster_raster_row"] = pd.Series(dtype="int64")
    empty["full_raster_row"] = pd.Series(dtype="int64")
    return empty


def resolve_phase_roles(events: pd.DataFrame) -> tuple[str, str, str]:
    """Resolve baseline/treatment/recovery phases by their generic role prefixes.

    Uses the ``baseline_`` / ``drug_`` / ``washout_after_`` phase naming produced
    by the generic event parser, so the analysis carries no drug or protocol name.
    The three roles must resolve to three distinct phase events: a missing prefix
    or a role collision (e.g. an events table with only drug_/washout_ phases,
    where the baseline fallback would silently equal the treatment phase) is a
    hard error that lists the phase labels found.
    """
    phases = list(dict.fromkeys(events.sort_values("start_s")["phase"].astype(str)))

    def all_with_prefix(prefix: str) -> list[str]:
        return [phase for phase in phases if phase.startswith(prefix)]

    baseline_candidates = all_with_prefix("baseline_")
    treatment_candidates = all_with_prefix("drug_")
    recovery_candidates = all_with_prefix("washout_after_")
    for role, prefix, candidates in (
        ("baseline", "baseline_", baseline_candidates),
        ("treatment", "drug_", treatment_candidates),
        ("recovery", "washout_after_", recovery_candidates),
    ):
        if len(candidates) > 1:
            print(
                f"WARNING: multiple '{prefix}' phases {candidates} could fill the "
                f"{role} role; taking the first ({candidates[0]!r}).",
                file=sys.stderr,
            )
    baseline = baseline_candidates[0] if baseline_candidates else (phases[0] if phases else None)
    if baseline is not None and not baseline_candidates:
        print(
            "WARNING: no 'baseline_'-prefixed phase found; falling back to the "
            f"earliest phase {baseline!r} for the baseline role.",
            file=sys.stderr,
        )
    treatment = treatment_candidates[0] if treatment_candidates else None
    recovery = recovery_candidates[0] if recovery_candidates else None
    missing = [
        role
        for role, value in (("baseline", baseline), ("treatment", treatment), ("recovery", recovery))
        if value is None
    ]
    if missing:
        raise ValueError(
            "Detailed SUA analysis expects a baseline_/drug_/washout_after_ three-phase "
            f"design; could not resolve roles {missing} from phases {phases}."
        )
    resolved = (str(baseline), str(treatment), str(recovery))
    if len(set(resolved)) != 3:
        raise ValueError(
            "Detailed SUA analysis requires three distinct baseline/treatment/"
            f"recovery phase events, but resolved baseline={resolved[0]!r}, "
            f"treatment={resolved[1]!r}, recovery={resolved[2]!r} from phases "
            f"{phases}; refusing to continue with colliding roles."
        )
    return resolved


def waveform_class_sort_key(cluster: str) -> tuple[int, int, str]:
    """Sort ``waveform_class_N`` ids numerically by suffix (2 before 10)."""
    suffix = str(cluster).removeprefix("waveform_class_")
    try:
        return (0, int(suffix), "")
    except ValueError:
        return (1, 0, suffix)


def waveform_display_name(cluster: str) -> str:
    """Derive the display label from the class id suffix, never from position.

    Matches the plot script so a recording that carries a non-contiguous subset
    of the global classes (e.g. only waveform_class_1 and waveform_class_3)
    keeps the global numbering in tables and figures alike.
    """
    if cluster == "single_waveform_continuum":
        return "Single waveform continuum"
    if cluster == "waveform_invalid":
        return "Waveform invalid (QC)"
    if cluster == "waveform_unclassified":
        return "Waveform unclassified"
    if cluster.startswith("waveform_class_"):
        return f"Waveform class {cluster.removeprefix('waveform_class_')}"
    return cluster.replace("_", " ").capitalize()


def resolve_clusters(waveforms: pd.DataFrame) -> list[str]:
    """Enumerate the waveform classes present in the curated units (no fixed count)."""
    curated = waveforms.loc[_tier_mask(waveforms, QUALITY_TIERS)]
    values = {
        str(value)
        for value in curated["waveform_cluster"].fillna("waveform_unclassified").unique()
    }
    ordered = sorted(
        (value for value in values if value.startswith("waveform_class_")),
        key=waveform_class_sort_key,
    )
    return ordered + sorted(values - set(ordered))


def load_activity_pattern_config() -> dict[str, object]:
    """Read the exact activity-pattern policy preserved by postprocessing."""
    manifest_path = SUA_DIR / RUN_MANIFEST_NAME
    defaults: dict[str, object] = {
        "rate_floor_hz": RATE_FLOOR_HZ,
        "response_threshold_abs_log2fc": LOG2_RESPONSE_THRESHOLD,
        "recovery_tolerance_abs_log2fc": LOG2_RESPONSE_THRESHOLD,
        "baseline_silent_spike_max": 4,
        "minimum_total_phase_spikes": 15,
        "require_credible_direction": True,
        "credible_interval_level": 0.95,
        "sensitivity_rate_floors_hz": [0.0001, 0.001, 0.01],
        "sensitivity_thresholds_abs_log2fc": [0.32, 0.5, 1.0],
    }
    if PIPELINE_CONFIG:
        defaults.update(PIPELINE_CONFIG.get("activity_patterns", {}))
        return defaults
    if not manifest_path.exists():
        return defaults
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    defaults.update(payload.get("config", {}).get("activity_patterns", {}))
    return defaults


def build_transitions(events: pd.DataFrame) -> dict[str, dict[str, object]]:
    """Derive transition onsets from the reviewed events table (never hard-coded).

    The pre/post phase pairing follows the resolved roles; the numeric onset is
    the start of the post-phase event, so it always agrees with the metadata used
    by every other stage.
    """
    baseline, treatment, recovery = resolve_phase_roles(events)
    definitions = (
        ("treatment_onset", baseline, treatment),
        ("recovery_onset", treatment, recovery),
    )
    phase_start = events.groupby("phase")["start_s"].min()
    transitions: dict[str, dict[str, object]] = {}
    for name, pre_phase, post_phase in definitions:
        if post_phase not in phase_start.index:
            raise ValueError(
                f"events.csv has no '{post_phase}' phase; cannot locate {name} onset"
            )
        transitions[name] = {
            "time_s": float(phase_start[post_phase]),
            "pre_phase": pre_phase,
            "post_phase": post_phase,
        }
    return transitions


def waveform_transition_data(
    spikes: pd.DataFrame,
    order: pd.DataFrame,
    bad: pd.DataFrame,
    transitions: dict[str, dict[str, object]],
    events: pd.DataFrame,
    bad_intervals_available: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, dict[str, object]]]:
    shared_bad = _shared_bad_with_pulses(bad)
    clock = clean_time_clock(shared_bad, REC_NAME)
    rec_bounds = (float(events["start_s"].min()), float(events["stop_s"].max()))
    extra_excl = _local_and_pulse_bad(bad)
    extra_clean_spans = (
        subtract_bad_intervals(rec_bounds[0], rec_bounds[1], extra_excl)
        if not extra_excl.empty
        else None
    )
    spike_table = spikes.merge(
        order[
            [
                "unit_id",
                "waveform_cluster",
                "cluster_label",
                "cluster_raster_row",
                "full_raster_row",
            ]
        ],
        on="unit_id",
        how="inner",
        validate="many_to_one",
    )
    duplicate_phases = {
        str(phase): group["event_id"].astype(str).tolist()
        for phase, group in events.groupby("phase")
        if len(group) > 1
    }
    if duplicate_phases:
        raise ValueError(
            "events table has multiple rows per phase label; min/max phase bounds "
            "would silently span interleaved epochs (washout spikes would enter the "
            f"treatment-onset PSTH): {duplicate_phases}. Disambiguate repeated "
            "applications (e.g. drug_DRUG_2) in the events table."
        )
    phase_bounds = {
        str(phase): (float(group["start_s"].min()), float(group["stop_s"].max()))
        for phase, group in events.groupby("phase")
    }
    raster_parts = []
    psth_rows = []
    transition_clean_times: dict[tuple[str, str], np.ndarray] = {}
    mask_metadata: dict[str, dict[str, object]] = {}
    edges = np.arange(
        TRANSITION_START_S,
        TRANSITION_STOP_S + TRANSITION_BIN_S,
        TRANSITION_BIN_S,
    )
    for transition, metadata in transitions.items():
        onset = float(metadata["time_s"])
        pre_bounds = phase_bounds[str(metadata["pre_phase"])]
        post_bounds = phase_bounds[str(metadata["post_phase"])]
        # The realized transition window is the intersection of the nominal
        # -300..+900 s span with the recording extent and the two phases the
        # transition joins (pre-phase for negative offsets, post-phase for
        # positive offsets). Spikes outside it belong to other phases or lie
        # beyond the recording and are excluded from raster and PSTH alike.
        allowed = clip_transition_window(
            onset, TRANSITION_START_S, TRANSITION_STOP_S, pre_bounds, post_bounds, rec_bounds
        )
        current = spike_table.loc[
            (spike_table.time_s >= onset + TRANSITION_START_S)
            & (spike_table.time_s < onset + TRANSITION_STOP_S)
            & spike_table.time_is_good
        ].copy()
        times = current.time_s.to_numpy(float)
        in_bounds = np.zeros(len(current), dtype=bool)
        for low, high in allowed:
            in_bounds |= (times >= low) & (times < high)
        current = current.loc[in_bounds].copy()
        current["transition"] = transition
        current["transition_time_s"] = onset
        current["relative_time_s"] = current.time_s - onset
        raster_parts.append(current)

        # Epoch exclusion boundaries come from the artifact pipeline's
        # condition_transition bad intervals; the historical -10/+60 s literals
        # are only a fallback for a missing bad-intervals table.
        mask_window = (
            transition_mask_window(onset, bad) if bad_intervals_available else None
        )
        if not bad_intervals_available:
            mask_rel = (-10.0, 60.0)
            mask_source = "literal_fallback_bad_intervals_absent"
        elif mask_window is None:
            mask_rel = (0.0, 0.0)
            mask_source = "no_condition_transition_interval"
            print(
                f"NOTE: no condition_transition bad interval covers the {transition} "
                f"onset at {onset:.1f} s; transition epochs abut the onset with no "
                "extra exclusion.",
                file=sys.stderr,
            )
        else:
            mask_rel = (mask_window[0] - onset, mask_window[1] - onset)
            mask_source = "artifacts_bad_intervals_condition_transition"
        mask_metadata[transition] = {
            "mask_start_s": onset + mask_rel[0],
            "mask_stop_s": onset + mask_rel[1],
            "mask_relative_start_s": mask_rel[0],
            "mask_relative_stop_s": mask_rel[1],
            "source": mask_source,
        }

        current_clean = (
            current.loc[
                mask_times_to_intervals(current["time_s"].to_numpy(float), extra_clean_spans)
            ]
            if (extra_clean_spans is not None and not current.empty)
            else current
        )
        for cluster in CLUSTERS:
            n_units = int((order.waveform_cluster == cluster).sum())
            cluster_spikes = current_clean.loc[current_clean.waveform_cluster == cluster]
            values = cluster_spikes["relative_time_s"].to_numpy(float)
            transition_clean_times[(cluster, transition)] = cluster_spikes["time_s"].to_numpy(float)
            counts, _ = np.histogram(values, bins=edges)
            for index, count in enumerate(counts):
                rel_start = float(edges[index])
                rel_stop = float(edges[index + 1])
                segments = clip_transition_window(
                    onset, rel_start, rel_stop, pre_bounds, post_bounds, rec_bounds
                )
                in_bounds_duration = float(
                    sum(high - low for low, high in segments)
                )
                valid_duration = float(
                    sum(max(0.0, clock(high) - clock(low)) for low, high in segments)
                )
                psth_rows.append(
                    {
                        "waveform_cluster": cluster,
                        "cluster_label": CLUSTER_LABELS[cluster],
                        "transition": transition,
                        "pre_phase": metadata["pre_phase"],
                        "post_phase": metadata["post_phase"],
                        "transition_time_s": onset,
                        "relative_bin_start_s": rel_start,
                        "relative_bin_stop_s": rel_stop,
                        "relative_bin_center_s": (rel_start + rel_stop) / 2,
                        "clipped_relative_start_s": (
                            segments[0][0] - onset if segments else np.nan
                        ),
                        "clipped_relative_stop_s": (
                            segments[-1][1] - onset if segments else np.nan
                        ),
                        "n_units": n_units,
                        "n_spikes": int(count),
                        "valid_duration_s": valid_duration,
                        "in_bounds_duration_s": in_bounds_duration,
                        "population_rate_hz_per_unit": (
                            count / (n_units * valid_duration)
                            if n_units > 0 and valid_duration > 0
                            else np.nan
                        ),
                        "bin_width_s": TRANSITION_BIN_S,
                    }
                )
    raster = (
        pd.concat(raster_parts, ignore_index=True)
        if raster_parts
        else pd.DataFrame(
            columns=[
                "unit_id",
                "time_s",
                "waveform_cluster",
                "cluster_label",
                "cluster_raster_row",
                "full_raster_row",
                "transition",
                "transition_time_s",
                "relative_time_s",
            ]
        )
    )
    psth_cols = [
        "waveform_cluster",
        "cluster_label",
        "transition",
        "pre_phase",
        "post_phase",
        "transition_time_s",
        "relative_bin_start_s",
        "relative_bin_stop_s",
        "relative_bin_center_s",
        "clipped_relative_start_s",
        "clipped_relative_stop_s",
        "n_units",
        "n_spikes",
        "valid_duration_s",
        "in_bounds_duration_s",
        "population_rate_hz_per_unit",
        "bin_width_s",
    ]
    psth = pd.DataFrame(psth_rows, columns=psth_cols)
    epoch_cols = [
        "waveform_cluster",
        "cluster_label",
        "transition",
        "epoch",
        "relative_start_s",
        "relative_stop_s",
        "realized_relative_start_s",
        "realized_relative_stop_s",
        "realized_in_bounds_duration_s",
        "mask_relative_start_s",
        "mask_relative_stop_s",
        "mask_source",
        "n_units",
        "total_spikes",
        "total_valid_duration_s",
        "population_rate_hz_per_unit",
        "change_from_pre_percent",
    ]
    epoch_rows = []
    for (cluster, transition), group in psth.groupby(
        ["waveform_cluster", "transition"], observed=True
    ):
        metadata = transitions[transition]
        onset = float(metadata["time_s"])
        pre_bounds = phase_bounds[str(metadata["pre_phase"])]
        post_bounds = phase_bounds[str(metadata["post_phase"])]
        mask_rel = (
            float(mask_metadata[transition]["mask_relative_start_s"]),
            float(mask_metadata[transition]["mask_relative_stop_s"]),
        )
        epochs = {
            "pre": (TRANSITION_START_S, min(mask_rel[0], 0.0)),
            "early_post": (max(mask_rel[1], 0.0), 300.0),
            "late_post": (600.0, 900.0),
        }
        pre_rate = np.nan
        group_rows = []
        n_units = int(group.n_units.iloc[0])
        cluster_abs_times = transition_clean_times.get(
            (str(cluster), str(transition)), np.empty(0, dtype=float)
        )
        for epoch, (start, stop) in epochs.items():
            segments = clip_transition_window(
                onset, start, stop, pre_bounds, post_bounds, rec_bounds
            )
            duration = float(
                sum(max(0.0, clock(high) - clock(low)) for low, high in segments)
            )
            if segments and cluster_abs_times.size:
                in_epoch = np.zeros(cluster_abs_times.size, dtype=bool)
                for low, high in segments:
                    in_epoch |= (cluster_abs_times >= low) & (cluster_abs_times < high)
                total_spikes = int(in_epoch.sum())
            else:
                total_spikes = 0
            rate = (
                total_spikes / (n_units * duration)
                if n_units > 0 and duration > 0
                else np.nan
            )
            if epoch == "pre":
                pre_rate = rate
            group_rows.append(
                {
                    "waveform_cluster": cluster,
                    "cluster_label": CLUSTER_LABELS[cluster],
                    "transition": transition,
                    "epoch": epoch,
                    "relative_start_s": start,
                    "relative_stop_s": stop,
                    "realized_relative_start_s": (
                        segments[0][0] - onset if segments else np.nan
                    ),
                    "realized_relative_stop_s": (
                        segments[-1][1] - onset if segments else np.nan
                    ),
                    "realized_in_bounds_duration_s": float(
                        sum(high - low for low, high in segments)
                    ),
                    "mask_relative_start_s": mask_rel[0],
                    "mask_relative_stop_s": mask_rel[1],
                    "mask_source": mask_metadata[transition]["source"],
                    "n_units": n_units,
                    "total_spikes": total_spikes,
                    "total_valid_duration_s": duration,
                    "population_rate_hz_per_unit": rate,
                }
            )
        for row in group_rows:
            row["change_from_pre_percent"] = (
                100 * (row["population_rate_hz_per_unit"] / pre_rate - 1)
                if np.isfinite(pre_rate) and pre_rate > 0
                else np.nan
            )
        epoch_rows.extend(group_rows)
    return raster, psth, pd.DataFrame(epoch_rows, columns=epoch_cols), mask_metadata


def waveform_full_timecourse(
    spikes: pd.DataFrame,
    assignments: pd.DataFrame,
    events: pd.DataFrame,
    bad: pd.DataFrame,
    condition_summary: pd.DataFrame,
) -> pd.DataFrame:
    template = build_bin_template(events, bad)
    extra_excl = _local_and_pulse_bad(bad)
    rec_start = float(events["start_s"].min()) if not events.empty else 0.0
    rec_stop = float(events["stop_s"].max()) if not events.empty else 0.0
    spike_table = spikes.loc[spikes.time_is_good].merge(
        assignments[["unit_id", "waveform_cluster"]],
        on="unit_id",
        how="inner",
        validate="many_to_one",
    )
    if not extra_excl.empty and not spike_table.empty:
        extra_clean_spans = subtract_bad_intervals(rec_start, rec_stop, extra_excl)
        spike_table = spike_table.loc[
            mask_times_to_intervals(spike_table["time_s"].to_numpy(float), extra_clean_spans)
        ]
    baseline_rates = condition_summary.loc[
        condition_summary.phase == BASELINE_PHASE
    ].set_index("waveform_cluster").mean_unit_rate_hz
    pieces = []
    for cluster in CLUSTERS:
        current = template.copy()
        n_units = int((assignments.waveform_cluster == cluster).sum())
        values = spike_table.loc[spike_table.waveform_cluster == cluster, "time_s"].to_numpy(float)
        count_parts = []
        for event in events.itertuples(index=False):
            bins = current.loc[current.event_id == event.event_id]
            if bins.empty:
                continue
            edges = np.append(bins.bin_start_s.to_numpy(float), float(bins.bin_stop_s.iloc[-1]))
            event_values = values[(values >= event.start_s) & (values < event.stop_s)]
            count_parts.append(np.histogram(event_values, bins=edges)[0])
        current["n_spikes"] = (
            np.concatenate(count_parts).astype(int) if count_parts else np.empty(0, dtype=int)
        )
        current["n_units"] = n_units
        current["population_rate_hz_per_unit"] = np.where(
            (n_units > 0) & (current.valid_duration_s > 0),
            current.n_spikes / (max(n_units, 1) * current.valid_duration_s),
            np.nan,
        )
        baseline_mean = float(baseline_rates.get(cluster, np.nan))
        baseline_valid = bool(np.isfinite(baseline_mean) and baseline_mean > 0)
        current["baseline_condition_mean_rate_hz_per_unit"] = baseline_mean
        current["baseline_normalized_percent"] = (
            100 * current.population_rate_hz_per_unit / baseline_mean
            if baseline_valid
            else np.nan
        )
        current["baseline_normalization_valid"] = baseline_valid
        baseline_bins = current.loc[
            (current.phase == BASELINE_PHASE)
            & current.population_rate_hz_per_unit.notna(),
            "population_rate_hz_per_unit",
        ]
        bin_mean = float(baseline_bins.mean())
        bin_sd = float(baseline_bins.std(ddof=1))
        current["baseline_zscore"] = (
            (current.population_rate_hz_per_unit - bin_mean) / bin_sd
            if np.isfinite(bin_sd) and bin_sd > 0
            else np.nan
        )
        current["smoothed_rate_hz_per_unit"] = current.groupby("phase", observed=True)[
            "population_rate_hz_per_unit"
        ].transform(lambda x: x.rolling(3, center=True, min_periods=1).median())
        current["smoothed_normalized_percent"] = current.groupby("phase", observed=True)[
            "baseline_normalized_percent"
        ].transform(lambda x: x.rolling(3, center=True, min_periods=1).median())
        current["smoothed_baseline_zscore"] = current.groupby("phase", observed=True)[
            "baseline_zscore"
        ].transform(lambda x: x.rolling(3, center=True, min_periods=1).median())
        current.loc[
            current.population_rate_hz_per_unit.isna(),
            ["smoothed_rate_hz_per_unit", "smoothed_normalized_percent", "smoothed_baseline_zscore"],
        ] = np.nan
        current.insert(0, "cluster_label", CLUSTER_LABELS[cluster])
        current.insert(0, "waveform_cluster", cluster)
        pieces.append(current)
    full_cols = [
        "waveform_cluster",
        "cluster_label",
        "event_id",
        "phase",
        "condition",
        "bin_start_s",
        "bin_stop_s",
        "bin_center_s",
        "bin_center_min",
        "valid_duration_s",
        "bin_width_s",
        "n_spikes",
        "n_units",
        "population_rate_hz_per_unit",
        "baseline_condition_mean_rate_hz_per_unit",
        "baseline_normalized_percent",
        "baseline_normalization_valid",
        "baseline_zscore",
        "smoothed_rate_hz_per_unit",
        "smoothed_normalized_percent",
        "smoothed_baseline_zscore",
    ]
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=full_cols)


def activity_unit_timecourse(
    spikes: pd.DataFrame,
    patterns: pd.DataFrame,
    events: pd.DataFrame,
    bad: pd.DataFrame,
    unit_channels: dict[str, str] | None = None,
) -> pd.DataFrame:
    template = build_bin_template(events, bad)
    rec_start = float(events["start_s"].min()) if not events.empty else 0.0
    rec_stop = float(events["stop_s"].max()) if not events.empty else 0.0
    has_channel_local = (
        bad is not None
        and not bad.empty
        and "channel_id" in bad.columns
        and bool(bad["channel_id"].notna().any())
        and bool(unit_channels)
    )
    good_spikes = spikes.loc[spikes.time_is_good]
    base_excl = _pulse_bad_intervals() if has_channel_local else _local_and_pulse_bad(bad)
    if not base_excl.empty and not good_spikes.empty:
        base_clean_spans = subtract_bad_intervals(rec_start, rec_stop, base_excl)
        good_spikes = good_spikes.loc[
            mask_times_to_intervals(good_spikes["time_s"].to_numpy(float), base_clean_spans)
        ]
    spikes_by_unit = {
        str(unit): group.time_s.to_numpy(float)
        for unit, group in good_spikes.groupby("unit_id", observed=True)
    }
    channel_clock_cache: dict[str, tuple[object, list[tuple[float, float]] | None]] = {}
    metadata = patterns.set_index("unit_id")
    pieces = []
    for unit_id in patterns.unit_id:
        current = template.copy()
        values = spikes_by_unit.get(str(unit_id), np.empty(0, dtype=float))
        ch = unit_channels.get(str(unit_id)) if has_channel_local and unit_channels is not None else None
        if ch is not None and not current.empty:
            if ch not in channel_clock_cache:
                unit_bad = _unit_bad_with_pulses(bad, ch)
                ch_clock = clean_time_clock(unit_bad, REC_NAME)
                local_only = bad.loc[bad["channel_id"].notna()]
                local_ch_bad = bad_for_recording(local_only, REC_NAME, channel_ids=(ch,))
                local_spans = (
                    subtract_bad_intervals(rec_start, rec_stop, local_ch_bad)
                    if not local_ch_bad.empty
                    else None
                )
                channel_clock_cache[ch] = (ch_clock, local_spans)
            ch_clock, local_spans = channel_clock_cache[ch]
            if local_spans is not None and values.size:
                values = values[mask_times_to_intervals(values, local_spans)]
            starts = current["bin_start_s"].to_numpy(float)
            stops = current["bin_stop_s"].to_numpy(float)
            current["valid_duration_s"] = np.maximum(0.0, ch_clock(stops) - ch_clock(starts))
        count_parts = []
        for event in events.itertuples(index=False):
            bins = current.loc[current.event_id == event.event_id]
            if bins.empty:
                continue
            edges = np.append(bins.bin_start_s.to_numpy(float), float(bins.bin_stop_s.iloc[-1]))
            event_values = values[(values >= event.start_s) & (values < event.stop_s)]
            count_parts.append(np.histogram(event_values, bins=edges)[0])
        current["n_spikes"] = (
            np.concatenate(count_parts).astype(int) if count_parts else np.empty(0, dtype=int)
        )
        current["rate_hz"] = np.where(
            current.valid_duration_s > 0,
            current.n_spikes / current.valid_duration_s,
            np.nan,
        )
        valid = current.loc[current.rate_hz.notna(), "rate_hz"]
        if valid.empty:
            current["unit_robust_scaled_0_1"] = np.nan
            current["unit_zscore"] = np.nan
        else:
            q05, q95 = valid.quantile([0.05, 0.95])
            spread = float(q95 - q05)
            current["unit_robust_scaled_0_1"] = (
                ((current.rate_hz - q05) / spread).clip(0, 1)
                if np.isfinite(spread) and spread > 0
                else 0.0
            )
            mean = float(valid.mean())
            sd = float(valid.std(ddof=1))
            current["unit_zscore"] = (
                (current.rate_hz - mean) / sd
                if np.isfinite(sd) and sd > 0
                else np.nan
            )
        current["unit_scaled_smoothed_3min"] = current.groupby("phase", observed=True)[
            "unit_robust_scaled_0_1"
        ].transform(lambda x: x.rolling(3, center=True, min_periods=1).median())
        current.loc[
            current.rate_hz.isna(),
            ["unit_robust_scaled_0_1", "unit_zscore", "unit_scaled_smoothed_3min"],
        ] = np.nan
        current.insert(0, "unit_id", unit_id)
        for column in [
            "waveform_cluster",
            "cluster_label",
            "quality_tier",
            "activity_pattern",
            "activity_pattern_label",
        ]:
            current[column] = metadata.loc[unit_id, column]
        pieces.append(current)
    unit_psth_cols = [
        "unit_id",
        "event_id",
        "phase",
        "condition",
        "bin_start_s",
        "bin_stop_s",
        "bin_center_s",
        "bin_center_min",
        "valid_duration_s",
        "bin_width_s",
        "n_spikes",
        "rate_hz",
        "unit_robust_scaled_0_1",
        "unit_zscore",
        "unit_scaled_smoothed_3min",
        "waveform_cluster",
        "cluster_label",
        "quality_tier",
        "activity_pattern",
        "activity_pattern_label",
    ]
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=unit_psth_cols)


def activity_pattern_summary(patterns: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pattern in PATTERN_ORDER:
        group = patterns.loc[patterns.activity_pattern == pattern]
        if group.empty:
            continue
        rows.append(
            {
                "activity_pattern": pattern,
                "activity_pattern_label": PATTERN_LABELS[pattern],
                "n_units": len(group),
                "fraction_of_curated_units": len(group) / len(patterns),
                "median_treatment_vs_baseline_log2fc": group.treatment_vs_baseline_log2fc.median(),
                "median_recovery_vs_treatment_log2fc": group.recovery_vs_treatment_log2fc.median(),
                "median_recovery_vs_baseline_log2fc": group.recovery_vs_baseline_log2fc.median(),
                "mean_baseline_rate_hz": group.baseline_rate_hz.mean(),
                "mean_treatment_rate_hz": group.treatment_rate_hz.mean(),
                "mean_recovery_rate_hz": group.recovery_rate_hz.mean(),
            }
        )
    if rows:
        return pd.DataFrame(rows)
    return pd.DataFrame(
        {
            "activity_pattern": pd.Series(dtype="object"),
            "activity_pattern_label": pd.Series(dtype="object"),
            "n_units": pd.Series(dtype="int64"),
            "fraction_of_curated_units": pd.Series(dtype="float64"),
            "median_treatment_vs_baseline_log2fc": pd.Series(dtype="float64"),
            "median_recovery_vs_treatment_log2fc": pd.Series(dtype="float64"),
            "median_recovery_vs_baseline_log2fc": pd.Series(dtype="float64"),
            "mean_baseline_rate_hz": pd.Series(dtype="float64"),
            "mean_treatment_rate_hz": pd.Series(dtype="float64"),
            "mean_recovery_rate_hz": pd.Series(dtype="float64"),
        }
    )


def activity_raster_order(patterns: pd.DataFrame) -> pd.DataFrame:
    pieces = []
    running = 0
    for pattern in PATTERN_ORDER:
        group = patterns.loc[patterns.activity_pattern == pattern].sort_values(
            ["baseline_rate_hz", "unit_id"], ascending=[False, True]
        )
        group = group.copy()
        group["pattern_row_within_group"] = np.arange(len(group), dtype=int)
        group["activity_pattern_raster_row"] = running + np.arange(len(group), dtype=int)
        running += len(group)
        pieces.append(group)
    if pieces:
        return pd.concat(pieces, ignore_index=True)
    empty = patterns.iloc[0:0].copy()
    empty["pattern_row_within_group"] = pd.Series(dtype="int64")
    empty["activity_pattern_raster_row"] = pd.Series(dtype="int64")
    return empty


def aggregate_activity_psth(unit_psth: pd.DataFrame) -> pd.DataFrame:
    group_keys = [
        "activity_pattern",
        "activity_pattern_label",
        "event_id",
        "phase",
        "condition",
        "bin_start_s",
        "bin_stop_s",
        "bin_center_s",
        "bin_center_min",
        "bin_width_s",
    ]
    if unit_psth.empty:
        return pd.DataFrame(
            columns=[
                "activity_pattern",
                "activity_pattern_label",
                "event_id",
                "phase",
                "condition",
                "bin_start_s",
                "bin_stop_s",
                "bin_center_s",
                "bin_center_min",
                "valid_duration_s",
                "bin_width_s",
                "n_units",
                "total_spikes",
                "median_unit_scaled",
                "q25_unit_scaled",
                "q75_unit_scaled",
                "mean_unit_zscore",
                "population_rate_hz_per_unit",
                "baseline_population_rate_hz_per_unit",
                "baseline_normalized_percent",
                "baseline_normalization_valid",
                "smoothed_normalized_percent",
            ]
        )
    summary = (
        unit_psth.groupby(group_keys, observed=True, dropna=False)
        .agg(
            valid_duration_s=("valid_duration_s", "mean"),
            _total_unit_valid_duration_s=("valid_duration_s", "sum"),
            n_units=("unit_id", "nunique"),
            total_spikes=("n_spikes", "sum"),
            median_unit_scaled=("unit_scaled_smoothed_3min", "median"),
            q25_unit_scaled=("unit_scaled_smoothed_3min", lambda x: float(x.quantile(0.25))),
            q75_unit_scaled=("unit_scaled_smoothed_3min", lambda x: float(x.quantile(0.75))),
            mean_unit_zscore=("unit_zscore", "mean"),
        )
        .reset_index()
    )
    summary["population_rate_hz_per_unit"] = np.where(
        summary._total_unit_valid_duration_s > 0,
        summary.total_spikes / summary._total_unit_valid_duration_s,
        np.nan,
    )
    summary = summary.drop(columns=["_total_unit_valid_duration_s"])
    baseline = {}
    for pattern, group in unit_psth.loc[
        (unit_psth.phase == BASELINE_PHASE) & (unit_psth.valid_duration_s > 0)
    ].groupby("activity_pattern", observed=True):
        total_unit_duration = float(group.valid_duration_s.sum())
        baseline[pattern] = (
            float(group.n_spikes.sum()) / total_unit_duration
            if total_unit_duration > 0
            else np.nan
        )
    summary["baseline_population_rate_hz_per_unit"] = summary.activity_pattern.map(baseline)
    summary["baseline_normalized_percent"] = (
        np.where(
            summary.baseline_population_rate_hz_per_unit > 0,
            100
            * summary.population_rate_hz_per_unit
            / summary.baseline_population_rate_hz_per_unit,
            np.nan,
        )
    )
    summary["baseline_normalization_valid"] = (
        summary.baseline_population_rate_hz_per_unit > 0
    )
    summary["smoothed_normalized_percent"] = summary.groupby(
        ["activity_pattern", "phase"], observed=True
    ).baseline_normalized_percent.transform(
        lambda x: x.rolling(3, center=True, min_periods=1).median()
    )
    return summary


def canonical_aligned_waveform(template: np.ndarray) -> tuple[np.ndarray, float, int]:
    arr = np.asarray(template, dtype=float)
    if arr.ndim != 2 or arr.size == 0 or not np.any(np.isfinite(arr)):
        return np.full_like(TARGET_TIME_MS, np.nan), np.nan, 0
    clean_ptp = np.ptp(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), axis=0)
    main_index = int(np.argmax(clean_ptp))
    waveform, normalized, trough_amplitude, _ = _canonical_waveform(arr[:, main_index])
    if not np.isfinite(trough_amplitude) or trough_amplitude <= 0:
        return np.full_like(TARGET_TIME_MS, np.nan), np.nan, main_index
    trough_index = int(np.argmin(waveform))
    native_time_ms = (
        np.arange(len(normalized), dtype=float) - trough_index
    ) / (SAMPLING_RATE_HZ / 1000)
    aligned = np.interp(TARGET_TIME_MS, native_time_ms, normalized, left=np.nan, right=np.nan)
    return aligned, trough_amplitude, main_index


def extract_unit_waveforms(assignments: pd.DataFrame) -> pd.DataFrame:
    wf_cols = [
        "unit_id",
        "quality_tier",
        "waveform_cluster",
        "cluster_label",
        "activity_pattern",
        "activity_pattern_label",
        "time_from_trough_ms",
        "normalized_amplitude",
        "template_trough_amplitude_native",
        "template_main_channel_index",
    ]
    if assignments.empty:
        return pd.DataFrame(columns=wf_cols)
    templates = np.load(ANALYZER / "extensions/templates/average.npy", mmap_mode="r")
    sorting_info = json.loads(
        (ANALYZER / "sorting/numpysorting_info.json").read_text(encoding="utf-8")
    )
    unit_index = {str(unit): index for index, unit in enumerate(sorting_info["unit_ids"])}
    rows = []
    for unit in assignments.itertuples(index=False):
        aligned, trough_amplitude, main_index = canonical_aligned_waveform(
            templates[unit_index[str(unit.unit_id)]]
        )
        for time_ms, amplitude in zip(TARGET_TIME_MS, aligned):
            rows.append(
                {
                    "unit_id": str(unit.unit_id),
                    "quality_tier": unit.quality_tier,
                    "waveform_cluster": unit.waveform_cluster,
                    "cluster_label": unit.cluster_label,
                    "activity_pattern": unit.activity_pattern,
                    "activity_pattern_label": unit.activity_pattern_label,
                    "time_from_trough_ms": float(time_ms),
                    "normalized_amplitude": float(amplitude),
                    "template_trough_amplitude_native": trough_amplitude,
                    "template_main_channel_index": main_index,
                }
            )
    return pd.DataFrame(rows)


def representative_for_group(
    members: pd.DataFrame, unit_waveforms: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, object]]:
    wave = unit_waveforms.loc[unit_waveforms.unit_id.isin(members.unit_id)].pivot(
        index="unit_id", columns="time_from_trough_ms", values="normalized_amplitude"
    ).reindex(columns=TARGET_TIME_MS)
    if wave.empty:
        rep_unit = str(members["unit_id"].iloc[0]) if not members.empty else ""
        curves = pd.DataFrame(
            {
                "time_from_trough_ms": TARGET_TIME_MS,
                "median_normalized_amplitude": np.full_like(TARGET_TIME_MS, np.nan),
                "q25_normalized_amplitude": np.full_like(TARGET_TIME_MS, np.nan),
                "q75_normalized_amplitude": np.full_like(TARGET_TIME_MS, np.nan),
                "representative_unit_id": rep_unit,
                "representative_normalized_amplitude": np.full_like(TARGET_TIME_MS, np.nan),
            }
        )
        return curves, {
            "representative_unit_id": rep_unit,
            "representative_waveform_rmse_to_group_median": np.nan,
            "representative_waveform_time_coverage": 0.0,
        }
    matrix = wave.to_numpy(float)
    any_finite_col = np.any(np.isfinite(matrix), axis=0)
    median = np.full(matrix.shape[1], np.nan, dtype=float)
    q25 = np.full(matrix.shape[1], np.nan, dtype=float)
    q75 = np.full(matrix.shape[1], np.nan, dtype=float)
    if np.any(any_finite_col):
        median[any_finite_col] = np.nanmedian(matrix[:, any_finite_col], axis=0)
        q25[any_finite_col] = np.nanquantile(matrix[:, any_finite_col], 0.25, axis=0)
        q75[any_finite_col] = np.nanquantile(matrix[:, any_finite_col], 0.75, axis=0)
    valid = np.isfinite(matrix) & np.isfinite(median[None, :])
    sq = np.where(valid, (matrix - median[None, :]) ** 2, np.nan)
    has_valid_row = np.any(valid, axis=1)
    rmse = np.full(matrix.shape[0], np.nan, dtype=float)
    if np.any(has_valid_row):
        rmse[has_valid_row] = np.sqrt(np.nanmean(sq[has_valid_row], axis=1))
    coverage = valid.mean(axis=1)
    member_by_id = members.set_index("unit_id").reindex(wave.index)
    feature_values = np.column_stack(
        [
            member_by_id.trough_to_peak_ms,
            member_by_id.half_width_ms,
            np.log1p(member_by_id.repolarization_slope_per_ms.clip(lower=0)),
            np.log1p(member_by_id.peak_to_peak_amplitude.clip(lower=0)),
        ]
    ).astype(float)
    finite_feat_col = np.any(np.isfinite(feature_values), axis=0)
    center = np.full(feature_values.shape[1], np.nan, dtype=float)
    iqr = np.full(feature_values.shape[1], np.nan, dtype=float)
    sd = np.full(feature_values.shape[1], np.nan, dtype=float)
    if np.any(finite_feat_col):
        center[finite_feat_col] = np.nanmedian(feature_values[:, finite_feat_col], axis=0)
        iqr[finite_feat_col] = (
            np.nanquantile(feature_values[:, finite_feat_col], 0.75, axis=0)
            - np.nanquantile(feature_values[:, finite_feat_col], 0.25, axis=0)
        )
        sd[finite_feat_col] = np.nanstd(feature_values[:, finite_feat_col], axis=0, ddof=1)
    scale = np.where(np.isfinite(iqr) & (iqr > 0), iqr, np.where(np.isfinite(sd) & (sd > 0), sd, 1.0))
    scaled_sq = ((feature_values - center) / scale) ** 2
    has_feat_row = np.any(np.isfinite(scaled_sq), axis=1)
    distance = np.full(matrix.shape[0], np.nan, dtype=float)
    if np.any(has_feat_row):
        distance[has_feat_row] = np.sqrt(np.nanmean(scaled_sq[has_feat_row], axis=1))
    rmse_scale = float(np.nanmedian(rmse[rmse > 0])) if np.any(rmse > 0) else 1.0
    distance_scale = float(np.nanmedian(distance[distance > 0])) if np.any(distance > 0) else 1.0
    score = 0.5 * rmse / rmse_scale + 0.5 * distance / distance_scale + 0.25 * (1 - coverage)
    if np.any(np.isfinite(score)):
        rep_index = int(np.nanargmin(score))
    elif np.any(np.isfinite(distance)):
        rep_index = int(np.nanargmin(distance))
    else:
        rep_index = 0
    rep_unit = str(wave.index[rep_index])
    curves = pd.DataFrame(
        {
            "time_from_trough_ms": TARGET_TIME_MS,
            "median_normalized_amplitude": median,
            "q25_normalized_amplitude": q25,
            "q75_normalized_amplitude": q75,
            "representative_unit_id": rep_unit,
            "representative_normalized_amplitude": matrix[rep_index],
        }
    )
    metadata = {
        "representative_unit_id": rep_unit,
        "representative_waveform_rmse_to_group_median": float(rmse[rep_index]),
        "representative_waveform_time_coverage": float(coverage[rep_index]),
    }
    return curves, metadata


def representative_waveform_tables(
    assignments: pd.DataFrame, unit_waveforms: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    class_curves = []
    class_summary = []
    for cluster in CLUSTERS:
        members = assignments.loc[assignments.waveform_cluster == cluster]
        curves, metadata = representative_for_group(members, unit_waveforms)
        curves.insert(0, "cluster_label", CLUSTER_LABELS[cluster])
        curves.insert(0, "waveform_cluster", cluster)
        class_curves.append(curves)
        class_summary.append(
            {
                "waveform_cluster": cluster,
                "cluster_label": CLUSTER_LABELS[cluster],
                "n_units": len(members),
                **metadata,
            }
        )

    composition = []
    atlas_curves = []
    for pattern in PATTERN_ORDER:
        pattern_members = assignments.loc[assignments.activity_pattern == pattern]
        for cluster in CLUSTERS:
            members = pattern_members.loc[pattern_members.waveform_cluster == cluster]
            row = {
                "activity_pattern": pattern,
                "activity_pattern_label": PATTERN_LABELS[pattern],
                "waveform_cluster": cluster,
                "cluster_label": CLUSTER_LABELS[cluster],
                "n_units": len(members),
                "percent_within_activity_pattern": (
                    100 * len(members) / len(pattern_members) if len(pattern_members) else 0.0
                ),
                "n_strict": int((members.quality_tier == "SUA_strict").sum()),
                "n_lenient": int((members.quality_tier == "SUA_lenient").sum()),
            }
            if len(members):
                curves, metadata = representative_for_group(members, unit_waveforms)
                curves.insert(0, "cluster_label", CLUSTER_LABELS[cluster])
                curves.insert(0, "waveform_cluster", cluster)
                curves.insert(0, "activity_pattern_label", PATTERN_LABELS[pattern])
                curves.insert(0, "activity_pattern", pattern)
                atlas_curves.append(curves)
                row.update(metadata)
                row["median_trough_to_peak_ms"] = members.trough_to_peak_ms.median()
                row["median_half_width_ms"] = members.half_width_ms.median()
            else:
                row.update(
                    {
                        "representative_unit_id": pd.NA,
                        "representative_waveform_rmse_to_group_median": np.nan,
                        "representative_waveform_time_coverage": np.nan,
                        "median_trough_to_peak_ms": np.nan,
                        "median_half_width_ms": np.nan,
                    }
                )
            composition.append(row)
    return (
        pd.concat(class_curves, ignore_index=True)
        if class_curves
        else pd.DataFrame(
            columns=[
                "waveform_cluster",
                "cluster_label",
                "time_from_trough_ms",
                "median_normalized_amplitude",
                "q25_normalized_amplitude",
                "q75_normalized_amplitude",
                "representative_unit_id",
                "representative_normalized_amplitude",
            ]
        )
    ), (
        pd.DataFrame(
            class_summary,
            columns=[
                "waveform_cluster",
                "cluster_label",
                "n_units",
                "representative_unit_id",
                "representative_waveform_rmse_to_group_median",
                "representative_waveform_time_coverage",
            ],
        )
    ), (
        pd.DataFrame(
            composition,
            columns=[
                "activity_pattern",
                "activity_pattern_label",
                "waveform_cluster",
                "cluster_label",
                "n_units",
                "percent_within_activity_pattern",
                "n_strict",
                "n_lenient",
                "representative_unit_id",
                "representative_waveform_rmse_to_group_median",
                "representative_waveform_time_coverage",
                "median_trough_to_peak_ms",
                "median_half_width_ms",
            ],
        )
    ), (
        pd.concat(atlas_curves, ignore_index=True)
        if atlas_curves
        else pd.DataFrame(
            columns=[
                "activity_pattern",
                "activity_pattern_label",
                "waveform_cluster",
                "cluster_label",
                "time_from_trough_ms",
                "median_normalized_amplitude",
                "q25_normalized_amplitude",
                "q75_normalized_amplitude",
                "representative_unit_id",
                "representative_normalized_amplitude",
            ]
        )
    )


def main() -> int:
    configure(parse_layout_args(__doc__))
    OUT.mkdir(parents=True, exist_ok=True)
    events = read_table(EVENTS_PATH)
    if "recording_id" in events.columns:
        events = events.loc[events["recording_id"].astype(str) == REC_NAME].copy()
    if events.empty:
        raise ValueError(f"events.csv has no rows for recording_id={REC_NAME!r}")
    features = pd.read_parquet(FEATURES_DIR / "unit_condition_features.parquet")
    spikes = pd.read_parquet(FEATURES_DIR / "sorted_unit_spikes.parquet")
    waveforms = pd.read_parquet(SUA_DIR / "putative_waveform_classes.parquet")
    # The tiers stamped into this table are the postprocess-time automatic ones.
    # When a manual waveform review has been applied, override them so the
    # QUALITY_TIERS filters below drop the units the reviewer deleted.
    curated_metrics_path = SUA_DIR / "unit_quality_metrics_manual_curated.parquet"
    # Shared gate: the manual review is mandatory, so a missing or stale
    # curation stops here unless MEA_IGNORE_MANUAL_CURATION bypasses it.
    from maxone_mea.waveform_review import manual_curation_ignored, resolve_quality_metrics

    try:
        metrics_path, curation_audit = resolve_quality_metrics(
            SUA_DIR / "unit_quality_metrics.parquet",
            ignore_manual_curation=IGNORE_REVIEW or manual_curation_ignored(),
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    manual_curation_applied = bool(curation_audit["manual_curation_applied"])
    if manual_curation_applied:
        # A curated table is only trusted when it was applied to the CURRENT
        # automatic metrics table; a stale one (post re-sort) fails loudly.
        from maxone_mea.waveform_review import verify_manual_curation_freshness

        verify_manual_curation_freshness(
            curated_metrics_path, SUA_DIR / "unit_quality_metrics.parquet"
        )
        curated_tiers = pd.read_parquet(curated_metrics_path)
        tier_columns = [
            column
            for column in ("quality_tier", "quality_tier_enhanced")
            if column in curated_tiers and column in waveforms
        ]
        curated_tiers["unit_id"] = curated_tiers["unit_id"].astype(str)
        waveforms["unit_id"] = waveforms["unit_id"].astype(str)
        overrides = curated_tiers.set_index("unit_id")[tier_columns]
        aligned = overrides.reindex(waveforms["unit_id"])
        for column in tier_columns:
            waveforms[column] = np.where(
                aligned[column].notna().to_numpy(),
                aligned[column].to_numpy(),
                waveforms[column].to_numpy(),
            )
    global_assignment_path = (
        GROUP_WAVEFORM_DIR
        / "global_waveform_cluster_assignments.parquet"
    )
    global_assignment_used = False
    waveform_assignment_method = (
        "existing per-recording robust waveform-model assignments"
    )
    waveform_model_reference = str(
        SUA_DIR / "waveform_cluster_selection_summary.parquet"
    )
    if global_assignment_path.exists():
        require_current_waveform_group(
            GROUP_WAVEFORM_DIR, SUA_DIR / "putative_waveform_classes.parquet", PIPELINE_CONFIG,
            allow_unreviewed=not manual_curation_applied,
        )
        global_assignments = pd.read_parquet(global_assignment_path)
        waveforms["unit_id"] = waveforms["unit_id"].astype(str)
        global_assignments["unit_id"] = global_assignments["unit_id"].astype(str)
        if "recording_id" in global_assignments:
            global_assignments = global_assignments.loc[
                global_assignments["recording_id"].astype(str) == REC_NAME
            ]
        replacement_columns = [
            "unit_id",
            "waveform_cluster",
            "waveform_cluster_probability",
            "waveform_cluster_assignment_status",
            "waveform_cluster_model_id",
        ]
        replacement_columns = [
            column
            for column in replacement_columns
            if column in global_assignments.columns
        ]
        if len(global_assignments) and "unit_id" in replacement_columns:
            waveforms = waveforms.drop(
                columns=[
                    column
                    for column in replacement_columns
                    if column != "unit_id" and column in waveforms
                ]
            ).merge(
                global_assignments[replacement_columns],
                on="unit_id",
                how="left",
                validate="one_to_one",
            )
            global_assignment_used = True
            waveform_assignment_method = (
                "shared cross-recording robust waveform model with an explicit "
                "k=1 null; assignments imported without per-slice refitting"
            )
            waveform_model_reference = str(
                GROUP_WAVEFORM_DIR
                / "global_waveform_cluster_selection_summary.parquet"
            )
    bad_intervals_path = ARTIFACTS_DIR / "bad_intervals.parquet"
    bad_intervals_available = bad_intervals_path.exists()
    if bad_intervals_available:
        bad = pd.read_parquet(bad_intervals_path)
        if "recording_id" in bad:
            bad = bad.loc[bad["recording_id"].astype(str).eq(REC_NAME)]
    else:
        print(
            f"WARNING: {bad_intervals_path} not found; transition epochs fall back "
            "to the literal -10/+60 s masked-transition window and no artifact "
            "intervals are excluded from valid durations.",
            file=sys.stderr,
        )
        bad = pd.DataFrame(columns=["start_s", "stop_s", "reason"])
    for table in (features, spikes, waveforms):
        table["unit_id"] = table.unit_id.astype(str)

    # Resolve phase roles, waveform classes, quality tiers, and sampling rate from
    # the data before any figure or table code reads the module-level views of them.
    global BASELINE_PHASE, TREATMENT_PHASE, RECOVERY_PHASE, CLUSTERS, CLUSTER_LABELS
    global SAMPLING_RATE_HZ, QUALITY_TIERS
    features_manifest = read_run_manifest(FEATURES_DIR / RUN_MANIFEST_NAME) or {}
    manifest_tiers = (
        features_manifest.get("extra", {}).get("quality_tiers")
        if isinstance(features_manifest.get("extra"), dict)
        else None
    )
    if isinstance(manifest_tiers, (list, tuple)) and manifest_tiers:
        QUALITY_TIERS = [str(t) for t in manifest_tiers]
    else:
        QUALITY_TIERS = ["SUA_strict", "SUA_lenient"]
    sorting_summary_path = SORTING_DIR / "sorting_summary.json"
    sorting_duration_s: float | None = None
    if sorting_summary_path.exists():
        sorting_summary_payload = json.loads(sorting_summary_path.read_text(encoding="utf-8"))
        SAMPLING_RATE_HZ = float(
            sorting_summary_payload.get("sampling_rate_hz", SAMPLING_RATE_HZ)
        )
        for dur_key in ("duration_s", "total_duration_s", "sorting_duration_s"):
            raw_dur = sorting_summary_payload.get(dur_key)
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
    BASELINE_PHASE, TREATMENT_PHASE, RECOVERY_PHASE = resolve_phase_roles(events)
    CLUSTERS = resolve_clusters(waveforms)
    # Display labels come from the class id suffix (waveform_class_N -> "Waveform
    # class N"), never from the enumerate position, so tables and figures agree
    # even when the recording holds a non-contiguous subset of global classes.
    CLUSTER_LABELS = {cluster: waveform_display_name(cluster) for cluster in CLUSTERS}
    unit_channels: dict[str, str] = {}
    wf_feat_path = SUA_DIR / "unit_waveform_features.parquet"
    ch_candidates = (
        "main_channel_id",
        "extremum_channel_id",
        "channel_id",
        "best_channel",
        "peak_channel_id",
        "max_channel_id",
    )
    for src_df in (
        pd.read_parquet(wf_feat_path) if wf_feat_path.is_file() else None,
        waveforms,
        pd.read_parquet(metrics_path) if Path(metrics_path).is_file() else None,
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

    transitions = build_transitions(events)
    assignments = waveform_assignments(waveforms)
    cluster_summary = waveform_cluster_summary(assignments)
    condition, contrasts = waveform_condition_analysis(features, assignments, events)
    cluster_order = waveform_raster_order(assignments, features, events)
    (
        transition_raster,
        transition_psth,
        transition_epochs,
        transition_masks,
    ) = waveform_transition_data(
        spikes, cluster_order, bad, transitions, events, bad_intervals_available
    )
    full_cluster = waveform_full_timecourse(
        spikes, assignments, events, bad, condition
    )

    activity_config = load_activity_pattern_config()
    patterns = classify_activity_patterns_robust(
        features,
        assignments,
        events,
        baseline_phase=BASELINE_PHASE,
        treatment_phase=TREATMENT_PHASE,
        recovery_phase=RECOVERY_PHASE,
        config=activity_config,
    )
    if "recording_id" not in patterns.columns:
        patterns.insert(0, "recording_id", REC_NAME)
    pattern_sensitivity = activity_pattern_sensitivity(
        features,
        assignments,
        events,
        baseline_phase=BASELINE_PHASE,
        treatment_phase=TREATMENT_PHASE,
        recovery_phase=RECOVERY_PHASE,
        config=activity_config,
    )
    if pattern_sensitivity.empty:
        pattern_sensitivity["primary_activity_pattern"] = pd.Series(dtype=object)
        pattern_sensitivity["matches_primary_pattern"] = pd.Series(dtype=bool)
        sensitivity_summary = pd.DataFrame(
            columns=[
                "sensitivity_threshold_abs_log2fc",
                "sensitivity_rate_floor_hz",
                "n_units",
                "fraction_matching_primary",
                "n_patterns",
            ]
        )
    else:
        primary_pattern = patterns.set_index("unit_id")["activity_pattern"]
        pattern_sensitivity["primary_activity_pattern"] = pattern_sensitivity[
            "unit_id"
        ].map(primary_pattern)
        pattern_sensitivity["matches_primary_pattern"] = (
            pattern_sensitivity["activity_pattern"]
            == pattern_sensitivity["primary_activity_pattern"]
        )
        sensitivity_summary = (
            pattern_sensitivity.groupby(
                [
                    "sensitivity_threshold_abs_log2fc",
                    "sensitivity_rate_floor_hz",
                ],
                observed=True,
            )
            .agg(
                n_units=("unit_id", "nunique"),
                fraction_matching_primary=(
                    "matches_primary_pattern",
                    "mean",
                ),
                n_patterns=("activity_pattern", "nunique"),
            )
            .reset_index()
        )
    pattern_summary = activity_pattern_summary(patterns)
    pattern_order = activity_raster_order(patterns)
    unit_psth = activity_unit_timecourse(
        spikes, patterns, events, bad, unit_channels=unit_channels
    )
    pattern_psth = aggregate_activity_psth(unit_psth)

    combined = patterns.merge(
        assignments[
            [
                "unit_id",
                "waveform_cluster_probability",
                "trough_to_peak_ms",
                "half_width_ms",
                "repolarization_slope_per_ms",
                "peak_to_peak_amplitude",
            ]
        ],
        on="unit_id",
        how="left",
        validate="one_to_one",
    )
    unit_waveforms = extract_unit_waveforms(combined)
    class_curves, class_reps, composition, atlas_curves = representative_waveform_tables(
        combined, unit_waveforms
    )
    cross_tab = (
        pd.crosstab(
            patterns.activity_pattern,
            patterns.waveform_cluster,
            margins=True,
            margins_name="total",
        ).reset_index()
        if not patterns.empty
        else pd.DataFrame(columns=["activity_pattern", "total"])
    )

    tables = {
        "sua_waveform_cluster_assignments": assignments,
        "sua_waveform_cluster_summary": cluster_summary,
        "sua_waveform_cluster_condition_summary": condition,
        "sua_waveform_cluster_rate_contrasts": contrasts,
        "sua_waveform_cluster_raster_order": cluster_order,
        "sua_waveform_cluster_transition_spikes": transition_raster,
        "sua_waveform_cluster_psth_10s": transition_psth,
        "sua_waveform_cluster_transition_epoch_summary": transition_epochs,
        "sua_waveform_cluster_full_recording_psth_60s": full_cluster,
        "sua_activity_pattern_assignments": patterns,
        "sua_activity_pattern_sensitivity": pattern_sensitivity,
        "sua_activity_pattern_sensitivity_summary": sensitivity_summary,
        "sua_activity_pattern_summary": pattern_summary,
        "sua_activity_pattern_raster_order": pattern_order,
        "sua_activity_pattern_unit_psth_60s": unit_psth,
        "sua_activity_pattern_psth_60s": pattern_psth,
        "sua_unit_aligned_waveforms": unit_waveforms,
        "sua_waveform_cluster_representative_waveforms": class_curves,
        "sua_waveform_cluster_representative_units": class_reps,
        "sua_activity_pattern_waveform_composition": composition,
        "sua_activity_pattern_representative_waveforms": atlas_curves,
        "sua_waveform_activity_pattern_crosstab": cross_tab,
    }
    for name, table in tables.items():
        write_table(table, name)

    manifest = {
        "recording_id": REC_NAME,
        "events_table": str(EVENTS_PATH),
        "events_table_fingerprint": input_fingerprint(EVENTS_PATH),
        "n_curated_sua": len(assignments),
        "manual_waveform_curation_applied": bool(manual_curation_applied),
        "quality_tier_source": (
            str(curated_metrics_path)
            if manual_curation_applied
            else str(SUA_DIR / "putative_waveform_classes.parquet")
        ),
        "waveform_clustering": {
            "method": waveform_assignment_method,
            "feature_definition": (
                "See the referenced model-selection and feature-manifest tables; "
                "the configured primary view is shape_plus_waveform_pca with "
                "declared fallbacks."
            ),
            "model_selection_reference": waveform_model_reference,
            "n_clusters": len(CLUSTERS),
            "counts": assignments.waveform_cluster.value_counts().sort_index().to_dict(),
            "assignment_source": (
                str(global_assignment_path)
                if global_assignment_used
                else str(SUA_DIR / "putative_waveform_classes.parquet")
            ),
            "global_cross_recording_model_used": global_assignment_used,
            "cell_type_warning": "Classes are unvalidated and are not FS/RS identities.",
        },
        "activity_pattern_classification": {
            "method": (
                "phase-level regularized rates plus Gamma-Poisson credible direction; "
                "recovery is defined relative to baseline"
            ),
            "regularization": (
                f"duration-independent additive rate floor of "
                f"{activity_config['rate_floor_hz']} Hz "
                "added to each phase firing rate"
            ),
            "rate_floor_hz": activity_config["rate_floor_hz"],
            "threshold_abs_log2fc": activity_config[
                "response_threshold_abs_log2fc"
            ],
            "threshold_fold": 2
            ** float(activity_config["response_threshold_abs_log2fc"]),
            "recovery_tolerance_abs_log2fc": activity_config[
                "recovery_tolerance_abs_log2fc"
            ],
            "credible_interval_level": activity_config[
                "credible_interval_level"
            ],
            "require_credible_direction": activity_config[
                "require_credible_direction"
            ],
            "sensitivity_grid": {
                "thresholds_abs_log2fc": activity_config[
                    "sensitivity_thresholds_abs_log2fc"
                ],
                "rate_floors_hz": activity_config[
                    "sensitivity_rate_floors_hz"
                ],
            },
            "counts": patterns.activity_pattern.value_counts().to_dict(),
        },
        "psth": {
            "transition_onsets_s": {
                name: meta["time_s"] for name, meta in transitions.items()
            },
            "transition_onset_source": "derived from events.csv phase start times",
            "transition_window_s": [TRANSITION_START_S, TRANSITION_STOP_S],
            "transition_window_clipping": (
                "bins and epochs are clipped to the recording extent and the two "
                "phases each transition joins (pre-phase for negative offsets, "
                "post-phase for positive offsets); zero in-bounds valid time "
                "yields NaN rates"
            ),
            "transition_bin_s": TRANSITION_BIN_S,
            "full_recording_bin_s": FULL_BIN_S,
            "mask_aware": True,
            "transition_mask_windows": transition_masks,
            "transition_mask_source": (
                "artifacts/bad_intervals.parquet rows whose reason contains "
                "condition_transition"
                if bad_intervals_available
                else "literal -10/+60 s fallback; bad_intervals.parquet absent"
            ),
            "normalizations": [
                "raw Hz/unit",
                "baseline condition mean = 100%",
                "baseline-bin z score",
                "unit 5th-95th percentile robust scaling to 0-1",
            ],
        },
        "representative_waveforms": {
            "source": "Kilosort/SpikeInterface average templates",
            "alignment": "negative trough at 0 ms; trough amplitude normalized to -1",
            "selection": "balanced waveform RMSE and robust waveform-feature distance",
        },
        "tables": {name: len(table) for name, table in tables.items()},
        "inference": "single slice; descriptive only; units are not biological replicates",
    }
    inputs = [
        FEATURES_DIR / "unit_condition_features.parquet",
        FEATURES_DIR / "sorted_unit_spikes.parquet",
        SUA_DIR / "putative_waveform_classes.parquet",
        SUA_DIR / "unit_quality_metrics.parquet",
        metrics_path,
    ]
    for optional_path in (
        bad_intervals_path if bad_intervals_available else None,
        sorting_summary_path if sorting_summary_path.is_file() else None,
        Path(waveform_model_reference) if Path(waveform_model_reference).is_file() else None,
        global_assignment_path if global_assignment_used else None,
        (GROUP_WAVEFORM_DIR / RUN_MANIFEST_NAME) if global_assignment_used else None,
        _resolve_pulses_path(),
    ):
        if optional_path is not None and optional_path.is_file():
            inputs.append(optional_path)
    if not assignments.empty:
        for analyzer_path in (
            ANALYZER / "extensions/templates/average.npy",
            ANALYZER / "sorting/numpysorting_info.json",
        ):
            if analyzer_path.is_file():
                inputs.append(analyzer_path)
    write_run_manifest(OUT / RUN_MANIFEST_NAME, "sua-detailed", inputs, PIPELINE_CONFIG,
                       metadata_inputs={"events": EVENTS_PATH}, report_fields=manifest)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
