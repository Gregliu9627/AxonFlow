#!/usr/bin/env python3
"""Create the publication-style result figure package for a single recording.

Generic three-role wash-in/washout summary: the event roles (baseline,
treatment, recovery) and all display labels are derived at runtime from the
reviewed events table, so the script carries no project-specific constants.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from maxone_mea.contracts import read_table
from maxone_mea.intervals import (
    bad_for_recording,
    clean_time_clock,
    mask_times_to_intervals,
    pulse_blank_intervals,
    subtract_bad_intervals,
)


# Mandatory editable-text settings for publication SVG/PDF output.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams.update(
    {
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 8,
        "axes.linewidth": 0.7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "legend.fontsize": 6,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.facecolor": "white",
    }
)


import sys  # noqa: E402

PIPELINE_SRC = Path(__file__).resolve().parents[2]
if (PIPELINE_SRC / "maxone_mea" / "__init__.py").is_file() and str(PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(PIPELINE_SRC))

from maxone_mea.bundled_workflows.layout_cli import UNCONFIGURED, parse_layout_args, workflow_config  # noqa: E402
from maxone_mea.provenance import input_fingerprint, require_current_waveform_group, write_run_manifest  # noqa: E402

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
OUT = SOURCE = UNCONFIGURED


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
    global OUT, SOURCE
    OUT = layout.summary_figures
    SOURCE = OUT / "source_data"


# The ordered event ids, labels, colors and role map are all derived from the
# reviewed events table at runtime in main(); nothing assumes specific ids or a
# fixed event count.
EVENTS: list[str] = []
# Populated per event_id in main() with generic, data-derived role labels.
PHASE_LABEL: dict[str, str] = {}
SHORT_LABEL: dict[str, str] = {}
# Palette cycled over the actual event ids (in start-time order) in main().
EVENT_PALETTE = ["#405B8A", "#B64342", "#42949E", "#D18B36", "#7A5C99", "#5A7D3C", "#8A6D3B"]
COLORS: dict[str, str] = {}
# Resolved role -> event_id map (baseline/treatment/recovery), set in main().
ROLE_EVENT: dict[str, str] = {}
# Palette indexed by waveform-cluster order; CLUSTER_COLORS is rebuilt from the
# clusters actually present in build_source_tables so it never assumes a count.
CLUSTER_PALETTE = ["#405B8A", "#D18B36", "#7A5C99", "#42949E", "#B64342", "#5A7D3C", "#8A6D3B"]
CLUSTER_COLORS: dict[str, str] = {}
# The events DataFrame and derived recording extent, both set in main().
EVENTS_DF: pd.DataFrame | None = None
RECORDING_END_MIN: float = 0.0
PSEUDO_RATE = 0.001
# Single source of truth for the transition-aligned window, shared by the data
# builder and the figure extent so the two never disagree (and matched to the
# detailed SUA workflow's -300..+900 s window, including its clipping to the
# recording extent and to the two phases each transition joins).
TRANSITION_WINDOW_S = (-300.0, 900.0)
TRANSITION_BIN_S = 10.0
# Generic transition name -> (pre-role, post phase-prefix). The pre-phase comes
# from the resolved role events; the actual post-phase and its numeric onset are
# resolved from events.csv by prefix at runtime, never hard-coded.
TRANSITION_ROLE_PREFIX = (
    ("baseline_to_treatment", "baseline", "drug_"),
    ("treatment_to_recovery", "treatment", "washout_after_"),
)


def waveform_display_name(cluster: str) -> str:
    """Return an explicit W-assignment/QC label for summary figures."""
    if cluster == "single_waveform_continuum":
        return "Single waveform continuum"
    if cluster == "waveform_invalid":
        return "Waveform invalid (QC)"
    if cluster == "waveform_unclassified":
        return "Waveform unclassified"
    if cluster.startswith("waveform_class_"):
        return f"Waveform class {cluster.removeprefix('waveform_class_')}"
    return cluster.replace("_", " ").capitalize()


def resolve_event_roles(events):
    ev = events.drop_duplicates("event_id").sort_values("start_s")
    roles = {}
    for row in ev.itertuples(index=False):
        phase = str(row.phase)
        if phase.startswith("baseline_"):
            roles[row.event_id] = "baseline"
        elif phase.startswith("drug_"):
            roles[row.event_id] = "treatment"
        elif phase.startswith("washout_after_"):
            roles[row.event_id] = "recovery"
        else:
            roles[row.event_id] = phase
    return list(ev["event_id"]), roles


def panel_label(ax: mpl.axes.Axes, label: str) -> None:
    ax.text(
        -0.10,
        1.04,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9,
        fontweight="bold",
    )


def save_figure(fig: mpl.figure.Figure, stem: str) -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for suffix, kwargs in (
        ("svg", {}),
        ("pdf", {}),
        ("png", {"dpi": 300}),
        ("tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}}),
    ):
        path = OUT / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.04, **kwargs)
        paths.append(path)
    plt.close(fig)
    return paths


def stage_spans(ax: mpl.axes.Axes, alpha: float = 0.08) -> None:
    ev = EVENTS_DF.drop_duplicates("event_id").sort_values("start_s")
    for row in ev.itertuples(index=False):
        start = float(row.start_s) / 60
        stop = float(row.stop_s) / 60
        ax.axvspan(start, stop, color=COLORS.get(row.event_id, "#999999"), alpha=alpha, lw=0)
    for row in ev.itertuples(index=False):
        start_min = float(row.start_s) / 60
        if start_min > 0:
            ax.axvline(start_min, color="#555555", lw=0.6, ls="--", zorder=1)


def custom_violin(
    ax: mpl.axes.Axes,
    arrays: list[np.ndarray],
    ylabel: str,
    title: str,
) -> None:
    positions = np.arange(len(arrays))
    for x, values, event_id in zip(positions, arrays, EVENTS):
        # NaN entries (e.g. an entity missing one event in the pivot) must never
        # reach the KDE; a group with <2 finite values gets a point, not a violin.
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        transformed = np.log10(finite + PSEUDO_RATE)
        if len(transformed) < 2:
            if len(transformed) == 1:
                ax.scatter(
                    x, transformed[0], s=12, color=COLORS[event_id], edgecolor="#272727", lw=0.6, zorder=4
                )
            continue
        vp = ax.violinplot([transformed], positions=[x], widths=0.76, showextrema=False)
        for body in vp["bodies"]:
            body.set_facecolor(COLORS[event_id])
            body.set_edgecolor("white")
            body.set_alpha(0.75)
        q1, med, q3 = np.percentile(transformed, [25, 50, 75])
        ax.vlines(x, q1, q3, color="#272727", lw=2.2, zorder=3)
        ax.scatter(x, med, s=12, color="white", edgecolor="#272727", lw=0.6, zorder=4)
    ax.set_xticks(positions, [SHORT_LABEL[e] for e in EVENTS], rotation=18, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold")


def paired_scatter(
    ax: mpl.axes.Axes,
    baseline: np.ndarray,
    treatment: np.ndarray,
    title: str,
    color: str,
) -> None:
    base = np.asarray(baseline, dtype=float)
    treat = np.asarray(treatment, dtype=float)
    x = base + PSEUDO_RATE
    y = treat + PSEUDO_RATE
    finite_xy = np.isfinite(x) & np.isfinite(y)
    if np.any(finite_xy):
        ax.scatter(x[finite_xy], y[finite_xy], s=7, color=color, alpha=0.28, lw=0, rasterized=True)
        lo = min(float(np.min(x[finite_xy])), float(np.min(y[finite_xy])))
        hi = max(float(np.max(x[finite_xy])), float(np.max(y[finite_xy])))
        lo = max(lo * 0.75, PSEUDO_RATE * 0.8)
        hi = max(hi * 1.25, lo * 10.0)
    else:
        lo = PSEUDO_RATE * 0.8
        hi = PSEUDO_RATE * 10.0
    ax.plot([lo, hi], [lo, hi], color="#666666", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    # Only complete pairs count: a NaN on either side (entity missing one event
    # in the pivot) must not be scored as "not below".
    paired = np.isfinite(base) & np.isfinite(treat)
    n_pairs = int(paired.sum())
    frac_down = (
        float(np.mean(treat[paired] < base[paired])) * 100 if n_pairs else float("nan")
    )
    ax.text(
        0.04,
        0.94,
        f"{frac_down:.1f}% below identity (n={n_pairs})" if n_pairs else "No paired units (n=0)",
        transform=ax.transAxes,
        va="top",
        color=color,
        fontweight="bold",
    )
    ax.set_xlabel(f"Baseline rate + {PSEUDO_RATE:g} (Hz)")
    ax.set_ylabel(f"Treatment rate + {PSEUDO_RATE:g} (Hz)")
    ax.set_title(title, loc="left", fontweight="bold")


# Filled by load_data for the manifest: where the quality tiers came from.
CURATION_INFO: dict[str, object] = {}


def apply_manual_curation(classes: pd.DataFrame) -> tuple[pd.DataFrame, set[str]]:
    """Override automatic tiers with curated ones and list deleted units.

    putative_waveform_classes carries the postprocess-time automatic tiers; when
    unit_quality_metrics_manual_curated.parquet exists the curated tiers must
    win so that manually deleted units drop out of every summary figure and
    source table.
    """
    global CURATION_INFO
    src = Path(__file__).resolve().parents[2]
    if (src / "maxone_mea" / "__init__.py").is_file() and str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from maxone_mea.waveform_review import manual_curation_ignored, resolve_quality_metrics

    # Shared gate: the manual review is mandatory, so a missing or stale
    # curation stops here unless MEA_IGNORE_MANUAL_CURATION bypasses it.
    try:
        metrics_path, audit = resolve_quality_metrics(
            SUA_DIR / "unit_quality_metrics.parquet",
            ignore_manual_curation=IGNORE_REVIEW or manual_curation_ignored(),
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    manual = bool(audit["manual_curation_applied"])
    CURATION_INFO = {
        "manual_waveform_curation_applied": bool(manual),
        "quality_tier_source": str(
            metrics_path if manual else SUA_DIR / "putative_waveform_classes.parquet"
        ),
    }
    if not manual:
        return classes, set()
    # A curated table is only trusted when it was applied to the CURRENT
    # automatic metrics table; a stale one (post re-sort) fails loudly.
    from maxone_mea.waveform_review import verify_manual_curation_freshness

    verify_manual_curation_freshness(
        metrics_path, SUA_DIR / "unit_quality_metrics.parquet"
    )
    curated = pd.read_parquet(metrics_path)
    curated["unit_id"] = curated["unit_id"].astype(str)
    if "recording_id" in curated.columns:
        curated = curated.loc[curated["recording_id"].astype(str) == REC_NAME]
    classes = classes.copy()
    class_unit_ids = classes["unit_id"].astype(str)
    tier_columns = [
        column
        for column in ("quality_tier", "quality_tier_enhanced")
        if column in curated.columns and column in classes.columns
    ]
    if tier_columns:
        aligned = curated.set_index("unit_id")[tier_columns].reindex(class_unit_ids)
        for column in tier_columns:
            classes[column] = np.where(
                aligned[column].notna().to_numpy(),
                aligned[column].to_numpy(),
                classes[column].to_numpy(),
            )
    if "manual_waveform_exclude" in curated.columns:
        excluded = set(
            curated.loc[
                curated["manual_waveform_exclude"].astype(bool), "unit_id"
            ].astype(str)
        )
    else:
        excluded = set(
            curated.loc[
                curated.get("quality_tier", pd.Series(dtype=object)).astype(str)
                == "manual_excluded_waveform",
                "unit_id",
            ].astype(str)
        )
    classes = classes.loc[~class_unit_ids.isin(excluded)].reset_index(drop=True)
    CURATION_INFO["n_manually_excluded_units"] = len(excluded)
    return classes, excluded


def drop_units(frame: pd.DataFrame, excluded: set[str]) -> pd.DataFrame:
    if not excluded or "unit_id" not in frame.columns:
        return frame
    return frame.loc[~frame["unit_id"].astype(str).isin(excluded)].reset_index(drop=True)


def transition_mask_window(
    onset: float, bad: pd.DataFrame
) -> tuple[float, float] | None:
    """Locate the artifact pipeline's transition mask around a phase onset.

    Mirrors analyze_sua_detailed.transition_mask_window: reads the
    ``condition_transition`` rows of the bad-intervals table and merges every
    such interval that contains (or transitively overlaps a chain containing)
    the onset. Returns absolute ``(start_s, stop_s)`` or ``None`` when no
    transition mask covers this onset.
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


# Whether artifacts/bad_intervals.parquet existed (set in load_data); the
# literal -10/+60 s transition shading is only a fallback for a missing table.
BAD_INTERVALS_AVAILABLE: bool = True


def valid_duration_per_bin(edges: np.ndarray, bad: pd.DataFrame) -> np.ndarray:
    return np.maximum(0.0, np.diff(clean_time_clock(bad, REC_NAME)(edges)))


def clip_transition_window(
    onset: float,
    rel_start: float,
    rel_stop: float,
    pre_bounds: tuple[float, float],
    post_bounds: tuple[float, float],
    rec_bounds: tuple[float, float],
) -> list[tuple[float, float]]:
    """Clip a transition-relative window to the recording and the joined phases.

    Mirrors analyze_sua_detailed.clip_transition_window: negative offsets may
    only draw time from the pre-phase, positive offsets only from the
    post-phase, and both are additionally clipped to the recording extent, so a
    window that leaves the recording or crosses into a third phase contributes
    no time. Returns in-bounds absolute-time segments (may be empty).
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


def _resolve_pulses_path() -> Path | None:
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


def _shared_bad_with_pulses(bad: pd.DataFrame) -> pd.DataFrame:
    """Return recording mask union merged with sibling stimulus pulse blanks."""
    shared = bad_for_recording(bad, REC_NAME)
    pulses_path = _resolve_pulses_path()
    pulses_df = read_table(pulses_path) if pulses_path is not None else None
    pulse_bad = pulse_blank_intervals(pulses_df, REC_NAME)
    if pulse_bad.empty:
        return shared
    parts = [pulse_bad]
    if not shared.empty:
        parts.append(shared.assign(recording_id=REC_NAME))
    return bad_for_recording(pd.concat(parts, ignore_index=True), REC_NAME)


def transition_bin_matrix(
    spikes: pd.DataFrame,
    order: list[str],
    onset: float,
    rel_edges: np.ndarray,
    pre_bounds: tuple[float, float],
    post_bounds: tuple[float, float],
    rec_bounds: tuple[float, float],
    bad: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Bin spikes around one transition with phase/recording-clipped exposure.

    Pure (matplotlib-free) core of transition_matrices. Each bin of the
    transition-relative grid keeps only the artifact-free time inside the
    clipped window from clip_transition_window, so bins wholly outside the
    joined phases or the recording get zero exposure and therefore NaN rates
    (never fake zeros), while partially covered bins use their actual valid
    exposure. Spikes outside the clipped window - e.g. from the phase after a
    short post-phase - are never counted. Within-unit z statistics are computed
    over valid bins only, and a unit with zero rate variance yields NaN z
    (missing), not 0 (at-mean).
    """
    rel_edges = np.asarray(rel_edges, dtype=float)
    shared_bad = _shared_bad_with_pulses(bad)
    clock = clean_time_clock(shared_bad, REC_NAME)
    common_clean_spans = subtract_bad_intervals(
        float(rec_bounds[0]), float(rec_bounds[1]), shared_bad
    )
    abs_edges = onset + rel_edges
    n_bins = len(rel_edges) - 1
    exposure = np.zeros(n_bins, dtype=float)
    for index in range(n_bins):
        segments = clip_transition_window(
            onset,
            float(rel_edges[index]),
            float(rel_edges[index + 1]),
            pre_bounds,
            post_bounds,
            rec_bounds,
        )
        exposure[index] = sum(
            max(0.0, clock(high) - clock(low))
            for low, high in segments
        )
    allowed = clip_transition_window(
        onset, float(rel_edges[0]), float(rel_edges[-1]), pre_bounds, post_bounds, rec_bounds
    )
    times = spikes.time_s.to_numpy(float)
    in_bounds = np.zeros(len(times), dtype=bool)
    for low, high in allowed:
        in_bounds |= (times >= low) & (times < high)
    in_bounds &= mask_times_to_intervals(times, common_clean_spans)
    current = spikes.loc[in_bounds]
    row_map = {unit: index for index, unit in enumerate(order)}
    unit_rows = current.unit_id.map(row_map)
    bin_cols = np.searchsorted(abs_edges, current.time_s.to_numpy(float), side="right") - 1
    keep = unit_rows.notna().to_numpy()
    unit_rows = unit_rows.to_numpy()[keep].astype(int)
    bin_cols = np.asarray(bin_cols)[keep]
    valid = (bin_cols >= 0) & (bin_cols < n_bins)
    counts = np.zeros((len(order), n_bins), dtype=np.int32)
    np.add.at(counts, (unit_rows[valid], bin_cols[valid]), 1)
    rate = np.divide(
        counts,
        exposure[None, :],
        out=np.full(counts.shape, np.nan, dtype=float),
        where=exposure[None, :] > 0.5,
    )
    log_rate = np.log10(rate + PSEUDO_RATE)
    unit_mean = np.nanmean(log_rate, axis=1, keepdims=True)
    unit_sd = np.nanstd(log_rate, axis=1, keepdims=True)
    # A constant-rate unit has no within-unit variance; nanstd can still return
    # a ~1e-16 rounding residue there, so gate on the exact value range as well
    # and emit NaN (missing), never a fake at-mean/garbage z.
    unit_range = np.nanmax(log_rate, axis=1, keepdims=True) - np.nanmin(
        log_rate, axis=1, keepdims=True
    )
    z = np.divide(
        log_rate - unit_mean,
        unit_sd,
        out=np.full_like(log_rate, np.nan),
        where=(unit_sd > 0) & (unit_range > 0),
    )
    z[:, exposure <= 0.5] = np.nan
    population = np.divide(
        counts.sum(axis=0),
        exposure * max(len(order), 1),
        out=np.full(n_bins, np.nan),
        where=(exposure > 0.5) & (len(order) > 0),
    )
    return {
        "counts": counts,
        "exposure": exposure,
        "rate": rate,
        "z": z,
        "population": population,
    }


def load_data() -> dict[str, pd.DataFrame]:
    events = read_table(EVENTS_PATH)
    if "recording_id" in events.columns:
        events = events.loc[events["recording_id"].astype(str) == REC_NAME].copy()
    if events.empty:
        raise ValueError(f"events.csv has no rows for recording_id={REC_NAME!r}")
    classes = pd.read_parquet(SUA_DIR / "putative_waveform_classes.parquet")
    # Manual curation (when present) overrides automatic tiers and removes
    # manually deleted units from every table used below.
    classes, manually_excluded = apply_manual_curation(classes)
    centers = pd.read_parquet(SUA_DIR / "waveform_cluster_centers.parquet")
    global_assignments_path = (
        GROUP_WAVEFORM_DIR
        / "global_waveform_cluster_assignments.parquet"
    )
    global_centers_path = (
        GROUP_WAVEFORM_DIR
        / "global_waveform_cluster_centers.parquet"
    )
    if global_assignments_path.exists():
        require_current_waveform_group(
            GROUP_WAVEFORM_DIR, SUA_DIR / "putative_waveform_classes.parquet", PIPELINE_CONFIG,
            allow_unreviewed=not CURATION_INFO["manual_waveform_curation_applied"],
        )
        global_assignments = pd.read_parquet(global_assignments_path)
        global_assignments = global_assignments.loc[
            global_assignments["recording_id"].astype(str) == REC_NAME
        ].copy()
        classes["unit_id"] = classes["unit_id"].astype(str)
        global_assignments["unit_id"] = global_assignments["unit_id"].astype(str)
        replacements = [
            "unit_id",
            "waveform_cluster",
            "waveform_cluster_probability",
            "waveform_cluster_assignment_status",
            "waveform_cluster_model_id",
        ]
        replacements = [column for column in replacements if column in global_assignments]
        classes = classes.drop(
            columns=[
                column
                for column in replacements
                if column != "unit_id" and column in classes
            ]
        ).merge(
            global_assignments[replacements],
            on="unit_id",
            how="left",
            validate="one_to_one",
        )
        if global_centers_path.exists():
            centers = pd.read_parquet(global_centers_path)
    bad_path = ARTIFACTS_DIR / "bad_intervals.parquet"
    global BAD_INTERVALS_AVAILABLE
    BAD_INTERVALS_AVAILABLE = bad_path.exists()
    bad = (
        pd.read_parquet(bad_path)
        if BAD_INTERVALS_AVAILABLE
        else pd.DataFrame(columns=["start_s", "stop_s", "reason"])
    )
    if "recording_id" in bad:
        bad = bad.loc[bad["recording_id"].astype(str).eq(REC_NAME)]
    effective_qc_path = ARTIFACTS_DIR / "channel_qc_effective.parquet"
    qc_path = effective_qc_path if effective_qc_path.is_file() else (QC_DIR / "channel_qc.parquet")
    spikes_df = drop_units(
        pd.read_parquet(FEATURES_DIR / "sorted_unit_spikes.parquet"),
        manually_excluded,
    )
    sorting_duration_s: float | None = None
    sorting_summary_path = SORTING_DIR / "sorting_summary.json"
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
    if sorting_duration_s is None and "sorting_duration_s" in spikes_df.columns and not spikes_df.empty:
        dur_vals = pd.to_numeric(spikes_df["sorting_duration_s"], errors="coerce").dropna()
        if not dur_vals.empty and np.isfinite(float(dur_vals.max())) and float(dur_vals.max()) > 0:
            sorting_duration_s = float(dur_vals.max())
    if sorting_duration_s is not None:
        events["start_s"] = pd.to_numeric(events["start_s"], errors="coerce").clip(
            lower=0.0, upper=sorting_duration_s
        )
        events["stop_s"] = pd.to_numeric(events["stop_s"], errors="coerce").clip(
            lower=0.0, upper=sorting_duration_s
        )
    CURATION_INFO["channel_qc_source"] = str(qc_path)
    tables = {
        "events": events,
        "qc": pd.read_parquet(qc_path),
        "bad": bad,
        "candidates": pd.read_parquet(ARTIFACTS_DIR / "artifact_candidate_bins.parquet"),
        "population": pd.read_parquet(VENDOR_MUA_DIR / "vendor_population_rate_1s.parquet"),
        "mua": pd.read_parquet(VENDOR_MUA_DIR / "vendor_mua_condition_rates.parquet"),
        "sua": drop_units(
            pd.read_parquet(FEATURES_DIR / "unit_condition_features.parquet"),
            manually_excluded,
        ),
        "spikes": spikes_df,
        "classes": classes,
        "centers": centers,
        "network": pd.read_parquet(NETWORK_DIR / "network_condition_summary.parquet"),
        "edges": pd.read_parquet(NETWORK_DIR / "sttc_edges.parquet"),
    }
    return tables


def build_source_tables(t: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    SOURCE.mkdir(parents=True, exist_ok=True)
    mua = t["mua"].copy()
    sua = t["sua"].copy()
    qc = t["qc"][["channel_id", "x_um", "y_um", "is_good", "qc_label"]].copy()
    classes = t["classes"].copy()

    # Assign a palette colour to each waveform cluster actually present, ordered,
    # so the number of classes is never assumed.
    global CLUSTER_COLORS
    cluster_values = sorted(classes["waveform_cluster"].dropna().unique())
    CLUSTER_COLORS = {
        cluster: (
            "#9A9A9A"
            if cluster == "waveform_invalid"
            else CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)]
        )
        for i, cluster in enumerate(cluster_values)
    }

    mua_wide = mua.pivot(index="channel_id", columns="event_id", values="firing_rate_hz").reset_index()
    mua_wide = mua_wide.merge(qc, on="channel_id", how="left")
    sua_wide = sua.pivot(index="unit_id", columns="event_id", values="firing_rate_hz").reset_index()
    sua_wide = sua_wide.merge(
        classes[
            [
                "unit_id",
                "unit_x_um",
                "unit_y_um",
                "quality_tier",
                "waveform_cluster",
                "trough_to_peak_ms",
                "half_width_ms",
                "repolarization_slope_per_ms",
            ]
        ],
        on="unit_id",
        how="left",
    )

    rows = []
    for entity, frame in (("MUA electrode", mua), ("SUA unit", sua)):
        for event_id in EVENTS:
            d = frame.loc[frame.event_id == event_id, "firing_rate_hz"].astype(float)
            rows.append(
                {
                    "entity": entity,
                    "event_id": event_id,
                    "phase": PHASE_LABEL[event_id],
                    "n_entities": len(d),
                    "mean_rate_hz": d.mean(),
                    "median_rate_hz": d.median(),
                    "q25_rate_hz": d.quantile(0.25),
                    "q75_rate_hz": d.quantile(0.75),
                    "active_fraction": (d > 0).mean(),
                }
            )
    stage_summary = pd.DataFrame(rows)

    contrasts = []
    baseline_event = ROLE_EVENT["baseline"]
    treatment_event = ROLE_EVENT["treatment"]
    recovery_event = ROLE_EVENT["recovery"]
    for entity, wide in (("MUA electrode", mua_wide), ("SUA unit", sua_wide)):
        for reference, comparison, label in (
            (baseline_event, treatment_event, "Treatment vs baseline"),
            (treatment_event, recovery_event, "Recovery vs treatment"),
            (baseline_event, recovery_event, "Recovery vs baseline"),
        ):
            if wide.empty or reference not in wide.columns or comparison not in wide.columns:
                contrasts.append(
                    {
                        "entity": entity,
                        "contrast": label,
                        "n_entities": 0,
                        "mean_rate_change_percent": np.nan,
                        "fraction_decreased": np.nan,
                        "fraction_increased": np.nan,
                        "fraction_unchanged": np.nan,
                    }
                )
                continue
            ref = wide[reference].to_numpy(float)
            comp = wide[comparison].to_numpy(float)
            finite_pair = np.isfinite(ref) & np.isfinite(comp)
            ref_v = ref[finite_pair]
            comp_v = comp[finite_pair]
            ref_mean = float(np.mean(ref_v)) if len(ref_v) else np.nan
            comp_mean = float(np.mean(comp_v)) if len(comp_v) else np.nan
            contrasts.append(
                {
                    "entity": entity,
                    "contrast": label,
                    "n_entities": int(len(ref_v)),
                    "mean_rate_change_percent": (
                        (comp_mean / ref_mean - 1.0) * 100.0
                        if np.isfinite(ref_mean) and ref_mean > 0.0 and np.isfinite(comp_mean)
                        else np.nan
                    ),
                    "fraction_decreased": float(np.mean(comp_v < ref_v)) if len(ref_v) else np.nan,
                    "fraction_increased": float(np.mean(comp_v > ref_v)) if len(ref_v) else np.nan,
                    "fraction_unchanged": float(np.mean(comp_v == ref_v)) if len(ref_v) else np.nan,
                }
            )
    contrast_summary = pd.DataFrame(contrasts)

    candidates = t["candidates"].copy()
    candidates["minute"] = np.floor(candidates.start_s / 60).astype(int)
    candidates["contains_saturation"] = candidates["reason"].astype(str).str.contains("saturation", na=False)
    artifact_minute = (
        candidates.groupby("minute", as_index=False)
        .agg(candidate_bins=("reason", "size"), saturation_bins=("contains_saturation", "sum"))
        .assign(start_min=lambda d: d.minute.astype(float))
    )

    population = t["population"].copy()
    population["time_min"] = (population.start_s + population.stop_s) / 120
    # Divide the population rate by the actual number of analysis (QC-good)
    # electrodes it was summed over, not a hard-coded count that silently breaks
    # if channel QC changes.
    n_good_electrodes = int(t["qc"]["is_good"].sum())
    population["rate_hz_per_electrode"] = population.population_rate_hz / max(n_good_electrodes, 1)
    population["rate_hz_per_electrode_smooth60s"] = (
        population.rate_hz_per_electrode.rolling(60, center=True, min_periods=15).median()
    )

    cluster_stage = sua.merge(
        classes[["unit_id", "waveform_cluster", "quality_tier"]], on="unit_id", how="left"
    )
    cluster_stage = (
        cluster_stage.dropna(subset=["waveform_cluster"])
        .groupby(["waveform_cluster", "event_id"], as_index=False)
        .agg(
            n_units=("unit_id", "nunique"),
            mean_rate_hz=("firing_rate_hz", "mean"),
            median_rate_hz=("firing_rate_hz", "median"),
            q25_rate_hz=("firing_rate_hz", lambda x: x.quantile(0.25)),
            q75_rate_hz=("firing_rate_hz", lambda x: x.quantile(0.75)),
        )
    )

    stage_summary.to_csv(SOURCE / "stage_rate_summary.csv", index=False)
    contrast_summary.to_csv(SOURCE / "rate_contrast_summary.csv", index=False)
    mua_wide.to_csv(SOURCE / "mua_channel_stage_rates_and_coordinates.csv", index=False)
    sua_wide.to_csv(SOURCE / "sua_unit_stage_rates_coordinates_and_classes.csv", index=False)
    population.to_csv(SOURCE / "mua_population_rate_1s_and_60s_smooth.csv", index=False)
    artifact_minute.to_csv(SOURCE / "artifact_candidates_per_minute.csv", index=False)
    t["network"].to_csv(SOURCE / "network_condition_summary.csv", index=False)
    cluster_stage.to_csv(SOURCE / "waveform_class_stage_summary.csv", index=False)
    t["centers"].to_csv(SOURCE / "waveform_class_feature_centers.csv", index=False)

    return {
        "mua_wide": mua_wide,
        "sua_wide": sua_wide,
        "stage_summary": stage_summary,
        "contrast_summary": contrast_summary,
        "artifact_minute": artifact_minute,
        "population": population,
        "cluster_stage": cluster_stage,
    }


def figure_1(t: dict[str, pd.DataFrame], s: dict[str, pd.DataFrame]) -> list[Path]:
    fig = plt.figure(figsize=(7.2, 6.4), constrained_layout=True)
    gs = fig.add_gridspec(4, 1, height_ratios=[0.52, 2.2, 1.35, 1.55])
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2], sharex=ax_b)
    ax_d = fig.add_subplot(gs[3])

    # a: experimental timeline, derived from the reviewed events table
    ev = EVENTS_DF.drop_duplicates("event_id").sort_values("start_s")
    for row in ev.itertuples(index=False):
        event_id = row.event_id
        left = float(row.start_s) / 60
        width = (float(row.stop_s) - float(row.start_s)) / 60
        ax_a.barh(0, width, left=left, height=0.56, color=COLORS.get(event_id, "#999999"), edgecolor="white")
        ax_a.text(left + width / 2, 0, PHASE_LABEL[event_id], ha="center", va="center", color="white", fontweight="bold")
    ax_a.set_xlim(0, RECORDING_END_MIN)
    ax_a.set_yticks([])
    ax_a.set_xlabel("Recording time (min)")
    for spine in ax_a.spines.values():
        spine.set_visible(False)
    panel_label(ax_a, "a")

    # b: full-recording MUA trajectory
    pop = s["population"]
    stage_spans(ax_b)
    ax_b.plot(pop.time_min, pop.rate_hz_per_electrode, color="#9A9A9A", lw=0.35, alpha=0.42, label="1-s rate")
    ax_b.plot(
        pop.time_min,
        pop.rate_hz_per_electrode_smooth60s,
        color="#272727",
        lw=1.0,
        label="60-s rolling median",
    )
    ax_b.set_ylabel("MUA rate\n(Hz/electrode)")
    ax_b.set_xlim(0, RECORDING_END_MIN)
    ax_b.set_title("Population activity across the complete recording", loc="left", fontweight="bold")
    ax_b.legend(loc="upper right", ncol=2)
    panel_label(ax_b, "b")

    # c: artifact burden over time
    art = s["artifact_minute"]
    stage_spans(ax_c)
    ax_c.fill_between(art.start_min, art.candidate_bins, color="#8F8F8F", alpha=0.55, lw=0, label="All candidate bins")
    ax_c.plot(art.start_min, art.saturation_bins, color="#D18B36", lw=0.9, label="Saturation bins")
    ax_c.set_yscale("symlog", linthresh=1)
    ax_c.set_ylabel("Candidate bins/min\n(symlog)")
    ax_c.set_xlabel("Recording time (min)")
    ax_c.legend(loc="upper right", ncol=2)
    ax_c.set_title("Diagnostic artifact burden", loc="left", fontweight="bold")
    panel_label(ax_c, "c")

    # d: mean-rate summary, normalized only for compact cross-entity comparison
    summary = s["stage_summary"]
    x = np.arange(len(EVENTS))
    all_relative: list[np.ndarray] = []
    for entity, marker, ls, text_offset in (
        ("MUA electrode", "o", "-", -0.035),
        ("SUA unit", "s", "--", 0.035),
    ):
        sub = summary.loc[summary.entity == entity].set_index("event_id").reindex(EVENTS)
        base_rate = float(sub.mean_rate_hz.loc[ROLE_EVENT["baseline"]]) if ROLE_EVENT["baseline"] in sub.index else np.nan
        if np.isfinite(base_rate) and base_rate > 0:
            relative = sub.mean_rate_hz.to_numpy(float) / base_rate
        else:
            relative = np.full(len(EVENTS), np.nan, dtype=float)
        all_relative.append(relative)
        ax_d.plot(x, relative, marker=marker, ms=4.5, lw=1.2, ls=ls, label=entity, color="#272727" if entity.startswith("MUA") else "#7A5C99")
        for xx, value in zip(x, relative):
            if not np.isfinite(value):
                continue
            ax_d.text(
                xx,
                value + text_offset,
                f"{value:.2f}×",
                ha="center",
                va="bottom" if text_offset > 0 else "top",
                fontsize=6,
                color="#272727" if entity.startswith("MUA") else "#7A5C99",
            )
    ax_d.axhline(1, color="#777777", lw=0.7, ls=":")
    ax_d.set_xticks(x, [SHORT_LABEL[e] for e in EVENTS])
    ax_d.set_ylabel("Mean rate relative to baseline")
    # Data-derived limits with padding: never clip suppressed or excited stages.
    values = np.concatenate(all_relative) if all_relative else np.empty(0, dtype=float)
    finite_vals = values[np.isfinite(values)]
    if finite_vals.size:
        top = float(np.max(finite_vals))
        bottom = float(np.min(finite_vals))
        pad = max(0.12 * max(top - bottom, 1e-6), 0.08)
        ax_d.set_ylim(min(0.0, bottom - pad), top + pad)
    else:
        ax_d.set_ylim(0.0, 1.5)
    ax_d.legend(loc="upper right")
    ax_d.set_title("Mean rate by stage, relative to baseline", loc="left", fontweight="bold")
    ax_d.text(0.01, 0.03, "One slice; descriptive estimates only", transform=ax_d.transAxes, color="#666666")
    panel_label(ax_d, "d")

    return save_figure(fig, "figure1_recording_overview")


def figure_2(s: dict[str, pd.DataFrame]) -> list[Path]:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), constrained_layout=True)
    mua = s["mua_wide"]
    sua = s["sua_wide"]

    custom_violin(
        axes[0, 0],
        [mua[event].to_numpy(float) if event in mua.columns else np.empty(0, dtype=float) for event in EVENTS],
        f"log10(rate + {PSEUDO_RATE:g} Hz)",
        f"MUA distributions (n={len(mua)} electrodes)",
    )
    custom_violin(
        axes[0, 1],
        [sua[event].to_numpy(float) if event in sua.columns else np.empty(0, dtype=float) for event in EVENTS],
        f"log10(rate + {PSEUDO_RATE:g} Hz)",
        f"SUA distributions (n={len(sua)} units)",
    )
    baseline_event = ROLE_EVENT["baseline"]
    treatment_event = ROLE_EVENT["treatment"]
    paired_scatter(
        axes[1, 0],
        mua[baseline_event].to_numpy(float) if baseline_event in mua.columns else np.empty(0, dtype=float),
        mua[treatment_event].to_numpy(float) if treatment_event in mua.columns else np.empty(0, dtype=float),
        "Paired electrode response",
        COLORS[treatment_event],
    )
    paired_scatter(
        axes[1, 1],
        sua[baseline_event].to_numpy(float) if baseline_event in sua.columns else np.empty(0, dtype=float),
        sua[treatment_event].to_numpy(float) if treatment_event in sua.columns else np.empty(0, dtype=float),
        "Paired unit response",
        COLORS[treatment_event],
    )
    for ax, label in zip(axes.flat, "abcd"):
        panel_label(ax, label)
    fig.suptitle(
        "Rate distributions by stage and paired treatment-vs-baseline responses",
        fontsize=9,
        fontweight="bold",
    )
    return save_figure(fig, "figure2_rate_distributions_and_paired_effects")


def figure_3(s: dict[str, pd.DataFrame]) -> list[Path]:
    # One absolute-rate map per event (however many there are) on the top row;
    # three role-based fold-change maps on the bottom row.
    n_cols = max(3, len(EVENTS))
    fig, axes = plt.subplots(2, n_cols, figsize=(2.4 * n_cols, 4.9), constrained_layout=True)
    mua = s["mua_wide"].copy()
    sua = s["sua_wide"].copy()
    letters = "abcdefghijklmnopqrstuvwxyz"
    rate_parts = [
        np.log10(mua[e].to_numpy(float) + PSEUDO_RATE)
        for e in EVENTS
        if e in mua.columns
    ]
    rate_values = np.concatenate(rate_parts) if rate_parts else np.empty(0, dtype=float)
    finite_rates = rate_values[np.isfinite(rate_values)]
    if finite_rates.size:
        r_lo = float(np.nanquantile(finite_rates, 0.01))
        r_hi = float(np.nanquantile(finite_rates, 0.99))
        if not np.isfinite(r_lo) or not np.isfinite(r_hi) or r_hi <= r_lo:
            r_lo, r_hi = float(np.min(finite_rates)) - 0.1, float(np.max(finite_rates)) + 0.1
    else:
        r_lo, r_hi = -3.0, 1.0
    rate_norm = Normalize(vmin=r_lo, vmax=r_hi)
    rate_cmap = "viridis"
    abs_scatter = None
    top_axes = []
    for ax, event_id, label in zip(axes[0], EVENTS, letters):
        if not mua.empty and event_id in mua.columns:
            values = np.log10(mua[event_id].to_numpy(float) + PSEUDO_RATE)
            abs_scatter = ax.scatter(
                mua.x_um,
                mua.y_um,
                c=values,
                cmap=rate_cmap,
                norm=rate_norm,
                s=9,
                linewidths=0,
                rasterized=True,
            )
        ax.set_title(PHASE_LABEL[event_id], fontweight="bold")
        panel_label(ax, label)
        top_axes.append(ax)

    baseline_event = ROLE_EVENT["baseline"]
    treatment_event = ROLE_EVENT["treatment"]
    recovery_event = ROLE_EVENT["recovery"]
    fold_letters = letters[len(EVENTS):]
    fc_norm = Normalize(vmin=-4, vmax=4)
    fold_specs = (
        (axes[1, 0], mua, treatment_event, baseline_event, "MUA: treatment / baseline", fold_letters[0], "x_um", "y_um"),
        (axes[1, 1], mua, recovery_event, treatment_event, "MUA: recovery / treatment", fold_letters[1], "x_um", "y_um"),
        (axes[1, 2], sua, treatment_event, baseline_event, "SUA: treatment / baseline", fold_letters[2], "unit_x_um", "unit_y_um"),
    )
    fc_scatter = None
    bottom_axes = []
    for ax, frame, numerator, denominator, title, label, x_col, y_col in fold_specs:
        if not frame.empty and numerator in frame.columns and denominator in frame.columns:
            fc = np.log2((frame[numerator].to_numpy(float) + PSEUDO_RATE) / (frame[denominator].to_numpy(float) + PSEUDO_RATE))
            fc_scatter = ax.scatter(
                frame[x_col],
                frame[y_col],
                c=np.clip(fc, -4, 4),
                cmap="coolwarm",
                norm=fc_norm,
                s=9 if len(frame) < 900 else 8,
                linewidths=0,
                rasterized=True,
            )
        ax.set_title(title, fontweight="bold")
        panel_label(ax, label)
        bottom_axes.append(ax)

    used_axes = top_axes + bottom_axes
    for ax in axes.flat:
        if ax not in used_axes:
            ax.axis("off")
            continue
        ax.set_aspect("equal", adjustable="box")
        ax.invert_yaxis()
        ax.set_xlabel("Array x (µm)")
        ax.set_ylabel("Array y (µm)")
        ax.tick_params(length=2)
    if abs_scatter is not None:
        cb1 = fig.colorbar(abs_scatter, ax=top_axes, shrink=0.85, pad=0.01)
        cb1.set_label(f"log10(rate + {PSEUDO_RATE:g} Hz)")
    if fc_scatter is not None:
        cb2 = fig.colorbar(fc_scatter, ax=bottom_axes, shrink=0.85, pad=0.01)
        cb2.set_label("log2 fold change (clipped ±4)")
    fig.suptitle("Spatial maps of stage rates and stage-contrast fold changes", fontsize=9, fontweight="bold")
    return save_figure(fig, "figure3_spatial_activity_maps")


def transition_matrices(
    t: dict[str, pd.DataFrame], s: dict[str, pd.DataFrame]
) -> tuple[dict[str, dict[str, np.ndarray]], pd.DataFrame]:
    spikes = t["spikes"].loc[t["spikes"].time_is_good, ["unit_id", "time_s"]].copy()
    sua = s["sua_wide"].copy()
    if (
        not sua.empty
        and ROLE_EVENT["treatment"] in sua.columns
        and ROLE_EVENT["baseline"] in sua.columns
    ):
        response = np.log2(
            (sua[ROLE_EVENT["treatment"]].astype(float) + PSEUDO_RATE)
            / (sua[ROLE_EVENT["baseline"]].astype(float) + PSEUDO_RATE)
        )
        order = sua.assign(response=response).sort_values("response", kind="mergesort").unit_id.tolist()
    else:
        order = sua["unit_id"].tolist() if "unit_id" in sua.columns else []
    bad = t["bad"]
    events = t["events"]
    duplicate_phases = {
        str(phase): group["event_id"].astype(str).tolist()
        for phase, group in events.groupby("phase")
        if len(group) > 1
    }
    if duplicate_phases:
        raise ValueError(
            "events table has multiple rows per phase label; min/max phase bounds "
            "would silently span interleaved epochs: "
            f"{duplicate_phases}. Disambiguate repeated applications in the events table."
        )
    # Transition onsets come from the reviewed events table, not magic constants.
    phase_start = events.groupby("phase")["start_s"].min()
    # Clipping bounds, mirroring the detailed SUA workflow: each transition
    # window may only draw time from the two phases it joins, intersected with
    # the recording extent, so a short post-phase never leaks the next phase
    # into the heatmap and bins beyond the recording end stay NaN.
    phase_bounds = {
        str(phase): (float(group["start_s"].min()), float(group["stop_s"].max()))
        for phase, group in events.groupby("phase")
    }
    rec_bounds = (float(events["start_s"].min()), float(events["stop_s"].max()))
    event_phase = (
        events.drop_duplicates("event_id").set_index("event_id")["phase"].astype(str)
    )
    results: dict[str, dict[str, np.ndarray]] = {}
    source_rows = []
    for name, pre_role, prefix in TRANSITION_ROLE_PREFIX:
        matching = phase_start[phase_start.index.astype(str).str.startswith(prefix)]
        if matching.empty:
            raise ValueError(f"events.csv has no phase starting with '{prefix}'; cannot locate {name}")
        post_phase = str(matching.idxmin())
        transition_s = float(matching.min())
        pre_bounds = phase_bounds[event_phase[ROLE_EVENT[pre_role]]]
        post_bounds = phase_bounds[post_phase]
        # Shaded/masked transition window: derived from the artifact pipeline's
        # condition_transition bad intervals (the same rows already excluded from
        # the exposure), so the annotation always agrees with the data. The
        # historical -10/+60 s literals are only a fallback for a missing table.
        mask_window = (
            transition_mask_window(transition_s, bad)
            if BAD_INTERVALS_AVAILABLE
            else None
        )
        if not BAD_INTERVALS_AVAILABLE:
            mask_rel = (-10.0, 60.0)
            print(
                "WARNING: artifacts/bad_intervals.parquet is absent; shading the "
                f"{name} transition with the literal fallback -10/+60 s window."
            )
        elif mask_window is None:
            mask_rel = (0.0, 0.0)
            print(
                f"NOTE: no condition_transition bad interval covers the {name} "
                f"onset at {transition_s:.1f} s; no masked-transition shading drawn."
            )
        else:
            mask_rel = (mask_window[0] - transition_s, mask_window[1] - transition_s)
        rel_edges = np.arange(
            TRANSITION_WINDOW_S[0], TRANSITION_WINDOW_S[1] + TRANSITION_BIN_S, TRANSITION_BIN_S
        )
        binned = transition_bin_matrix(
            spikes, order, transition_s, rel_edges, pre_bounds, post_bounds, rec_bounds, bad
        )
        exposure = binned["exposure"]
        rate = binned["rate"]
        z = binned["z"]
        population_rate = binned["population"]
        population_smooth = pd.Series(population_rate).rolling(3, center=True, min_periods=1).mean().to_numpy()
        centers = (rel_edges[:-1] + rel_edges[1:]) / 2
        results[name] = {
            "z": z,
            "population": population_rate,
            "population_smooth": population_smooth,
            "centers": centers,
            "exposure": exposure,
            "order": np.asarray(order),
            "mask_rel_s": np.asarray(mask_rel, dtype=float),
        }
        for row, unit_id in enumerate(order):
            frame = pd.DataFrame(
                {
                    "transition": name,
                    "unit_id": unit_id,
                    "ordered_row": row,
                    "relative_bin_center_s": centers,
                    "valid_duration_s": exposure,
                    "firing_rate_hz": rate[row],
                    "within_unit_log_rate_z": z[row],
                }
            )
            source_rows.append(frame)
    source = (
        pd.concat(source_rows, ignore_index=True)
        if source_rows
        else pd.DataFrame(
            {
                "transition": pd.Series(dtype="object"),
                "unit_id": pd.Series(dtype="object"),
                "ordered_row": pd.Series(dtype="int64"),
                "relative_bin_center_s": pd.Series(dtype="float64"),
                "valid_duration_s": pd.Series(dtype="float64"),
                "firing_rate_hz": pd.Series(dtype="float64"),
                "within_unit_log_rate_z": pd.Series(dtype="float64"),
            }
        )
    )
    source.to_csv(SOURCE / "transition_aligned_sua_heatmap_source.csv.gz", index=False, compression="gzip")
    return results, source


def figure_4(t: dict[str, pd.DataFrame], s: dict[str, pd.DataFrame]) -> list[Path]:
    # transition_matrices computes the data and writes the
    # transition_aligned_sua_heatmap_source.csv.gz source file before any
    # matplotlib rendering begins, so a render crash below can never leave the
    # figure without its source table.
    matrices, _ = transition_matrices(t, s)
    fig = plt.figure(figsize=(7.2, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[3.2, 1.0])
    transition_names = ["baseline_to_treatment", "treatment_to_recovery"]
    titles = ["Baseline → Treatment", "Treatment → Recovery"]
    heat_axes = []
    image = None
    for col, (name, title) in enumerate(zip(transition_names, titles)):
        data = matrices[name]
        ax = fig.add_subplot(gs[0, col])
        heat_axes.append(ax)
        if len(data["order"]) > 0:
            image = ax.imshow(
                np.clip(data["z"], -3, 3),
                aspect="auto",
                interpolation="nearest",
                cmap="RdBu_r",
                vmin=-3,
                vmax=3,
                extent=[
                    TRANSITION_WINDOW_S[0] / 60,
                    TRANSITION_WINDOW_S[1] / 60,
                    len(data["order"]),
                    0,
                ],
                rasterized=True,
            )
        else:
            ax.set_xlim(TRANSITION_WINDOW_S[0] / 60, TRANSITION_WINDOW_S[1] / 60)
            ax.set_ylim(0, 1)
            ax.text(0.5, 0.5, "0 curated SUA units", transform=ax.transAxes, ha="center", va="center", color="#666666")
        mask_lo_min, mask_hi_min = (float(v) / 60 for v in data["mask_rel_s"])
        ax.axvline(0, color="#272727", lw=0.8, ls="--")
        ax.axvspan(mask_lo_min, mask_hi_min, color="white", alpha=0.55, lw=0)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Time from transition (min)")
        ax.set_ylabel("SUA units ordered by treatment response" if col == 0 else "")
        panel_label(ax, "a" if col == 0 else "b")

        pop_ax = fig.add_subplot(gs[1, col], sharex=ax)
        centers_min = data["centers"] / 60
        pop_ax.plot(centers_min, data["population"], color="#A8A8A8", lw=0.7, label="10-s bins")
        pop_ax.plot(centers_min, data["population_smooth"], color="#272727", lw=1.2, label="30-s mean")
        pop_ax.axvline(0, color="#272727", lw=0.8, ls="--")
        pop_ax.axvspan(mask_lo_min, mask_hi_min, color="#D8D8D8", alpha=0.6, lw=0)
        pop_ax.set_xlabel("Time from transition (min)")
        pop_ax.set_ylabel("Mean SUA rate\n(Hz/unit)")
        if col == 0:
            pop_ax.legend(loc="upper right")
        panel_label(pop_ax, "c" if col == 0 else "d")
    if image is not None:
        cbar = fig.colorbar(image, ax=heat_axes, shrink=0.78, pad=0.02)
        cbar.set_label("Within-unit log-rate z score")
    fig.suptitle("Transition-aligned SUA dynamics around treatment onset and washout", fontsize=9, fontweight="bold")
    return save_figure(fig, "figure4_transition_aligned_sua")


def figure_5(t: dict[str, pd.DataFrame], s: dict[str, pd.DataFrame]) -> list[Path]:
    # Panel-c source data is computed and written before any matplotlib
    # rendering begins, so a render crash below can never leave the figure
    # without its sttc_quantile_curves.csv source table.
    edges = t["edges"].loc[t["edges"].estimable & t["edges"].value.notna()]
    probs = np.linspace(0.01, 0.995, 160)
    sttc_quantiles: dict[str, np.ndarray] = {}
    sttc_quantile_rows = []
    for event_id in EVENTS:
        values = edges.loc[edges.event_id == event_id, "value"].to_numpy(float)
        values = values[np.isfinite(values)]
        quantiles = np.quantile(values, probs) if values.size else np.full_like(probs, np.nan)
        sttc_quantiles[event_id] = quantiles
        sttc_quantile_rows.extend(
            {"event_id": event_id, "quantile": p, "sttc": q}
            for p, q in zip(probs, quantiles)
        )
    pd.DataFrame(sttc_quantile_rows).to_csv(SOURCE / "sttc_quantile_curves.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8), constrained_layout=True)
    quality_tiers = ("SUA_strict", "SUA_lenient")
    feat_man_path = FEATURES_DIR / "run_manifest.json"
    if feat_man_path.is_file():
        try:
            feat_man = json.loads(feat_man_path.read_text(encoding="utf-8"))
            cfg_tiers = (feat_man.get("extra") or {}).get("quality_tiers")
            if isinstance(cfg_tiers, list) and cfg_tiers:
                quality_tiers = tuple(str(item).strip() for item in cfg_tiers if str(item).strip())
        except (OSError, json.JSONDecodeError):
            pass
    cls_df = t["classes"]
    tier_mask = pd.Series(False, index=cls_df.index, dtype=bool)
    if "quality_tier" in cls_df.columns:
        tier_mask |= cls_df["quality_tier"].isin(quality_tiers)
    if "quality_tier_enhanced" in cls_df.columns:
        tier_mask |= cls_df["quality_tier_enhanced"].isin(quality_tiers)
    classes = cls_df.loc[tier_mask].dropna(subset=["waveform_cluster"])
    clusters = sorted(classes.waveform_cluster.unique())

    ax = axes[0, 0]
    for cluster in clusters:
        d = classes.loc[classes.waveform_cluster == cluster]
        ax.scatter(
            d.trough_to_peak_ms,
            d.half_width_ms,
            s=8,
            color=CLUSTER_COLORS[cluster],
            alpha=0.45,
            lw=0,
            rasterized=True,
            label=f"{waveform_display_name(cluster)} (n={len(d)})",
        )
    ax.set_xlabel("Trough-to-peak time (ms)")
    ax.set_ylabel("Half-width (ms)")
    ax.set_title("Shared waveform phenotype space", loc="left", fontweight="bold")
    ax.legend(loc="upper right")
    panel_label(ax, "a")

    ax = axes[0, 1]
    summary = s["cluster_stage"]
    x = np.arange(len(EVENTS))
    for cluster in clusters:
        d = summary.loc[summary.waveform_cluster == cluster].set_index("event_id").reindex(EVENTS)
        ax.plot(
            x,
            d.mean_rate_hz,
            marker="o",
            lw=1.1,
            ms=4,
            color=CLUSTER_COLORS[cluster],
            label=waveform_display_name(cluster),
        )
    ax.set_xticks(x, [SHORT_LABEL[e] for e in EVENTS])
    ax.set_ylabel("Mean SUA rate (Hz/unit)")
    ax.set_title("Stage response by W/QC stratum", loc="left", fontweight="bold")
    if clusters:
        ax.legend(loc="upper right")
    panel_label(ax, "b")

    ax = axes[1, 0]
    for event_id in EVENTS:
        ax.plot(
            probs * 100,
            sttc_quantiles[event_id],
            color=COLORS[event_id],
            lw=1.2,
            label=SHORT_LABEL[event_id],
        )
    ax.axhline(0, color="#777777", lw=0.6, ls=":")
    ax.set_xlabel("STTC percentile")
    ax.set_ylabel("STTC")
    ax.set_title("Distribution of estimable pairwise STTC", loc="left", fontweight="bold")
    ax.legend(loc="upper left")
    panel_label(ax, "c")

    ax = axes[1, 1]
    network = t["network"].set_index("event_id").reindex(EVENTS).reset_index()
    for event_id, row in network.set_index("event_id").iterrows():
        mean_sttc = float(row.mean_sttc) if pd.notna(row.mean_sttc) else np.nan
        q99_sttc = float(row.sttc_q99) if pd.notna(row.sttc_q99) else np.nan
        if not (np.isfinite(mean_sttc) and np.isfinite(q99_sttc)):
            continue
        est_frac = float(row.estimable_pair_fraction) if pd.notna(row.estimable_pair_fraction) else 0.0
        size = 35 + 170 * max(0.0, est_frac)
        ax.scatter(
            mean_sttc,
            q99_sttc,
            s=size,
            color=COLORS[event_id],
            edgecolor="white",
            lw=0.8,
            zorder=3,
        )
        dens_txt = (
            f"{float(row.density_at_descriptive_threshold):.4f}"
            if pd.notna(row.density_at_descriptive_threshold)
            else "NA"
        )
        ax.annotate(
            f"{SHORT_LABEL[event_id]}\ndensity={dens_txt}",
            (mean_sttc, q99_sttc),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=5.7,
        )
    ax.set_xlabel("Mean STTC")
    ax.set_ylabel("STTC q99")
    ax.set_title("Network summary", loc="left", fontweight="bold")
    ax.text(0.99, 0.01, "Point size = estimable-pair fraction", transform=ax.transAxes, ha="right", va="bottom", color="#666666")
    panel_label(ax, "d")
    fig.suptitle(
        "Waveform W/QC strata and network synchrony summaries",
        fontsize=9,
        fontweight="bold",
    )
    n_phenotype_strata = len(
        [c for c in clusters if c not in ("waveform_invalid", "waveform_unclassified")]
    )
    fig.text(
        0.5,
        -0.01,
        (
            f"Shared waveform selection retained {n_phenotype_strata} waveform "
            f"strat{'um' if n_phenotype_strata == 1 else 'a'}; waveform-invalid is a "
            "QC status, not an independent phenotype. Network summaries are descriptive."
        ),
        ha="center",
        fontsize=5.5,
        color="#606060",
    )
    return save_figure(fig, "figure5_waveform_classes_and_network")


def main() -> None:
    configure(parse_layout_args(__doc__))
    OUT.mkdir(parents=True, exist_ok=True)
    SOURCE.mkdir(parents=True, exist_ok=True)
    tables = load_data()

    # Derive the ordered event ids, generic role labels, colors, role map,
    # timeline spans and recording extent from the reviewed events table before
    # any figure runs.
    global EVENTS, PHASE_LABEL, SHORT_LABEL, COLORS, ROLE_EVENT, EVENTS_DF, RECORDING_END_MIN
    events = tables["events"]
    EVENTS_DF = events
    EVENTS, roles = resolve_event_roles(events)
    COLORS = {
        event_id: EVENT_PALETTE[index % len(EVENT_PALETTE)]
        for index, event_id in enumerate(EVENTS)
    }
    role_event: dict[str, str] = {}
    for event_id in EVENTS:
        role = roles[event_id]
        if role in ("baseline", "treatment", "recovery") and role not in role_event:
            role_event[role] = event_id
    missing_roles = [
        role for role in ("baseline", "treatment", "recovery") if role not in role_event
    ]
    if missing_roles:
        raise SystemExit(
            "events.csv must resolve distinct baseline/treatment/recovery events "
            f"(baseline_/drug_/washout_after_ phase prefixes); missing {missing_roles} "
            f"among events {EVENTS}."
        )
    ROLE_EVENT = role_event
    RECORDING_END_MIN = float(events["stop_s"].max()) / 60
    phase_by_event = (
        events.drop_duplicates("event_id").set_index("event_id")["phase"].astype(str).to_dict()
    )
    phase_label: dict[str, str] = {}
    short_label: dict[str, str] = {}
    role_short = {"baseline": "Baseline", "treatment": "Treatment", "recovery": "Recovery"}
    for event_id in EVENTS:
        role = roles[event_id]
        phase = phase_by_event.get(event_id, "")
        if role == "treatment":
            condition = phase.split("_", 1)[1] if "_" in phase else phase
            phase_label[event_id] = f"Treatment ({condition})" if condition else "Treatment"
        elif role == "recovery":
            phase_label[event_id] = "Recovery/Washout"
        elif role == "baseline":
            phase_label[event_id] = "Baseline"
        else:
            phase_label[event_id] = role.replace("_", " ").title()
        short_label[event_id] = role_short.get(role, role.replace("_", " ").title())
    PHASE_LABEL = phase_label
    SHORT_LABEL = short_label

    source = build_source_tables(tables)
    outputs = []
    outputs.extend(figure_1(tables, source))
    outputs.extend(figure_2(source))
    outputs.extend(figure_3(source))
    outputs.extend(figure_4(tables, source))
    outputs.extend(figure_5(tables, source))
    manifest = {
        "recording_id": REC_NAME,
        "events_table": str(EVENTS_PATH),
        "events_table_fingerprint": input_fingerprint(EVENTS_PATH),
        "backend": "Python/matplotlib",
        **CURATION_INFO,
        "event_ids": EVENTS,
        "event_roles": {role: ROLE_EVENT[role] for role in sorted(ROLE_EVENT)},
        "n_figures": 5,
        "formats": ["svg", "pdf", "png", "tiff"],
        "outputs": [str(path.relative_to(DERIV)) for path in outputs],
        "source_data_dir": str(SOURCE.relative_to(DERIV)),
        "statistics_scope": "single-slice descriptive; no inferential test",
        "svg_text_editable": True,
        "tiff_dpi": 600,
    }
    qc_source = Path(str(CURATION_INFO.get("channel_qc_source", QC_DIR / "channel_qc.parquet")))
    inputs = [
        qc_source,
        ARTIFACTS_DIR / "artifact_candidate_bins.parquet",
        VENDOR_MUA_DIR / "vendor_population_rate_1s.parquet",
        VENDOR_MUA_DIR / "vendor_mua_condition_rates.parquet",
        FEATURES_DIR / "unit_condition_features.parquet",
        FEATURES_DIR / "sorted_unit_spikes.parquet",
        NETWORK_DIR / "network_condition_summary.parquet",
        NETWORK_DIR / "sttc_edges.parquet",
        SUA_DIR / "putative_waveform_classes.parquet",
        SUA_DIR / "waveform_cluster_centers.parquet",
        SUA_DIR / "unit_quality_metrics.parquet",
        Path(CURATION_INFO["quality_tier_source"]),
    ]
    global_assign_path = GROUP_WAVEFORM_DIR / "global_waveform_cluster_assignments.parquet"
    for optional_path in (
        ARTIFACTS_DIR / "bad_intervals.parquet" if BAD_INTERVALS_AVAILABLE else None,
        global_assign_path if global_assign_path.is_file() else None,
        (GROUP_WAVEFORM_DIR / "global_waveform_cluster_centers.parquet") if global_assign_path.is_file() else None,
        (GROUP_WAVEFORM_DIR / "run_manifest.json") if global_assign_path.is_file() else None,
        _resolve_pulses_path(),
    ):
        if optional_path is not None and optional_path.is_file():
            inputs.append(optional_path)
    write_run_manifest(OUT / "run_manifest.json", "summary-figures", inputs, PIPELINE_CONFIG,
                       metadata_inputs={"events": EVENTS_PATH}, report_fields=manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
