#!/usr/bin/env python3
"""Plot detailed waveform- and activity-pattern-based SUA results."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

PIPELINE_SRC = Path(__file__).resolve().parents[2]
if (PIPELINE_SRC / "maxone_mea" / "__init__.py").is_file() and str(PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(PIPELINE_SRC))

from maxone_mea.contracts import read_table  # noqa: E402
from maxone_mea.response_patterns import (  # noqa: E402
    PATTERN_LABELS,
    PATTERN_ORDER,
)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams.update(
    {
        "font.size": 7,
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "savefig.facecolor": "white",
    }
)

from maxone_mea.bundled_workflows.layout_cli import (  # noqa: E402
    UNCONFIGURED,
    parse_layout_args,
    require_current_detailed_analysis,
)
from maxone_mea.provenance import input_fingerprint  # noqa: E402

# Directories are resolved through maxone_mea.paths by configure(); nothing
# here builds a directory name or reads its location from the environment.
DERIV = UNCONFIGURED
REC_NAME = ""
SORTER_NAME = ""
METADATA_DIR = QC_DIR = ARTIFACTS_DIR = VENDOR_MUA_DIR = UNCONFIGURED
SORTING_DIR = SUA_DIR = FEATURES_DIR = NETWORK_DIR = UNCONFIGURED
DETAILED_DIR = GROUP_WAVEFORM_DIR = EVENTS_PATH = UNCONFIGURED
DATA = FIG = UNCONFIGURED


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
    global DATA, FIG
    DATA = layout.sua_detailed
    FIG = DATA / "figures"


CLUSTER_PALETTE = [
    "#405B8A",
    "#D18B36",
    "#7A5C99",
    "#3D8B82",
    "#B85C45",
    "#6B8E23",
    "#A05A2C",
    "#5F6B78",
]
CLUSTERS: list[str] = []
CLUSTER_NAMES: dict = {}
CLUSTER_SHORT_NAMES: dict = {}
CLUSTER_COLORS: dict = {}
PATTERNS: list[str] = []
PATTERN_PALETTE = [
    "#4F81BD",
    "#6C91BF",
    "#294C6B",
    "#7A7A7A",
    "#E2A14B",
    "#C77A49",
    "#B85C45",
    "#8A64A6",
    "#3D8B82",
    "#8C6D46",
    "#6B8E23",
    "#9A6FB0",
    "#555555",
]
PATTERN_COLORS: dict[str, str] = {}
PATTERN_CODES = {
    pattern: f"P{index + 1}" for index, pattern in enumerate(PATTERN_ORDER)
}
PATTERN_SHORT_LABELS = {
    "treatment_suppressed_recovered": "Treatment↓ / recovered",
    "treatment_suppressed_partial_recovery": "Treatment↓ / partial recovery",
    "treatment_suppressed_persistent": "Treatment↓ / persistent",
    "stable_mixed": "Stable / mixed",
    "treatment_activated_reversed": "Treatment↑ / reversed",
    "treatment_activated_partial_reversal": "Treatment↑ / partial reversal",
    "treatment_activated_persistent": "Treatment↑ / persistent",
    "recovery_recruited": "Recovery recruited",
    "recovery_suppressed": "Recovery suppressed",
    "baseline_silent": "Baseline-silent",
    "baseline_silent_treatment_recruited": "Silent → treatment recruited",
    "uncertain_response": "Uncertain response",
    "insufficient_data": "Insufficient data",
}
BASELINE_PHASE = "baseline"
TREATMENT_PHASE = "treatment"
RECOVERY_PHASE = "recovery"
# Phase colors, spans, boundary lines and the x-axis extent are all derived at
# runtime in main() from the events table, so nothing about the protocol is
# hard-coded here.
PHASE_COLORS: dict = {}
PHASE_SPANS: dict = {}
PHASE_BOUNDARIES_MIN: list = []
RECORDING_END_MIN: float = 0.0
XTICKS_MIN: list = []
# Transition mask bands in recording minutes for full-recording panels.
# Populated in main() from the artifacts bad_intervals condition_transition
# rows (literal onset-10..onset+60 s only as a fallback when that table is
# absent); left empty when the onsets column is unavailable.
TRANSITION_MASKS: list = []
# Per-transition "Masked transition" band in transition-relative seconds.
TRANSITION_MASK_SPANS: dict = {}
# Per-transition realized (clipped) pre/post shading windows in relative
# seconds: {transition: {"pre": (lo, hi), "post": (lo, hi)}}. Only the realized
# portion of the nominal -300..+900 s window is shaded.
TRANSITION_REALIZED: dict = {}
TRANSITIONS = ["treatment_onset", "recovery_onset"]
TRANSITION_TITLES = {
    "treatment_onset": "Baseline → Treatment",
    "recovery_onset": "Treatment → Recovery",
}
TRANSITION_PHASES: dict = {}
QUALITY_COLORS = {"SUA_strict": "#3F3F3F", "SUA_lenient": "#B9B9B9"}


def shared_waveform_selected_k() -> int:
    """Return the selected shared-W cluster count used by every slice plot."""
    selection_path = (
        GROUP_WAVEFORM_DIR
        / "global_waveform_cluster_selection_summary.parquet"
    )
    if selection_path.exists():
        selection = pd.read_parquet(selection_path)
        if not selection.empty and "selected_k" in selection.columns:
            return int(selection["selected_k"].iloc[0])
    observed_classes = {
        str(cluster) for cluster in CLUSTERS if str(cluster).startswith("waveform_class_")
    }
    return max(1, len(observed_classes))


def shared_waveform_selection_note(*, compact: bool = False) -> str:
    """Describe W using the actual shared-model selection, not a fixed k."""
    selected_k = shared_waveform_selected_k()
    if selected_k == 1:
        primary = "one waveform continuum (k=1)"
    else:
        primary = f"{selected_k} stable waveform classes (k={selected_k})"
    if compact:
        return (
            f"Shared W: {primary};\n"
            "ambiguous/invalid = assignment/QC status"
        )
    return (
        f"Shared W selection retained {primary}; waveform-ambiguous and "
        "waveform-invalid are assignment/QC statuses, not independent phenotypes. "
        "Waveforms are trough-aligned and scaled to trough = −1."
    )


def waveform_display_name(cluster: str) -> str:
    """Return a scientifically explicit W-assignment/QC display label."""
    if cluster == "single_waveform_continuum":
        return "Single waveform continuum"
    if cluster == "waveform_invalid":
        return "Waveform invalid (QC)"
    if cluster == "waveform_unclassified":
        return "Waveform unclassified"
    if cluster.startswith("waveform_class_"):
        return f"Waveform class {cluster.removeprefix('waveform_class_')}"
    return cluster.replace("_", " ").capitalize()


def waveform_short_name(cluster: str) -> str:
    """Return a compact label suitable for narrow axes."""
    if cluster == "single_waveform_continuum":
        return "W continuum"
    if cluster == "waveform_invalid":
        return "Invalid waveform\n(QC)"
    return waveform_display_name(cluster)


def waveform_class_sort_key(cluster: str) -> tuple[int, int, str]:
    """Sort ``waveform_class_N`` ids numerically by suffix (2 before 10)."""
    suffix = str(cluster).removeprefix("waveform_class_")
    try:
        return (0, int(suffix), "")
    except ValueError:
        return (1, 0, suffix)


def resolve_phase_roles(events):
    """Resolve the three roles; they must map to three distinct phase events."""
    phases = list(dict.fromkeys(events.sort_values("start_s")["phase"].astype(str)))

    def all_with_prefix(prefix):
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
    missing = [r for r, v in (("baseline", baseline), ("treatment", treatment), ("recovery", recovery)) if v is None]
    if missing:
        raise ValueError(f"Expected baseline_/drug_/washout_after_ phases; missing {missing} in {phases}")
    resolved = (str(baseline), str(treatment), str(recovery))
    if len(set(resolved)) != 3:
        raise ValueError(
            "Baseline/treatment/recovery roles must resolve to three distinct "
            f"phase events, got baseline={resolved[0]!r}, treatment={resolved[1]!r}, "
            f"recovery={resolved[2]!r} from phases {phases}."
        )
    return resolved


def transition_mask_window(onset: float, bad: pd.DataFrame):
    """Locate the artifact pipeline's condition_transition mask around an onset.

    Merges every bad interval whose reason contains ``condition_transition`` and
    that contains (or transitively overlaps a chain containing) the onset.
    Returns absolute ``(start_s, stop_s)`` or ``None`` when no mask covers it.
    """
    if bad is None or bad.empty or "reason" not in bad.columns:
        return None
    rows = bad.loc[bad["reason"].astype(str).str.contains("condition_transition", na=False)]
    if rows.empty:
        return None
    intervals = sorted(
        (float(row.start_s), float(row.stop_s)) for row in rows.itertuples(index=False)
    )
    window = None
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


def panel_label(ax: mpl.axes.Axes, label: str, x: float = -0.10, y: float = 1.03) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def save_figure(fig: mpl.figure.Figure, stem: str) -> list[Path]:
    FIG.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix, kwargs in (
        ("svg", {}),
        ("pdf", {}),
        ("png", {"dpi": 300}),
        ("tiff", {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}}),
    ):
        path = FIG / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.04, **kwargs)
        paths.append(path)
    plt.close(fig)
    return paths


def shade_recording(ax: mpl.axes.Axes, masks: bool = True) -> None:
    for phase, (start, stop) in PHASE_SPANS.items():
        ax.axvspan(start, stop, color=PHASE_COLORS[phase], alpha=0.42, lw=0, zorder=0)
    if masks:
        for start, stop in TRANSITION_MASKS:
            ax.axvspan(start, stop, color="#A8A8A8", alpha=0.55, lw=0, zorder=5)
    for time in PHASE_BOUNDARIES_MIN:
        ax.axvline(time, color="#333333", lw=0.7, ls="--", zorder=6)
    ax.set_xlim(0, RECORDING_END_MIN)


def shade_transition(ax: mpl.axes.Axes, transition: str) -> None:
    pre, post = TRANSITION_PHASES[transition]
    realized = TRANSITION_REALIZED.get(
        transition, {"pre": (-300.0, 0.0), "post": (0.0, 900.0)}
    )
    pre_span = realized.get("pre")
    post_span = realized.get("post")
    if pre_span is not None:
        ax.axvspan(pre_span[0], pre_span[1], color=PHASE_COLORS[pre], alpha=0.42, lw=0, zorder=0)
    if post_span is not None:
        ax.axvspan(post_span[0], post_span[1], color=PHASE_COLORS[post], alpha=0.42, lw=0, zorder=0)
    mask_span = TRANSITION_MASK_SPANS.get(transition)
    if mask_span is not None and mask_span[1] > mask_span[0]:
        ax.axvspan(mask_span[0], mask_span[1], color="#A8A8A8", alpha=0.56, lw=0, zorder=5)
    ax.axvline(0, color="#272727", lw=0.8, ls="--", zorder=6)
    ax.set_xlim(-300, 900)


def load_tables() -> dict[str, pd.DataFrame]:
    names = [
        "sua_waveform_cluster_assignments",
        "sua_waveform_cluster_summary",
        "sua_waveform_cluster_condition_summary",
        "sua_waveform_cluster_rate_contrasts",
        "sua_waveform_cluster_raster_order",
        "sua_waveform_cluster_transition_spikes",
        "sua_waveform_cluster_psth_10s",
        "sua_waveform_cluster_full_recording_psth_60s",
        "sua_activity_pattern_assignments",
        "sua_activity_pattern_summary",
        "sua_activity_pattern_raster_order",
        "sua_activity_pattern_unit_psth_60s",
        "sua_activity_pattern_psth_60s",
        "sua_waveform_cluster_representative_waveforms",
        "sua_waveform_cluster_representative_units",
        "sua_activity_pattern_waveform_composition",
        "sua_activity_pattern_representative_waveforms",
    ]
    tables = {name: pd.read_parquet(DATA / f"{name}.parquet") for name in names}
    spikes = pd.read_parquet(FEATURES_DIR / "sorted_unit_spikes.parquet")
    spikes["unit_id"] = spikes.unit_id.astype(str)
    tables["sorted_spikes"] = spikes
    return tables


def figure_sua1(t: dict[str, pd.DataFrame]) -> list[Path]:
    waveform_rows = max(1, int(np.ceil(len(CLUSTERS) / 3)))
    fig = plt.figure(
        figsize=(7.2, 2.6 + 2.35 * waveform_rows), constrained_layout=True
    )
    grid = fig.add_gridspec(1 + waveform_rows, 3)
    overview_axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    assignments = t["sua_waveform_cluster_assignments"]
    summary = t["sua_waveform_cluster_summary"].set_index("waveform_cluster").loc[CLUSTERS]
    contrasts = t["sua_waveform_cluster_rate_contrasts"]
    curves = t["sua_waveform_cluster_representative_waveforms"]

    ax = overview_axes[0]
    for cluster in CLUSTERS:
        d = assignments.loc[assignments.waveform_cluster == cluster]
        ax.scatter(
            d.trough_to_peak_ms,
            d.half_width_ms,
            s=8,
            color=CLUSTER_COLORS[cluster],
            alpha=0.42,
            lw=0,
            rasterized=True,
            label=f"{CLUSTER_NAMES[cluster]} (n={len(d)})",
        )
    ax.set_xlabel("Trough-to-peak (ms)")
    ax.set_ylabel("Half-width (ms)")
    ax.set_title("Waveform phenotype space", loc="left", fontweight="bold")
    ax.legend(fontsize=5.5)
    panel_label(ax, "a")

    ax = overview_axes[1]
    x = np.arange(len(CLUSTERS))
    strict = summary.n_strict.to_numpy()
    lenient = summary.n_lenient.to_numpy()
    ax.bar(x, strict, color=QUALITY_COLORS["SUA_strict"], label="SUA strict")
    ax.bar(x, lenient, bottom=strict, color=QUALITY_COLORS["SUA_lenient"], label="SUA lenient")
    for xx, total in zip(x, summary.n_units):
        ax.text(xx, total + 7, str(int(total)), ha="center", fontsize=6)
    ax.set_xticks(x, [CLUSTER_SHORT_NAMES[cluster] for cluster in CLUSTERS])
    ax.set_ylabel("SUA count")
    max_units = float(summary.n_units.max()) if not summary.empty else 1.0
    ax.set_ylim(0, max(max_units, 1.0) * 1.18)
    ax.set_title("W / QC assignment", loc="left", fontweight="bold")
    ax.legend(fontsize=5.7)
    panel_label(ax, "b")

    ax = overview_axes[2]
    contrast_order = [
        (BASELINE_PHASE, TREATMENT_PHASE, "Treat vs base"),
        (TREATMENT_PHASE, RECOVERY_PHASE, "Recov vs treat"),
        (BASELINE_PHASE, RECOVERY_PHASE, "Recov vs base"),
    ]
    matrix = np.full((len(CLUSTERS), len(contrast_order)), np.nan, dtype=float)
    for i, cluster in enumerate(CLUSTERS):
        for j, (ref, comp, _) in enumerate(contrast_order):
            match = contrasts.loc[
                (contrasts.waveform_cluster == cluster)
                & (contrasts.reference == ref)
                & (contrasts.comparison == comp),
                "mean_rate_change_percent",
            ]
            if not match.empty:
                matrix[i, j] = float(match.iloc[0])
    norm = TwoSlopeNorm(vmin=-80, vcenter=0, vmax=120)
    im = ax.imshow(matrix, cmap="RdBu_r", norm=norm, aspect="auto")
    ax.set_xticks(range(len(contrast_order)), [x[2] for x in contrast_order], rotation=23, ha="right")
    ax.set_yticks(
        range(len(CLUSTERS)),
        [CLUSTER_SHORT_NAMES[cluster] for cluster in CLUSTERS],
    )
    for i in range(len(CLUSTERS)):
        for j in range(len(contrast_order)):
            val = matrix[i, j]
            if np.isfinite(val):
                label_txt = f"{val:+.1f}%"
                txt_color = "white" if abs(val) > 55 else "#272727"
            else:
                label_txt = "NA"
                txt_color = "#444444"
            ax.text(j, i, label_txt, ha="center", va="center", fontsize=5.8, color=txt_color)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Mean rate change (%)", fontsize=6)
    ax.set_title("Response by W/QC stratum", loc="left", fontweight="bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    panel_label(ax, "c")

    for index, cluster in enumerate(CLUSTERS):
        ax = fig.add_subplot(grid[1 + index // 3, index % 3])
        d = curves.loc[curves.waveform_cluster == cluster]
        xw = d.time_from_trough_ms.to_numpy(float)
        ax.fill_between(xw, d.q25_normalized_amplitude, d.q75_normalized_amplitude, color=CLUSTER_COLORS[cluster], alpha=0.22, lw=0)
        ax.plot(xw, d.median_normalized_amplitude, color=CLUSTER_COLORS[cluster], lw=1.4, label="Stratum median")
        ax.plot(xw, d.representative_normalized_amplitude, color="#202020", lw=0.8, ls="--", label=f"Representative unit {d.representative_unit_id.iloc[0]}")
        ax.axvline(0, color="#888888", lw=0.55, ls=":")
        ax.axhline(0, color="#AAAAAA", lw=0.45)
        ax.set_xlim(-0.5, 1.8)
        ax.set_ylim(-1.15, 0.78)
        ax.set_xlabel("Time from trough (ms)")
        if index == 0:
            ax.set_ylabel("Normalized amplitude")
        ax.set_title(
            f"{CLUSTER_NAMES[cluster]}\nrepresentative",
            loc="left",
            color=CLUSTER_COLORS[cluster],
            fontweight="bold",
            fontsize=6.9,
        )
        ax.legend(fontsize=5.5)
        panel_label(ax, chr(ord("d") + index))
    for empty_index in range(len(CLUSTERS), waveform_rows * 3):
        empty = fig.add_subplot(grid[1 + empty_index // 3, empty_index % 3])
        empty.axis("off")
    fig.suptitle(
        "Shared waveform W assignment and representative Kilosort templates",
        fontsize=9.3,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.01,
        shared_waveform_selection_note(),
        ha="center",
        fontsize=5.7,
        color="#606060",
    )
    return save_figure(fig, "figure_sua1_waveform_clustering_and_representatives")


def figure_sua2(t: dict[str, pd.DataFrame]) -> list[Path]:
    assignments = t["sua_waveform_cluster_assignments"]
    raster = t["sua_waveform_cluster_transition_spikes"]
    psth = t["sua_waveform_cluster_psth_10s"]
    fig = plt.figure(figsize=(7.2, max(5.8, 2.35 * len(CLUSTERS) + 0.8)))
    height_ratios = [value for _ in CLUSTERS for value in (2, 0.9)]
    grid = fig.add_gridspec(
        2 * len(CLUSTERS),
        2,
        height_ratios=height_ratios,
        left=0.13,
        right=0.985,
        top=0.92,
        bottom=0.20,
        hspace=0.10,
        wspace=0.12,
    )
    first_axes = []
    for ci, cluster in enumerate(CLUSTERS):
        n_units = int((assignments.waveform_cluster == cluster).sum())
        cluster_psth = psth.loc[psth.waveform_cluster == cluster]
        # Python's max() keeps the first argument when comparison with NaN is
        # False, so an all-NaN cluster row (fully masked PSTH) would set NaN
        # y-limits; fall back to the 0.02 floor instead.
        psth_values = cluster_psth.population_rate_hz_per_unit.to_numpy(float)
        finite_values = psth_values[np.isfinite(psth_values)]
        ymax = max(float(finite_values.max()) * 1.12, 0.02) if finite_values.size else 0.02
        for ti, transition in enumerate(TRANSITIONS):
            rax = fig.add_subplot(grid[ci * 2, ti])
            pax = fig.add_subplot(grid[ci * 2 + 1, ti], sharex=rax)
            if ci == 0:
                first_axes.append(rax)
            shade_transition(rax, transition)
            shade_transition(pax, transition)
            current = raster.loc[(raster.waveform_cluster == cluster) & (raster.transition == transition)]
            rax.scatter(current.relative_time_s, current.cluster_raster_row, s=0.28, color=CLUSTER_COLORS[cluster], alpha=0.38, lw=0, rasterized=True, zorder=3)
            rax.set_ylim(n_units - 0.5, -0.5)
            rax.set_yticks([])
            rax.tick_params(axis="x", labelbottom=False, length=0)
            if ti == 0:
                rax.set_ylabel(f"{CLUSTER_NAMES[cluster]}\n{n_units} units", color=CLUSTER_COLORS[cluster], fontweight="bold", labelpad=8)
            if ci == 0:
                rax.set_title(TRANSITION_TITLES[transition], fontweight="bold")
            current_psth = cluster_psth.loc[cluster_psth.transition == transition]
            x = current_psth.relative_bin_center_s.to_numpy(float)
            y = current_psth.population_rate_hz_per_unit.to_numpy(float)
            pax.step(x, y, where="mid", color=CLUSTER_COLORS[cluster], lw=1.15, zorder=4)
            pax.fill_between(x, 0, y, step="mid", color=CLUSTER_COLORS[cluster], alpha=0.16, lw=0)
            pax.set_ylim(0, ymax)
            pax.set_xticks([-300, 0, 300, 600, 900])
            if ti == 0:
                pax.set_ylabel("Hz/unit")
            if ci == len(CLUSTERS) - 1:
                pax.set_xlabel("Time from transition (s)")
            else:
                pax.tick_params(axis="x", labelbottom=False)
    panel_label(first_axes[0], "a", x=-0.18)
    panel_label(first_axes[1], "b")
    handles = [
        Patch(facecolor=PHASE_COLORS[BASELINE_PHASE], alpha=0.7, label="Baseline"),
        Patch(facecolor=PHASE_COLORS[TREATMENT_PHASE], alpha=0.7, label="Treatment"),
        Patch(facecolor=PHASE_COLORS[RECOVERY_PHASE], alpha=0.7, label="Recovery"),
        Patch(facecolor="#A8A8A8", alpha=0.65, label="Masked transition"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.075),
        ncol=4,
        fontsize=6,
    )
    fig.suptitle("W-assignment/QC-stratum transition rasters and raw 10-s PSTHs", fontsize=9.5, fontweight="bold", y=0.985)
    fig.text(0.5, 0.018, "Units are ordered by baseline firing rate within each stratum. PSTH = spikes / units / valid bin duration; one transition per condition, so no trial-average CI.", ha="center", fontsize=5.7, color="#606060")
    return save_figure(fig, "figure_sua2_waveform_cluster_transition_raster_psth")


def figure_sua3(t: dict[str, pd.DataFrame]) -> list[Path]:
    order = t["sua_waveform_cluster_raster_order"]
    spikes = t["sorted_spikes"].loc[t["sorted_spikes"].time_is_good]
    raster = spikes.merge(order[["unit_id", "waveform_cluster", "full_raster_row"]], on="unit_id", how="inner", validate="many_to_one")
    psth = t["sua_waveform_cluster_full_recording_psth_60s"]
    fig = plt.figure(figsize=(7.2, max(5.2, 2.8 + 1.15 * len(CLUSTERS))))
    grid = fig.add_gridspec(
        1 + len(CLUSTERS),
        1,
        height_ratios=[2.55, *([1] * len(CLUSTERS))],
        left=0.13,
        right=0.985,
        top=0.925,
        bottom=0.12,
        hspace=0.13,
    )
    rax = fig.add_subplot(grid[0])
    shade_recording(rax)
    for cluster in CLUSTERS:
        d = raster.loc[raster.waveform_cluster == cluster]
        rax.scatter(d.time_s / 60, d.full_raster_row, s=0.08, color=CLUSTER_COLORS[cluster], alpha=0.30, lw=0, rasterized=True, zorder=3)
    rax.set_ylim(len(order) - 0.5, -0.5)
    rax.set_yticks([])
    rax.tick_params(axis="x", labelbottom=False, length=0)
    rax.set_title("Full-recording raster ordered by W/QC stratum and baseline rate", loc="left", fontweight="bold")
    panel_label(rax, "a", x=-0.08)
    running = 0
    for cluster in CLUSTERS:
        n = int((order.waveform_cluster == cluster).sum())
        rax.text(-3.0, running + (n - 1) / 2, f"{CLUSTER_NAMES[cluster]}\n{n} units", color=CLUSTER_COLORS[cluster], ha="right", va="center", fontweight="bold", fontsize=6, clip_on=False)
        running += n
        if running < len(order):
            rax.axhline(running - 0.5, color="white", lw=0.8, zorder=4)
    axes = []
    smoothed_vals = psth.smoothed_rate_hz_per_unit.to_numpy(float)
    finite_smoothed = smoothed_vals[np.isfinite(smoothed_vals)]
    ymax = max(float(finite_smoothed.max()) * 1.13, 0.02) if finite_smoothed.size else 0.02
    for index, cluster in enumerate(CLUSTERS):
        ax = fig.add_subplot(grid[index + 1], sharex=rax)
        axes.append(ax)
        shade_recording(ax)
        d = psth.loc[psth.waveform_cluster == cluster]
        ax.plot(d.bin_center_min, d.population_rate_hz_per_unit, color=CLUSTER_COLORS[cluster], lw=0.45, alpha=0.28)
        ax.plot(d.bin_center_min, d.smoothed_rate_hz_per_unit, color=CLUSTER_COLORS[cluster], lw=1.3)
        ax.set_ylim(0, ymax)
        short_name = CLUSTER_SHORT_NAMES[cluster].replace("\n", " ")
        ax.set_ylabel(f"{short_name}\nHz/unit", color=CLUSTER_COLORS[cluster])
        if index < len(CLUSTERS) - 1:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel("Recording time (min)")
            ax.set_xticks(XTICKS_MIN)
    panel_label(axes[0], "b", x=-0.08)
    fig.suptitle("Full-recording SUA raster and raw W/QC-stratum PSTHs", fontsize=9.5, fontweight="bold", y=0.982)
    fig.text(0.5, 0.025, "PSTH: 60-s mask-aware bins; thick line = 3-min within-phase rolling median, thin line = raw bins.", ha="center", fontsize=5.7, color="#606060")
    return save_figure(fig, "figure_sua3_waveform_cluster_full_recording_raster_raw_psth")


def figure_sua4(t: dict[str, pd.DataFrame]) -> list[Path]:
    table = t["sua_waveform_cluster_full_recording_psth_60s"]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.3), sharex=True, constrained_layout=True)
    for ax in axes:
        shade_recording(ax)
    for cluster in CLUSTERS:
        d = table.loc[table.waveform_cluster == cluster]
        axes[0].plot(d.bin_center_min, d.smoothed_normalized_percent, color=CLUSTER_COLORS[cluster], lw=1.25, label=CLUSTER_NAMES[cluster])
        axes[1].plot(d.bin_center_min, d.smoothed_baseline_zscore, color=CLUSTER_COLORS[cluster], lw=1.25)
    axes[0].axhline(100, color="#555555", lw=0.7, ls=":")
    axes[1].axhline(0, color="#555555", lw=0.7, ls=":")
    axes[0].set_ylabel("Baseline-normalized\nactivity (%)")
    axes[1].set_ylabel("Baseline-scaled\nactivity (z score)")
    axes[1].set_xlabel("Recording time (min)")
    axes[1].set_xticks(XTICKS_MIN)
    axes[0].legend(loc="upper right", ncol=3, fontsize=5.8)
    axes[0].set_title("Baseline mean = 100%", loc="left", fontweight="bold")
    axes[1].set_title("Baseline-bin mean = 0 and SD = 1", loc="left", fontweight="bold")
    panel_label(axes[0], "a")
    panel_label(axes[1], "b")
    fig.suptitle("Scaled and normalized W/QC-stratum PSTHs", fontsize=9.2, fontweight="bold")
    return save_figure(fig, "figure_sua4_waveform_cluster_scaled_normalized_psth")


def pattern_ranges(order: pd.DataFrame) -> list[tuple[str, int, int, int]]:
    result = []
    for pattern in PATTERNS:
        rows = order.loc[order.activity_pattern == pattern, "activity_pattern_raster_row"]
        if len(rows):
            result.append((pattern, int(rows.min()), int(rows.max()), len(rows)))
    return result


def label_pattern_blocks(ax: mpl.axes.Axes, ranges: list[tuple[str, int, int, int]]) -> None:
    if not ranges:
        return
    centers = np.asarray([(start + stop) / 2 for _, start, stop, _ in ranges], dtype=float)
    total_rows = max(stop for _, _, stop, _ in ranges) + 1
    # Several response classes can contain only a handful of units, making
    # their true block centers closer than one line of text.  Keep short P-code
    # labels in block order, repel them vertically, and connect each label back
    # to the exact block center.  Full class names remain in panel c and SUA6.
    minimum_gap = max(2.0, 0.035 * total_rows)
    label_positions = centers.copy()
    for index in range(1, len(label_positions)):
        label_positions[index] = max(
            label_positions[index], label_positions[index - 1] + minimum_gap
        )
    upper_bound = total_rows - 0.5
    if label_positions[-1] > upper_bound:
        label_positions -= label_positions[-1] - upper_bound
    for index in range(len(label_positions) - 2, -1, -1):
        label_positions[index] = min(
            label_positions[index], label_positions[index + 1] - minimum_gap
        )
    lower_bound = -0.5
    if label_positions[0] < lower_bound:
        label_positions += lower_bound - label_positions[0]

    for index, ((pattern, _start, stop, count), center, label_y) in enumerate(
        zip(ranges, centers, label_positions, strict=True)
    ):
        ax.annotate(
            f"{PATTERN_CODES[pattern]} · n={count}",
            xy=(-0.35, center),
            xytext=(-3.0, label_y),
            color=PATTERN_COLORS[pattern],
            fontsize=5.4,
            fontweight="bold",
            ha="right",
            va="center",
            clip_on=False,
            annotation_clip=False,
            arrowprops={
                "arrowstyle": "-",
                "color": PATTERN_COLORS[pattern],
                "lw": 0.35,
                "alpha": 0.75,
                "shrinkA": 1.5,
                "shrinkB": 0.0,
            },
        )
        if index < len(ranges) - 1:
            ax.axhline(stop + 0.5, color="white", lw=0.9, zorder=7)


def figure_sua5(t: dict[str, pd.DataFrame]) -> list[Path]:
    order = t["sua_activity_pattern_raster_order"]
    unit_psth = t["sua_activity_pattern_unit_psth_60s"]
    pattern_psth = t["sua_activity_pattern_psth_60s"]
    spikes = t["sorted_spikes"].loc[t["sorted_spikes"].time_is_good]
    raster = spikes.merge(order[["unit_id", "activity_pattern", "activity_pattern_raster_row"]], on="unit_id", how="inner", validate="many_to_one")
    unit_order = order.sort_values("activity_pattern_raster_row").unit_id.tolist()
    heatmap = unit_psth.pivot(index="unit_id", columns="bin_start_s", values="unit_scaled_smoothed_3min").reindex(unit_order)
    bin_rows = unit_psth[["bin_start_s", "bin_stop_s"]].drop_duplicates().sort_values("bin_start_s").reset_index(drop=True)
    # Build pcolormesh edges inserting explicit NaN separator columns across any
    # inter-event gaps so a bin never stretches visually over unrecorded time.
    edge_min: list[float] = []
    heat_cols: list[np.ndarray] = []
    raw_matrix = heatmap.reindex(columns=bin_rows["bin_start_s"]).to_numpy(float)
    for idx, brow in enumerate(bin_rows.itertuples(index=False)):
        b_start_min = float(brow.bin_start_s) / 60.0
        b_stop_min = float(brow.bin_stop_s) / 60.0
        if idx == 0:
            edge_min.append(b_start_min)
        elif b_start_min > edge_min[-1] + 1e-6:
            edge_min.append(b_start_min)
            heat_cols.append(np.full((len(unit_order), 1), np.nan, dtype=float))
        edge_min.append(b_stop_min)
        heat_cols.append(raw_matrix[:, idx : idx + 1])
    x_edges = np.asarray(edge_min, dtype=float)
    heat_array = (
        np.hstack(heat_cols)
        if heat_cols
        else np.empty((len(unit_order), 0), dtype=float)
    )
    ranges = pattern_ranges(order)

    pattern_rows = max(1, int(np.ceil(len(PATTERNS) / 2)))
    fig = plt.figure(figsize=(7.2, 5.6 + 1.3 * pattern_rows))
    outer = fig.add_gridspec(3, 1, height_ratios=[2.15, 2.15, 3.4], left=0.19, right=0.985, top=0.92, bottom=0.075, hspace=0.20)
    rax = fig.add_subplot(outer[0])
    shade_recording(rax)
    for pattern in PATTERNS:
        d = raster.loc[raster.activity_pattern == pattern]
        rax.scatter(d.time_s / 60, d.activity_pattern_raster_row, s=0.08, color=PATTERN_COLORS[pattern], alpha=0.30, lw=0, rasterized=True, zorder=3)
    rax.set_ylim(len(order) - 0.5, -0.5)
    rax.set_yticks([])
    rax.tick_params(axis="x", labelbottom=False, length=0)
    rax.set_title("Raw spike raster grouped by activity pattern", loc="left", fontweight="bold")
    label_pattern_blocks(rax, ranges)
    panel_label(rax, "a", x=-0.17)

    hax = fig.add_subplot(outer[1], sharex=rax)
    cmap = LinearSegmentedColormap.from_list("white_navy", ["#F7F7F7", "#C7D6E8", "#4E79A7", "#18324B"])
    cmap.set_bad("#A8A8A8")
    mesh = hax.pcolormesh(x_edges, np.arange(len(order) + 1), heat_array, cmap=cmap, vmin=0, vmax=1, shading="flat", rasterized=True)
    for time in PHASE_BOUNDARIES_MIN:
        hax.axvline(time, color="white", lw=0.8, ls="--")
    hax.set_ylim(len(order), 0)
    hax.set_yticks([])
    hax.set_xlabel("Recording time (min)")
    hax.set_title("Unit-wise robust-scaled PSTH heatmap (5th–95th percentile → 0–1)", loc="left", fontweight="bold")
    label_pattern_blocks(hax, ranges)
    cb = fig.colorbar(mesh, ax=hax, fraction=0.018, pad=0.012)
    cb.set_label("Unit-scaled activity", fontsize=6)
    panel_label(hax, "b", x=-0.17)

    lower = outer[2].subgridspec(pattern_rows, 2, hspace=0.34, wspace=0.20)
    small_axes = []
    for index, pattern in enumerate(PATTERNS):
        ax = fig.add_subplot(lower[index // 2, index % 2])
        small_axes.append(ax)
        shade_recording(ax)
        d = pattern_psth.loc[pattern_psth.activity_pattern == pattern]
        x = d.bin_center_min.to_numpy(float)
        med = d.median_unit_scaled.to_numpy(float)
        q25 = d.q25_unit_scaled.to_numpy(float)
        q75 = d.q75_unit_scaled.to_numpy(float)
        ax.fill_between(x, q25, q75, color=PATTERN_COLORS[pattern], alpha=0.18, lw=0)
        ax.plot(x, med, color=PATTERN_COLORS[pattern], lw=1.15)
        n = int(d.n_units.max())
        ax.set_title(
            f"{PATTERN_CODES[pattern]} · {PATTERN_SHORT_LABELS[pattern]} | n={n}",
            loc="left",
            fontsize=6.3,
            color=PATTERN_COLORS[pattern],
            fontweight="bold",
        )
        ax.set_ylim(0, 1.02)
        ax.set_yticks([0, 0.5, 1])
        ax.set_xticks(XTICKS_MIN)
        if index // 2 < pattern_rows - 1:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel("Time (min)")
        if index % 2 == 0:
            ax.set_ylabel("Scaled activity")
    if len(PATTERNS) % 2:
        empty = fig.add_subplot(lower[-1, 1])
        empty.axis("off")
        empty.legend(
            handles=[
                Patch(facecolor=PHASE_COLORS[phase], alpha=0.7, label=label)
                for phase, label in [
                    (BASELINE_PHASE, "Baseline"),
                    (TREATMENT_PHASE, "Treatment"),
                    (RECOVERY_PHASE, "Recovery"),
                ]
            ],
            loc="center",
            fontsize=6,
        )
    panel_label(small_axes[0], "c", x=-0.17)
    fig.suptitle("SUA activity-pattern raster, scaled heatmap and pattern PSTHs", fontsize=9.4, fontweight="bold", y=0.98)
    assignments = t["sua_activity_pattern_assignments"]
    threshold = float(assignments["response_threshold_abs_log2fc"].iloc[0])
    first_code = PATTERN_CODES[PATTERNS[0]]
    last_code = PATTERN_CODES[PATTERNS[-1]]
    fig.text(0.5, 0.015, f"{first_code}–{last_code} short labels are shown in panel c; full definitions are in SUA6. Patterns use phase-level regularized rates, Gamma–Poisson direction support and |log₂FC| ≥ {threshold:g}. Heatmap/PSTHs use 60-s bins and 3-min within-phase median smoothing.", ha="center", fontsize=5.6, color="#606060")
    return save_figure(fig, "figure_sua5_activity_pattern_raster_scaled_psth")


def figure_sua6(t: dict[str, pd.DataFrame]) -> list[Path]:
    assignments = t["sua_activity_pattern_assignments"]
    summary = t["sua_activity_pattern_summary"].set_index("activity_pattern")
    composition = t["sua_activity_pattern_waveform_composition"]
    fig = plt.figure(figsize=(7.2, 5.35))
    grid = fig.add_gridspec(
        2,
        3,
        height_ratios=[3.05, 1.65],
        width_ratios=[1.25, 0.78, 1.18],
        left=0.085,
        right=0.985,
        top=0.89,
        bottom=0.035,
        hspace=0.48,
        wspace=0.42,
    )
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]

    ax = axes[0]
    display_limit = 8.0
    for pattern in PATTERNS:
        d = assignments.loc[assignments.activity_pattern == pattern]
        ax.scatter(
            np.clip(d.treatment_vs_baseline_log2fc, -display_limit, display_limit),
            np.clip(d.recovery_vs_baseline_log2fc, -display_limit, display_limit),
            s=9,
            color=PATTERN_COLORS[pattern],
            alpha=0.48,
            lw=0,
            rasterized=True,
        )
    threshold = float(assignments["response_threshold_abs_log2fc"].iloc[0])
    for value in (-threshold, threshold):
        ax.axvline(value, color="#777777", lw=0.6, ls="--")
        ax.axhline(value, color="#777777", lw=0.6, ls="--")
    ax.axvline(0, color="#AAAAAA", lw=0.5)
    ax.axhline(0, color="#AAAAAA", lw=0.5)
    ax.set_xlim(-display_limit - 0.25, display_limit + 0.25)
    ax.set_ylim(-display_limit - 0.25, display_limit + 0.25)
    ax.set_xlabel("Treatment / baseline\nlog₂ rate ratio")
    ax.set_ylabel("Recovery / baseline\nlog₂ rate ratio")
    ax.set_title("Response plane", loc="left", fontweight="bold", fontsize=7.5)
    ax.text(
        0.02,
        0.02,
        "Display clipped at ±8",
        transform=ax.transAxes,
        fontsize=5.2,
        color="#666666",
    )
    panel_label(ax, "a", x=-0.16, y=1.02)

    ax = axes[1]
    counts = np.array([summary.loc[p, "n_units"] for p in PATTERNS])
    y = np.arange(len(PATTERNS))
    ax.barh(y, counts, color=[PATTERN_COLORS[p] for p in PATTERNS])
    count_limit = max(float(counts.max()) * 1.24, float(counts.max()) + 8)
    for yy, count in zip(y, counts, strict=True):
        ax.text(count + count_limit * 0.025, yy, str(int(count)), va="center", fontsize=5.7)
    ax.set_xlim(0, count_limit)
    ax.set_yticks(y, [PATTERN_CODES[p] for p in PATTERNS], fontsize=5.7)
    ax.invert_yaxis()
    ax.set_xlabel("SUA count")
    ax.set_title("Pattern counts", loc="left", fontweight="bold", fontsize=7.5)
    panel_label(ax, "b", x=-0.20, y=1.02)

    ax = axes[2]
    left = np.zeros(len(PATTERNS))
    for cluster in CLUSTERS:
        values = np.array([
            composition.loc[(composition.activity_pattern == pattern) & (composition.waveform_cluster == cluster), "percent_within_activity_pattern"].iloc[0]
            for pattern in PATTERNS
        ])
        ax.barh(y, values, left=left, color=CLUSTER_COLORS[cluster], label=CLUSTER_NAMES[cluster])
        for yy, x0, value in zip(y, left, values):
            if value >= 15:
                ax.text(x0 + value / 2, yy, f"{value:.0f}%", ha="center", va="center", fontsize=5.2, color="white" if value > 30 else "#272727")
        left += values
    ax.set_xlim(0, 100)
    ax.set_yticks(y, [PATTERN_CODES[p] for p in PATTERNS], fontsize=5.7)
    ax.invert_yaxis()
    ax.set_xlabel("Waveform composition (%)")
    ax.set_title(
        "Waveform composition",
        loc="left",
        fontweight="bold",
        fontsize=7.5,
    )
    panel_label(ax, "c", x=-0.15, y=1.02)

    key_grid = grid[1, :].subgridspec(1, 2, width_ratios=[4.8, 1.2], wspace=0.08)
    definitions_ax = fig.add_subplot(key_grid[0])
    definitions_ax.axis("off")
    split = int(np.ceil(len(PATTERNS) / 2))
    for index, pattern in enumerate(PATTERNS):
        column = index // split
        row = index % split
        definitions_ax.text(
            0.01 + 0.50 * column,
            0.94 - 0.155 * row,
            f"{PATTERN_CODES[pattern]}  {PATTERN_LABELS[pattern]}",
            transform=definitions_ax.transAxes,
            fontsize=5.35,
            color=PATTERN_COLORS[pattern],
            fontweight="bold",
            ha="left",
            va="top",
        )
    definitions_ax.set_title(
        "Activity-pattern definitions",
        loc="left",
        fontsize=6.6,
        fontweight="bold",
        pad=1,
    )

    legend_ax = fig.add_subplot(key_grid[1])
    legend_ax.axis("off")
    legend_ax.legend(
        handles=[
            Patch(facecolor=CLUSTER_COLORS[cluster], label=CLUSTER_NAMES[cluster])
            for cluster in CLUSTERS
        ],
        title="W assignment / QC",
        title_fontsize=5.8,
        loc="upper left",
        fontsize=5.25,
        borderaxespad=0,
    )
    legend_ax.text(
        0,
        0.42,
        shared_waveform_selection_note(compact=True),
        transform=legend_ax.transAxes,
        fontsize=5.3,
        color="#606060",
        ha="left",
        va="top",
    )
    fig.suptitle(
        "Activity-response phenotypes and W/QC-stratum composition",
        fontsize=9.2,
        fontweight="bold",
        y=0.975,
    )
    return save_figure(fig, "figure_sua6_activity_pattern_definition_and_composition")


def figure_sua7(t: dict[str, pd.DataFrame]) -> list[Path]:
    curves = t["sua_activity_pattern_representative_waveforms"]
    composition = t["sua_activity_pattern_waveform_composition"]
    fig, axes = plt.subplots(
        len(PATTERNS),
        len(CLUSTERS),
        figsize=(max(7.2, 2.25 * len(CLUSTERS)), max(4.8, 1.2 * len(PATTERNS))),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    fig.subplots_adjust(left=0.205, right=0.985, top=0.92, bottom=0.095, hspace=0.35, wspace=0.12)
    totals = composition.groupby("activity_pattern", observed=True).n_units.sum()
    for row, pattern in enumerate(PATTERNS):
        for col, cluster in enumerate(CLUSTERS):
            ax = axes[row, col]
            d = curves.loc[(curves.activity_pattern == pattern) & (curves.waveform_cluster == cluster)]
            meta = composition.loc[(composition.activity_pattern == pattern) & (composition.waveform_cluster == cluster)].iloc[0]
            if d.empty:
                ax.text(0.5, 0.5, "n=0", transform=ax.transAxes, ha="center", va="center", color="#999999")
            else:
                x = d.time_from_trough_ms.to_numpy(float)
                ax.fill_between(x, d.q25_normalized_amplitude, d.q75_normalized_amplitude, color=CLUSTER_COLORS[cluster], alpha=0.20, lw=0)
                ax.plot(x, d.median_normalized_amplitude, color=CLUSTER_COLORS[cluster], lw=1.3)
                ax.plot(x, d.representative_normalized_amplitude, color="#202020", lw=0.65, ls="--")
                ax.text(0.02, 0.91, f"n={int(meta.n_units)} | rep u{meta.representative_unit_id}", transform=ax.transAxes, fontsize=5.2, ha="left", va="top")
            ax.axvline(0, color="#8A8A8A", lw=0.5, ls=":")
            ax.axhline(0, color="#B0B0B0", lw=0.4)
            ax.set_xlim(-0.5, 1.8)
            ax.set_ylim(-1.15, 0.75)
            if row == 0:
                ax.set_title(CLUSTER_NAMES[cluster], color=CLUSTER_COLORS[cluster], fontweight="bold")
            if row == len(PATTERNS) - 1:
                ax.set_xlabel("Time from trough (ms)", fontsize=5.7)
            if col == 0:
                ax.set_ylabel("Normalized\namplitude", fontsize=5.5)
                ax.text(-0.34, 0.5, f"{PATTERN_CODES[pattern]} · {PATTERN_SHORT_LABELS[pattern]}\n(n={int(totals.loc[pattern])})", transform=ax.transAxes, ha="right", va="center", fontsize=5.8, color=PATTERN_COLORS[pattern], fontweight="bold")
    fig.legend(handles=[Line2D([0], [0], color="#555555", lw=1.3, label="Subgroup median"), Patch(facecolor="#8EA9C4", alpha=0.25, label="IQR"), Line2D([0], [0], color="#202020", lw=0.7, ls="--", label="Representative SUA")], loc="lower center", bbox_to_anchor=(0.58, 0.045), ncol=3, fontsize=6)
    fig.suptitle("Representative SUA waveforms for every activity-pattern × W/QC subgroup", fontsize=9.3, fontweight="bold", y=0.975)
    fig.text(0.5, 0.012, "Templates are polarity-canonical, trough-aligned and scaled to trough = −1; representatives minimize waveform-shape and robust feature distance.", ha="center", fontsize=5.5, color="#606060")
    return save_figure(fig, "figure_sua7_activity_pattern_representative_waveform_atlas")


def figure_sua8(t: dict[str, pd.DataFrame]) -> list[Path]:
    table = t["sua_activity_pattern_psth_60s"]
    rows = max(1, int(np.ceil(len(PATTERNS) / 2)))
    fig, axes = plt.subplots(
        rows,
        2,
        figsize=(7.2, 1.75 * rows + 0.75),
        sharex=True,
        squeeze=False,
    )
    fig.subplots_adjust(
        left=0.10,
        right=0.985,
        top=0.94,
        bottom=0.105,
        hspace=0.43,
        wspace=0.20,
    )
    axes_flat = list(axes.flat)
    for index, pattern in enumerate(PATTERNS):
        ax = axes_flat[index]
        shade_recording(ax)
        d = table.loc[table.activity_pattern == pattern]
        ax.plot(d.bin_center_min, d.baseline_normalized_percent, color=PATTERN_COLORS[pattern], lw=0.45, alpha=0.28)
        ax.plot(d.bin_center_min, d.smoothed_normalized_percent, color=PATTERN_COLORS[pattern], lw=1.2)
        ax.axhline(100, color="#555555", lw=0.65, ls=":")
        ax.set_title(f"{PATTERN_CODES[pattern]} · {PATTERN_SHORT_LABELS[pattern]} | n={int(d.n_units.max())}", loc="left", color=PATTERN_COLORS[pattern], fontweight="bold")
        ax.set_ylabel("% baseline")
        if index // 2 == rows - 1:
            ax.set_xlabel("Recording time (min)")
            ax.set_xticks(XTICKS_MIN)
        panel_label(ax, chr(ord("a") + index))
    for empty in axes_flat[len(PATTERNS) :]:
        empty.axis("off")
    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color="#555555",
                lw=0.45,
                alpha=0.4,
                label="Raw 60-s bins",
            ),
            Line2D(
                [0],
                [0],
                color="#555555",
                lw=1.2,
                label="3-min rolling median",
            ),
            Line2D(
                [0],
                [0],
                color="#555555",
                lw=0.65,
                ls=":",
                label="100% baseline",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.045),
        ncol=3,
        fontsize=6,
    )
    fig.suptitle("Baseline-normalized PSTHs for activity-pattern groups", fontsize=9.3, fontweight="bold")
    fig.text(
        0.5,
        0.012,
        "Percent-baseline curves are descriptive; baseline-silent groups can yield very large ratios and should be read with the raw/scaled PSTHs in SUA5.",
        ha="center",
        fontsize=5.5,
        color="#606060",
    )
    return save_figure(fig, "figure_sua8_activity_pattern_baseline_normalized_psth")


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def main() -> int:
    layout = parse_layout_args(__doc__)
    require_current_detailed_analysis(layout)
    configure(layout)
    global CLUSTERS, CLUSTER_NAMES, CLUSTER_SHORT_NAMES, CLUSTER_COLORS
    global PATTERNS, PATTERN_COLORS
    global BASELINE_PHASE, TREATMENT_PHASE, RECOVERY_PHASE
    global PHASE_COLORS, PHASE_SPANS, PHASE_BOUNDARIES_MIN, RECORDING_END_MIN, XTICKS_MIN
    global TRANSITION_PHASES, TRANSITION_MASKS, TRANSITION_MASK_SPANS, TRANSITION_REALIZED

    TRANSITION_MASKS = []
    TRANSITION_MASK_SPANS = {}
    TRANSITION_REALIZED = {}

    FIG.mkdir(parents=True, exist_ok=True)
    tables = load_tables()

    cluster_values = set(
        tables["sua_waveform_cluster_assignments"]["waveform_cluster"]
        .fillna("waveform_unclassified")
        .unique()
    )
    CLUSTERS = sorted(
        (value for value in cluster_values if str(value).startswith("waveform_class_")),
        key=waveform_class_sort_key,
    ) + sorted(
        value for value in cluster_values if not str(value).startswith("waveform_class_")
    )
    CLUSTER_NAMES = {cluster: waveform_display_name(cluster) for cluster in CLUSTERS}
    CLUSTER_SHORT_NAMES = {
        cluster: waveform_short_name(cluster) for cluster in CLUSTERS
    }
    CLUSTER_COLORS = {
        cluster: (
            "#9A9A9A"
            if cluster == "waveform_invalid"
            else CLUSTER_PALETTE[index % len(CLUSTER_PALETTE)]
        )
        for index, cluster in enumerate(CLUSTERS)
    }
    observed_patterns = set(
        tables["sua_activity_pattern_assignments"]["activity_pattern"].unique()
    )
    PATTERNS = [pattern for pattern in PATTERN_ORDER if pattern in observed_patterns]
    PATTERN_COLORS = {
        pattern: PATTERN_PALETTE[index % len(PATTERN_PALETTE)]
        for index, pattern in enumerate(PATTERNS)
    }

    events = read_table(EVENTS_PATH)
    if "recording_id" in events.columns:
        events = events.loc[events["recording_id"].astype(str) == REC_NAME].copy()
    if events.empty:
        raise ValueError(f"events.csv has no rows for recording_id={REC_NAME!r}")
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
    if sorting_duration_s is None and "sorting_duration_s" in tables["sorted_spikes"].columns and not tables["sorted_spikes"].empty:
        dur_vals = pd.to_numeric(tables["sorted_spikes"]["sorting_duration_s"], errors="coerce").dropna()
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
    duplicate_phases = {
        str(phase): group["event_id"].astype(str).tolist()
        if "event_id" in events.columns
        else group.index.tolist()
        for phase, group in events.groupby("phase")
        if len(group) > 1
    }
    if duplicate_phases:
        raise ValueError(
            "events.csv has multiple rows per phase label; min/max phase bounds "
            "would silently shade interleaved epochs as one span: "
            f"{duplicate_phases}. Disambiguate repeated applications "
            "(e.g. drug_DRUG_2) in the events table."
        )
    phase_bounds = events.groupby("phase").agg(start=("start_s", "min"), stop=("stop_s", "max"))
    PHASE_COLORS = {
        BASELINE_PHASE: "#E5E8F2",
        TREATMENT_PHASE: "#F6CFCB",
        RECOVERY_PHASE: "#DCEEEF",
    }
    PHASE_SPANS = {
        phase: (
            float(phase_bounds.loc[phase, "start"]) / 60,
            float(phase_bounds.loc[phase, "stop"]) / 60,
        )
        for phase in (BASELINE_PHASE, TREATMENT_PHASE, RECOVERY_PHASE)
    }
    PHASE_BOUNDARIES_MIN = [PHASE_SPANS[TREATMENT_PHASE][0], PHASE_SPANS[RECOVERY_PHASE][0]]
    RECORDING_END_MIN = float(events["stop_s"].max()) / 60
    XTICKS_MIN = sorted({0.0, *PHASE_BOUNDARIES_MIN, round(RECORDING_END_MIN)})
    TRANSITION_PHASES = {
        "treatment_onset": (BASELINE_PHASE, TREATMENT_PHASE),
        "recovery_onset": (TREATMENT_PHASE, RECOVERY_PHASE),
    }

    # Derive the transition mask bands from the recording's artifacts
    # bad_intervals table (reason contains condition_transition) so annotations
    # track the true masked windows; the -10/+60 s literals are only a fallback
    # when that table is absent. Realized pre/post shading windows are clipped
    # to the recording extent and the two phases each transition joins.
    rec_extent = (float(events["start_s"].min()), float(events["stop_s"].max()))
    phase_extents = {
        str(phase): (float(group["start_s"].min()), float(group["stop_s"].max()))
        for phase, group in events.groupby("phase")
    }
    try:
        onset_rows = (
            tables["sua_waveform_cluster_psth_10s"][["transition", "transition_time_s"]]
            .drop_duplicates()
        )
        onsets_by_transition = {
            str(row.transition): float(row.transition_time_s)
            for row in onset_rows.itertuples(index=False)
        }
    except (KeyError, ValueError, TypeError):
        onsets_by_transition = {}
    bad_intervals_path = ARTIFACTS_DIR / "bad_intervals.parquet"
    if bad_intervals_path.exists():
        bad_intervals = pd.read_parquet(bad_intervals_path)
        if "recording_id" in bad_intervals.columns:
            bad_intervals = bad_intervals.loc[bad_intervals["recording_id"].astype(str) == REC_NAME].copy()
    else:
        bad_intervals = None
        if onsets_by_transition:
            print(
                f"WARNING: {bad_intervals_path} not found; falling back to literal "
                "-10/+60 s transition-mask bands.",
                file=sys.stderr,
            )
    mask_bands_min = []
    for transition, onset in sorted(onsets_by_transition.items(), key=lambda item: item[1]):
        phases_pair = TRANSITION_PHASES.get(transition)
        if phases_pair is not None:
            pre_phase, post_phase = phases_pair
            realized = {}
            if pre_phase in phase_extents:
                pre_lo = max(-300.0, phase_extents[pre_phase][0] - onset, rec_extent[0] - onset)
                pre_hi = min(0.0, phase_extents[pre_phase][1] - onset, rec_extent[1] - onset)
                if pre_hi > pre_lo:
                    realized["pre"] = (pre_lo, pre_hi)
            if post_phase in phase_extents:
                post_lo = max(0.0, phase_extents[post_phase][0] - onset, rec_extent[0] - onset)
                post_hi = min(900.0, phase_extents[post_phase][1] - onset, rec_extent[1] - onset)
                if post_hi > post_lo:
                    realized["post"] = (post_lo, post_hi)
            TRANSITION_REALIZED[transition] = realized
        if bad_intervals is not None:
            mask = transition_mask_window(onset, bad_intervals)
            if mask is None:
                print(
                    f"NOTE: no condition_transition bad interval covers the "
                    f"{transition} onset at {onset:.1f} s; no 'Masked transition' "
                    "band is drawn for it.",
                    file=sys.stderr,
                )
            else:
                TRANSITION_MASK_SPANS[transition] = (mask[0] - onset, mask[1] - onset)
                mask_bands_min.append((mask[0] / 60.0, mask[1] / 60.0))
        else:
            TRANSITION_MASK_SPANS[transition] = (-10.0, 60.0)
            mask_bands_min.append(((onset - 10.0) / 60, (onset + 60.0) / 60))
    if mask_bands_min:
        TRANSITION_MASKS = mask_bands_min
    if tables["sua_waveform_cluster_assignments"].empty or not CLUSTERS or not PATTERNS:
        manifest = {
            "recording_id": REC_NAME,
            "events_table": str(EVENTS_PATH),
            "events_table_fingerprint": input_fingerprint(EVENTS_PATH),
            "backend": "Python/matplotlib",
            "n_figures": 0,
            "formats": ["svg", "pdf", "png", "tiff"],
            "outputs": [],
            "note": "0 curated SUA units; skipped figure rendering",
            "statistics_scope": "single-slice descriptive; no unit-level inferential p-values",
            "svg_text_editable": True,
            "tiff_dpi": 600,
        }
        _atomic_write_json(FIG / "run_manifest.json", manifest)
        print(json.dumps(manifest, indent=2))
        return 0

    outputs = []
    outputs += figure_sua1(tables)
    outputs += figure_sua2(tables)
    outputs += figure_sua3(tables)
    outputs += figure_sua4(tables)
    outputs += figure_sua5(tables)
    outputs += figure_sua6(tables)
    outputs += figure_sua7(tables)
    outputs += figure_sua8(tables)
    manifest = {
        "recording_id": REC_NAME,
        "events_table": str(EVENTS_PATH),
        "events_table_fingerprint": input_fingerprint(EVENTS_PATH),
        "backend": "Python/matplotlib",
        "n_figures": 8,
        "formats": ["svg", "pdf", "png", "tiff"],
        "outputs": [str(path.relative_to(DATA)) for path in outputs],
        "statistics_scope": "single-slice descriptive; no unit-level inferential p-values",
        "svg_text_editable": True,
        "tiff_dpi": 600,
    }
    _atomic_write_json(FIG / "run_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
