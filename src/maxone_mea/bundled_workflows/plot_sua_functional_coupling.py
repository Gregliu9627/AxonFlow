#!/usr/bin/env python3
"""Plot the exploratory treatment-associated SUA functional-coupling / disinhibition screen."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PIPELINE_SRC = Path(__file__).resolve().parents[2]
if (PIPELINE_SRC / "maxone_mea" / "__init__.py").is_file() and str(PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(PIPELINE_SRC))

from maxone_mea.bundled_workflows.layout_cli import UNCONFIGURED, parse_layout_args  # noqa: E402
from maxone_mea.response_patterns import PATTERN_LABELS, PATTERN_ORDER  # noqa: E402

# Directories are resolved through maxone_mea.paths by configure(); nothing
# here builds a directory name or reads its location from the environment.
DERIV = UNCONFIGURED
REC_NAME = ""
SORTER_NAME = ""
METADATA_DIR = QC_DIR = ARTIFACTS_DIR = VENDOR_MUA_DIR = UNCONFIGURED
SORTING_DIR = SUA_DIR = FEATURES_DIR = NETWORK_DIR = UNCONFIGURED
DETAILED_DIR = GROUP_WAVEFORM_DIR = EVENTS_PATH = UNCONFIGURED
DATA_DIR = FIGURE_DIR = UNCONFIGURED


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
    global DATA_DIR, FIGURE_DIR
    DATA_DIR = layout.functional_coupling
    FIGURE_DIR = DATA_DIR / "figures"


PHASE_COLORS = {
    "baseline": "#3B6FB6",
    "treatment": "#D55E52",
    "recovery": "#2A9D8F",
}
CLUSTER_PALETTE = [
    "#4C78A8",
    "#E45756",
    "#72B7B2",
    "#F58518",
    "#B279A2",
    "#54A24B",
    "#EECA3B",
]
PATTERN_SHORT = {
    "treatment_suppressed_recovered": "Treat↓\nrec.",
    "treatment_suppressed_partial_recovery": "Treat↓\npart.rec.",
    "treatment_suppressed_persistent": "Treat↓\npers.",
    "treatment_suppressed_rebound": "Treat↓\nrebound",
    "treatment_activated_reversed": "Treat↑\nrev.",
    "treatment_activated_partial_reversal": "Treat↑\npart.rev.",
    "treatment_activated_persistent": "Treat↑\npers.",
    "treatment_activated_overshoot_suppression": "Treat↑\novershoot",
    "recovery_recruited": "Rec\nrecruit.",
    "recovery_suppressed": "Rec\nsuppress.",
    "stable_mixed": "Stable/\nmixed",
    "baseline_silent_recruited": "Silent→\nrecruit.",
    "low_count_unclassified": "Low-count\nunclass.",
}
CLUSTER_FALLBACK_COLOR = "#8A8A8A"


def cluster_color(cluster: object) -> str:
    text = str(cluster)
    if text in ("waveform_invalid", "waveform_unclassified"):
        return CLUSTER_FALLBACK_COLOR
    if text.startswith("waveform_class_"):
        suffix = text.removeprefix("waveform_class_")
        if suffix.isdigit():
            return CLUSTER_PALETTE[int(suffix) % len(CLUSTER_PALETTE)]
    return CLUSTER_PALETTE[abs(hash(text)) % len(CLUSTER_PALETTE)]


def cluster_short(cluster: object) -> str:
    text = str(cluster)
    if text.startswith("waveform_class_"):
        return f"C{text.removeprefix('waveform_class_')}"
    if text == "single_waveform_continuum":
        return "Continuum"
    if text == "waveform_invalid":
        return "Invalid (QC)"
    if text == "waveform_unclassified":
        return "Unclassified"
    return text.replace("_", " ")


def load_phase_durations() -> dict[str, float]:
    """Per-phase valid durations derived from the reviewed events table.

    The analysis script writes phase_windows.csv (events-driven, via
    events_windows.py); reading ``valid_duration_s`` (falling back to
    ``duration_s``) guarantees rate normalization reflects clean exposure.
    """
    path = DATA_DIR / "phase_windows.csv"
    if not path.exists():
        raise SystemExit(
            f"{path} not found; re-run analyze_sua_functional_coupling.py first "
            "(it derives the phase windows from the reviewed events table)."
        )
    windows = pd.read_csv(path)
    phases = windows.loc[windows["window_kind"] == "phase"]
    durations: dict[str, float] = {}
    for row in phases.itertuples(index=False):
        valid_dur = getattr(row, "valid_duration_s", np.nan)
        raw_dur = getattr(row, "duration_s", np.nan)
        dur = float(valid_dur) if (pd.notna(valid_dur) and float(valid_dur) > 0) else float(raw_dur)
        durations[str(row.window_name)] = dur
    missing = [
        role for role in ("baseline", "treatment", "recovery") if role not in durations
    ]
    if missing:
        raise SystemExit(f"{path} is missing phase windows for roles {missing}")
    return durations


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
            "font.size": 6.4,
            "axes.titlesize": 7.2,
            "axes.labelsize": 6.8,
            "xtick.labelsize": 5.8,
            "ytick.labelsize": 5.8,
            "legend.fontsize": 5.8,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.1,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def clean_axis(axis: plt.Axes) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(length=2.5, width=0.65, pad=1.5)


def panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(
        -0.14,
        1.08,
        label,
        transform=axis.transAxes,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="top",
    )


def export_figure(fig: plt.Figure, stem: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in {
        ".svg": {},
        ".pdf": {},
        ".png": {"dpi": 300},
        ".tiff": {"dpi": 600},
    }.items():
        fig.savefig(
            FIGURE_DIR / f"{stem}{suffix}",
            bbox_inches="tight",
            facecolor="white",
            **kwargs,
        )


def draw_funnel(axis: plt.Axes, summary: pd.Series) -> None:
    axis.axis("off")
    stages = [
        ("Curated SUA", f"{int(summary.n_curated_sua):,}"),
        ("Analyzable directed\npairs", f"{int(summary.n_analyzable_directed_pairs):,}"),
        ("Suppressed→activated\nmotif", f"{int(summary.n_motif_pairs)}"),
        ("Nominal\ncandidates", f"{int(summary.n_exploratory_disinhibition_candidates)}"),
        ("FDR-\nsupported", f"{int(summary.n_fdr_supported_disinhibition_candidates)}"),
    ]
    widths = [0.94, 0.83, 0.67, 0.51, 0.38]
    y_positions = np.linspace(0.88, 0.08, len(stages))
    for index, ((label, count), width, y) in enumerate(zip(stages, widths, y_positions)):
        x = (1 - width) / 2
        color = "#DCE6F2" if index < 3 else ("#F5D8D3" if index == 3 else "#E7E7E7")
        box = FancyBboxPatch(
            (x, y),
            width,
            0.13,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            linewidth=0.7,
            edgecolor="#555555",
            facecolor=color,
            transform=axis.transAxes,
        )
        axis.add_patch(box)
        axis.text(x + 0.025, y + 0.065, label, transform=axis.transAxes, va="center", fontsize=5.6)
        axis.text(
            x + width - 0.025,
            y + 0.065,
            count,
            transform=axis.transAxes,
            va="center",
            ha="right",
            fontweight="bold",
            fontsize=6.0,
        )
        if index < len(stages) - 1:
            arrow = FancyArrowPatch(
                (0.5, y - 0.005),
                (0.5, y_positions[index + 1] + 0.14),
                arrowstyle="-|>",
                mutation_scale=7,
                linewidth=0.7,
                color="#777777",
                transform=axis.transAxes,
            )
            axis.add_patch(arrow)
    axis.set_title("Evidence funnel", loc="left", pad=3)


def plot_aggregate_ccg(axis: plt.Axes, aggregate: pd.DataFrame, n_motif_pairs: int) -> None:
    for phase, label in [("baseline", "Baseline"), ("treatment", "Treatment"), ("recovery", "Recovery")]:
        subset = aggregate.loc[aggregate.phase == phase]
        values = subset.log2_observed_over_expected.rolling(3, center=True, min_periods=1).mean()
        axis.plot(subset.lag_ms, values, color=PHASE_COLORS[phase], label=label)
    axis.axvspan(2, 10, color="#F2C14E", alpha=0.24, linewidth=0)
    axis.axhline(0, color="#666666", linestyle="--", linewidth=0.65)
    axis.set_xlim(-50, 50)
    axis.set_xlabel("Target lag from source spike (ms)")
    axis.set_ylabel("log₂(observed / expected)")
    axis.set_title(f"Aggregate CCG, {int(n_motif_pairs)} motif pairs", loc="left", pad=3)
    axis.legend(frameon=False, ncol=3, loc="lower left", handlelength=1.4, columnspacing=1.0)
    axis.text(6, axis.get_ylim()[1] * 0.91, "2–10 ms", ha="center", va="top", fontsize=5.5)
    clean_axis(axis)


def plot_phase_effect(axis: plt.Axes, summary: pd.Series) -> None:
    phases = ["baseline", "treatment", "recovery"]
    labels = ["Baseline", "Treatment", "Recovery"]
    means = [summary[f"mean_source_level_{phase}_coupling_log2"] for phase in phases]
    lows = [summary[f"mean_source_level_{phase}_coupling_log2_ci_low"] for phase in phases]
    highs = [summary[f"mean_source_level_{phase}_coupling_log2_ci_high"] for phase in phases]
    errors = np.vstack([np.array(means) - np.array(lows), np.array(highs) - np.array(means)])
    x = np.arange(3)
    axis.errorbar(
        x,
        means,
        yerr=errors,
        fmt="o-",
        color="#333333",
        markerfacecolor="white",
        markeredgewidth=0.9,
        capsize=2.5,
        linewidth=0.9,
    )
    for index, phase in enumerate(phases):
        axis.scatter(index, means[index], s=24, color=PHASE_COLORS[phase], zorder=3)
    axis.axhline(0, color="#777777", linestyle="--", linewidth=0.65)
    axis.set_xticks(x, labels)
    axis.set_ylabel("Mean source-level coupling\nlog₂(observed / expected)")
    axis.set_title("Source-clustered phase estimate", loc="left", pad=3)
    delta = float(summary.mean_source_level_treatment_minus_baseline_coupling_log2)
    low = float(summary.mean_source_level_treatment_minus_baseline_coupling_log2_ci_low)
    high = float(summary.mean_source_level_treatment_minus_baseline_coupling_log2_ci_high)
    p_value = float(summary.pair_level_wilcoxon_treatment_vs_baseline_p_descriptive)
    delta_txt = f"{delta:+.2f}" if np.isfinite(delta) else "NA"
    ci_txt = f"[{low:+.2f}, {high:+.2f}]" if (np.isfinite(low) and np.isfinite(high)) else "[NA, NA]"
    p_txt = f"{p_value:.3f}" if np.isfinite(p_value) else "NA"
    axis.text(
        0.02,
        0.03,
        f"Treatment − baseline = {delta_txt}\n95% source bootstrap CI {ci_txt}\nwithin-slice descriptive pair Wilcoxon P = {p_txt}",
        transform=axis.transAxes,
        va="bottom",
        fontsize=5.2,
    )
    clean_axis(axis)


def candidate_sort(candidates: pd.DataFrame) -> pd.DataFrame:
    return candidates.sort_values(
        "source_unit_id", key=lambda s: pd.to_numeric(s, errors="coerce")
    )


def plot_candidate_rates(axis: plt.Axes, motif: pd.DataFrame) -> None:
    candidates = candidate_sort(
        motif.loc[motif.exploratory_disinhibition_candidate].copy()
    )
    for index, row in enumerate(candidates.itertuples(index=False)):
        pair_label = f"{row.source_unit_id}→{row.target_unit_id}"
        source_change = 100 * row.source_treatment_rate_hz / max(row.source_baseline_rate_hz, 1e-12)
        target_change = 100 * row.target_treatment_rate_hz / max(row.target_baseline_rate_hz, 1e-12)
        axis.scatter(source_change, index + 0.11, marker="v", s=25, color="#5B6C8F", label="Source" if index == 0 else None)
        axis.scatter(target_change, index - 0.11, marker="^", s=25, color="#D55E52", label="Target" if index == 0 else None)
        axis.plot([source_change, target_change], [index + 0.11, index - 0.11], color="#BBBBBB", linewidth=0.7, zorder=0)
        axis.text(max(source_change, target_change) + 5, index, pair_label, va="center", fontsize=5.4)
    axis.axvline(100, color="#666666", linestyle="--", linewidth=0.65)
    axis.set_yticks([])
    axis.set_xlabel("Treatment firing rate (% baseline)")
    axis.set_title(
        f"Nominal candidate pairs (n={len(candidates)})", loc="left", pad=3
    )
    if len(candidates):
        axis.legend(frameon=False, loc="upper left", ncol=2, handletextpad=0.3, columnspacing=0.8)
    else:
        axis.text(
            0.5,
            0.5,
            "No nominal candidate pairs",
            transform=axis.transAxes,
            ha="center",
            va="center",
            fontsize=6,
            color="#666666",
        )
    axis.set_xlim(0, max(260, axis.get_xlim()[1]))
    clean_axis(axis)


def plot_pair_scatter(axis: plt.Axes, motif: pd.DataFrame) -> None:
    for cluster, subset in motif.groupby("source_waveform_cluster", observed=True):
        axis.scatter(
            subset.baseline_causal_log2_ratio,
            subset.treatment_causal_log2_ratio,
            s=12,
            alpha=0.65,
            color=cluster_color(cluster),
            edgecolor="none",
            label=cluster_short(cluster),
        )
    candidates = motif.loc[motif.exploratory_disinhibition_candidate]
    axis.scatter(
        candidates.baseline_causal_log2_ratio,
        candidates.treatment_causal_log2_ratio,
        s=33,
        facecolor="none",
        edgecolor="#111111",
        linewidth=0.9,
        zorder=4,
    )
    for row in candidates.itertuples(index=False):
        axis.annotate(
            f"{row.source_unit_id}→{row.target_unit_id}",
            (row.baseline_causal_log2_ratio, row.treatment_causal_log2_ratio),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=4.8,
        )
    limits = [-4.5, 4.5]
    axis.plot(limits, limits, color="#777777", linestyle="--", linewidth=0.65)
    axis.axhline(0, color="#DDDDDD", linewidth=0.6)
    axis.axvline(0, color="#DDDDDD", linewidth=0.6)
    axis.set_xlim(limits)
    axis.set_ylim(limits)
    axis.set_xlabel("Baseline coupling log₂ ratio")
    axis.set_ylabel("Treatment coupling log₂ ratio")
    axis.set_title("Pairwise coupling shift", loc="left", pad=3)
    if axis.get_legend_handles_labels()[0]:
        axis.legend(frameon=False, loc="lower right", handletextpad=0.2, borderaxespad=0.2)
    clean_axis(axis)


def plot_pattern_heatmap(axis: plt.Axes, network: pd.DataFrame) -> None:
    observed_patterns = [
        p for p in PATTERN_ORDER
        if (
            p in set(network["source_activity_pattern"].astype(str))
            or p in set(network["target_activity_pattern"].astype(str))
        )
    ] or list(PATTERN_ORDER)
    matrix = network.pivot(
        index="source_activity_pattern",
        columns="target_activity_pattern",
        values="median_treatment_minus_baseline_coupling_log2",
    ).reindex(index=observed_patterns, columns=observed_patterns)
    counts = network.pivot(
        index="source_activity_pattern",
        columns="target_activity_pattern",
        values="n_analyzable_directed_pairs",
    ).reindex(index=observed_patterns, columns=observed_patterns)
    values = matrix.to_numpy(float)
    count_values = counts.to_numpy(float)
    display_values = np.where(count_values >= 5, values, np.nan)
    finite = np.abs(display_values[np.isfinite(display_values)])
    vmax = float(np.percentile(finite, 90)) if finite.size else 0.5
    vmax = max(vmax, 0.5)
    cmap = mpl.colormaps["RdBu_r"].copy()
    cmap.set_bad("#F1F1F1")
    image = axis.imshow(display_values, cmap=cmap, norm=TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax), aspect="auto")
    short_labels = [PATTERN_SHORT.get(p, PATTERN_LABELS.get(p, p)) for p in observed_patterns]
    axis.set_xticks(np.arange(len(observed_patterns)), short_labels, rotation=45, ha="right")
    axis.set_yticks(np.arange(len(observed_patterns)), [s.replace("\n", " ") for s in short_labels])
    axis.set_xlabel("Target activity pattern")
    axis.set_ylabel("Source activity pattern")
    axis.set_title("Median treatment − baseline coupling (grey: n<5)", loc="left", pad=3)
    for i in range(len(observed_patterns)):
        for j in range(len(observed_patterns)):
            if np.isfinite(values[i, j]) and count_values[i, j] >= 5:
                text_color = "white" if abs(values[i, j]) > 0.63 * vmax else "#222222"
                axis.text(j, i, f"{values[i, j]:+.1f}\nn={int(counts.iloc[i, j])}", ha="center", va="center", fontsize=4.0, color=text_color)
            elif np.isfinite(count_values[i, j]):
                axis.text(j, i, f"n={int(count_values[i, j])}", ha="center", va="center", fontsize=4.0, color="#777777")
    colorbar = axis.figure.colorbar(image, ax=axis, fraction=0.045, pad=0.025)
    colorbar.set_label("Δ log₂ ratio", fontsize=5.8)
    colorbar.ax.tick_params(labelsize=5.2, length=2)
    axis.tick_params(length=0)


def make_screen_figure(
    motif: pd.DataFrame,
    aggregate: pd.DataFrame,
    summary: pd.Series,
    network: pd.DataFrame,
) -> None:
    fig = plt.figure(figsize=(7.2, 6.3), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, width_ratios=[0.88, 1.08, 1.06], height_ratios=[1, 1])
    axes = [fig.add_subplot(grid[i, j]) for i in range(2) for j in range(3)]
    draw_funnel(axes[0], summary)
    plot_aggregate_ccg(axes[1], aggregate, int(summary.n_motif_pairs))
    plot_phase_effect(axes[2], summary)
    plot_candidate_rates(axes[3], motif)
    plot_pair_scatter(axes[4], motif)
    plot_pattern_heatmap(axes[5], network)
    for label, axis in zip("abcdef", axes):
        panel_label(axis, label)
    # Neutral, data-derived headline: state the screen and its counts, not a
    # baked conclusion about direction or strength.
    n_nominal = int(summary.n_exploratory_disinhibition_candidates)
    n_fdr = int(summary.n_fdr_supported_disinhibition_candidates)
    fig.suptitle(
        "Treatment-associated disinhibition screen: "
        f"{n_nominal} nominal candidate pair{'s' if n_nominal != 1 else ''}, "
        f"{n_fdr} FDR-supported",
        fontsize=9.2,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.012,
        f"Functional CCG screen only; {int(summary.n_curated_sua):,} units are technical "
        "observations nested within the analyzed recording, and waveform classes are not "
        "cell-type labels.",
        ha="center",
        fontsize=5.7,
    )
    export_figure(fig, "sua_treatment_disinhibition_screen")
    plt.close(fig)


def plot_candidate_ccgs(
    motif: pd.DataFrame, ccg: pd.DataFrame, phase_durations: dict[str, float]
) -> None:
    candidates = candidate_sort(
        motif.loc[motif.exploratory_disinhibition_candidate].copy()
    )
    if candidates.empty:
        # A 0-row gridspec is invalid; nothing to plot is a clean outcome here.
        print(
            "No exploratory disinhibition candidate pairs; skipping the "
            "per-candidate CCG figure."
        )
        return
    phases = [("baseline", "Baseline"), ("treatment", "Treatment"), ("recovery", "Recovery")]
    fig = plt.figure(
        figsize=(7.2, max(2.6, 1.45 * len(candidates) + 0.9)),
        constrained_layout=True,
    )
    grid = fig.add_gridspec(len(candidates), 4, width_ratios=[0.78, 1, 1, 1])
    label_axes = [fig.add_subplot(grid[row_index, 0]) for row_index in range(len(candidates))]
    axes = np.array(
        [
            [fig.add_subplot(grid[row_index, column_index + 1]) for column_index in range(3)]
            for row_index in range(len(candidates))
        ]
    )
    for row_index, candidate in enumerate(candidates.itertuples(index=False)):
        label_axis = label_axes[row_index]
        label_axis.axis("off")
        source_rate = f"{candidate.source_baseline_rate_hz:.2f}→{candidate.source_treatment_rate_hz:.2f} Hz"
        target_rate = f"{candidate.target_baseline_rate_hz:.2f}→{candidate.target_treatment_rate_hz:.2f} Hz"
        q_motif_val = getattr(candidate, "baseline_inhibitory_q_motif", np.nan)
        q_all_val = getattr(candidate, "baseline_inhibitory_q_all", np.nan)
        q_motif_txt = f"{float(q_motif_val):.3f}" if pd.notna(q_motif_val) else "NA"
        q_all_txt = f"{float(q_all_val):.3f}" if pd.notna(q_all_val) else "NA"
        label_axis.text(
            0.02,
            0.50,
            (
                f"{candidate.source_unit_id} → {candidate.target_unit_id}\n"
                f"{candidate.slice_side}; {candidate.distance_um:.0f} µm\n"
                f"{cluster_short(candidate.source_waveform_cluster)} → "
                f"{cluster_short(candidate.target_waveform_cluster)}\n"
                f"source {source_rate}\n"
                f"target {target_rate}\n"
                f"q_motif={q_motif_txt}; q_all={q_all_txt}"
            ),
            transform=label_axis.transAxes,
            ha="left",
            va="center",
            fontsize=5.1,
            linespacing=1.18,
        )
        pair_ccg = ccg.loc[
            (ccg.source_unit_id.astype(str) == str(candidate.source_unit_id))
            & (ccg.target_unit_id.astype(str) == str(candidate.target_unit_id))
        ]
        for column_index, (phase, phase_label) in enumerate(phases):
            axis = axes[row_index, column_index]
            subset = pair_ccg.loc[pair_ccg.phase == phase]
            dur_s = float(phase_durations.get(phase, np.nan))
            scale = 1000.0 / dur_s if (np.isfinite(dur_s) and dur_s > 0) else 0.0
            axis.bar(subset.lag_ms, subset.observed_count * scale, width=0.92, color=PHASE_COLORS[phase], alpha=0.48, linewidth=0)
            axis.plot(subset.lag_ms, subset.hollow_gaussian_expected_count * scale, color="#222222", linewidth=0.85, label="Expected")
            axis.axvspan(2, 10, color="#F2C14E", alpha=0.26, linewidth=0)
            axis.axvline(0, color="#777777", linestyle=":", linewidth=0.6)
            axis.set_xlim(-50, 50)
            if row_index == 0:
                axis.set_title(phase_label, fontweight="bold", pad=3)
            if row_index == len(candidates) - 1:
                axis.set_xlabel("Target lag from source (ms)")
            if column_index == 0:
                axis.set_ylabel("Coincidence count /\n1000 s / 1 ms bin")
            observed = getattr(candidate, f"{phase}_causal_observed")
            expected = getattr(candidate, f"{phase}_causal_expected")
            axis.text(
                0.98,
                0.95,
                f"2–10 ms: {observed:.0f}/{expected:.1f}",
                transform=axis.transAxes,
                ha="right",
                va="top",
                fontsize=5.1,
            )
            clean_axis(axis)
    n_fdr = int(candidates.fdr_supported_disinhibition_candidate.sum())
    fig.suptitle(
        f"{len(candidates)} exploratory CCG pair{'s' if len(candidates) != 1 else ''}; "
        f"{n_fdr} FDR-supported",
        fontsize=9.2,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.012,
        "Bars: observed coincidences; black line: hollow-Gaussian expected background; yellow: prespecified 2–10 ms causal window.",
        ha="center",
        fontsize=5.7,
    )
    export_figure(fig, "sua_disinhibition_candidate_ccgs")
    plt.close(fig)


def main() -> None:
    configure(parse_layout_args(__doc__))
    configure_style()
    phase_durations = load_phase_durations()
    motif = pd.read_parquet(DATA_DIR / "sua_disinhibition_motif_candidates.parquet")
    aggregate = pd.read_parquet(DATA_DIR / "sua_disinhibition_motif_aggregate_ccg.parquet")
    summary = pd.read_parquet(DATA_DIR / "sua_disinhibition_motif_summary.parquet").iloc[0]
    network = pd.read_parquet(DATA_DIR / "sua_pattern_functional_network_summary.parquet")
    ccg = pd.read_parquet(DATA_DIR / "sua_disinhibition_motif_ccg_1ms.parquet")
    if "exploratory_disinhibition_candidate" not in motif.columns:
        # The analysis found no analyzable pairs at all; report it instead of
        # crashing on missing columns.
        print(
            "Functional-coupling tables contain no analyzable pairs "
            f"({summary.get('analysis_note', 'nothing to analyze')}); "
            "no figures to draw."
        )
        return
    # An empty (but typed) motif table still yields the screen figure: the
    # funnel and pattern-network panels remain informative with zero motif pairs.
    make_screen_figure(motif, aggregate, summary, network)
    plot_candidate_ccgs(motif, ccg, phase_durations)
    print(f"Wrote functional-coupling figures to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
