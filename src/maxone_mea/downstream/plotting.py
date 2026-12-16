"""Publication-grade, colorblind-safe multi-panel plotting primitives for AxonFlow downstream analyses.

Provides a unified Nature/Neuron visual system shared across built-in recipes,
AxonFlow-Agent playbooks, and custom user/AI downstream scripts:

- Deterministic Okabe-Ito color palette locked across every figure in a cohort;
- Clean despined axes, crisp typography, 300-DPI PNG + editable vector SVG export;
- Non-overlapping outside-axis legend placement when cohorts have >= 4 strata;
- Explicit biological replicate counts (`n=`) and locked methodology footers.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import html as _html
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .exposure import ExposureClock

OKABE_ITO_PALETTE: tuple[str, ...] = (
    "#0072B2",  # Blue
    "#D55E00",  # Vermilion
    "#009E73",  # Bluish green
    "#CC79A7",  # Reddish purple
    "#E69F00",  # Orange
    "#56B4E9",  # Sky blue
    "#1E293B",  # Slate charcoal
    "#8B5CF6",  # Violet fallback for >7 strata
)

PHASE_SHADING_COLORS: dict[str, str] = {
    "baseline": "#F8FAFC",
    "settle": "#F1F5F9",
    "pretreatment_blocker": "#FEF3C7",
    "blocker": "#FEF3C7",
    "drug": "#DBEAFE",
    "treatment": "#DBEAFE",
    "washout": "#DCFCE7",
    "recovery": "#DCFCE7",
    "challenge_depolarizing": "#FEE2E2",
    "viability_positive_control": "#FEE2E2",
    "viability": "#FEE2E2",
}


def build_cohort_palette(labels: Sequence[str]) -> dict[str, str]:
    """Deterministically map cohort/stratum labels to the colorblind-safe Okabe-Ito palette."""
    unique_ordered = sorted({str(lab) for lab in labels if str(lab).strip()})
    return {
        lab: OKABE_ITO_PALETTE[idx % len(OKABE_ITO_PALETTE)]
        for idx, lab in enumerate(unique_ordered)
    }


def resolve_stratum_column(
    df: pd.DataFrame,
    *,
    group_col: str = "group",
    arm_col: str = "treatment_arm",
) -> tuple[pd.DataFrame, str, list[str]]:
    """Build a consistent human-readable stratum column (`group` or `group · arm`) preserving order."""
    out = df.copy()
    has_group = group_col in out.columns and out[group_col].astype(str).nunique(dropna=True) > 1
    has_arm = arm_col in out.columns and out[arm_col].astype(str).nunique(dropna=True) > 1
    same_as_group = bool(
        has_group
        and has_arm
        and (out[group_col].astype(str).str.strip() == out[arm_col].astype(str).str.strip()).all()
    )
    if has_group and has_arm and not same_as_group:
        out["_plot_stratum"] = (
            out[group_col].astype(str).str.strip() + " · " + out[arm_col].astype(str).str.strip()
        )
    elif has_arm:
        out["_plot_stratum"] = out[arm_col].astype(str).str.strip()
    elif group_col in out.columns:
        out["_plot_stratum"] = out[group_col].astype(str).str.strip()
    else:
        out["_plot_stratum"] = "Cohort"
    strata = sorted(dict.fromkeys(out["_plot_stratum"].astype(str)))
    return out, "_plot_stratum", strata


@contextmanager
def publication_style_context() -> Iterator[None]:
    """Context manager applying clean Nature/Neuron matplotlib typography and line weights."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "axes.labelcolor": "#0F172A",
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "legend.fontsize": 8.4,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
    with plt.rc_context(rc):
        yield


def despine_axes(ax: Any, *, grid_axis: str | None = "y") -> None:
    """Remove top/right spines and apply subtle gridlines for journal readability."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(direction="out", length=3.8, width=0.85)
    if grid_axis in {"x", "y", "both"}:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.65, color="#CBD5E1", alpha=0.55)
        ax.set_axisbelow(True)


def place_smart_legend(
    ax: Any,
    *,
    outside_threshold: int = 4,
    fontsize: float = 8.2,
    title: str | None = None,
) -> Any:
    """Place legend cleanly inside when compact, or outside-right when >= threshold items."""
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return None
    if len(handles) >= outside_threshold:
        return ax.legend(
            handles,
            labels,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0.0,
            frameon=False,
            fontsize=fontsize,
            title=title,
            title_fontsize=fontsize,
        )
    return ax.legend(
        handles,
        labels,
        loc="best",
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        framealpha=0.88,
        fontsize=fontsize,
        title=title,
        title_fontsize=fontsize,
    )


def save_publication_figure(
    fig: Any,
    fig_dir: str | Path,
    stem: str,
    *,
    dpi: int = 300,
    formats: Sequence[str] = ("svg", "png"),
) -> list[str]:
    """Save figure at 300 DPI PNG + vector SVG with tight bounding box and close cleanly."""
    import matplotlib.pyplot as plt

    out_dir = Path(fig_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    try:
        for ext in formats:
            target = out_dir / f"{stem}.{ext}"
            save_kw: dict[str, Any] = {"bbox_inches": "tight", "facecolor": "white"}
            if str(ext).lower() in {"png", "jpg", "jpeg", "tiff"}:
                save_kw["dpi"] = int(dpi)
            fig.savefig(target, **save_kw)
            saved.append(str(target))
    finally:
        plt.close(fig)
    return saved


def _minimal_svg_fallback(fig_dir: Path, stem: str, title: str) -> list[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    svg_path = fig_dir / f"{stem}.svg"
    safe_title = _html.escape(str(title))
    svg_path.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="640" height="120">'
        f'<rect width="100%" height="100%" fill="#f8fafc"/>'
        f'<text x="20" y="55" font-family="sans-serif" font-size="14" fill="#0f172a">{safe_title}</text>'
        f'<text x="20" y="85" font-family="sans-serif" font-size="12" fill="#475569">'
        f"Source data written beside figures/</text></svg>\n",
        encoding="utf-8",
    )
    return [str(svg_path)]


def _draw_box_strip(
    ax: Any,
    groups_data: list[tuple[str, np.ndarray, str]],
    *,
    ylabel: str,
    title: str,
    zero_line: bool = False,
    seed: int = 202608,
) -> None:
    """Draw clean publication box + jittered replicate dot plot (zero Matplotlib 3.9 warnings)."""
    rng = np.random.default_rng(seed)
    positions = np.arange(len(groups_data), dtype=float)
    valid_series: list[np.ndarray] = []
    valid_pos: list[float] = []
    valid_colors: list[str] = []
    tick_labels: list[str] = []

    for pos, (label, vals, color) in zip(positions, groups_data):
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        clean_lbl = str(label).replace("\n", " · ")
        if len(groups_data) > 3:
            tick_labels.append(f"{clean_lbl} (n={len(arr)})")
        else:
            tick_labels.append(f"{label}\n(n={len(arr)})")
        if len(arr) > 0:
            valid_series.append(arr)
            valid_pos.append(float(pos))
            valid_colors.append(color)

    if valid_series:
        bp = ax.boxplot(
            valid_series,
            positions=valid_pos,
            widths=0.44,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#0F172A", "linewidth": 1.8},
            whiskerprops={"color": "#475569", "linewidth": 1.0},
            capprops={"color": "#475569", "linewidth": 1.0},
            boxprops={"linewidth": 1.0},
        )
        for patch, color in zip(bp["boxes"], valid_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.24)
            patch.set_edgecolor(color)
        for pos_val, arr, color in zip(valid_pos, valid_series, valid_colors):
            jitter = rng.uniform(-0.13, 0.13, size=len(arr)) if len(arr) > 1 else np.zeros(1)
            ax.scatter(
                pos_val + jitter,
                arr,
                color=color,
                edgecolors="white",
                linewidths=0.65,
                s=38,
                alpha=0.92,
                zorder=4,
            )

    if zero_line:
        ax.axhline(0.0, color="#64748B", linestyle=":", linewidth=1.1, zorder=1)
    ax.set_xticks(positions)
    if len(groups_data) > 3:
        ax.set_xticklabels(tick_labels, rotation=26, ha="right", rotation_mode="anchor", fontsize=8.4)
    else:
        ax.set_xticklabels(tick_labels, rotation=0, ha="center", fontsize=8.8)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=8)
    despine_axes(ax, grid_axis="y")


def plot_paired_trajectory_and_shift_panel(
    out_dir: str | Path,
    stem: str,
    subject_df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    title: str,
    y_label: str,
    group_col: str = "group",
    arm_col: str = "treatment_arm",
    x_order: Sequence[str] | None = None,
    shift_col: str | None = None,
    shift_y_label: str | None = None,
    reference_labels: Sequence[str] | None = None,
    stats_df: pd.DataFrame | None = None,
    dpi: int = 300,
) -> list[str]:
    """Render a 2-panel publication figure: (A) Subject trajectories; (B) Phase/group box+strip summary."""
    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if subject_df is None or subject_df.empty or y_col not in subject_df.columns:
        return []

    try:
        with publication_style_context():
            import matplotlib.pyplot as plt

            observed_labels = list(dict.fromkeys(subject_df[x_col].astype(str)))
            if x_order is not None:
                ordered_pref = [str(lab) for lab in x_order]
                labels = [lab for lab in ordered_pref if lab in observed_labels] + [
                    lab for lab in observed_labels if lab not in ordered_pref
                ]
            else:
                labels = observed_labels
            x_map = {lab: idx for idx, lab in enumerate(labels)}

            plot_df, stratum_col, strata = resolve_stratum_column(
                subject_df, group_col=group_col, arm_col=arm_col
            )
            palette = build_cohort_palette(strata)

            # Choose Panel B metric: explicit shift_col -> log2fc if available -> y_col
            panel_b_col = shift_col
            if panel_b_col is None or panel_b_col not in plot_df.columns:
                if (
                    y_col != "firing_rate_hz_log2fc_vs_baseline"
                    and "firing_rate_hz_log2fc_vs_baseline" in plot_df.columns
                    and pd.to_numeric(plot_df["firing_rate_hz_log2fc_vs_baseline"], errors="coerce").notna().any()
                ):
                    panel_b_col = "firing_rate_hz_log2fc_vs_baseline"
                    panel_b_ylabel = shift_y_label or "Firing Rate Shift (log2FC vs Baseline)"
                else:
                    panel_b_col = y_col
                    panel_b_ylabel = shift_y_label or y_label
            else:
                panel_b_ylabel = shift_y_label or y_label

            fig, (ax_a, ax_b) = plt.subplots(
                1,
                2,
                figsize=(max(11.6, 1.55 * len(labels)), 4.5),
                gridspec_kw={"width_ratios": [1.22, 1.0]},
            )

            # Panel A: Subject Trajectories (individual paired lines + median ± IQR ribbon)
            for s_name in strata:
                color = palette[s_name]
                sub = plot_df.loc[plot_df[stratum_col].astype(str) == s_name]
                n_subj = int(sub["inference_unit_id"].nunique()) if "inference_unit_id" in sub.columns else len(sub)
                if "inference_unit_id" in sub.columns:
                    for _, u_grp in sub.groupby("inference_unit_id", sort=False):
                        order_x = np.array([x_map[str(v)] for v in u_grp[x_col]], dtype=int)
                        ys_raw = pd.to_numeric(u_grp[y_col], errors="coerce").to_numpy(float)
                        sort_idx = np.argsort(order_x, kind="mergesort")
                        ax_a.plot(
                            order_x[sort_idx],
                            ys_raw[sort_idx],
                            marker="o",
                            markersize=3.2,
                            alpha=0.28,
                            linewidth=1.0,
                            color=color,
                        )
                gx, meds, q25s, q75s = [], [], [], []
                for lab in labels:
                    vals = (
                        pd.to_numeric(sub.loc[sub[x_col].astype(str) == lab, y_col], errors="coerce")
                        .dropna()
                        .to_numpy(float)
                    )
                    if len(vals):
                        gx.append(x_map[lab])
                        meds.append(float(np.median(vals)))
                        q25s.append(float(np.percentile(vals, 25)))
                        q75s.append(float(np.percentile(vals, 75)))
                if gx:
                    ax_a.plot(
                        gx,
                        meds,
                        marker="s",
                        markersize=5.2,
                        linewidth=2.3,
                        color=color,
                        label=f"{s_name} (n={n_subj})",
                        zorder=4,
                    )
                    if len(gx) > 1 or any(q75 > q25 for q25, q75 in zip(q25s, q75s)):
                        ax_a.fill_between(gx, q25s, q75s, color=color, alpha=0.14, zorder=2)

            if "log2fc" in y_col.lower() or "delta" in y_col.lower():
                ax_a.axhline(0.0, color="#64748B", linestyle=":", linewidth=1.0, zorder=1)
            ax_a.set_xticks(range(len(labels)))
            ax_a.set_xticklabels(labels, rotation=18 if len(labels) > 3 else 0, ha="right" if len(labels) > 3 else "center")
            ax_a.set_ylabel(y_label)
            ax_a.set_title(f"A. {title}", pad=8)
            despine_axes(ax_a, grid_axis="y")

            # Panel B: Non-baseline (or final-phase) distribution box + individual subject strip
            # Prefer explicit baseline/settling roles, including custom labels.
            excluded = set(reference_labels or ())
            non_base_labels = [
                lab for lab in labels
                if lab not in excluded and not str(lab).strip().lower().startswith(
                    ("baseline", "settle", "pre_baseline_settle", "equilibration")
                )
            ]
            target_labels_b = non_base_labels if non_base_labels else labels
            if len(strata) > 1 and len(target_labels_b) >= 2:
                # Grouped multi-phase box+strip: x-axis displays clean phase labels while colors
                # match the shared figure-level stratum legend above — zero tick-label collisions!
                rng_b = np.random.default_rng(42)
                show_phases = target_labels_b
                n_s = len(strata)
                cluster_w = 0.72
                step_w = cluster_w / max(1, n_s)
                box_w = min(0.24, step_w * 0.72)
                offsets = np.linspace(-0.5 * cluster_w + 0.5 * step_w, 0.5 * cluster_w - 0.5 * step_w, n_s)
                valid_series_b, valid_pos_b, valid_cols_b = [], [], []
                for p_i, lab in enumerate(show_phases):
                    for s_i, s_name in enumerate(strata):
                        sub = plot_df.loc[
                            (plot_df[stratum_col].astype(str) == s_name)
                            & (plot_df[x_col].astype(str) == lab)
                        ]
                        vals = pd.to_numeric(sub[panel_b_col], errors="coerce").dropna().to_numpy(float)
                        if len(vals) > 0:
                            valid_series_b.append(vals)
                            valid_pos_b.append(float(p_i) + float(offsets[s_i]))
                            valid_cols_b.append(palette[s_name])
                if valid_series_b:
                    bp = ax_b.boxplot(
                        valid_series_b,
                        positions=valid_pos_b,
                        widths=box_w,
                        patch_artist=True,
                        showfliers=False,
                        medianprops={"color": "#0F172A", "linewidth": 1.6},
                        whiskerprops={"color": "#475569", "linewidth": 0.9},
                        capprops={"color": "#475569", "linewidth": 0.9},
                        boxprops={"linewidth": 0.95},
                    )
                    for patch, col in zip(bp["boxes"], valid_cols_b):
                        patch.set_facecolor(col)
                        patch.set_alpha(0.24)
                        patch.set_edgecolor(col)
                    for pos_v, arr, col in zip(valid_pos_b, valid_series_b, valid_cols_b):
                        jit = rng_b.uniform(-box_w * 0.28, box_w * 0.28, size=len(arr)) if len(arr) > 1 else np.zeros(1)
                        ax_b.scatter(
                            pos_v + jit,
                            arr,
                            color=col,
                            edgecolors="white",
                            linewidths=0.6,
                            s=34,
                            alpha=0.92,
                            zorder=4,
                        )
                for p_i in range(len(show_phases) - 1):
                    ax_b.axvline(p_i + 0.5, color="#CBD5E1", linestyle="--", linewidth=0.8, zorder=0)
                if "log2fc" in panel_b_col.lower() or "delta" in panel_b_col.lower():
                    ax_b.axhline(0.0, color="#64748B", linestyle=":", linewidth=1.1, zorder=1)
                ax_b.set_xlim(-0.55, len(show_phases) - 0.45)
                ax_b.set_xticks(range(len(show_phases)))
                ax_b.set_xticklabels(
                    show_phases,
                    rotation=18 if len(show_phases) > 3 else 0,
                    ha="right" if len(show_phases) > 3 else "center",
                )
                ax_b.set_ylabel(panel_b_ylabel)
                ax_b.set_title("B. Subject Replicate Distributions", pad=8)
                despine_axes(ax_b, grid_axis="y")
            elif len(strata) == 1:
                groups_data_b: list[tuple[str, np.ndarray, str]] = []
                for idx_l, lab in enumerate(target_labels_b):
                    sub = plot_df.loc[plot_df[x_col].astype(str) == lab]
                    vals = pd.to_numeric(sub[panel_b_col], errors="coerce").dropna().to_numpy(float)
                    groups_data_b.append((lab, vals, OKABE_ITO_PALETTE[idx_l % len(OKABE_ITO_PALETTE)]))
                _draw_box_strip(
                    ax_b,
                    groups_data_b,
                    ylabel=panel_b_ylabel,
                    title="B. Phase Distribution (Replicates)",
                    zero_line=("log2fc" in panel_b_col.lower() or "delta" in panel_b_col.lower()),
                )
            else:
                focus_phase = target_labels_b[0]
                groups_data_b = []
                for s_name in strata:
                    sub = plot_df.loc[
                        (plot_df[stratum_col].astype(str) == s_name)
                        & (plot_df[x_col].astype(str) == focus_phase)
                    ]
                    vals = pd.to_numeric(sub[panel_b_col], errors="coerce").dropna().to_numpy(float)
                    groups_data_b.append((s_name, vals, palette[s_name]))
                _draw_box_strip(
                    ax_b,
                    groups_data_b,
                    ylabel=panel_b_ylabel,
                    title=f"B. Stratum Distribution ({focus_phase})",
                    zero_line=("log2fc" in panel_b_col.lower() or "delta" in panel_b_col.lower()),
                )

            # Shared figure-level legend cleanly centered at top (zero overlap with trajectories)
            handles_leg, labels_leg = ax_a.get_legend_handles_labels()
            if handles_leg:
                fig.legend(
                    handles_leg,
                    labels_leg,
                    loc="upper center",
                    bbox_to_anchor=(0.5, 1.03),
                    ncol=min(4, len(handles_leg)),
                    frameon=False,
                    fontsize=8.6,
                )

            # Optional concise statistical summary subtitle from stats_df
            if stats_df is not None and not stats_df.empty and "test_status" in stats_df.columns:
                statuses = sorted(set(stats_df["test_status"].dropna().astype(str)))
                if any("underpowered" in s for s in statuses) and not any(s.startswith("tested_") for s in statuses):
                    fig.text(
                        0.5,
                        -0.02,
                        "Note: Biological replicate count below inferential floor — displaying descriptive medians, IQR, and individual replicates.",
                        ha="center",
                        fontsize=8.2,
                        color="#475569",
                        style="italic",
                    )

            fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.93), w_pad=2.4)
            return save_publication_figure(fig, fig_dir, stem, dpi=dpi)
    except Exception:
        return _minimal_svg_fallback(fig_dir, stem, title)


def plot_raster_and_dual_psth(
    out_dir: str | Path,
    stem: str,
    *,
    recording_id: str,
    trains: dict[str, np.ndarray],
    events_df: pd.DataFrame,
    bad_intervals: pd.DataFrame | None = None,
    pulses: pd.DataFrame | None = None,
    duration_s: float,
    bin_s: float = 10.0,
    max_raster_units: int = 60,
    entity_channels: dict[str, str] | None = None,
    dpi: int = 300,
) -> tuple[list[str], pd.DataFrame]:
    """Render a 3-row aligned Spike Raster + Raw Rate PSTH + Baseline-Normalized log2FC PSTH."""
    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rec_events = events_df.loc[events_df["recording_id"].astype(str) == str(recording_id)].sort_values("start_s").copy()

    clock = ExposureClock(
        str(recording_id),
        float(duration_s),
        bad_intervals=bad_intervals,
        pulses=pulses,
    )
    eff_bin_s = float(max(1.0, min(float(bin_s), max(1.0, float(duration_s) / 4.0))))
    windows = clock.build_sliding_windows(
        0.0,
        float(duration_s),
        window_s=eff_bin_s,
        step_s=eff_bin_s,
        min_valid_fraction=0.25,
        phase="full_recording",
        role="psth",
    )
    if windows.empty or not trains:
        empty_df = pd.DataFrame(
            columns=[
                "representative_recording",
                "bin_index",
                "bin_start_s",
                "bin_stop_s",
                "bin_center_min",
                "phase",
                "median_hz",
                "q25_hz",
                "q75_hz",
                "median_log2fc_vs_baseline",
                "q25_log2fc_vs_baseline",
                "q75_log2fc_vs_baseline",
                "n_estimable_units",
            ]
        )
        return [], empty_df

    measured = clock.measure_spike_trains(
        trains,
        windows,
        entity_column="unit_id",
        window_id_column="window_id",
        entity_channels=entity_channels,
    )
    if "center_s" not in measured.columns:
        measured["center_s"] = 0.5 * (
            pd.to_numeric(measured["start_s"], errors="coerce")
            + pd.to_numeric(measured["stop_s"], errors="coerce")
        )

    # Identify baseline span(s) for sorting raster and computing log2FC
    base_spans: list[tuple[float, float]] = []
    for ev_row in rec_events.itertuples(index=False):
        r_l = str(getattr(ev_row, "role", "") or "").strip().lower()
        p_l = str(getattr(ev_row, "phase", "") or getattr(ev_row, "condition", "") or "").strip().lower()
        if r_l == "baseline" or p_l.startswith("baseline"):
            base_spans.append((float(ev_row.start_s), float(ev_row.stop_s)))
    if not base_spans and not rec_events.empty:
        first_ev = rec_events.iloc[0]
        base_spans.append((float(first_ev["start_s"]), float(first_ev["stop_s"])))

    def _in_spans(t_center: float, spans: list[tuple[float, float]]) -> bool:
        return any(s0 <= t_center < s1 for s0, s1 in spans)

    measured["is_baseline_bin"] = [
        _in_spans(float(c), base_spans) for c in measured["center_s"].to_numpy(float)
    ]
    base_sub = measured.loc[measured["is_baseline_bin"]]
    if base_sub.empty:
        base_sub = measured
    base_by_unit = (
        base_sub.groupby("unit_id", observed=True)["firing_rate_hz"]
        .mean()
        .fillna(0.0)
        .to_dict()
    )
    pseudocount = 0.05
    measured["unit_baseline_hz"] = measured["unit_id"].map(base_by_unit).fillna(0.0)
    measured["log2fc_bin"] = np.log2(
        (pd.to_numeric(measured["firing_rate_hz"], errors="coerce") + pseudocount)
        / (pd.to_numeric(measured["unit_baseline_hz"], errors="coerce") + pseudocount)
    )

    # Map each bin center to its protocol phase label
    def _phase_for_t(t_val: float) -> str:
        for ev_row in rec_events.itertuples(index=False):
            if float(ev_row.start_s) <= t_val < float(ev_row.stop_s):
                return str(getattr(ev_row, "phase", None) or getattr(ev_row, "condition", ""))
        return "other"

    def _q(series: pd.Series, q: float) -> float:
        arr = pd.to_numeric(series, errors="coerce").dropna().to_numpy(float)
        return float(np.percentile(arr, q)) if len(arr) else float("nan")

    bin_rows: list[dict[str, Any]] = []
    for b_idx, (w_id, grp) in enumerate(measured.groupby("window_id", sort=True, observed=True), start=1):
        s0 = float(grp["start_s"].iloc[0])
        s1 = float(grp["stop_s"].iloc[0])
        c_s = float(grp["center_s"].iloc[0])
        rates_v = pd.to_numeric(grp["firing_rate_hz"], errors="coerce").dropna()
        bin_rows.append(
            {
                "representative_recording": str(recording_id),
                "bin_index": b_idx,
                "bin_start_s": s0,
                "bin_stop_s": s1,
                "bin_center_min": c_s / 60.0,
                "phase": _phase_for_t(c_s),
                "median_hz": _q(grp["firing_rate_hz"], 50),
                "q25_hz": _q(grp["firing_rate_hz"], 25),
                "q75_hz": _q(grp["firing_rate_hz"], 75),
                "median_log2fc_vs_baseline": _q(grp["log2fc_bin"], 50),
                "q25_log2fc_vs_baseline": _q(grp["log2fc_bin"], 25),
                "q75_log2fc_vs_baseline": _q(grp["log2fc_bin"], 75),
                "n_estimable_units": int(len(rates_v)),
            }
        )
    psth_df = pd.DataFrame(bin_rows).sort_values("bin_start_s").reset_index(drop=True)

    try:
        with publication_style_context():
            import matplotlib.pyplot as plt

            fig, (ax_r, ax_raw, ax_fc) = plt.subplots(
                3,
                1,
                figsize=(11.4, 7.6),
                sharex=True,
                gridspec_kw={"height_ratios": [1.55, 1.0, 1.0]},
            )
            dur_min = float(duration_s) / 60.0

            # Shade protocol phases across all 3 rows + label top banner on Raster row
            for ax in (ax_r, ax_raw, ax_fc):
                for ev_row in rec_events.itertuples(index=False):
                    ev_s = max(0.0, float(ev_row.start_s)) / 60.0
                    ev_e = min(float(duration_s), float(ev_row.stop_s)) / 60.0
                    if ev_e <= ev_s:
                        continue
                    role_k = str(getattr(ev_row, "role", "") or "").strip().lower()
                    shade = PHASE_SHADING_COLORS.get(role_k, "#F8FAFC")
                    ax.axvspan(ev_s, ev_e, color=shade, alpha=0.55, zorder=0)
                    if ev_s > 0.0:
                        ax.axvline(ev_s, color="#475569", linestyle="--", linewidth=0.9, alpha=0.75, zorder=2)

                # Highlight shared bad intervals as translucent dark-gray bars
                if not clock.excluded_intervals.empty:
                    for b_row in clock.excluded_intervals.itertuples(index=False):
                        bs0 = float(b_row.start_s) / 60.0
                        bs1 = float(b_row.stop_s) / 60.0
                        if bs1 - bs0 >= 0.005:
                            ax.axvspan(bs0, bs1, color="#94A3B8", alpha=0.30, zorder=1)

            # Row 1: Spike raster sorted by baseline firing rate (capped cleanly at max_raster_units)
            ordered_units = sorted(
                trains.keys(),
                key=lambda uid: (-float(base_by_unit.get(uid, 0.0)), str(uid)),
            )
            shown_units = ordered_units[: int(max_raster_units)]
            raster_data = [np.asarray(trains[uid], dtype=float) / 60.0 for uid in shown_units]
            if raster_data:
                raster_artists = ax_r.eventplot(
                    raster_data,
                    lineoffsets=np.arange(1, len(shown_units) + 1),
                    linelengths=0.78,
                    linewidths=0.55,
                    color="#0F172A",
                    alpha=0.78,
                    zorder=3,
                )
                if sum(map(len, raster_data)) > 20_000:
                    for artist in raster_artists:
                        artist.set_rasterized(True)
            ax_r.set_ylim(0.2, max(1.8, len(shown_units) + 0.8))
            ax_r.set_ylabel(f"Curated Units\n(shown {len(shown_units)}/{len(ordered_units)})")
            ax_r.set_title(
                f"A. Curated SUA Spike Raster & Aligned Population PSTH — {recording_id} (bin = {eff_bin_s:g} s)",
                pad=18,
            )
            despine_axes(ax_r, grid_axis=None)

            # Phase header labels above Row 1
            for ev_row in rec_events.itertuples(index=False):
                ev_s = max(0.0, float(ev_row.start_s)) / 60.0
                ev_e = min(float(duration_s), float(ev_row.stop_s)) / 60.0
                if ev_e - ev_s >= 0.04 * max(dur_min, 1e-6):
                    lbl = str(getattr(ev_row, "phase", None) or getattr(ev_row, "condition", ""))
                    ax_r.text(
                        0.5 * (ev_s + ev_e),
                        1.03,
                        lbl,
                        transform=ax_r.get_xaxis_transform(),
                        ha="center",
                        va="bottom",
                        fontsize=8.2,
                        fontweight="bold",
                        color="#1E293B",
                    )

            # Row 2: Raw Population Firing Rate PSTH (Hz)
            t_min = psth_df["bin_center_min"].to_numpy(float)
            med_r = psth_df["median_hz"].to_numpy(float)
            q25_r = psth_df["q25_hz"].to_numpy(float)
            q75_r = psth_df["q75_hz"].to_numpy(float)
            ax_raw.plot(t_min, med_r, color="#0072B2", linewidth=2.0, label="Median unit rate (Hz)", zorder=4)
            ax_raw.fill_between(t_min, q25_r, q75_r, color="#0072B2", alpha=0.18, label="IQR (25th–75th)", zorder=3)
            ax_raw.set_ylabel("Firing Rate (Hz)")
            ax_raw.set_title("B. Mask-Exact Raw Firing Rate PSTH (Median ± IQR across Curated Units)", pad=6)
            despine_axes(ax_raw, grid_axis="y")
            place_smart_legend(ax_raw, outside_threshold=5, fontsize=8.0)

            # Row 3: Baseline-Normalized log2FC PSTH
            med_fc = psth_df["median_log2fc_vs_baseline"].to_numpy(float)
            q25_fc = psth_df["q25_log2fc_vs_baseline"].to_numpy(float)
            q75_fc = psth_df["q75_log2fc_vs_baseline"].to_numpy(float)
            ax_fc.axhline(0.0, color="#64748B", linestyle=":", linewidth=1.0, zorder=2)
            ax_fc.plot(t_min, med_fc, color="#D55E00", linewidth=2.0, label="Median log2FC vs Baseline", zorder=4)
            ax_fc.fill_between(t_min, q25_fc, q75_fc, color="#D55E00", alpha=0.18, label="IQR (25th–75th)", zorder=3)
            ax_fc.set_xlabel("Recording Time (min)")
            ax_fc.set_ylabel("log2FC vs Baseline")
            ax_fc.set_title("C. Baseline-Normalized Population Trajectory (pseudocount = 0.05 Hz)", pad=6)
            ax_fc.set_xlim(0.0, max(dur_min, 0.1))
            despine_axes(ax_fc, grid_axis="y")
            place_smart_legend(ax_fc, outside_threshold=5, fontsize=8.0)

            fig.tight_layout(h_pad=1.35)
            saved = save_publication_figure(fig, fig_dir, stem, dpi=dpi)
            return saved, psth_df
    except Exception:
        return _minimal_svg_fallback(fig_dir, stem, f"Raster & PSTH — {recording_id}"), psth_df


def plot_waveform_and_array_atlas(
    out_dir: str | Path,
    stem: str,
    *,
    waveform_features_df: pd.DataFrame | None,
    template_waveforms_df: pd.DataFrame | None = None,
    channel_qc_df: pd.DataFrame | None = None,
    unit_rates_df: pd.DataFrame | None = None,
    dpi: int = 300,
) -> tuple[list[str], pd.DataFrame]:
    """Render a 3-panel Extracellular Waveform Morphology & HD-MEA Spatial Array Atlas."""
    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    wf = waveform_features_df.copy() if waveform_features_df is not None else pd.DataFrame()
    if wf.empty:
        return [], wf

    # Attach anonymous morphology stratum (never claiming FS/RS or E/I identity!)
    if "trough_to_peak_ms_upsampled" in wf.columns:
        tp = pd.to_numeric(wf["trough_to_peak_ms_upsampled"], errors="coerce")
        valid_tp = tp.dropna()
        split_ms = float(np.median(valid_tp)) if len(valid_tp) >= 4 else 0.45
        wf["morphology_stratum"] = np.where(
            tp.isna(),
            "morphology_unmeasured",
            np.where(tp < split_ms, f"narrow_trough (<{split_ms:.2f} ms)", f"broad_trough (>={split_ms:.2f} ms)"),
        )
    else:
        wf["morphology_stratum"] = "all_curated_units"

    strata = sorted(dict.fromkeys(wf["morphology_stratum"].astype(str)))
    palette = build_cohort_palette(strata)

    try:
        with publication_style_context():
            import matplotlib.pyplot as plt

            fig, (ax_tpl, ax_scat, ax_arr) = plt.subplots(1, 3, figsize=(13.2, 4.35))
            if "recording_id" in wf and wf["recording_id"].nunique() == 1:
                fig.suptitle(f"Recording {wf['recording_id'].iloc[0]} · {len(wf)} curated units")

            # Panel A: Normalized mean ± SD waveform templates by anonymous morphology stratum
            plotted_tpl = False
            if template_waveforms_df is not None and not template_waveforms_df.empty:
                tpl = template_waveforms_df.copy()
                if "normalized_value" in tpl and "amplitude_norm" not in tpl:
                    tpl = tpl.rename(columns={"normalized_value": "amplitude_norm"})
                if "unit_id" in tpl:
                    tpl["unit_id"] = tpl["unit_id"].astype(str)
                    wf["unit_id"] = wf["unit_id"].astype(str)
                # Detect time & amplitude columns across long or wide format
                if {"unit_id", "time_ms", "amplitude_norm"}.issubset(tpl.columns):
                    join_cols = [c for c in ("recording_id", "unit_id") if c in tpl.columns and c in wf.columns]
                    tpl_m = tpl.merge(wf[[*join_cols, "morphology_stratum"]].drop_duplicates(join_cols), on=join_cols, how="inner")
                    for s_name in strata:
                        sub_t = tpl_m.loc[tpl_m["morphology_stratum"] == s_name]
                        if sub_t.empty:
                            continue
                        n_u = int(sub_t[join_cols].drop_duplicates().shape[0])
                        agg_t = (
                            sub_t.groupby("time_ms", observed=True)["amplitude_norm"]
                            .agg(["mean", "std"])
                            .reset_index()
                            .sort_values("time_ms")
                        )
                        xs = agg_t["time_ms"].to_numpy(float)
                        mu = agg_t["mean"].to_numpy(float)
                        sd = agg_t["std"].fillna(0.0).to_numpy(float)
                        c = palette[s_name]
                        ax_tpl.plot(xs, mu, color=c, linewidth=2.1, label=f"{s_name} (n={n_u})")
                        ax_tpl.fill_between(xs, mu - sd, mu + sd, color=c, alpha=0.18)
                        plotted_tpl = True
                elif {"unit_id", "normalized_waveform"}.issubset(tpl.columns):
                    join_cols = [c for c in ("recording_id", "unit_id") if c in tpl.columns and c in wf.columns]
                    tpl_m = tpl.merge(wf[[*join_cols, "morphology_stratum"]].drop_duplicates(join_cols), on=join_cols, how="inner")
                    for s_name in strata:
                        sub_t = tpl_m.loc[tpl_m["morphology_stratum"] == s_name]
                        mats = [np.asarray(v, dtype=float) for v in sub_t["normalized_waveform"] if isinstance(v, (list, tuple, np.ndarray)) and len(v) >= 5]
                        if not mats:
                            continue
                        min_len = min(len(m) for m in mats)
                        arr = np.vstack([m[:min_len] for m in mats])
                        xs = np.linspace(-1.0, 2.0, min_len)
                        mu = np.nanmean(arr, axis=0)
                        sd = np.nanstd(arr, axis=0)
                        c = palette[s_name]
                        ax_tpl.plot(xs, mu, color=c, linewidth=2.1, label=f"{s_name} (n={len(arr)})")
                        ax_tpl.fill_between(xs, mu - sd, mu + sd, color=c, alpha=0.18)
                        plotted_tpl = True
            if not plotted_tpl:
                # Fallback synthetic trough-aligned illustrative histogram of trough-to-peak durations
                if "trough_to_peak_ms_upsampled" in wf.columns:
                    for s_name in strata:
                        vals = pd.to_numeric(
                            wf.loc[wf["morphology_stratum"] == s_name, "trough_to_peak_ms_upsampled"],
                            errors="coerce",
                        ).dropna().to_numpy(float)
                        if len(vals):
                            ax_tpl.hist(
                                vals,
                                bins=min(16, max(5, len(vals) // 2)),
                                color=palette[s_name],
                                alpha=0.55,
                                edgecolor="white",
                                label=f"{s_name} (n={len(vals)})",
                            )
                    ax_tpl.set_xlabel("Trough-to-Peak Duration (ms)")
                    ax_tpl.set_ylabel("Curated Units (count)")
                    ax_tpl.set_title("A. Trough-to-Peak Morphology Distribution", pad=8)
                else:
                    ax_tpl.text(0.5, 0.5, "Template waveforms not exported\nfor this bundle", ha="center", va="center", color="#64748B")
                    ax_tpl.set_title("A. Normalized Extracellular Templates", pad=8)
            else:
                ax_tpl.axhline(0.0, color="#94A3B8", linestyle=":", linewidth=0.9)
                ax_tpl.set_xlabel("Time Relative to Trough (ms)")
                ax_tpl.set_ylabel("Normalized Amplitude (a.u.)")
                ax_tpl.set_title("A. Normalized Mean ± SD Templates", pad=8)
            despine_axes(ax_tpl, grid_axis="y")
            place_smart_legend(ax_tpl, outside_threshold=5, fontsize=7.8)

            # Panel B: Trough-to-Peak vs Half-Width morphology scatter
            if {"trough_to_peak_ms_upsampled", "negative_half_width_ms_upsampled"}.issubset(wf.columns):
                for s_name in strata:
                    sub = wf.loc[wf["morphology_stratum"] == s_name]
                    x_v = pd.to_numeric(sub["trough_to_peak_ms_upsampled"], errors="coerce")
                    y_v = pd.to_numeric(sub["negative_half_width_ms_upsampled"], errors="coerce")
                    m = x_v.notna() & y_v.notna()
                    if m.any():
                        ax_scat.scatter(
                            x_v.loc[m],
                            y_v.loc[m],
                            color=palette[s_name],
                            edgecolors="white",
                            linewidths=0.6,
                            s=40,
                            alpha=0.86,
                            label=f"{s_name} (n={int(m.sum())})",
                        )
                ax_scat.set_xlabel("Trough-to-Peak Duration (ms)")
                ax_scat.set_ylabel("Negative Half-Width (ms)")
                ax_scat.set_title("B. Anonymous Waveform Morphology Space", pad=8)
                place_smart_legend(ax_scat, outside_threshold=5, fontsize=7.8)
            else:
                ax_scat.text(0.5, 0.5, "Upsampled waveform metrics unavailable", ha="center", va="center", color="#64748B")
                ax_scat.set_title("B. Anonymous Waveform Morphology Space", pad=8)
            despine_axes(ax_scat, grid_axis="both")

            # Panel C: HD-MEA Spatial Electrode & Unit Activity Map
            if channel_qc_df is not None and not channel_qc_df.empty and {"x_um", "y_um"}.issubset(channel_qc_df.columns):
                is_g = channel_qc_df["is_good"].astype(bool) if "is_good" in channel_qc_df.columns else pd.Series(True, index=channel_qc_df.index)
                good_c = channel_qc_df.loc[is_g]
                bad_c = channel_qc_df.loc[~is_g]
                if not good_c.empty:
                    ax_arr.scatter(good_c["x_um"], good_c["y_um"], s=9, color="#CBD5E1", alpha=0.65, label="Good electrodes", zorder=1)
                if not bad_c.empty:
                    ax_arr.scatter(bad_c["x_um"], bad_c["y_um"], s=14, marker="x", color="#94A3B8", alpha=0.6, label="Demoted electrodes", zorder=1)

            x_col_u = "unit_x_um" if "unit_x_um" in wf.columns else ("x_um" if "x_um" in wf.columns else None)
            y_col_u = "unit_y_um" if "unit_y_um" in wf.columns else ("y_um" if "y_um" in wf.columns else None)
            if x_col_u and y_col_u:
                map_df = wf.copy()
                if unit_rates_df is not None and not unit_rates_df.empty and "firing_rate_hz" in unit_rates_df.columns:
                    j_cols = [c for c in ("recording_id", "unit_id") if c in map_df.columns and c in unit_rates_df.columns]
                    if j_cols:
                        u_med = (
                            unit_rates_df.groupby(j_cols, observed=True)["firing_rate_hz"]
                            .mean()
                            .rename("_mean_rate_hz")
                            .reset_index()
                        )
                        map_df = map_df.merge(u_med, on=j_cols, how="left")
                rate_vals = pd.to_numeric(map_df.get("_mean_rate_hz", pd.Series(np.nan, index=map_df.index)), errors="coerce")
                finite = np.isfinite(rate_vals)
                if not finite.all():
                    ax_arr.scatter(map_df.loc[~finite, x_col_u], map_df.loc[~finite, y_col_u],
                                   marker="x", c="#64748b", label="Rate unavailable")
                map_df, rate_vals = map_df.loc[finite], rate_vals[finite]
                sizes = np.clip(28.0 + 18.0 * np.log1p(np.maximum(rate_vals.to_numpy(float), 0.0)), 26.0, 140.0)
                sc = ax_arr.scatter(
                    pd.to_numeric(map_df[x_col_u], errors="coerce"),
                    pd.to_numeric(map_df[y_col_u], errors="coerce"),
                    c=rate_vals,
                    s=sizes,
                    cmap="viridis",
                    edgecolors="#0F172A",
                    linewidths=0.5,
                    alpha=0.90,
                    zorder=3,
                )
                if len(rate_vals):
                    cbar = fig.colorbar(sc, ax=ax_arr, fraction=0.046, pad=0.04)
                    cbar.set_label("Mean Firing Rate (Hz)", fontsize=8.5)
                if not finite.all():
                    place_smart_legend(ax_arr)
                ax_arr.set_xlabel("Array X (µm)")
                ax_arr.set_ylabel("Array Y (µm)")
                ax_arr.set_aspect("equal", adjustable="datalim")
                ax_arr.set_title("C. Spatial Array Electrode & SUA Map", pad=8)
            else:
                ax_arr.text(0.5, 0.5, "Unit spatial coordinates unavailable", ha="center", va="center", color="#64748B")
                ax_arr.set_title("C. Spatial Array Electrode & SUA Map", pad=8)
            despine_axes(ax_arr, grid_axis="both")

            fig.text(
                0.5,
                -0.025,
                "Claim boundary: Waveform strata represent anonymous extracellular morphology only (not FS/RS, E/I, or transmitter identity).",
                ha="center",
                fontsize=8.0,
                color="#475569",
                style="italic",
            )
            fig.tight_layout(w_pad=2.0)
            saved = save_publication_figure(fig, fig_dir, stem, dpi=dpi)
            return saved, wf
    except Exception:
        return _minimal_svg_fallback(fig_dir, stem, "Waveform & Array Atlas"), wf


def plot_unified_group_comparison_grid(
    out_dir: str | Path,
    stem: str,
    subject_df: pd.DataFrame,
    *,
    endpoints: Sequence[tuple[str, str]] | None = None,
    group_col: str = "group",
    arm_col: str = "treatment_arm",
    x_order: Sequence[str] | None = None,
    methodology_summary: str = "",
    primary_shift: str = "firing_rate_hz_log2fc_vs_baseline",
    dpi: int = 300,
) -> list[str]:
    """Render a 2x2 multi-endpoint publication comparison dashboard with locked group colors."""
    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if subject_df is None or subject_df.empty:
        return []

    default_eps = [
        ("firing_rate_hz", "Subject Firing Rate (Hz)"),
        ("burst_rate_per_min", "Burst Rate (bursts/min)"),
        ("mean_sttc", "Pairwise Synchrony (STTC)"),
        ("active_entity_fraction", "Active Curated Unit Fraction"),
        ("network_bursts_per_min", "Network Burst Rate (/min)"),
    ]
    if primary_shift != "firing_rate_hz":
        shift_label = "Firing Rate Shift (log2FC)" if "log2fc" in primary_shift else "Firing Rate Change (Hz)"
        default_eps.insert(1, (primary_shift, shift_label))
    chosen_eps = [
        (col, lbl)
        for col, lbl in (endpoints if endpoints is not None else default_eps)
        if col in subject_df.columns and pd.to_numeric(subject_df[col], errors="coerce").notna().any()
    ][:4]
    if not chosen_eps:
        return []

    try:
        with publication_style_context():
            import matplotlib.pyplot as plt

            plot_df, stratum_col, strata = resolve_stratum_column(
                subject_df, group_col=group_col, arm_col=arm_col
            )
            palette = build_cohort_palette(strata)
            observed_labels = list(dict.fromkeys(plot_df["analysis_label"].astype(str)))
            if x_order is not None:
                pref = [str(x) for x in x_order]
                labels = [x for x in pref if x in observed_labels] + [x for x in observed_labels if x not in pref]
            else:
                labels = observed_labels
            x_map = {lab: idx for idx, lab in enumerate(labels)}

            n_panels = len(chosen_eps)
            nrows = 1 if n_panels <= 2 else 2
            ncols = 1 if n_panels == 1 else 2
            fig, axes = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 4.15 * nrows), squeeze=False)
            flat_axes = [ax for row in axes for ax in row]
            panel_letters = ("A", "B", "C", "D")

            for p_idx, (ep_col, ep_lbl) in enumerate(chosen_eps):
                ax = flat_axes[p_idx]
                for s_name in strata:
                    color = palette[s_name]
                    sub = plot_df.loc[plot_df[stratum_col].astype(str) == s_name]
                    n_subj = int(sub["inference_unit_id"].nunique())
                    for _, u_grp in sub.groupby("inference_unit_id", sort=False):
                        xs = np.array([x_map[str(v)] for v in u_grp["analysis_label"]], dtype=int)
                        ys = pd.to_numeric(u_grp[ep_col], errors="coerce").to_numpy(float)
                        ord_i = np.argsort(xs, kind="mergesort")
                        ax.plot(xs[ord_i], ys[ord_i], marker="o", markersize=3.0, alpha=0.25, linewidth=1.0, color=color)
                    gx, meds, q25s, q75s = [], [], [], []
                    for lab in labels:
                        vals = pd.to_numeric(sub.loc[sub["analysis_label"].astype(str) == lab, ep_col], errors="coerce").dropna().to_numpy(float)
                        if len(vals):
                            gx.append(x_map[lab])
                            meds.append(float(np.median(vals)))
                            q25s.append(float(np.percentile(vals, 25)))
                            q75s.append(float(np.percentile(vals, 75)))
                    if gx:
                        ax.plot(gx, meds, marker="s", markersize=5.0, linewidth=2.2, color=color, label=f"{s_name} (n={n_subj})", zorder=4)
                        ax.fill_between(gx, q25s, q75s, color=color, alpha=0.14, zorder=2)

                if "log2fc" in ep_col.lower() or "delta" in ep_col.lower():
                    ax.axhline(0.0, color="#64748B", linestyle=":", linewidth=1.0, zorder=1)
                ax.set_xticks(range(len(labels)))
                ax.set_xticklabels(labels, rotation=18 if len(labels) > 3 else 0, ha="right" if len(labels) > 3 else "center")
                ax.set_ylabel(ep_lbl)
                ax.set_title(f"{panel_letters[p_idx]}. {ep_lbl}", pad=8)
                despine_axes(ax, grid_axis="y")

            # Hide any unused subplot slots
            for unused_ax in flat_axes[n_panels:]:
                unused_ax.set_visible(False)

            # Single shared figure legend at top so all 4 panels stay uncluttered
            handles, leg_labels = flat_axes[0].get_legend_handles_labels()
            if handles:
                fig.legend(
                    handles,
                    leg_labels,
                    loc="upper center",
                    bbox_to_anchor=(0.5, 1.03),
                    ncol=min(4, max(1, len(handles))),
                    frameon=False,
                    fontsize=8.8,
                )
            if methodology_summary:
                fig.text(
                    0.5,
                    -0.02,
                    methodology_summary,
                    ha="center",
                    fontsize=8.1,
                    color="#475569",
                    style="italic",
                )
            fig.tight_layout(rect=(0.0, 0.01, 1.0, 0.95), h_pad=2.0, w_pad=2.0)
            return save_publication_figure(fig, fig_dir, stem, dpi=dpi)
    except Exception:
        return _minimal_svg_fallback(fig_dir, stem, "Unified Cohort Comparison Dashboard")


__all__ = [
    "OKABE_ITO_PALETTE",
    "PHASE_SHADING_COLORS",
    "build_cohort_palette",
    "despine_axes",
    "place_smart_legend",
    "plot_paired_trajectory_and_shift_panel",
    "plot_raster_and_dual_psth",
    "plot_unified_group_comparison_grid",
    "plot_waveform_and_array_atlas",
    "publication_style_context",
    "resolve_stratum_column",
    "save_publication_figure",
]
