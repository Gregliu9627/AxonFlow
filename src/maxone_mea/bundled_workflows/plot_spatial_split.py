#!/usr/bin/env python3
"""Plot ActivityScan, routed electrodes, and curated SUA around a slice boundary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from maxone_mea.spatial_split import ElectrodeBoundary


# Editable SVG text and consistent sans-serif typography.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.size"] = 7
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["legend.frameon"] = False


LEFT = "#3775BA"
RIGHT = "#E28E2C"
BOUNDARY = "#B64342"
NEUTRAL = "#CFCECE"
NEUTRAL_DARK = "#606060"
ARRAY_EDGE = "#A8A8A8"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activity-metrics", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-electrode", type=int, required=True)
    parser.add_argument("--bottom-electrode", type=int, required=True)
    return parser.parse_args()


def array_extent_um(boundary: ElectrodeBoundary) -> tuple[float, float]:
    x_max = (boundary.n_columns - 1) * boundary.pitch_um
    y_max = (boundary.n_rows - 1) * boundary.pitch_um
    return x_max, y_max


def boundary_endpoints_um(boundary: ElectrodeBoundary) -> tuple[float, float]:
    top_x = boundary.top_column * boundary.pitch_um
    bottom_x = boundary.bottom_column * boundary.pitch_um
    return top_x, bottom_x


def prepare_activityscan(
    activity_metrics: Path, boundary: ElectrodeBoundary
) -> pd.DataFrame:
    activity = pd.read_hdf(activity_metrics, "/electrode_metrics").rename(
        columns={
            "electrodeNo": "electrode_id",
            "x": "x_um",
            "y": "y_um",
            "elecFiringRate": "firing_rate_hz",
            "isActive": "is_active",
        }
    )
    activity["electrode_id"] = activity["electrode_id"].astype(int)
    activity["x_um"] = pd.to_numeric(activity["x_um"], errors="coerce")
    activity["y_um"] = pd.to_numeric(activity["y_um"], errors="coerce")
    finite_xy = activity["x_um"].notna() & activity["y_um"].notna()
    activity["boundary_x_um"] = np.where(
        finite_xy, boundary.x_at_y_um(activity["y_um"].fillna(0.0)), np.nan
    )
    activity["signed_x_distance_um"] = activity["x_um"] - activity["boundary_x_um"]
    activity["slice_side"] = np.where(
        ~finite_xy,
        "unknown",
        np.where(activity["signed_x_distance_um"] < 0, "left", "right"),
    )
    return activity


def setup_spatial_axis(
    ax: plt.Axes, title: str, boundary: ElectrodeBoundary
) -> None:
    x_max, y_max = array_extent_um(boundary)
    top_x, bottom_x = boundary_endpoints_um(boundary)
    ax.add_patch(
        Rectangle(
            (0, 0),
            x_max,
            y_max,
            facecolor="none",
            edgecolor=ARRAY_EDGE,
            linewidth=0.7,
            zorder=0,
        )
    )
    ax.plot(
        [top_x, bottom_x],
        [0, y_max],
        color=BOUNDARY,
        linewidth=1.5,
        linestyle=(0, (4, 2)),
        zorder=6,
    )
    ax.set_xlim(-75, x_max + 75)
    ax.set_ylim(y_max + 75, -75)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, loc="left", fontsize=8, fontweight="bold", pad=4)
    ax.set_xlabel("Array x (µm)")
    ax.set_ylabel("Array y (µm; top → bottom)")
    ax.set_xticks([0, 1000, 2000, 3000, x_max])
    ax.set_yticks([0, 500, 1000, 1500, y_max])
    ax.tick_params(length=2.5, width=0.7, labelsize=6)


def add_side_labels(ax: plt.Axes, boundary: ElectrodeBoundary) -> None:
    x_max, y_max = array_extent_um(boundary)
    top_x, bottom_x = boundary_endpoints_um(boundary)
    left_x = max(140.0, 0.5 * min(top_x, bottom_x))
    right_x = min(x_max - 140.0, 0.5 * (max(top_x, bottom_x) + x_max))
    label_y = 0.09 * y_max
    ax.text(
        left_x,
        label_y,
        "LEFT SLICE",
        color=LEFT,
        fontsize=8,
        fontweight="bold",
        ha="center",
    )
    ax.text(
        right_x,
        label_y,
        "RIGHT SLICE",
        color=RIGHT,
        fontsize=8,
        fontweight="bold",
        ha="center",
    )


def add_boundary_labels(
    ax: plt.Axes, boundary: ElectrodeBoundary, show_endpoints: bool = False
) -> None:
    x_max, y_max = array_extent_um(boundary)
    top_x, bottom_x = boundary_endpoints_um(boundary)
    mid_y = 0.5 * y_max
    mid_x = float(boundary.x_at_y_um(mid_y))
    dx = bottom_x - top_x
    rot_deg = float(np.clip(-np.degrees(np.arctan2(dx, max(y_max, 1.0))), -35.0, 35.0))
    place_right = (x_max - mid_x) >= mid_x
    ax.text(
        mid_x + (55.0 if place_right else -55.0),
        mid_y,
        f"{boundary.top_electrode} → {boundary.bottom_electrode} boundary",
        color=BOUNDARY,
        fontsize=6.5,
        rotation=rot_deg,
        rotation_mode="anchor",
        ha="left" if place_right else "right",
        va="bottom",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1},
        zorder=8,
    )
    if show_endpoints:
        ax.scatter(
            [top_x, bottom_x],
            [0, y_max],
            s=22,
            facecolor="white",
            edgecolor=BOUNDARY,
            linewidth=1,
            zorder=9,
        )
        ax.annotate(
            str(boundary.top_electrode),
            (top_x, 0),
            xytext=(-7, 8),
            textcoords="offset points",
            color=BOUNDARY,
            fontsize=6.5,
            fontweight="bold",
            ha="right",
        )
        ax.annotate(
            str(boundary.bottom_electrode),
            (bottom_x, y_max),
            xytext=(7, -8),
            textcoords="offset points",
            color=BOUNDARY,
            fontsize=6.5,
            fontweight="bold",
            ha="left",
        )


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.075,
        1.025,
        label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def main() -> int:
    args = parse_args()
    boundary = ElectrodeBoundary(args.top_electrode, args.bottom_electrode)
    manifest_path = args.split_dir / "run_manifest.json"
    if manifest_path.is_file():
        split_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        saved_boundary = (
            split_manifest.get("boundary")
            or (split_manifest.get("extra") or {}).get("boundary")
            or {}
        )
        saved_top = saved_boundary.get("top_electrode")
        saved_bottom = saved_boundary.get("bottom_electrode")
        if (saved_top is not None and int(saved_top) != int(args.top_electrode)) or (
            saved_bottom is not None and int(saved_bottom) != int(args.bottom_electrode)
        ):
            raise SystemExit(
                f"CLI boundary ({args.top_electrode} -> {args.bottom_electrode}) does not match "
                f"{manifest_path} boundary ({saved_top} -> {saved_bottom})."
            )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    activity = prepare_activityscan(args.activity_metrics, boundary)
    channels = pd.read_csv(args.split_dir / "channel_slice_map.csv")
    units = pd.read_csv(args.split_dir / "unit_slice_map.csv")
    curated_mask = units["quality_tier"].isin(["SUA_strict", "SUA_lenient"])
    if "quality_tier_enhanced" in units.columns:
        curated_mask |= units["quality_tier_enhanced"].isin(["SUA_strict", "SUA_lenient"])
    curated = units.loc[curated_mask].copy()

    # Source data for the hero spatial panel.
    activity.to_csv(args.output_dir / "activityscan_spatial_source_data.csv", index=False)

    fig = plt.figure(figsize=(7.20, 4.35), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.34, 1.0], height_ratios=[1, 1])
    ax_a = fig.add_subplot(grid[:, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 1])

    # a: ActivityScan is the closest available functional proxy for tissue placement.
    setup_spatial_axis(ax_a, "ActivityScan functional footprint", boundary)
    ax_a.scatter(
        activity["x_um"],
        activity["y_um"],
        s=2.0,
        color=NEUTRAL,
        alpha=0.22,
        linewidths=0,
        rasterized=False,
        zorder=1,
    )
    active = activity.loc[activity["is_active"] == 1]
    for side, color in [("left", LEFT), ("right", RIGHT)]:
        current = active.loc[active["slice_side"] == side]
        sizes = 5.5 + 6.0 * np.sqrt(current["firing_rate_hz"].clip(lower=0).fillna(0))
        ax_a.scatter(
            current["x_um"],
            current["y_um"],
            s=sizes,
            color=color,
            alpha=0.82,
            edgecolors="white",
            linewidths=0.15,
            zorder=4,
        )
    add_side_labels(ax_a, boundary)
    add_boundary_labels(ax_a, boundary, show_endpoints=True)
    add_panel_label(ax_a, "a")
    n_active = int((activity["is_active"] == 1).sum())
    n_scanned = int(len(activity))
    ax_a.text(
        0.02,
        0.02,
        f"{n_active:,} active / {n_scanned:,} scanned electrodes\nPoint size ∝ firing rate",
        transform=ax_a.transAxes,
        fontsize=6.3,
        color=NEUTRAL_DARK,
        ha="left",
        va="bottom",
        bbox={"facecolor": "white", "edgecolor": NEUTRAL, "alpha": 0.9, "pad": 2},
        zorder=10,
    )

    # b: final routed electrode coverage.
    setup_spatial_axis(ax_b, "Final routed electrodes", boundary)
    for side, color in [("left", LEFT), ("right", RIGHT)]:
        current = channels.loc[channels["slice_side"] == side]
        ax_b.scatter(
            current["x_um"],
            current["y_um"],
            s=7,
            color=color,
            alpha=0.80,
            linewidths=0,
            zorder=3,
        )
    bad = channels.loc[~channels["is_good"].fillna(False).astype(bool)]
    ax_b.scatter(
        bad["x_um"],
        bad["y_um"],
        marker="x",
        s=22,
        color=BOUNDARY,
        linewidths=1.1,
        zorder=7,
    )
    add_boundary_labels(ax_b, boundary)
    add_panel_label(ax_b, "b")
    routed_lines = []
    for side in ("left", "right"):
        side_channels = channels.loc[channels["slice_side"] == side]
        n_routed = int(len(side_channels))
        n_qc_pass = int(side_channels["is_good"].fillna(False).astype(bool).sum())
        routed_lines.append(f"{side}: {n_routed} routed ({n_qc_pass} QC pass)")
    ax_b.text(
        0.02,
        0.02,
        "\n".join(routed_lines),
        transform=ax_b.transAxes,
        fontsize=5.8,
        color=NEUTRAL_DARK,
        ha="left",
        va="bottom",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.5},
        zorder=10,
    )

    # c: spatial validation from curated sorted units.
    setup_spatial_axis(ax_c, "Curated SUA locations", boundary)
    for side, color in [("left", LEFT), ("right", RIGHT)]:
        current = curated.loc[curated["slice_side"] == side]
        strict = current["quality_tier"] == "SUA_strict"
        ax_c.scatter(
            current.loc[~strict, "unit_x_um"],
            current.loc[~strict, "unit_y_um"],
            s=7,
            color=color,
            alpha=0.48,
            linewidths=0,
            zorder=2,
        )
        ax_c.scatter(
            current.loc[strict, "unit_x_um"],
            current.loc[strict, "unit_y_um"],
            s=12,
            facecolor=color,
            edgecolor="#272727",
            linewidth=0.25,
            alpha=0.90,
            zorder=4,
        )
    add_boundary_labels(ax_c, boundary)
    add_panel_label(ax_c, "c")
    curated_lines = []
    for side in ("left", "right"):
        n_curated = int((curated["slice_side"] == side).sum())
        curated_lines.append(f"{side}: {n_curated} curated SUA")
    ax_c.text(
        0.02,
        0.02,
        "\n".join(curated_lines),
        transform=ax_c.transAxes,
        fontsize=5.8,
        color=NEUTRAL_DARK,
        ha="left",
        va="bottom",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 1.5},
        zorder=10,
    )

    for ax in (ax_b, ax_c):
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(labelsize=5.2)

    handles = [
        Line2D([0], [0], marker="o", linestyle="none", color=LEFT, markersize=4, label="Left of boundary"),
        Line2D([0], [0], marker="o", linestyle="none", color=RIGHT, markersize=4, label="Right of boundary"),
        Line2D([0], [0], color=BOUNDARY, linewidth=1.4, linestyle=(0, (4, 2)), label="User-defined boundary"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.015),
        ncol=3,
        fontsize=6.4,
        handlelength=2.4,
        columnspacing=1.8,
    )
    fig.suptitle(
        "Spatial validation of the two-slice split",
        fontsize=10,
        fontweight="bold",
        y=1.025,
    )
    fig.text(
        0.5,
        -0.055,
        "ActivityScan and routed electrodes are functional/electrode coverage proxies, not a photograph of the tissue edge. Array origin is shown at the upper left.",
        ha="center",
        va="top",
        fontsize=5.8,
        color=NEUTRAL_DARK,
    )

    base = args.output_dir / "spatial_split_validation"
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(
        base.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.04,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)
    print(base)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
