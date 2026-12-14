#!/usr/bin/env python3
"""Render the AxonFlow (v2.0.8) stage flowchart used by the learning manual.

The stage list and the default/opt-in split are read from the pipeline driver
itself, so the figure cannot drift away from the code it documents.

    python docs/assets/render_pipeline_flowchart.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

def _register_cjk_font() -> str | None:
    """Register a CJK face that also carries Latin, and return its family name.

    Labels mix Chinese with stage names like ``sort-prepared``; matplotlib
    resolves one font per string, so a CJK-only fallback would render the Latin
    half as boxes. The Noto CJK collections are usually invisible to
    matplotlib's scan, so add the file explicitly.
    """
    from matplotlib import font_manager

    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    ]
    for path in candidates:
        if not Path(path).exists():
            continue
        try:
            font_manager.fontManager.addfont(path)
            return font_manager.FontProperties(fname=path).get_name()
        except Exception:
            continue
    return None


_CJK_FAMILY = _register_cjk_font()
if _CJK_FAMILY:
    matplotlib.rcParams["font.sans-serif"] = [_CJK_FAMILY, "DejaVu Sans"]
    matplotlib.rcParams["font.monospace"] = [_CJK_FAMILY, "DejaVu Sans Mono"]
matplotlib.rcParams["axes.unicode_minus"] = False

DOCS_ASSETS = Path(__file__).resolve().parent
REPO = DOCS_ASSETS.parents[1]
DRIVER = REPO / "src" / "maxone_mea" / "bundled_workflows" / "run_mea_pipeline.py"

INK = "#1B2429"
MUTED = "#5C6E77"
TEAL = "#0E7C86"
AMBER = "#A0641A"
LIGHT = "#E6F2F3"
SAND = "#FAF6EF"

HUMAN = "#C2571A"
HUMAN_FILL = "#FDF1E7"

# Hand-placed grid: the default workflow is the vertical spine at x = 0, side
# branches hang off it, and every arrow joins two neighbouring rows so no line
# runs through a box. (column, row); rows grow downward.
POSITIONS: dict[str, tuple[float, float]] = {
    "qc": (0, 0),
    "scan-artifacts": (0, 1),
    "lfp": (-6, 1),
    "lfp-pac": (-6, 2),
    "vendor-mua": (-3, 2),
    "drift-audit": (-3, 3),
    "prepare": (0, 2),
    "sort-prepared": (0, 3),
    "sort-comparisons": (3, 3),
    "compare-sorters": (6, 3),
    "postprocess": (0, 4),
    "array-waveform-map": (-6, 4),
    "export-waveform-review": (-3, 5),
    "unit-features": (0, 5),
    "cluster-waveforms-group": (3, 5),
    "network": (-3, 6),
    "cluster-baseline-activity": (0, 6),
    "cluster-hierarchical-taxonomy": (3, 6),
    "sua-detailed": (6, 6),
    "spike-field": (-6, 6),
    "phenotype-signatures": (-3, 7),
    "sua-cluster-downstream": (0, 7),
    "summary-figures": (-6, 7),
}

# The one or two inputs that define each stage. Secondary inputs (QC tables and
# artifact masks reach almost every stage) are listed in docs/parts/part8_appendix.md
# and enforced by STAGE_PRODUCERS in the driver; drawing them all hides the flow.
EDGES = [
    ("qc", "scan-artifacts"),
    ("scan-artifacts", "lfp"),
    ("scan-artifacts", "lfp-pac"),
    ("scan-artifacts", "vendor-mua"),
    ("scan-artifacts", "drift-audit"),
    ("vendor-mua", "drift-audit"),
    ("scan-artifacts", "prepare"),
    ("prepare", "sort-prepared"),
    ("prepare", "sort-comparisons"),
    ("sort-comparisons", "compare-sorters"),
    ("sort-prepared", "postprocess"),
    ("vendor-mua", "array-waveform-map"),
    ("postprocess", "export-waveform-review"),
    ("export-waveform-review", "unit-features"),
    ("unit-features", "spike-field"),
    ("postprocess", "cluster-waveforms-group"),
    ("unit-features", "cluster-baseline-activity"),
    ("unit-features", "network"),
    ("unit-features", "cluster-hierarchical-taxonomy"),
    ("cluster-waveforms-group", "cluster-hierarchical-taxonomy"),
    ("cluster-waveforms-group", "sua-detailed"),
    ("network", "phenotype-signatures"),
    ("cluster-baseline-activity", "sua-cluster-downstream"),
    ("network", "sua-cluster-downstream"),
    ("cluster-hierarchical-taxonomy", "sua-cluster-downstream"),
    ("network", "summary-figures"),
]
# The step a person performs by hand (review page -> apply-waveform-curation).
HUMAN_STAGES = {"export-waveform-review"}


def load_driver_stages() -> tuple[tuple[str, ...], set[str]]:
    """Read STAGE_ORDER and the opt-in set straight from the driver module."""
    package_src = REPO / "src"
    if str(package_src) not in sys.path:
        sys.path.insert(0, str(package_src))
    spec = importlib.util.spec_from_file_location("_mea_driver", DRIVER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    order = tuple(module.STAGE_ORDER)
    optional = set(order) - set(module.DEFAULT_STAGES)
    return order, optional


def render() -> None:
    order, optional = load_driver_stages()
    missing = [stage for stage in order if stage not in POSITIONS]
    if missing:
        raise SystemExit(
            f"Stage(s) {missing} exist in the driver but are not placed; "
            "update POSITIONS in this renderer."
        )

    box_w, box_h = 2.66, 0.58
    row_gap = 1.25
    positions = {stage: (x, -row * row_gap) for stage, (x, row) in POSITIONS.items()}

    figure, axis = plt.subplots(figsize=(13.2, 9.2))
    for source, target in EDGES:
        x0, y0 = positions[source]
        x1, y1 = positions[target]
        if y0 == y1:  # same row: leave from the side
            direction = 1 if x1 > x0 else -1
            start = (x0 + direction * box_w / 2, y0)
            end = (x1 - direction * (box_w / 2 + 0.05), y1)
        else:
            start = (x0, y0 - box_h / 2)
            start = (x0, y0 - box_h / 2 - 0.05)
            end = (x1, y1 + box_h / 2 + 0.05)
        dashed = target in optional or source in optional
        axis.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>,head_width=2.6,head_length=5.0",
                linewidth=1.15,
                linestyle=(0, (4, 3)) if dashed else "solid",
                color=AMBER if dashed else TEAL,
                shrinkA=0,
                shrinkB=0,
                zorder=2,
            )
        )

    for stage, (x, y) in positions.items():
        is_optional = stage in optional
        is_human = stage in HUMAN_STAGES
        edge = HUMAN if is_human else AMBER if is_optional else TEAL
        axis.add_patch(
            FancyBboxPatch(
                (x - box_w / 2, y - box_h / 2),
                box_w,
                box_h,
                boxstyle="round,pad=0.03,rounding_size=0.12",
                linewidth=1.5,
                linestyle=(0, (4, 3)) if is_optional and not is_human else "solid",
                edgecolor=edge,
                facecolor=HUMAN_FILL if is_human else "#FFFFFF" if is_optional else LIGHT,
                zorder=3,
            )
        )
        axis.text(x, y, stage, ha="center", va="center", fontsize=9.2,
                  color=INK, zorder=4)

    review_x, review_y = positions["export-waveform-review"]
    axis.text(
        review_x - box_w / 2 - 0.12, review_y - 0.02,
        "Human Review (Mandatory)\nPass by default; click to delete",
        ha="right", va="center", fontsize=8.4, color=HUMAN, linespacing=1.35,
    )

    handles = [
        FancyBboxPatch((0, 0), 1, 1, edgecolor=TEAL, facecolor=LIGHT, linewidth=1.5),
        FancyBboxPatch((0, 0), 1, 1, edgecolor=AMBER, facecolor="#FFFFFF", linewidth=1.5,
                       linestyle=(0, (4, 3))),
        FancyBboxPatch((0, 0), 1, 1, edgecolor=HUMAN, facecolor=HUMAN_FILL, linewidth=1.5),
    ]
    axis.legend(
        handles, ["Default stage", "Opt-in stage", "Human review (mandatory)"],
        loc="upper right", frameon=False, fontsize=9.6, handlelength=2.2, handleheight=1.1,
    )
    axis.set_title("AxonFlow Pipeline Stage Dependencies", fontsize=13, color=INK, pad=10, loc="left")
    axis.text(
        -7.45, -7 * row_gap - 0.85,
        "Only primary stage-determining inputs are drawn; channel QC tables and artifact masks enter nearly every stage.\n"
        "lfp / lfp-pac / spike-field run exclusively on recordings passing the hardware LFP eligibility gate. "
        "See STAGE_PRODUCERS in the driver for complete dependencies.",
        ha="left", va="top", fontsize=8.4, color=MUTED,
    )
    axis.set_xlim(-7.6, 7.6)
    axis.set_ylim(-7 * row_gap - 1.25, 0.75)
    axis.axis("off")
    figure.tight_layout()
    for suffix in ("png", "svg", "pdf"):
        figure.savefig(DOCS_ASSETS / f"pipeline_flowchart.{suffix}", dpi=220,
                       bbox_inches="tight")
    plt.close(figure)
    print(f"Wrote pipeline_flowchart.{{png,svg,pdf}} for {len(order)} stages "
          f"({len(optional)} opt-in)")


if __name__ == "__main__":
    render()
