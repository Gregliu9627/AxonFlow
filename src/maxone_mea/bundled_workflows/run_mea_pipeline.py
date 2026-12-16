#!/usr/bin/env python3
"""Plan or execute the MEA workflow from reviewed metadata tables.

Every directory is resolved through ``maxone_mea.paths``. Before anything
runs, the driver refuses an output root written by the earlier flat layout and
checks that no selected stage would consume an upstream result that is out of
date (see ``upstream_problems``).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from maxone_mea import __version__
from maxone_mea.config import bundled_config_path, load_config, resolve_config_path
from maxone_mea.contracts import read_table, validate_analysis_contracts
from maxone_mea.paths import (
    AUTOMATIC_METRICS_NAME,
    CURATED_METRICS_NAME,
    ProjectLayout,
    require_current_layout,
    run_manifest_path,
    run_provenance_path,
    safe_name,
    stage_dir,
)
from maxone_mea.provenance import (
    full_sha256,
    input_fingerprint,
    pipeline_git_commit,
    read_run_manifest,
    stale_manifest_config,
    stale_manifest_inputs,
)


WORKFLOW_DIR = Path(__file__).resolve().parent

STAGE_ORDER = (
    "qc",
    "scan-artifacts",
    "vendor-mua",
    "drift-audit",
    "lfp",
    "lfp-pac",
    "prepare",
    "sort-prepared",
    "sort-comparisons",
    "compare-sorters",
    "postprocess",
    "export-waveform-review",
    "cluster-waveforms-group",
    "unit-features",
    "cluster-baseline-activity",
    "cluster-hierarchical-taxonomy",
    "network",
    "spike-field",
    "array-waveform-map",
    "sua-cluster-downstream",
    "phenotype-signatures",
    "sua-detailed",
    "summary-figures",
)
# The manual SUA review sits between these two groups of per-recording stages:
# everything up to postprocess runs first, export-waveform-review renders the
# page, and nothing that reads sorted units runs until the review is applied.
POST_REVIEW_RECORDING_STAGES = ("unit-features", "network", "spike-field", "array-waveform-map")
# Stages that consume reviewed units directly.
REVIEW_GATED_STAGES = (
    "cluster-baseline-activity",
    "cluster-hierarchical-taxonomy",
    "cluster-waveforms-group",
    "unit-features",
    "array-waveform-map",
    "sua-detailed",
    "summary-figures",
)
# Re-running these regenerates the automatic quality table a completed review
# is bound to, which silently discards that review.
REVIEW_INVALIDATING_STAGES = ("sort-prepared", "postprocess")
GLOBAL_STAGES = {
    "export-waveform-review",
    "cluster-waveforms-group",
    "cluster-baseline-activity",
    "cluster-hierarchical-taxonomy",
    "sua-cluster-downstream",
    "phenotype-signatures",
}
# Per-recording stages that read the cross-recording models, so they run after
# the global stages instead of inside the first per-recording pass.
LATE_RECORDING_STAGES = ("sua-detailed", "summary-figures")
DEFAULT_STAGES = tuple(
    stage
    for stage in STAGE_ORDER
    if stage
    not in {
        "sort-comparisons",
        "compare-sorters",
        # Opt-in: phase-resolved LFP coupling, only meaningful on recordings
        # that pass the LFP eligibility gate.
        "lfp-pac",
        "spike-field",
        "cluster-baseline-activity",
        # Opt-in for the same reason as cluster-baseline-activity: both need a
        # reviewed baseline label, and the taxonomy additionally needs an
        # accepted waveform solution to stratify by. Neither can be guessed.
        "cluster-hierarchical-taxonomy",
        "sua-cluster-downstream",
        "phenotype-signatures",
        # Opt-in: three-role (baseline/treatment/recovery) pharmacology views.
        "sua-detailed",
        "summary-figures",
    }
)

# stage -> layout key of the directory holding its run manifest.
STAGE_DIR_KEYS = {
    "qc": "qc",
    "scan-artifacts": "artifacts",
    "vendor-mua": "vendor_mua",
    "drift-audit": "drift_audit",
    "lfp": "lfp",
    "lfp-pac": "lfp_pac",
    "spike-field": "spike_field",
    "prepare": "prepared_ap",
    "sort-prepared": "sorting",
    "sort-comparisons": "sorting",
    "compare-sorters": "sorter_comparison",
    "postprocess": "sua",
    "export-waveform-review": "waveform_review",
    "cluster-waveforms-group": "waveform_clustering",
    "unit-features": "features",
    "cluster-baseline-activity": "baseline_activity_clustering",
    "cluster-hierarchical-taxonomy": "hierarchical_taxonomy",
    "network": "network",
    "array-waveform-map": "array_waveform_map",
    "sua-cluster-downstream": "cluster_downstream",
    "phenotype-signatures": "phenotype_signatures",
    "sua-detailed": "sua_detailed",
    "summary-figures": "summary_figures",
}

# stage -> the stages whose outputs it reads. A "?" prefix marks an optional
# input: it is used when present and its absence is not an error.
STAGE_PRODUCERS: dict[str, tuple[str, ...]] = {
    "qc": (),
    "scan-artifacts": ("qc",),
    "vendor-mua": ("qc", "scan-artifacts"),
    "drift-audit": ("qc", "scan-artifacts", "?vendor-mua"),
    "lfp": ("qc", "scan-artifacts", "?vendor-mua"),
    "lfp-pac": ("qc", "scan-artifacts", "?vendor-mua"),
    "spike-field": ("qc", "scan-artifacts", "?vendor-mua", "postprocess", "unit-features"),
    "prepare": ("qc", "scan-artifacts"),
    "sort-prepared": ("prepare",),
    "sort-comparisons": ("prepare",),
    "compare-sorters": ("sort-prepared", "sort-comparisons"),
    "postprocess": ("qc", "scan-artifacts", "prepare", "sort-prepared"),
    "export-waveform-review": ("postprocess",),
    "cluster-waveforms-group": ("postprocess",),
    "unit-features": ("scan-artifacts", "sort-prepared", "postprocess"),
    "cluster-baseline-activity": ("scan-artifacts", "unit-features", "postprocess"),
    "cluster-hierarchical-taxonomy": (
        "scan-artifacts",
        "unit-features",
        "postprocess",
        "?cluster-waveforms-group",
    ),
    "network": ("scan-artifacts", "unit-features"),
    "array-waveform-map": ("qc", "scan-artifacts", "?vendor-mua", "?postprocess"),
    "sua-cluster-downstream": (
        "unit-features",
        "?cluster-waveforms-group",
        "?cluster-baseline-activity",
        "?cluster-hierarchical-taxonomy",
        "?network",
    ),
    "phenotype-signatures": (
        "?lfp",
        "?cluster-hierarchical-taxonomy",
        "unit-features",
        "network",
        "vendor-mua",
        "?cluster-waveforms-group",
        "?cluster-baseline-activity",
    ),
    "sua-detailed": (
        "scan-artifacts",
        "postprocess",
        "unit-features",
        "?cluster-waveforms-group",
    ),
    "summary-figures": (
        "qc",
        "scan-artifacts",
        "vendor-mua",
        "postprocess",
        "unit-features",
        "network",
        "?cluster-waveforms-group",
    ),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build reproducible per-recording commands; add --execute to run them."
    )
    parser.add_argument("--version", action="version", version=f"axonflow {__version__}")
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--pulses", type=Path, default=None, help="Optional stimulus pulses CSV/Parquet passed to scan-artifacts, prepare, postprocess, unit-features, and network.")
    parser.add_argument("--sorter", default=None, help="Override sorting.primary_sorter across all planned/executed stages.")
    parser.add_argument("--config", type=Path, default=bundled_config_path("default.yaml"))
    parser.add_argument("--output-root", type=Path, default=Path("derivatives"))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--stages", default=",".join(DEFAULT_STAGES))
    parser.add_argument("--quality-tiers", default="SUA_strict,SUA_lenient")
    parser.add_argument("--baseline-label")
    parser.add_argument("--label-column", default="phase")
    parser.add_argument("--primary-cluster-view", default="none")
    parser.add_argument("--network-cluster-view", default="none")
    pairing = parser.add_mutually_exclusive_group()
    pairing.add_argument("--paired", action="store_true", help="Use paired inference for SUA cluster contrasts.")
    pairing.add_argument("--independent", action="store_false", dest="paired", help="Use independent-group inference (default).")
    parser.set_defaults(paired=False)
    parser.add_argument(
        "--signature-plan",
        type=Path,
        help=(
            "Reviewed signature YAML; required when phenotype-signatures is "
            "selected."
        ),
    )
    parser.add_argument(
        "--ignore-manual-curation",
        action="store_true",
        help=(
            "Bypass the mandatory manual SUA review and use the automatic "
            "quality tiers (recorded in every affected run manifest)."
        ),
    )
    parser.add_argument(
        "--discard-manual-review",
        action="store_true",
        help=(
            "Allow sort-prepared / postprocess to rerun although a completed "
            "manual review exists; the review then has to be redone."
        ),
    )
    parser.add_argument(
        "--allow-stale-upstream",
        action="store_true",
        help=(
            "Escape hatch: run although an unselected upstream stage is out of "
            "date or cannot be verified. The default abort is correct; select "
            "the stale stages instead."
        ),
    )
    parser.add_argument(
        "--skip-completed",
        action="store_true",
        help=(
            "Skip per-recording stages whose run_manifest.json and required outputs "
            "are already complete and fresh for the current inputs and config."
        ),
    )
    parser.add_argument(
        "--clean-prepared-on-the-fly",
        action="store_true",
        help=(
            "Delete each recording's prepared_ap/recording.dat immediately after its "
            "postprocess stage finishes, reclaiming disk space during multi-slice runs."
        ),
    )
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args(argv)


def command_prefix(args: argparse.Namespace) -> list[str]:
    prefix = [args.python, "-m", "maxone_mea.cli"]
    if getattr(args, "allow_stale_upstream", False):
        prefix.append("--allow-stale-upstream")
    return prefix


def resolve_stage_input(
    label: str,
    path: Path,
    producer_stage: str,
    selected: list[str],
) -> Path | None:
    """Resolve a producer stage's artifact independently of stage selection.

    Downstream stages receive the artifact whenever the producer stage runs in
    this invocation (freshly produced) or the expected file already exists on
    disk from an earlier run; an explicit provenance line is printed either
    way, and a missing artifact is reported instead of being silently omitted.
    Whether an on-disk artifact is still current is decided separately, before
    anything runs, by ``upstream_problems``.
    """
    if producer_stage in selected:
        print(
            f"# input {label}: freshly produced by selected stage "
            f"'{producer_stage}' -> {path}",
            flush=True,
        )
        return path
    if path.exists():
        print(
            f"# input {label}: picked up existing on-disk artifact -> {path}",
            flush=True,
        )
        return path
    print(
        f"# input {label}: absent (stage '{producer_stage}' not selected and no "
        f"artifact at {path}); flag omitted",
        flush=True,
    )
    return None


def _optional_flag(
    flag: str,
    label: str,
    path: Path,
    producer_stage: str,
    selected: list[str],
) -> list[str]:
    """Return ``[flag, path]`` only when the artifact will exist at run time."""
    resolved = resolve_stage_input(label, path, producer_stage, selected)
    return [flag, str(resolved)] if resolved is not None else []


def primary_sorter(pipeline_config: dict) -> str:
    """The sorter whose units every downstream stage consumes."""
    name = pipeline_config.get("sorting", {}).get("primary_sorter")
    if not name:
        raise SystemExit("config sorting.primary_sorter is required")
    try:
        return safe_name(name, "sorter name")
    except ValueError as error:
        raise SystemExit(str(error)) from error


def comparison_sorters(pipeline_config: dict) -> list[str]:
    primary = str(pipeline_config.get("sorting", {}).get("primary_sorter", ""))
    return [
        str(sorter)
        for sorter in pipeline_config.get("sorting", {}).get("comparison_sorters", [])
        if str(sorter) != primary
    ]


def _curation_flags(args: argparse.Namespace) -> list[str]:
    return ["--ignore-manual-curation"] if getattr(args, "ignore_manual_curation", False) else []


def _resolve_canonical_pulses(layout: ProjectLayout, pulses_path: Path | None) -> Path | None:
    """Resolve post-scan canonical pulses: pulses/stim_pulses -> artifacts/stim_pulses -> CLI --pulses."""
    for cand in (
        layout.pulses / "stim_pulses.parquet",
        layout.artifacts / "stim_pulses.parquet",
    ):
        if cand.is_file():
            return cand
    return pulses_path


def _recording_parts_match_manifest(
    recording_path: str | Path,
    manifest: dict,
    *,
    base_dir: Path | None = None,
) -> bool:
    """Verify every current recording part exists and matches manifest fingerprints, with no dropped H5 parts."""
    from maxone_mea.io import split_recording_paths

    saved_fps = manifest.get("input_fingerprints") or {}
    if not saved_fps:
        return False
    try:
        rec_parts = split_recording_paths(str(recording_path), base_dir=base_dir)
    except ValueError:
        rec_parts = [Path(str(recording_path))]
    if not rec_parts:
        return False
    resolved_parts: list[Path] = []
    for part in rec_parts:
        if not part.exists():
            return False
        rp = part.resolve()
        part_key = str(rp)
        fp = input_fingerprint(part)
        if part_key in saved_fps:
            if saved_fps[part_key] != fp:
                return False
        elif len(rec_parts) == 1 and str(part) in saved_fps and saved_fps[str(part)] == fp:
            pass
        else:
            return False
        resolved_parts.append(rp)
    expected_set = {str(p) for p in resolved_parts}
    recorded_h5 = {
        str(Path(str(inp)).resolve())
        for inp in (manifest.get("inputs") or [])
        if Path(str(inp)).suffix.lower() in {".h5", ".hdf5"}
    }
    if recorded_h5 and recorded_h5 != expected_set:
        return False
    return True


def _post_scan_pulses_satisfied(
    layout: ProjectLayout,
    pulses_path: Path | None,
    saved_fps: dict,
) -> bool:
    """Check canonical pulse binding for post-scan consumers without rejecting empty-pulse recordings."""
    sib_pulse = next(
        (
            p
            for p in (layout.pulses / "stim_pulses.parquet", layout.artifacts / "stim_pulses.parquet")
            if p.is_file()
        ),
        None,
    )
    if sib_pulse is not None:
        return str(sib_pulse.resolve()) in saved_fps
    if pulses_path is None:
        return True
    art_man = read_run_manifest(run_manifest_path(layout.artifacts)) or {}
    art_fps = art_man.get("input_fingerprints") or {}
    if str(pulses_path.resolve()) in art_fps:
        # scan-artifacts already processed pulses_path and emitted no stim_pulses.parquet (0 pulses for this rec).
        return True
    return str(pulses_path.resolve()) in saved_fps


def stage_commands(
    args: argparse.Namespace,
    recording_id: str,
    recording_path: Path,
    pipeline_config: dict,
    selected: list[str] | None = None,
) -> dict[str, list[list[str]]]:
    selected = selected or []
    sorter = primary_sorter(pipeline_config)
    layout = ProjectLayout(args.output_root, recording_id, sorter)
    prefix = command_prefix(args)
    common_recording = [
        "--recording",
        str(recording_path),
        "--recording-id",
        recording_id,
    ]
    config = ["--config", str(args.config)]
    raw_pulses = getattr(args, "pulses", None)
    pulses_flag = ["--pulses", str(raw_pulses)] if raw_pulses else []
    if "scan-artifacts" in selected:
        if (layout.pulses / "stim_pulses.parquet").is_file():
            post_scan_pulses_flag = ["--pulses", str(layout.pulses / "stim_pulses.parquet")]
        else:
            post_scan_pulses_flag = []
    else:
        canonical_pulses = _resolve_canonical_pulses(layout, raw_pulses)
        post_scan_pulses_flag = ["--pulses", str(canonical_pulses)] if canonical_pulses is not None else []
    sorter_flag = ["--sorter", sorter] if getattr(args, "sorter", None) else []
    channel_qc = str(layout.qc / "channel_qc.parquet")
    bad_intervals = str(layout.artifacts / "bad_intervals.parquet")
    prepared_binary = str(layout.prepared_ap / "recording.dat")
    prepared_metadata = str(layout.prepared_ap / "recording_metadata.json")
    saved_sorting = str(layout.sorting / "sorting")
    # Always the automatic table: the consumer runs the manual-review gate
    # itself and switches to the curated sibling when that one is fresh. The
    # choice cannot be made here, because postprocess may run between planning
    # and consumption and regenerate the table the curation is bound to.
    quality_metrics = layout.sua / AUTOMATIC_METRICS_NAME
    single_commands = {
        "qc": prefix
        + ["qc", *common_recording, "--events", str(args.events), *pulses_flag, "--output-dir", str(layout.qc), *config],
        "scan-artifacts": prefix
        + [
            "scan-artifacts",
            *common_recording,
            "--channel-qc",
            channel_qc,
            "--events",
            str(args.events),
            *pulses_flag,
            "--output-dir",
            str(layout.artifacts),
            *config,
        ],
        "vendor-mua": prefix
        + [
            "vendor-mua",
            *common_recording,
            "--events",
            str(args.events),
            "--channel-qc",
            channel_qc,
            "--bad-intervals",
            bad_intervals,
            *post_scan_pulses_flag,
            "--output-dir",
            str(layout.vendor_mua),
            *config,
        ],
        "drift-audit": prefix
        + [
            "drift-audit",
            *common_recording,
            "--channel-qc",
            channel_qc,
            "--bad-intervals",
            bad_intervals,
            "--events",
            str(args.events),
            *_optional_flag(
                "--vendor-spikes",
                "drift-audit vendor MUA spikes",
                layout.vendor_mua / "vendor_mua_spikes.parquet",
                "vendor-mua",
                selected,
            ),
            *post_scan_pulses_flag,
            "--output-dir",
            str(layout.drift_audit),
            *config,
        ],
        "lfp": prefix
        + [
            "lfp",
            *common_recording,
            "--events",
            str(args.events),
            "--channel-qc",
            channel_qc,
            "--bad-intervals",
            bad_intervals,
            "--output-dir",
            str(layout.lfp),
            *config,
        ],
        "lfp-pac": prefix
        + [
            "lfp-pac",
            *common_recording,
            "--events",
            str(args.events),
            "--channel-qc",
            channel_qc,
            "--bad-intervals",
            bad_intervals,
            "--output-dir",
            str(layout.lfp_pac),
            *config,
        ],
        "spike-field": prefix
        + [
            "spike-field",
            *common_recording,
            "--events",
            str(args.events),
            "--channel-qc",
            channel_qc,
            "--bad-intervals",
            bad_intervals,
            "--spikes",
            str(layout.features / "sorted_unit_spikes.parquet"),
            "--waveform-features",
            str(layout.sua / "unit_waveform_features.parquet"),
            "--output-dir",
            str(layout.spike_field),
            *config,
        ],
        "prepare": prefix
        + [
            "prepare",
            *common_recording,
            "--channel-qc",
            channel_qc,
            "--bad-intervals",
            bad_intervals,
            *post_scan_pulses_flag,
            *sorter_flag,
            "--output-dir",
            str(layout.prepared_ap),
            *config,
        ],
        "sort-prepared": prefix
        + [
            "sort-prepared",
            "--binary",
            prepared_binary,
            "--metadata",
            prepared_metadata,
            *sorter_flag,
            "--output-dir",
            str(layout.sorting),
            *config,
        ],
        "postprocess": prefix
        + [
            "postprocess",
            "--recording",
            str(recording_path),
            "--sorting",
            saved_sorting,
            "--recording-id",
            recording_id,
            "--channel-qc",
            channel_qc,
            "--bad-intervals",
            bad_intervals,
            "--events",
            str(args.events),
            *_optional_flag(
                "--prepared-binary",
                "postprocess prepared AP binary",
                Path(prepared_binary),
                "prepare",
                selected,
            ),
            *_optional_flag(
                "--prepared-metadata",
                "postprocess prepared AP metadata",
                Path(prepared_metadata),
                "prepare",
                selected,
            ),
            *post_scan_pulses_flag,
            "--output-dir",
            str(layout.sua),
            *config,
        ],
        "unit-features": prefix
        + [
            "unit-features",
            "--sorting",
            saved_sorting,
            "--events",
            str(args.events),
            "--recording-id",
            recording_id,
            "--bad-intervals",
            bad_intervals,
            *post_scan_pulses_flag,
            "--quality-metrics",
            str(quality_metrics),
            "--quality-tiers",
            args.quality_tiers,
            *_curation_flags(args),
            "--output-dir",
            str(layout.features),
            *config,
        ],
        "network": prefix
        + [
            "network",
            "--spikes",
            str(layout.features / "sorted_unit_spikes.parquet"),
            "--events",
            str(args.events),
            "--recording-id",
            recording_id,
            "--bad-intervals",
            bad_intervals,
            *post_scan_pulses_flag,
            "--output-dir",
            str(layout.network),
            *config,
        ],
        # Optional inputs are only passed when their producer runs in this
        # invocation or the artifact is already on disk: the CLI requires every
        # supplied path to exist, and a view whose inputs are missing is simply
        # not drawn rather than failing the stage.
        "array-waveform-map": prefix
        + [
            "array-waveform-map",
            *common_recording,
            "--channel-qc",
            channel_qc,
            "--bad-intervals",
            bad_intervals,
            "--events",
            str(args.events),
            *_optional_flag(
                "--mua-spikes",
                "array-waveform-map MUA spikes",
                layout.vendor_mua / "vendor_mua_spikes.parquet",
                "vendor-mua",
                selected,
            ),
            *_optional_flag(
                "--waveform-features",
                "array-waveform-map SUA features",
                layout.sua / "unit_waveform_features.parquet",
                "postprocess",
                selected,
            ),
            *_optional_flag(
                "--templates",
                "array-waveform-map SUA templates",
                layout.sua / "unit_template_waveforms.parquet",
                "postprocess",
                selected,
            ),
            *_optional_flag(
                "--sorting-analyzer",
                "array-waveform-map sorting analyzer",
                layout.sua / "sorting_analyzer",
                "postprocess",
                selected,
            ),
            *_optional_flag(
                "--quality-metrics",
                "array-waveform-map quality tiers",
                quality_metrics,
                "postprocess",
                selected,
            ),
            "--quality-tiers",
            args.quality_tiers,
            *_curation_flags(args),
            "--output-dir",
            str(layout.array_waveform_map),
            *(
                [
                    "--window-label",
                    str(args.baseline_label),
                    *(
                        ["--label-column", str(args.label_column)]
                        if getattr(args, "label_column", None)
                        else []
                    ),
                ]
                if getattr(args, "baseline_label", None)
                else []
            ),
            *config,
        ],
    }
    commands = {stage: [command] for stage, command in single_commands.items()}
    others = comparison_sorters(pipeline_config)
    commands["sort-comparisons"] = [
        prefix
        + [
            "sort-prepared",
            "--binary",
            prepared_binary,
            "--metadata",
            prepared_metadata,
            "--output-dir",
            str(ProjectLayout(args.output_root, recording_id, other).sorting),
            "--sorter",
            other,
            *config,
        ]
        for other in others
    ]
    compare_command = [
        *prefix,
        "compare-sorters",
        "--primary",
        saved_sorting,
        "--output-dir",
        str(layout.sorter_comparison),
    ]
    for other in others:
        compare_command.extend(
            [
                "--comparison",
                str(ProjectLayout(args.output_root, recording_id, other).sorting / "sorting"),
            ]
        )
    commands["compare-sorters"] = [compare_command] if others else []
    layout_arguments = [
        "--config", str(args.config), *_curation_flags(args),
        "--derivatives",
        str(args.output_root),
        "--recording-id",
        recording_id,
        "--sorter",
        sorter,
        "--events",
        str(args.events),
    ]
    commands["sua-detailed"] = [
        [args.python, str(WORKFLOW_DIR / name), *layout_arguments]
        for name in ("analyze_sua_detailed.py", "plot_sua_detailed.py")
    ]
    commands["summary-figures"] = [
        [args.python, str(WORKFLOW_DIR / "plot_summary.py"), *layout_arguments]
    ]
    return commands


# --------------------------------------------------------------------------- #
# Upstream freshness
# --------------------------------------------------------------------------- #
def _strip(producer: str) -> tuple[str, bool]:
    return (producer[1:], True) if producer.startswith("?") else (producer, False)


def missing_intermediate_stages(
    selected: list[str], optional_is_materialized=None
) -> list[tuple[str, str, str]]:
    """Unselected stages sitting between two selected ones.

    Returns ``(upstream, skipped, downstream)`` triples: ``upstream`` is
    regenerated in this invocation and ``downstream`` reads ``skipped``, which
    is not regenerated, so ``downstream`` would combine a new ``upstream`` with
    a ``skipped`` result computed from the old one.

    An optional input only counts when ``optional_is_materialized(stage)`` says
    it exists on disk (default: always), because an optional input that was
    never produced is simply not read.
    """
    chosen = set(selected)

    def selected_ancestor(stage: str, seen: set[str]) -> str | None:
        for producer in STAGE_PRODUCERS[stage]:
            name, _ = _strip(producer)
            if name in seen:
                continue
            seen.add(name)
            if name in chosen:
                return name
            found = selected_ancestor(name, seen)
            if found:
                return found
        return None

    gaps: list[tuple[str, str, str]] = []
    for stage in STAGE_ORDER:
        if stage not in chosen:
            continue
        for producer in STAGE_PRODUCERS[stage]:
            name, optional = _strip(producer)
            if name in chosen:
                continue
            if optional and optional_is_materialized and not optional_is_materialized(name):
                continue
            ancestor = selected_ancestor(name, {name})
            if ancestor:
                gaps.append((ancestor, name, stage))
    return gaps


def _stage_manifest_dirs(
    stage: str,
    output_root: Path,
    recording_ids: list[str],
    pipeline_config: dict,
    recording_id: str | None,
) -> list[tuple[str, Path]]:
    """Directories whose run manifest describes ``stage`` (label, path)."""
    sorter = primary_sorter(pipeline_config)
    key = STAGE_DIR_KEYS[stage]
    if stage in GLOBAL_STAGES:
        return [(stage, stage_dir(output_root, key, sorter=sorter))]
    targets = [recording_id] if recording_id is not None else recording_ids
    rows: list[tuple[str, Path]] = []
    for target in targets:
        if stage == "sort-comparisons":
            for other in comparison_sorters(pipeline_config):
                rows.append(
                    (
                        f"{stage}[{target}/{other}]",
                        stage_dir(output_root, key, recording=target, sorter=other),
                    )
                )
        else:
            rows.append(
                (
                    f"{stage}[{target}]",
                    stage_dir(output_root, key, recording=target, sorter=sorter),
                )
            )
    return rows


def _curation_resolution_problem(
    features_dir: Path,
    sua_dir: Path,
    *,
    ignore_manual_curation: bool = False,
) -> str | None:
    """Detect a manual curation applied (or removed) after unit-features ran."""
    manifest = read_run_manifest(run_manifest_path(features_dir)) or {}
    audit = (manifest.get("extra") or {}).get("manual_curation") or {}
    if not audit:
        return None
    is_curated = (sua_dir / CURATED_METRICS_NAME).exists()
    if audit.get("manual_curation_ignored"):
        if (not ignore_manual_curation) and is_curated:
            return "unit-features ran with --ignore-manual-curation, but manual waveform curation is now active"
        return None
    was_curated = bool(audit.get("manual_curation_applied"))
    if was_curated != is_curated:
        return (
            "manual waveform curation was "
            + ("applied" if is_curated else "removed")
            + " after unit-features ran"
        )
    return None


def upstream_problems(
    selected: list[str],
    output_root: Path,
    recording_ids: list[str],
    pipeline_config: dict,
    *, events_path: Path | None = None, recordings_path: Path | None = None,
    recording_paths: dict[str, str] | None = None,
    ignore_manual_curation: bool = False,
) -> list[str]:
    """Out-of-date or unverifiable results a selected stage would consume.

    For every selected stage, each unselected producer is checked: its run
    manifest must exist, every input fingerprint recorded in it must still
    match what is on disk, and the configuration sections that determine its
    output must equal the current configuration, recursively up the chain. A
    re-sort or a changed threshold followed by a partial rerun therefore cannot
    silently mix old and new results.
    """
    chosen = set(selected)
    problems: list[str] = []

    metadata = {role: input_fingerprint(path) for role, path in
                (("events", events_path), ("recordings", recordings_path)) if path is not None}

    def materialized(stage: str) -> bool:
        return any(
            run_manifest_path(directory).exists()
            for _, directory in _stage_manifest_dirs(
                stage, output_root, recording_ids, pipeline_config, None
            )
        )

    for upstream, skipped, downstream in missing_intermediate_stages(selected, materialized):
        problems.append(
            f"'{skipped}' is not selected, but '{upstream}' (selected) feeds it and "
            f"'{downstream}' (selected) reads it: add '{skipped}' to --stages"
        )
    checked: set[tuple[str, str | None]] = set()
    sorter = primary_sorter(pipeline_config)

    def check(stage: str, recording_id: str | None, optional: bool, consumer: str) -> None:
        if stage in GLOBAL_STAGES:
            recording_id = None
        if stage in chosen or (stage, recording_id) in checked:
            return
        checked.add((stage, recording_id))
        for label, directory in _stage_manifest_dirs(
            stage, output_root, recording_ids, pipeline_config, recording_id
        ):
            manifest_path = run_manifest_path(directory)
            if optional and not manifest_path.exists():
                # An optional input that was never produced is simply not used.
                continue
            effective_cfg = (
                {
                    **pipeline_config,
                    "sorting": {
                        **(pipeline_config.get("sorting") or {}),
                        "primary_sorter": directory.parent.name,
                    },
                }
                if stage == "sort-comparisons"
                else pipeline_config
            )
            for record in [
                *stale_manifest_inputs(manifest_path),
                *stale_manifest_config(manifest_path, effective_cfg),
            ]:
                problems.append(
                    f"{label} (read by '{consumer}') is {record['status']}: "
                    f"{record['path']} — {record['reason']}"
                )
            if metadata:
                manifest = read_run_manifest(manifest_path) or {}
                paths = manifest.get("inputs", [])
                saved = manifest.get("input_fingerprints", {})
                roles = dict(manifest.get("metadata_inputs", {}))
                if stage in {"qc", "scan-artifacts"}:
                    # Historical QC and scan manifests used positional inputs.
                    position = 1 if stage == "qc" else 2
                    roles.setdefault("events", paths[position] if len(paths) > position else None)
                    target = directory.parent.name
                    if recording_paths and target in recording_paths:
                        if not _recording_parts_match_manifest(
                            str(recording_paths[target]),
                            manifest,
                            base_dir=recordings_path.parent if recordings_path is not None else None,
                        ):
                            problems.append(f"{label}: current recording differs from the upstream input")
                for role, path in roles.items():
                    if role in metadata and saved.get(path) != metadata[role]:
                        problems.append(f"{label}: current --{role} differs from the reviewed input; rerun {stage} and its dependents")
            if stage == "unit-features":
                target = label[label.index("[") + 1 : -1]
                reason = _curation_resolution_problem(
                    directory,
                    stage_dir(output_root, "sua", recording=target, sorter=sorter),
                    ignore_manual_curation=ignore_manual_curation,
                )
                if reason:
                    problems.append(f"{label} (read by '{consumer}') is changed: {reason}")
        for producer in STAGE_PRODUCERS[stage]:
            name, producer_optional = _strip(producer)
            check(name, recording_id, optional or producer_optional, stage)

    for stage in STAGE_ORDER:
        if stage not in chosen:
            continue
        targets: list[str | None] = [None] if stage in GLOBAL_STAGES else list(recording_ids)
        for target in targets:
            for producer in STAGE_PRODUCERS[stage]:
                name, optional = _strip(producer)
                check(name, target, optional, stage)
    return problems


# --------------------------------------------------------------------------- #
# Mandatory manual review
# --------------------------------------------------------------------------- #
def review_pending(layouts: list[ProjectLayout]) -> list[str]:
    """Recordings whose manual SUA review is missing or stale (with the reason)."""
    from maxone_mea.waveform_review import resolve_quality_metrics

    pending: list[str] = []
    for layout in layouts:
        automatic = layout.sua / AUTOMATIC_METRICS_NAME
        if not automatic.exists():
            pending.append(f"{layout.recording}: not postprocessed yet")
            continue
        try:
            resolve_quality_metrics(automatic)
        except ValueError as error:
            reason = "stale (re-sorted after the review)" if "stale" in str(error) else (
                "no applied review"
                if not (layout.sua / CURATED_METRICS_NAME).exists()
                else str(error)
            )
            pending.append(f"{layout.recording}: {reason}")
    return pending


def reviews_at_risk(selected: list[str], layouts: list[ProjectLayout]) -> list[str]:
    """Recordings whose completed review a selected stage would invalidate."""
    if not any(stage in selected for stage in REVIEW_INVALIDATING_STAGES):
        return []
    done = {item.split(":")[0] for item in review_pending(layouts)}
    return [layout.recording for layout in layouts if layout.recording not in done]


# --------------------------------------------------------------------------- #
# Whole-run provenance
# --------------------------------------------------------------------------- #
def _record_run(output_root: Path, entry: dict) -> None:
    path = run_provenance_path(output_root)
    payload = {"pipeline": "axonflow", "runs": []}
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(existing.get("runs"), list):
                payload = existing
        except (OSError, json.JSONDecodeError):
            pass
    payload["runs"].append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, ensure_ascii=False))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class ReviewPending(Exception):
    """The run reached the manual review and cannot continue without a person."""


# Distinct from 0 (finished) and 1 (failed): the run stopped where it must.
REVIEW_PENDING_EXIT_CODE = 3


def _run(command: list[str], execute: bool) -> None:
    print(shlex.join(command), flush=True)
    if execute:
        subprocess.run(command, check=True)


def _per_recording_stage_completed(
    stage: str,
    layout: ProjectLayout,
    pipeline_config: dict,
    pulses_path: Path | None = None,
    *,
    events_path: Path | None = None,
    recording_path: Path | None = None,
    quality_tiers: str | None = None,
    ignore_manual_curation: bool = False,
) -> bool:
    """Return True iff `stage` has valid outputs and a fresh run_manifest.json."""
    stage_spec: dict[str, tuple[Path, tuple[Path, ...]]] = {
        "qc": (layout.qc, (layout.qc / "channel_qc.parquet", layout.qc / "qc_summary.json")),
        "scan-artifacts": (
            layout.artifacts,
            (layout.artifacts / "bad_intervals.parquet", layout.artifacts / "artifact_scan_summary.json"),
        ),
        "drift-audit": (
            layout.drift_audit,
            (layout.drift_audit / "drift_audit_summary.json",),
        ),
        "vendor-mua": (
            layout.vendor_mua,
            (layout.vendor_mua / "vendor_mua_condition_rates.parquet",),
        ),
        "lfp": (layout.lfp, (layout.lfp / "lfp_eligibility.json",)),
        "lfp-pac": (layout.lfp_pac, (layout.lfp_pac / "lfp_eligibility.json",)),
        "spike-field": (layout.spike_field, (layout.spike_field / "lfp_eligibility.json",)),
        "prepare": (
            layout.prepared_ap,
            (layout.prepared_ap / "recording.dat", layout.prepared_ap / "recording_metadata.json"),
        ),
        "sort-prepared": (
            layout.sorting,
            (layout.sorting / "sorting_summary.json",),
        ),
        "postprocess": (
            layout.sua,
            (layout.sua / AUTOMATIC_METRICS_NAME, layout.sua / "unit_waveform_features.parquet"),
        ),
        "unit-features": (
            layout.features,
            (layout.features / "unit_condition_features.parquet", layout.features / "sorted_unit_spikes.parquet"),
        ),
        "network": (
            layout.network,
            (layout.network / "network_condition_summary.parquet",),
        ),
    }
    spec = stage_spec.get(stage)
    if spec is None:
        return False
    stage_dir, required_files = spec
    if not all(p.is_file() for p in required_files):
        return False
    manifest_path = run_manifest_path(stage_dir)
    if not manifest_path.is_file():
        return False
    if stale_manifest_inputs(manifest_path) or stale_manifest_config(manifest_path, pipeline_config):
        return False
    man_data = read_run_manifest(manifest_path) or {}
    saved_fps = man_data.get("input_fingerprints") or {}
    meta_inputs = man_data.get("metadata_inputs") or {}
    if events_path is not None and "events" in meta_inputs:
        if saved_fps.get(meta_inputs["events"]) != input_fingerprint(events_path):
            return False
    if recording_path is not None and stage in {
        "qc",
        "scan-artifacts",
        "vendor-mua",
        "drift-audit",
        "lfp",
        "lfp-pac",
        "spike-field",
        "prepare",
        "postprocess",
    }:
        if not _recording_parts_match_manifest(recording_path, man_data):
            return False
    if stage == "scan-artifacts":
        try:
            scan_sum = json.loads((layout.artifacts / "artifact_scan_summary.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if scan_sum.get("full_recording_scanned") is not True:
            return False
    if stage in {"qc", "scan-artifacts"} and pulses_path is not None:
        if str(pulses_path.resolve()) not in saved_fps:
            return False
    if stage in {"vendor-mua", "drift-audit", "prepare", "postprocess", "unit-features", "network"}:
        if not _post_scan_pulses_satisfied(layout, pulses_path, saved_fps):
            return False
    if stage in {"lfp", "lfp-pac", "spike-field"}:
        lfp_computed = (man_data.get("extra") or {}).get("computed", True)
        if lfp_computed is not False:
            sib_pulse = next(
                (
                    p
                    for p in (layout.pulses / "stim_pulses.parquet", layout.artifacts / "stim_pulses.parquet")
                    if p.is_file()
                ),
                None,
            )
            if sib_pulse is not None and str(sib_pulse.resolve()) not in saved_fps:
                return False
    if stage == "unit-features":
        extra = man_data.get("extra") or {}
        if quality_tiers is not None and isinstance(extra.get("quality_tiers"), list):
            requested_tiers = [t.strip() for t in quality_tiers.split(",") if t.strip()]
            if [str(t) for t in extra["quality_tiers"]] != requested_tiers:
                return False
        if _curation_resolution_problem(
            layout.features, layout.sua, ignore_manual_curation=ignore_manual_curation
        ) is not None:
            return False
        curation_audit = extra.get("manual_curation") or {}
        if bool(curation_audit.get("manual_curation_ignored", False)) != bool(ignore_manual_curation):
            return False
    if stage == "prepare":
        try:
            meta = json.loads((layout.prepared_ap / "recording_metadata.json").read_text(encoding="utf-8"))
            if (layout.prepared_ap / "recording.dat").stat().st_size != int(meta.get("expected_bytes", -1)):
                return False
            used_sorter = str(pipeline_config.get("sorting", {}).get("primary_sorter", layout.sorter))
            wants_native = used_sorter.startswith("kilosort") and bool(
                pipeline_config.get("preprocessing", {}).get("kilosort_native_preprocessing", True)
            )
            sig_prep = str(meta.get("signal_preprocessing", ""))
            sig_compatible = (sig_prep == "centered_masked_then_sorter_native") or (
                (not wants_native) and sig_prep == "external_ap_filtered_referenced_masked"
            )
            if not sig_compatible:
                return False
        except (OSError, json.JSONDecodeError, ValueError):
            return False
    return True


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.config = resolve_config_path(args.config)
    if not args.config.is_file():
        raise SystemExit(f"Config file not found: {args.config}")
    selected = [item.strip() for item in args.stages.split(",") if item.strip()]
    unknown = sorted(set(selected) - set(STAGE_ORDER))
    if unknown:
        raise SystemExit(f"Unknown stages: {unknown}; choose from {STAGE_ORDER}")
    if "phenotype-signatures" in selected and args.signature_plan is None:
        raise SystemExit(
            "--signature-plan is required when phenotype-signatures is selected"
        )
    signature_plan = (
        yaml.safe_load(args.signature_plan.read_text(encoding="utf-8")) or {}
        if args.signature_plan is not None
        else {}
    )
    baseline_label = args.baseline_label or signature_plan.get(
        "baseline_label"
    )
    # Per-recording stage builders read the resolved label off args, so the
    # signature-plan fallback reaches them too.
    args.baseline_label = baseline_label
    baseline_label_stages = [
        stage
        for stage in ("cluster-baseline-activity", "cluster-hierarchical-taxonomy")
        if stage in selected
    ]
    if baseline_label_stages and not baseline_label:
        raise SystemExit(
            "--baseline-label or signature_plan.baseline_label is required "
            f"when {' / '.join(baseline_label_stages)} is selected"
        )
    require_current_layout(args.output_root)
    if getattr(args, "pulses", None) is None:
        proto_manifest_path = args.output_root / "metadata" / "protocol_table_manifest.json"
        if proto_manifest_path.is_file():
            proto_meta = json.loads(proto_manifest_path.read_text(encoding="utf-8"))
            p_str = proto_meta.get("pulses_csv")
            if p_str and Path(p_str).is_file():
                args.pulses = Path(p_str)
        elif (args.output_root / "metadata" / "pulses.csv").is_file():
            args.pulses = args.output_root / "metadata" / "pulses.csv"
    pipeline_config = load_config(args.config)
    if getattr(args, "sorter", None):
        pipeline_config.setdefault("sorting", {})["primary_sorter"] = safe_name(args.sorter, "sorter name")
    sorter = primary_sorter(pipeline_config)

    def group_dir(key: str) -> Path:
        return stage_dir(args.output_root, key, sorter=sorter)

    waveform_classes_artifact = (
        group_dir("waveform_clustering") / "global_waveform_cluster_assignments.parquet"
    )
    baseline_activity_artifact = (
        group_dir("baseline_activity_clustering")
        / "baseline_activity_cluster_assignments.parquet"
    )
    hierarchical_taxonomy_artifact = (
        group_dir("hierarchical_taxonomy") / "hierarchical_taxonomy_assignments.parquet"
    )
    if "sua-cluster-downstream" in selected:
        # A fixed-view input may either be produced by a stage selected in this
        # invocation or already exist on disk from an earlier run; only when
        # neither holds for ANY view is the downstream stage unrunnable.
        has_waveform_view = (
            "cluster-waveforms-group" in selected or waveform_classes_artifact.exists()
        )
        has_activity_view = (
            "cluster-baseline-activity" in selected
            or baseline_activity_artifact.exists()
        )
        has_taxonomy_view = (
            "cluster-hierarchical-taxonomy" in selected
            or hierarchical_taxonomy_artifact.exists()
        )
        if not (has_waveform_view or has_activity_view or has_taxonomy_view):
            raise SystemExit(
                "sua-cluster-downstream requires cluster-waveforms-group, "
                "cluster-baseline-activity or cluster-hierarchical-taxonomy to "
                "be selected in this invocation or already materialized on disk "
                f"(checked {waveform_classes_artifact}, "
                f"{baseline_activity_artifact} and "
                f"{hierarchical_taxonomy_artifact})"
            )
    recordings, _, issues, validation = validate_analysis_contracts(
        read_table(args.recordings), read_table(args.events), base_dir=args.recordings.parent,
        require_source_files=args.execute,
    )
    if not validation["valid"]:
        raise SystemExit("Metadata validation failed:\n" + issues.to_string(index=False))
    try:
        recording_ids = [
            safe_name(value, "recording id") for value in recordings["recording_id"]
        ]
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if len(set(recording_ids)) != len(recording_ids):
        raise SystemExit("Recordings table has duplicate recording_id values")

    def layout_of(recording_id: str) -> ProjectLayout:
        return ProjectLayout(args.output_root, recording_id, sorter)

    # Fail before anything runs when a selected stage would consume a result
    # that no longer matches its own inputs.
    problems = upstream_problems(
        selected,
        args.output_root,
        recording_ids,
        pipeline_config,
        events_path=args.events,
        recordings_path=args.recordings,
        recording_paths=dict(zip(recording_ids, recordings.recording_path)),
        ignore_manual_curation=args.ignore_manual_curation,
    )
    if problems:
        for problem in problems:
            print(f"# STALE UPSTREAM: {problem}", flush=True)
        if args.execute and not args.allow_stale_upstream:
            raise SystemExit(
                f"{len(problems)} upstream result(s) are out of date or cannot be "
                "verified (listed above). Add the stale stages to --stages, or "
                "pass --allow-stale-upstream to override deliberately."
            )

    run_entry = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "pipeline_version": __version__,
        "git_commit": pipeline_git_commit(),
        "argv": list(sys.argv[1:] if argv is None else argv),
        "stages": [stage for stage in STAGE_ORDER if stage in selected],
        "sorter": sorter,
        "recordings": recording_ids,
        "config": str(Path(args.config).resolve()),
        "config_sha256": full_sha256(args.config),
        "stale_upstream_override": bool(problems and args.allow_stale_upstream),
        "stale_upstream": problems,
        "status": "running",
    }

    # Everything that needs reviewed units, directly or through unit-features.
    after_review = {
        stage
        for stage in STAGE_ORDER
        if stage in REVIEW_GATED_STAGES
        or stage in POST_REVIEW_RECORDING_STAGES
        or (stage in GLOBAL_STAGES and stage != "export-waveform-review")
        or stage in LATE_RECORDING_STAGES
    }
    from maxone_mea.io import split_recording_paths

    recording_paths_by_id: dict[str, Path] = {}
    for row, recording_id in zip(recordings.itertuples(index=False), recording_ids):
        rec_parts = split_recording_paths(
            str(row.recording_path), base_dir=args.recordings.parent
        )
        recording_paths_by_id[recording_id] = Path(";".join(str(p) for p in rec_parts))

    def _prepare_skipped_for_cleaned_binary(
        lay: ProjectLayout,
        rec_path: Path | None,
    ) -> bool:
        if (
            not args.skip_completed
            or (lay.prepared_ap / "recording.dat").is_file()
            or "sort-comparisons" in selected
            or rec_path is None
        ):
            return False
        prep_man = run_manifest_path(lay.prepared_ap)
        if not prep_man.is_file():
            return False
        prep_man_data = read_run_manifest(prep_man) or {}
        prep_consumers = [s for s in ("sort-prepared", "postprocess") if s in selected]
        return bool(
            prep_consumers
            and not stale_manifest_inputs(prep_man)
            and not stale_manifest_config(prep_man, pipeline_config)
            and _recording_parts_match_manifest(rec_path, prep_man_data)
            and _post_scan_pulses_satisfied(
                lay,
                getattr(args, "pulses", None),
                prep_man_data.get("input_fingerprints") or {},
            )
            and all(
                _per_recording_stage_completed(
                    cons_stage,
                    lay,
                    pipeline_config,
                    getattr(args, "pulses", None),
                    events_path=args.events,
                    recording_path=rec_path,
                    quality_tiers=args.quality_tiers,
                    ignore_manual_curation=args.ignore_manual_curation,
                )
                for cons_stage in prep_consumers
            )
        )

    def _stage_will_execute(stage_name: str, lay: ProjectLayout) -> bool:
        rec_p = recording_paths_by_id.get(lay.recording)
        if _per_recording_stage_completed(
            stage_name,
            lay,
            pipeline_config,
            getattr(args, "pulses", None),
            events_path=args.events,
            recording_path=rec_p,
            quality_tiers=args.quality_tiers,
            ignore_manual_curation=args.ignore_manual_curation,
        ):
            return False
        if stage_name == "prepare" and _prepare_skipped_for_cleaned_binary(lay, rec_p):
            return False
        return True

    at_risk_layouts = [layout_of(item) for item in recording_ids]
    if args.skip_completed:
        # Recordings whose review-invalidating stages (AND all selected transitive
        # upstream producers that would cascade into regenerating them) are already
        # complete and fresh will be skipped, so their reviews are not at risk.
        selected_invalidating = [s for s in REVIEW_INVALIDATING_STAGES if s in selected]
        cascade_stages: set[str] = set(selected_invalidating)
        frontier = list(selected_invalidating)
        while frontier:
            cur = frontier.pop()
            for raw_prod in STAGE_PRODUCERS.get(cur, ()):
                prod_name, _ = _strip(raw_prod)
                if prod_name in selected and prod_name not in cascade_stages:
                    cascade_stages.add(prod_name)
                    frontier.append(prod_name)
        at_risk_layouts = [
            lay
            for lay in at_risk_layouts
            if selected_invalidating and any(_stage_will_execute(s, lay) for s in cascade_stages)
        ]
    at_risk = (
        []
        if args.discard_manual_review
        else reviews_at_risk(selected, at_risk_layouts)
    )
    if at_risk:
        message = (
            f"a completed manual review exists for {at_risk}, and the selected "
            f"stages include {[s for s in REVIEW_INVALIDATING_STAGES if s in selected]}, "
            "which regenerate the quality table that review is bound to. Select "
            "only the stages after the review, or pass --discard-manual-review "
            "to redo sorting/postprocessing and review again."
        )
        if args.execute:
            raise SystemExit(message)
        print(f"# REVIEW AT RISK: {message}", flush=True)

    def execute_all() -> None:
        per_recording_commands: dict[str, dict[str, list[list[str]]]] = {}
        for row, recording_id in zip(recordings.itertuples(index=False), recording_ids):
            recording_path = recording_paths_by_id[recording_id]
            commands = stage_commands(
                args, recording_id, recording_path, pipeline_config, selected
            )
            per_recording_commands[recording_id] = commands
            layout = layout_of(recording_id)
            for stage in STAGE_ORDER:
                if (
                    stage not in selected
                    or stage in GLOBAL_STAGES
                    or stage in LATE_RECORDING_STAGES
                    or stage in POST_REVIEW_RECORDING_STAGES
                ):
                    continue
                if args.skip_completed and _per_recording_stage_completed(
                    stage,
                    layout,
                    pipeline_config,
                    getattr(args, "pulses", None),
                    events_path=args.events,
                    recording_path=recording_path,
                    quality_tiers=args.quality_tiers,
                    ignore_manual_curation=args.ignore_manual_curation,
                ):
                    print(f"# SKIP (completed & fresh): {recording_id} / {stage}", flush=True)
                    continue
                if stage == "prepare" and _prepare_skipped_for_cleaned_binary(layout, recording_path):
                    print(
                        f"# SKIP (prepared binary cleaned after fresh sort/postprocess): {recording_id} / prepare",
                        flush=True,
                    )
                    continue
                stage_command_list = commands[stage]
                if not stage_command_list:
                    print(
                        f"# {stage}: no configured comparison sorters",
                        flush=True,
                    )
                for command in stage_command_list:
                    _run(command, args.execute)
                if (
                    stage == "postprocess"
                    and args.clean_prepared_on_the_fly
                    and args.execute
                ):
                    prep_bin = layout.prepared_ap / "recording.dat"
                    if prep_bin.is_file():
                        prep_bin.unlink()
                        print(f"# CLEANED prepared binary after postprocess: {prep_bin}", flush=True)
        if "export-waveform-review" in selected:
            review_command = [
                *command_prefix(args),
                "export-waveform-review",
                "--derivatives",
                str(args.output_root),
                "--sorter",
                sorter,
                "--output-dir",
                str(group_dir("waveform_review")),
                "--config",
                str(args.config),
            ]
            for recording_id in recording_ids:
                review_command.extend(["--recording-id", recording_id])
            _run(review_command, args.execute)
        # ---- mandatory manual SUA review ------------------------------------
        gated = [stage for stage in STAGE_ORDER if stage in selected and stage in after_review]
        has_sorted_units = "postprocess" in selected or any(
            (layout_of(item).sua / AUTOMATIC_METRICS_NAME).exists() for item in recording_ids
        )
        if gated == ["array-waveform-map"] and not has_sorted_units:
            # MUA-only map of an unsorted recording: no units, nothing to review.
            gated = []
        if gated and not args.ignore_manual_curation:
            page = group_dir("waveform_review") / "spike_waveform_review.html"
            apply_hint = shlex.join(
                [
                    *command_prefix(args),
                    "apply-waveform-curation",
                    "--derivatives",
                    str(args.output_root),
                    "--sorter",
                    sorter,
                    "--browser-csv",
                    "manual_waveform_review.csv",
                ]
            )
            if not args.execute:
                print(
                    "# MANUAL REVIEW GATE: the stages below run only after every "
                    f"recording has an applied, current review ({page}; "
                    "record a decision for each unit and enter your reviewer name).",
                    flush=True,
                )
            else:
                pending = review_pending([layout_of(item) for item in recording_ids])
                if pending:
                    generate_hint = ""
                    if not page.exists():
                        generate_hint = "\nGenerate the missing page with this driver and --stages export-waveform-review --execute."
                    raise ReviewPending(
                        "Manual SUA review is pending:\n"
                        + "\n".join(f"  {item}" for item in pending)
                        + generate_hint
                        + f"\n1. Open {page} and explicitly retain or exclude every "
                        "unit. Enter your reviewer name. P finds remaining pending cards.\n"
                        "2. Download the CSV from the page and apply it (omit "
                        "--browser-csv only when the page lists no unit at all):\n"
                        f"     {apply_hint}\n"
                        "3. Continue with the remaining stages (do not rerun "
                        "sort-prepared / postprocess, that would discard the "
                        f"review):\n     --stages {','.join(gated)}"
                    )
        for recording_id in recording_ids:
            layout = layout_of(recording_id)
            for stage in POST_REVIEW_RECORDING_STAGES:
                if stage not in selected:
                    continue
                if args.skip_completed and _per_recording_stage_completed(
                    stage,
                    layout,
                    pipeline_config,
                    getattr(args, "pulses", None),
                    events_path=args.events,
                    recording_path=recording_paths_by_id.get(recording_id),
                    quality_tiers=args.quality_tiers,
                    ignore_manual_curation=args.ignore_manual_curation,
                ):
                    print(f"# SKIP (completed & fresh): {recording_id} / {stage}", flush=True)
                    continue
                for command in per_recording_commands[recording_id][stage]:
                    _run(command, args.execute)
        if "cluster-waveforms-group" in selected:
            group_command = [
                *command_prefix(args),
                "cluster-waveforms-group",
                "--output-dir",
                str(group_dir("waveform_clustering")),
                "--config",
                str(args.config),
            ]
            if getattr(args, "recordings", None) is not None:
                group_command.extend(["--recordings", str(args.recordings)])
            decisions = group_dir("waveform_review") / "manual_waveform_decisions.csv"
            if args.ignore_manual_curation:
                group_command.append("--ignore-manual-curation")
            else:
                # This stage reads putative_waveform_classes.parquet directly, so
                # it never sees the curated quality table unit-features consumes.
                # The command requires the decisions and verifies, when it runs,
                # that they are still bound to every recording's current metrics.
                group_command.extend(["--manual-decisions", str(decisions)])
            for recording_id in recording_ids:
                group_command.extend(
                    [
                        "--waveform-table",
                        str(layout_of(recording_id).sua / "putative_waveform_classes.parquet"),
                    ]
                )
            _run(group_command, args.execute)
        if "cluster-baseline-activity" in selected:
            activity_command = [
                *command_prefix(args),
                "cluster-baseline-activity",
                "--recordings",
                str(args.recordings),
                "--events",
                str(args.events),
                "--baseline-label",
                str(baseline_label),
                "--label-column",
                str(args.label_column),
                "--output-dir",
                str(group_dir("baseline_activity_clustering")),
                "--config",
                str(args.config),
            ]
            for recording_id in recording_ids:
                layout = layout_of(recording_id)
                quality_name = AUTOMATIC_METRICS_NAME if args.ignore_manual_curation else CURATED_METRICS_NAME
                activity_command.extend(
                    [
                        "--unit-quality", str(layout.sua / quality_name),
                        "--spikes",
                        str(layout.features / "sorted_unit_spikes.parquet"),
                        "--bad-intervals",
                        str(layout.artifacts / "bad_intervals.parquet"),
                    ]
                )
            def _should_pass_raw_global_pulses() -> bool:
                raw_p = getattr(args, "pulses", None)
                if raw_p is None:
                    return False
                if "scan-artifacts" in selected:
                    return False
                raw_p_str = str(Path(raw_p).resolve())
                all_bound_in_artifacts = bool(recording_ids)
                for r_id in recording_ids:
                    r_lay = layout_of(r_id)
                    if (r_lay.pulses / "stim_pulses.parquet").is_file() or (
                        r_lay.artifacts / "stim_pulses.parquet"
                    ).is_file():
                        return False
                    art_man = read_run_manifest(run_manifest_path(r_lay.artifacts)) or {}
                    if raw_p_str not in (art_man.get("input_fingerprints") or {}):
                        all_bound_in_artifacts = False
                return not all_bound_in_artifacts

            activity_command.extend(["--quality-tiers", args.quality_tiers])
            activity_command.extend(_curation_flags(args))
            if _should_pass_raw_global_pulses():
                activity_command.extend(["--pulses", str(args.pulses)])
            _run(activity_command, args.execute)
        if "cluster-hierarchical-taxonomy" in selected:
            # Runs AFTER cluster-baseline-activity in STAGE_ORDER. The two views
            # are not alternatives to each other in the run: the flat A view is
            # the declared fallback and both tables stay readable, so the
            # taxonomy never overwrites or invalidates the flat assignments.
            taxonomy_command = [
                *command_prefix(args),
                "cluster-hierarchical-taxonomy",
                "--recordings",
                str(args.recordings),
                "--events",
                str(args.events),
                "--baseline-label",
                str(baseline_label),
                "--label-column",
                str(args.label_column),
                "--output-dir",
                str(group_dir("hierarchical_taxonomy")),
                "--config",
                str(args.config),
            ]
            for recording_id in recording_ids:
                layout = layout_of(recording_id)
                quality_name = AUTOMATIC_METRICS_NAME if args.ignore_manual_curation else CURATED_METRICS_NAME
                taxonomy_command.extend(
                    [
                        "--unit-quality", str(layout.sua / quality_name),
                        "--spikes",
                        str(layout.features / "sorted_unit_spikes.parquet"),
                        "--bad-intervals",
                        str(layout.artifacts / "bad_intervals.parquet"),
                    ]
                )
            # Level 1 consumes an EXISTING waveform solution. The group table is
            # preferred because its labels come from one fitted model shared
            # across recordings, so waveform_class_2 means the same morphology
            # stratum in every slice; the per-recording tables are the declared
            # fallback and each recording's numbering is then its own.
            taxonomy_waveform_classes = resolve_stage_input(
                "--waveform-classes (cluster-hierarchical-taxonomy)",
                waveform_classes_artifact,
                "cluster-waveforms-group",
                selected,
            )
            if taxonomy_waveform_classes is not None:
                taxonomy_command.extend(
                    ["--waveform-classes", str(taxonomy_waveform_classes)]
                )
            else:
                for recording_id in recording_ids:
                    per_recording = resolve_stage_input(
                        f"--waveform-table [{recording_id}] "
                        "(cluster-hierarchical-taxonomy)",
                        layout_of(recording_id).sua / "putative_waveform_classes.parquet",
                        "postprocess",
                        selected,
                    )
                    if per_recording is not None:
                        taxonomy_command.extend(
                            ["--waveform-table", str(per_recording)]
                        )
            taxonomy_command.extend(["--quality-tiers", args.quality_tiers])
            taxonomy_command.extend(_curation_flags(args))
            raw_p_tax = getattr(args, "pulses", None)
            pass_raw_tax_pulses = False
            if raw_p_tax is not None and "scan-artifacts" not in selected:
                has_any_sib = any(
                    (layout_of(r_id).pulses / "stim_pulses.parquet").is_file()
                    or (layout_of(r_id).artifacts / "stim_pulses.parquet").is_file()
                    for r_id in recording_ids
                )
                if not has_any_sib:
                    raw_p_str = str(Path(raw_p_tax).resolve())
                    all_bound = bool(recording_ids) and all(
                        raw_p_str
                        in (
                            (read_run_manifest(run_manifest_path(layout_of(r_id).artifacts)) or {}).get(
                                "input_fingerprints"
                            )
                            or {}
                        )
                        for r_id in recording_ids
                    )
                    pass_raw_tax_pulses = not all_bound
            if pass_raw_tax_pulses:
                taxonomy_command.extend(["--pulses", str(args.pulses)])
            _run(taxonomy_command, args.execute)
        if "sua-cluster-downstream" in selected:
            downstream_command = [
                *command_prefix(args),
                "sua-cluster-downstream",
                "--paired" if args.paired else "--independent",
                "--recordings",
                str(args.recordings),
                "--events",
                str(args.events),
                "--label-column",
                str(args.label_column),
                "--primary-view",
                str(args.primary_cluster_view),
                "--network-view",
                str(args.network_cluster_view),
                "--output-dir",
                str(group_dir("cluster_downstream")),
                "--config",
                str(args.config),
            ]
            for recording_id in recording_ids:
                layout = layout_of(recording_id)
                downstream_command.extend(
                    [
                        "--features",
                        str(layout.features / "unit_condition_features.parquet"),
                    ]
                )
                if args.network_cluster_view != "none":
                    edges_path = resolve_stage_input(
                        f"--network-edges [{recording_id}] (sua-cluster-downstream)",
                        layout.network / "sttc_edges.parquet",
                        "network",
                        selected,
                    )
                    if edges_path is not None:
                        downstream_command.extend(["--network-edges", str(edges_path)])
            waveform_classes = resolve_stage_input(
                "--waveform-classes (sua-cluster-downstream)",
                waveform_classes_artifact,
                "cluster-waveforms-group",
                selected,
            )
            if waveform_classes is not None:
                downstream_command.extend(["--waveform-classes", str(waveform_classes)])
            activity_classes = resolve_stage_input(
                "--baseline-activity-classes (sua-cluster-downstream)",
                baseline_activity_artifact,
                "cluster-baseline-activity",
                selected,
            )
            if activity_classes is not None:
                downstream_command.extend(
                    ["--baseline-activity-classes", str(activity_classes)]
                )
            taxonomy_classes = resolve_stage_input(
                "--hierarchical-taxonomy-classes (sua-cluster-downstream)",
                hierarchical_taxonomy_artifact,
                "cluster-hierarchical-taxonomy",
                selected,
            )
            if taxonomy_classes is not None:
                downstream_command.extend(
                    ["--hierarchical-taxonomy-classes", str(taxonomy_classes)]
                )
            _run(downstream_command, args.execute)
        if "phenotype-signatures" in selected:
            signature_command = [
                *command_prefix(args),
                "phenotype-signatures",
                "--recordings",
                str(args.recordings),
                "--events",
                str(args.events),
                "--signature-plan",
                str(args.signature_plan),
                "--output-dir",
                str(group_dir("phenotype_signatures")),
                "--config",
                str(args.config),
            ]
            for recording_id in recording_ids:
                layout = layout_of(recording_id)
                signature_command.extend(
                    [
                        "--features",
                        str(layout.features / "unit_condition_features.parquet"),
                        "--network-summary",
                        str(layout.network / "network_condition_summary.parquet"),
                        "--mua-rates",
                        str(layout.vendor_mua / "vendor_mua_condition_rates.parquet"),
                    ]
                )
            waveform_classes = resolve_stage_input(
                "--waveform-classes (phenotype-signatures)",
                waveform_classes_artifact,
                "cluster-waveforms-group",
                selected,
            )
            if waveform_classes is not None:
                signature_command.extend(["--waveform-classes", str(waveform_classes)])
            activity_classes = resolve_stage_input(
                "--baseline-activity-classes (phenotype-signatures)",
                baseline_activity_artifact,
                "cluster-baseline-activity",
                selected,
            )
            if activity_classes is not None:
                signature_command.extend(
                    ["--baseline-activity-classes", str(activity_classes)]
                )
            signature_command.extend(_optional_flag(
                "--hierarchical-taxonomy-classes", "taxonomy for phenotype-signatures",
                hierarchical_taxonomy_artifact, "cluster-hierarchical-taxonomy", selected,
            ))
            for recording_id in recording_ids:
                directory = layout_of(recording_id).lfp
                power = directory / "lfp_channel_band_power.parquet"
                if "lfp" not in selected and not power.exists():
                    continue
                if args.execute or "lfp" not in selected:
                    eligibility = directory / "lfp_eligibility.json"
                    if not eligibility.exists():
                        raise SystemExit(f"Missing LFP eligibility for {recording_id}: rerun lfp")
                    if not json.loads(eligibility.read_text())["eligible"]:
                        continue
                    if not power.is_file():
                        raise SystemExit(f"Missing eligible LFP band power for {recording_id}: rerun lfp")
                signature_command.extend(["--lfp-band-power", str(power)])
            _run(signature_command, args.execute)
        for stage in LATE_RECORDING_STAGES:
            if stage not in selected:
                continue
            for recording_id in recording_ids:
                for command in per_recording_commands[recording_id][stage]:
                    _run(command, args.execute)

    if not args.execute:
        execute_all()
        return 0
    try:
        execute_all()
    except ReviewPending as pending:
        print(str(pending), flush=True)
        run_entry["status"] = "awaiting_manual_review"
        run_entry["finished_at"] = datetime.now(timezone.utc).isoformat()
        _record_run(args.output_root, run_entry)
        return REVIEW_PENDING_EXIT_CODE
    except BaseException as error:
        run_entry["status"] = "failed"
        run_entry["error"] = f"{type(error).__name__}: {error}"
        run_entry["finished_at"] = datetime.now(timezone.utc).isoformat()
        _record_run(args.output_root, run_entry)
        raise
    run_entry["status"] = "completed"
    run_entry["finished_at"] = datetime.now(timezone.utc).isoformat()
    _record_run(args.output_root, run_entry)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
