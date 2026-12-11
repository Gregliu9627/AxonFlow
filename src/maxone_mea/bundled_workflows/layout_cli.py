"""Shared command line of the per-recording workflow scripts.

Every workflow script takes the same three arguments and resolves all of its
input and output directories through ``maxone_mea.paths``; none of them reads
its location from environment variables or builds directory names itself.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

PIPELINE_SRC = Path(__file__).resolve().parents[2]
if (PIPELINE_SRC / "maxone_mea" / "__init__.py").is_file() and str(PIPELINE_SRC) not in sys.path:
    sys.path.insert(0, str(PIPELINE_SRC))

from maxone_mea.config import load_config  # noqa: E402
from maxone_mea.paths import ProjectLayout, run_manifest_path  # noqa: E402
from maxone_mea.provenance import (  # noqa: E402
    input_fingerprint, read_run_manifest, require_current_waveform_group, stale_manifest_config,
    stale_manifest_inputs,
)

# Placeholder of the module-level directory globals until configure() runs.
UNCONFIGURED = Path("UNCONFIGURED_RUN_configure_FIRST")


def parse_layout_args(description: str | None, argv: list[str] | None = None) -> ProjectLayout:
    """Parse ``--derivatives/--recording-id/--sorter/--events`` into a resolved layout."""
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--derivatives",
        type=Path,
        required=True,
        help="Derivatives root (holds metadata/, recordings/ and group/).",
    )
    parser.add_argument(
        "--recording-id",
        required=True,
        help="Recording to analyze (a directory under <derivatives>/recordings/).",
    )
    parser.add_argument(
        "--sorter",
        help="Sorter tree to analyze; detected when only one carries SUA.",
    )
    parser.add_argument(
        "--events",
        type=Path,
        required=True,
        help=(
            "The reviewed events table the upstream stages ran with. It is "
            "never looked up under the derivatives root: a stale copy there "
            "would silently move every phase boundary."
        ),
    )
    parser.add_argument("--config", type=Path, help="Pipeline YAML. Defaults to the configuration saved by postprocess.")
    parser.add_argument("--ignore-manual-curation", action="store_true")
    args = parser.parse_args(argv)
    if not args.events.is_file():
        raise SystemExit(f"Reviewed events table not found: {args.events}")
    try:
        layout = ProjectLayout.resolve(
            args.derivatives, args.recording_id, args.sorter, events=args.events
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    require_events_used_upstream(layout)
    return replace(layout, config_path=args.config, ignore_manual_curation=args.ignore_manual_curation)


def workflow_config(layout: ProjectLayout, *, require_config: bool = False) -> dict:
    path = run_manifest_path(layout.sua)
    manifest = read_run_manifest(path) or {}
    if require_config and layout.config_path is None and not manifest:
        raise SystemExit(
            f"No postprocess run manifest found at {path} and no --config YAML was supplied. "
            "Pass --config <pipeline.yaml> or regenerate postprocess."
        )
    config = load_config(layout.config_path) if layout.config_path is not None else manifest.get("config", {})
    if manifest:
        issues = stale_manifest_config(path, config)
        if issues:
            raise SystemExit(f"{path}: {issues[0]['reason']}. Regenerate postprocess and its dependent stages.")
    return config


def require_current_detailed_analysis(layout: ProjectLayout) -> None:
    """Verify the numerical analysis behind a standalone detailed replot."""
    path = run_manifest_path(layout.sua_detailed)
    config = workflow_config(layout, require_config=True)
    issues = stale_manifest_inputs(path) + stale_manifest_config(path, config)
    if issues:
        issue = issues[0]
        raise SystemExit(f"{issue['path']}: {issue['reason']}. Use the analysis YAML or rerun sua-detailed.")
    manifest = read_run_manifest(path) or {}
    wc = manifest.get("waveform_clustering") or {}
    global_assign = layout.group("waveform_clustering") / "global_waveform_cluster_assignments.parquet"
    if wc.get("global_cross_recording_model_used"):
        try:
            require_current_waveform_group(
                layout.group("waveform_clustering"), layout.sua / "putative_waveform_classes.parquet", config,
                allow_unreviewed=not manifest.get("manual_waveform_curation_applied", False),
            )
        except ValueError as exc:
            raise SystemExit(f"{path}: {exc}. Rerun cluster-waveforms/sua-detailed.") from exc
    elif global_assign.is_file():
        raise SystemExit(
            f"{path}: sua-detailed ran without the global cross-recording waveform model, "
            f"but {global_assign} now exists. Rerun sua-detailed so plots reflect the cohort waveform model."
        )


def require_events_used_upstream(layout: ProjectLayout) -> None:
    """Refuse an events table other than the one unit-features was computed with.

    Rates, PSTHs and phase boundaries drawn from a different table than the
    features they are plotted against would describe two different protocols.
    A features manifest without fingerprints cannot be
    compared and is left to the driver's upstream check.
    """
    manifest = read_run_manifest(run_manifest_path(layout.features)) or {}
    recorded = manifest.get("input_fingerprints")
    if not isinstance(recorded, dict) or not recorded:
        return
    current = input_fingerprint(layout.events)
    if current not in recorded.values():
        raise SystemExit(
            f"{layout.events} is not the events table unit-features was computed "
            f"with for {layout.recording} (see {run_manifest_path(layout.features)}). "
            "Pass the same reviewed table, or rerun unit-features and the stages "
            "after it with the new one."
        )
