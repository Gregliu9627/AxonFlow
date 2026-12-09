#!/usr/bin/env python3
"""Plan or run the detailed SUA analysis and figure scripts for one recording.

Generic three-role wash-in/washout analysis: it drives analyze_sua_detailed.py
(waveform clustering, activity-pattern classification, rasters, PSTHs,
representative waveforms), plot_sua_detailed.py, and plot_summary.py with the
same --derivatives / --recording-id / --sorter arguments. Nothing about the
protocol, drug, phase times, or unit counts is hard-coded; the scripts resolve
phase roles and counts from the reviewed events and data tables, and every
directory through maxone_mea.paths.

The same scripts run as the opt-in `sua-detailed` and `summary-figures` stages
of run_pipeline.py, which additionally checks that their upstream results are
current; prefer those stages for a whole cohort.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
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
        help="Recording under <derivatives>/recordings/ (sorted and curated).",
    )
    parser.add_argument(
        "--sorter", help="Sorter tree to analyze; detected when only one carries SUA."
    )
    parser.add_argument(
        "--events",
        type=Path,
        required=True,
        help="The reviewed events table the upstream stages ran with.",
    )
    parser.add_argument("--config", type=Path, help="Use this pipeline YAML for the detailed and figure stages.")
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    pipeline = Path(__file__).resolve().parent.parent
    workflow_dir = pipeline / "workflows"
    # analyze must precede the detailed plots (they read its tables); the summary
    # figure reads the upstream pipeline outputs and is order-independent.
    scripts = (
        "analyze_sua_detailed.py",
        "plot_sua_detailed.py",
        "plot_summary.py",
    )
    layout_arguments = [
        "--derivatives",
        str(args.derivatives.expanduser().resolve()),
        "--recording-id",
        args.recording_id,
        "--events",
        str(args.events.expanduser().resolve()),
    ]
    if args.config:
        bundled_src_path = pipeline / "src"
        if (bundled_src_path / "maxone_mea" / "__init__.py").is_file() and str(bundled_src_path) not in sys.path:
            sys.path.insert(0, str(bundled_src_path))
        from maxone_mea.config import resolve_config_path

        layout_arguments += ["--config", str(resolve_config_path(args.config))]
    if args.sorter:
        layout_arguments += ["--sorter", args.sorter]
    environment = os.environ.copy()
    bundled_src = str(pipeline / "src")
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = bundled_src if not existing else f"{bundled_src}:{existing}"
    for name in scripts:
        command = [sys.executable, str(workflow_dir / name), *layout_arguments]
        print(shlex.join(command), flush=True)
        if args.execute:
            subprocess.run(command, env=environment, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
