#!/usr/bin/env python3
"""Run the bundled generic pipeline driver with its bundled source on PYTHONPATH."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
PIPELINE = HERE.parent


def main() -> int:
    environment = os.environ.copy()
    bundled_src = str(PIPELINE / "src")
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = bundled_src if not existing else f"{bundled_src}:{existing}"
    command = [
        sys.executable,
        str(PIPELINE / "workflows" / "run_mea_pipeline.py"),
        *sys.argv[1:],
    ]
    return subprocess.run(command, env=environment, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
