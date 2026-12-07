#!/usr/bin/env python3
"""Direct standalone launcher for the `mea` CLI without requiring editable install."""

from __future__ import annotations

from pathlib import Path
import sys

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from maxone_mea.cli import app  # noqa: E402

if __name__ == "__main__":
    app()
