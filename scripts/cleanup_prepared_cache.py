#!/usr/bin/env python3
"""Inventory or explicitly remove reproducible prepared_ap/recording.dat caches."""

from __future__ import annotations

from pathlib import Path
import sys

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from maxone_mea.cli_human.cache_cleaner import candidates, main, parse_args  # noqa: E402

__all__ = ["candidates", "main", "parse_args"]

if __name__ == "__main__":
    raise SystemExit(main())
