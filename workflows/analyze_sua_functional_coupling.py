#!/usr/bin/env python3
"""Compatibility alias of `maxone_mea.bundled_workflows.analyze_sua_functional_coupling` (the packaged single source of truth)."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

_impl = importlib.import_module("maxone_mea.bundled_workflows.analyze_sua_functional_coupling")

if __name__ == "__main__":
    _main = getattr(_impl, "main", None)
    if _main is None:
        import runpy

        runpy.run_module("maxone_mea.bundled_workflows.analyze_sua_functional_coupling", run_name="__main__")
    else:
        raise SystemExit(_main())
else:
    # Importing `workflows/analyze_sua_functional_coupling.py` yields the packaged module itself, so monkeypatching works.
    sys.modules[__name__] = _impl
