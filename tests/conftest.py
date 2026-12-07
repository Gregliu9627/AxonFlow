"""Ensure local `src/` is imported first and cap BLAS thread oversubscription during tests."""

from __future__ import annotations

import os
from pathlib import Path
import sys

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
_existing_pp = os.environ.get("PYTHONPATH", "")
if _SRC not in _existing_pp.split(":"):
    os.environ["PYTHONPATH"] = f"{_SRC}:{_existing_pp}" if _existing_pp else _SRC
