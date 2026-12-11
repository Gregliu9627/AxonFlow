"""Public alias package matching PyPI distribution `axonflow-mea` (`import axonflow_mea` -> `maxone_mea`)."""

from __future__ import annotations

import importlib
import sys
from typing import Any

import maxone_mea
from axonflow import _install_alias_finder
from maxone_mea import __version__

__all__ = ["__version__", "maxone_mea"]

_install_alias_finder("axonflow_mea.")


def __getattr__(name: str) -> Any:
    if hasattr(maxone_mea, name):
        return getattr(maxone_mea, name)
    target = f"maxone_mea.{name}"
    try:
        module = importlib.import_module(target)
    except ModuleNotFoundError as exc:
        if exc.name == target:
            raise AttributeError(f"module 'axonflow_mea' has no attribute {name!r}") from exc
        raise
    sys.modules[f"axonflow_mea.{name}"] = module
    return module
