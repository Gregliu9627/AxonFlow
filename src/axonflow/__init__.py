"""Public alias package for AxonFlow (`import axonflow` -> `maxone_mea`)."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys
from typing import Any

import maxone_mea
from maxone_mea import __version__

__all__ = ["__version__", "maxone_mea"]


class _AxonFlowAliasLoader(importlib.abc.Loader):
    def __init__(self, target_name: str) -> None:
        self._target_name = target_name

    def create_module(self, spec: importlib.machinery.ModuleSpec):
        module = importlib.import_module(self._target_name)
        sys.modules[spec.name] = module
        return module

    def exec_module(self, module) -> None:
        return None


class _AxonFlowAliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path=None, target=None):
        if not fullname.startswith("axonflow."):
            return None
        target_name = "maxone_mea." + fullname[len("axonflow.") :]
        try:
            target_spec = importlib.util.find_spec(target_name)
        except (ImportError, ValueError):
            return None
        if target_spec is None:
            return None
        return importlib.machinery.ModuleSpec(
            fullname,
            _AxonFlowAliasLoader(target_name),
            is_package=target_spec.submodule_search_locations is not None,
        )


if not any(isinstance(f, _AxonFlowAliasFinder) for f in sys.meta_path):
    sys.meta_path.append(_AxonFlowAliasFinder())


def __getattr__(name: str) -> Any:
    if hasattr(maxone_mea, name):
        return getattr(maxone_mea, name)
    target = f"maxone_mea.{name}"
    try:
        module = importlib.import_module(target)
    except ModuleNotFoundError as exc:
        if exc.name == target:
            raise AttributeError(f"module 'axonflow' has no attribute {name!r}") from exc
        raise
    sys.modules[f"axonflow.{name}"] = module
    return module
