"""Public alias package for AxonFlow (`import axonflow` -> `maxone_mea`)."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
from typing import Any

import maxone_mea
from maxone_mea import __version__

__all__ = ["__version__", "maxone_mea"]


class _AxonFlowAliasLoader(importlib.abc.Loader):
    def __init__(self, target_name: str) -> None:
        self._target_name = target_name
        self._orig_spec: importlib.machinery.ModuleSpec | None = None

    def create_module(self, spec: importlib.machinery.ModuleSpec):
        module = importlib.import_module(self._target_name)
        self._orig_spec = getattr(module, "__spec__", None)
        sys.modules[spec.name] = module
        return module

    def exec_module(self, module) -> None:
        if self._orig_spec is not None:
            module.__spec__ = self._orig_spec
        return None


class _AxonFlowAliasFinder(importlib.abc.MetaPathFinder):
    def __init__(self, prefix: str = "axonflow.") -> None:
        self._prefix = prefix

    def find_spec(self, fullname: str, path=None, target=None):
        if not fullname.startswith(self._prefix):
            return None
        target_name = "maxone_mea." + fullname[len(self._prefix) :]
        try:
            target_spec = importlib.util.find_spec(target_name)
        except (ImportError, ValueError):
            return None
        if target_spec is None:
            return None
        alias_spec = importlib.machinery.ModuleSpec(
            fullname,
            _AxonFlowAliasLoader(target_name),
            origin=target_spec.origin,
            is_package=target_spec.submodule_search_locations is not None,
        )
        if target_spec.submodule_search_locations is not None:
            alias_spec.submodule_search_locations = list(target_spec.submodule_search_locations)
        return alias_spec


def _install_alias_finder(prefix: str) -> None:
    if not any(
        isinstance(f, _AxonFlowAliasFinder) and f._prefix == prefix
        for f in sys.meta_path
    ):
        # Insert ahead of built-in PathFinder so nested subpackage imports
        # (e.g. `axonflow.core.bundle`) never execute a duplicate module via
        # `maxone_mea.<subpkg>.__path__`.
        sys.meta_path.insert(0, _AxonFlowAliasFinder(prefix))


_install_alias_finder("axonflow.")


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
