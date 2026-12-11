from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

BUNDLED_CONFIGS_DIR = Path(__file__).resolve().parent / "bundled_configs"


def bundled_config_path(name: str = "default.yaml") -> Path:
    """Resolve a packaged YAML config inside `maxone_mea/bundled_configs` (wheel-safe)."""
    candidate = BUNDLED_CONFIGS_DIR / name
    if candidate.is_file():
        return candidate
    repo_fallback = Path(__file__).resolve().parents[2] / "configs" / name
    return repo_fallback


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if value is None and isinstance(merged.get(key), dict):
            continue
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def resolve_config_path(raw_path: str | Path, *, relative_anchor: Path | None = None) -> Path:
    """Resolve a pipeline YAML path cleanly across CWD, relative `extends:` anchor, and bundled configs.

    When resolving a relative `extends:` target (`relative_anchor is not None`),
    the declaring config's directory ALWAYS takes precedence over the caller's
    current working directory so moving CWD never hijacks config inheritance.
    """
    path = Path(raw_path).expanduser()
    if path.is_absolute():
        if path.is_file():
            return path.resolve()
        # If an absolute path stored inside an older project.yaml pointed to a moved checkout's configs/<name>.yaml
        if path.parent.name in {"configs", "bundled_configs"} and (BUNDLED_CONFIGS_DIR / path.name).is_file():
            return (BUNDLED_CONFIGS_DIR / path.name).resolve()
        return path.resolve()

    if relative_anchor is not None:
        anchored = relative_anchor / path
        if anchored.is_file():
            return anchored.resolve()
    else:
        if path.is_file():
            return path.resolve()

    is_bare_name = len(path.parts) == 1
    is_bundled_shorthand = len(path.parts) == 2 and path.parts[0] in {"configs", "bundled_configs"}
    if (is_bare_name or is_bundled_shorthand) and (BUNDLED_CONFIGS_DIR / path.name).is_file():
        return (BUNDLED_CONFIGS_DIR / path.name).resolve()
    pkg_root = Path(__file__).resolve().parents[2]
    candidates = [pkg_root / path]
    if is_bare_name or is_bundled_shorthand:
        candidates.append(pkg_root / "configs" / path.name)
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    if relative_anchor is not None and path.is_file():
        return path.resolve()
    if relative_anchor is not None:
        return (relative_anchor / path).resolve()
    return path.resolve()


_resolve_config_file = resolve_config_path


def _load_yaml_mapping(resolved: Path) -> dict[str, Any]:
    with resolved.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(
            f"Pipeline config {resolved} must be a YAML mapping (dict), got {type(loaded).__name__}"
        )
    return loaded


def load_config(
    path: str | Path,
    override_path: str | Path | None = None,
    *,
    _seen: frozenset[Path] = frozenset(),
) -> dict[str, Any]:
    resolved = _resolve_config_file(path)
    if resolved in _seen:
        chain = " -> ".join(str(p) for p in sorted(_seen))
        raise ValueError(f"Circular config extends chain detected at {resolved} (visited: {chain})")
    config = _load_yaml_mapping(resolved)
    parent = config.pop("extends", None)
    if parent is not None:
        if not isinstance(parent, (str, Path)) or not str(parent).strip():
            raise ValueError(f"Invalid 'extends' value {parent!r} in pipeline config {resolved}")
        parent_path = _resolve_config_file(parent, relative_anchor=resolved.parent)
        config = _deep_merge(load_config(parent_path, _seen=_seen | {resolved}), config)
    if override_path is not None:
        ov_resolved = _resolve_config_file(override_path)
        override = load_config(ov_resolved, _seen=frozenset())
        config = _deep_merge(config, override)
    return config
