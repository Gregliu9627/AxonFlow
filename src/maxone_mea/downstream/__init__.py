"""Guardrailed downstream analysis primitives for personalized MEA experimental designs.

All downstream analyses — both Repo A's built-in standard recipes and Repo C's
custom AI-authored pharmacology/screening scripts — consume the frozen
``CanonicalMEABundle`` through these invariant-enforcing primitives:

1. ``ExposureClock``: Subtracts ``bad_intervals`` and stimulus blanking dead-zones
   on every custom window and enforces complete entity x window grids (explicit 0 Hz rows).
2. ``BaselineAnchor`` (& ``detrend_rundown``, ``verify_terminal_viability``):
   Prohibits treatment/challenge leakage into baseline normalization and removes
   slow ex-vivo rundown bias.
3. ``EvokedResponseExtractor``: Pulse-locked PSTH, response probability, first-spike
   latency/jitter, and paired-pulse ratios across blocker/washout phases.
4. ``ChallengeKineticsExtractor``: Transient peak, onset latency, mask-weighted AUC,
   and depolarization-block detection for High-K+ / agonist challenges.
5. ``SubjectInferenceEngine``: Blocks unit/electrode pseudoreplication, runs
   time-matched Vehicle Difference-in-Differences, and scores multi-dimensional
   Disease Rescue trajectories with explicit neurotoxicity/silencing penalties.
6. ``validate_custom_analysis_dir``: Verifies exit contracts on custom downstream
   output directories before tables or figures are reported.

Submodules are loaded lazily via PEP 562 ``__getattr__`` so lightweight primitives
such as ``ExposureClock`` do not eagerly import heavy ML backends (e.g. ``sklearn``).
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BUNDLE_LOCK_NAME": ("..core.bundle", "BUNDLE_LOCK_NAME"),
    "CanonicalMEABundle": ("..core.bundle", "CanonicalMEABundle"),
    "bundle_lock_path": ("..core.bundle", "bundle_lock_path"),
    "freeze_canonical_bundle": ("..core.bundle", "freeze_canonical_bundle"),
    "load_canonical_bundle": ("..core.bundle", "load_canonical_bundle"),
    "BaselineAnchor": (".baseline", "BaselineAnchor"),
    "detrend_rundown": (".baseline", "detrend_rundown"),
    "verify_terminal_viability": (".baseline", "verify_terminal_viability"),
    "ComparisonSpec": (".comparison", "ComparisonSpec"),
    "run_unified_cohort_comparison": (".comparison", "run_unified_cohort_comparison"),
    "ChallengeKineticsExtractor": (".evoked", "ChallengeKineticsExtractor"),
    "EvokedResponseExtractor": (".evoked", "EvokedResponseExtractor"),
    "ExposureClock": (".exposure", "ExposureClock"),
    "SubjectInferenceEngine": (".inference", "SubjectInferenceEngine"),
    "assert_inference_unit_table": (".inference", "assert_inference_unit_table"),
    "bh_adjust": (".inference", "bh_adjust"),
    "OKABE_ITO_PALETTE": (".plotting", "OKABE_ITO_PALETTE"),
    "build_cohort_palette": (".plotting", "build_cohort_palette"),
    "despine_axes": (".plotting", "despine_axes"),
    "place_smart_legend": (".plotting", "place_smart_legend"),
    "plot_paired_trajectory_and_shift_panel": (".plotting", "plot_paired_trajectory_and_shift_panel"),
    "plot_raster_and_dual_psth": (".plotting", "plot_raster_and_dual_psth"),
    "plot_unified_group_comparison_grid": (".plotting", "plot_unified_group_comparison_grid"),
    "plot_waveform_and_array_atlas": (".plotting", "plot_waveform_and_array_atlas"),
    "publication_style_context": (".plotting", "publication_style_context"),
    "resolve_stratum_column": (".plotting", "resolve_stratum_column"),
    "save_publication_figure": (".plotting", "save_publication_figure"),
    "format_bundle_inspection_markdown": (".preflight", "format_bundle_inspection_markdown"),
    "inspect_bundle_capabilities": (".preflight", "inspect_bundle_capabilities"),
    "CustomAnalysisSession": (".session", "CustomAnalysisSession"),
    "classify_semantic_stage": (".validator", "classify_semantic_stage"),
    "validate_custom_analysis_dir": (".validator", "validate_custom_analysis_dir"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    rel_module, attr = target
    mod = importlib.import_module(rel_module, __name__)
    val = getattr(mod, attr)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
