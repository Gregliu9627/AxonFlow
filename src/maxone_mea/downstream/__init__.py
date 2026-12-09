"""Guardrailed downstream analysis primitives for personalized MEA experimental designs.

All downstream analyses — both Repo A's built-in standard recipes and Repo C's
custom AI-authored pharmacology/screening scripts — consume the frozen
``CanonicalMEABundle`` through these five invariant-enforcing primitives:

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
"""

from ..core.bundle import (
    BUNDLE_LOCK_NAME,
    CanonicalMEABundle,
    bundle_lock_path,
    freeze_canonical_bundle,
    load_canonical_bundle,
)
from .baseline import (
    BaselineAnchor,
    detrend_rundown,
    verify_terminal_viability,
)
from .evoked import (
    ChallengeKineticsExtractor,
    EvokedResponseExtractor,
)
from .exposure import ExposureClock
from .inference import (
    SubjectInferenceEngine,
    assert_inference_unit_table,
    bh_adjust,
)

__all__ = [
    "BUNDLE_LOCK_NAME",
    "BaselineAnchor",
    "CanonicalMEABundle",
    "ChallengeKineticsExtractor",
    "EvokedResponseExtractor",
    "ExposureClock",
    "SubjectInferenceEngine",
    "assert_inference_unit_table",
    "bh_adjust",
    "bundle_lock_path",
    "detrend_rundown",
    "freeze_canonical_bundle",
    "load_canonical_bundle",
    "verify_terminal_viability",
]
