"""Two-level group-blind SUA taxonomy: waveform strata x within-stratum activity.

WHY THIS MODULE EXISTS
======================

The flat A view (:mod:`maxone_mea.activity_clusters`) fits baseline
activity/dynamics ACROSS ALL curated units at once, pooling every putative
waveform class into one feature space. The reference pipeline (ephysflow)
deliberately DELETED exactly that design and documented the reason: activity
patterns are only comparable WITHIN a putative waveform class, so a flat
all-unit activity fit

    "可能把不同 waveform 类别的细胞混入同一群"

("may mix cells of different waveform classes into the same group") and lets an
unreliable waveform assumption propagate downstream unchallenged.

The scientific content of that objection is concrete. A narrow-spiking
interneuron firing at 20 Hz and a broad-spiking pyramidal-like unit firing at
20 Hz are NOT the same activity phenotype: the same rate means different things
against different intrinsic backgrounds, and the ISI/burst/ACG statistics that
describe "20 Hz" differ systematically between the two populations. Pooling
them makes the A view partly a noisy proxy for the W view — the A clusters
recover the waveform split, badly, and are then reported as if they were an
independent phenotype axis. Two views that secretly measure one thing are worse
than one view, because their agreement looks like corroboration.

The fix is not to add waveform features to the A view (that would make A a
worse W). It is to make the waveform assignment a STRATUM and fit activity
inside it:

    Level 1  waveform strata   consumed VERBATIM from the W view, never refitted
    Level 2  activity leaves   fitted INSIDE each stratum, on stratum-local
                               standardized coordinates

THREE DESIGN DECISIONS THAT MAKE NESTING SAFE
=============================================

1. **Depth is earned.** Nesting multiplies the number of reported taxa while
   dividing the units available to support each one. A stratum with fewer than
   ``min_stratum_units`` units, or spanning fewer than ``min_stratum_subjects``
   independent subjects, is NOT subdivided: it stays whole and BECOMES the
   terminal taxon, with an explicit reason recorded per stratum. A two-level
   taxonomy that always splits is a machine for manufacturing cell types.

2. **An unsplit stratum's membership does not depend on activity-feature
   eligibility.** When a stratum is not subdivided, EVERY unit in the stratum
   is a member of that terminal taxon — including units that would have been
   excluded from an activity FIT (too few baseline spikes, too few gap-safe ISI
   pairs, too few ACG pairs). Using the fit-eligible subset there would delete
   real units from a taxon that was never fitted in the first place, silently
   and in a way that correlates with firing rate. See
   :func:`_terminal_stratum_assignment`.

3. **Cross-method consensus is advisory at level 2, not a gate.** Within a
   stratum n is small, and an independently fitted K-means/Ward partner
   routinely disagrees with a GMM for reasons of sample size alone. Gating on
   that would force-split (when a partner happens to agree on a spurious split)
   or force-collapse (whenever the partner is merely underpowered) — neither is
   evidence about the biology. The agreement ARI, the partner model id and the
   ``consensus_partner_status`` are still computed and reported for every
   level-2 candidate, and ``method_consensus_required`` records the regime that
   was applied.

GROUP-BLINDNESS
===============

Experimental group labels never reach feature construction, fitting, model
selection, label ordering, or validation. Columns that could carry a group,
treatment, dose, or response annotation are dropped from the fitting frame
before anything is standardized, and the names of any that were dropped are
reported in the manifest (see :data:`GROUP_ANNOTATION_COLUMNS`). The manifest
flags are machine-checkable, not decorative: the tests assert them.

WHAT THE TAXA ARE NOT
=====================

See :data:`HIERARCHICAL_TAXONOMY_INTERPRETATION`. The same prohibition list the
W view carries applies here, plus one more: a taxon is not a treatment-response
class, because nothing after the declared baseline entered the fit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .activity_clusters import (
    ACTIVITY_FEATURES,
    ACTIVITY_SCALER_NAME,
    _stability_group_column,
    activity_cluster_label_map,
    build_activity_feature_matrix,
    fit_activity_partition_grid,
)
from .clustering import stratum_min_cluster_size


#: Long-form interpretation contract carried on every exported taxonomy row.
#:
#: Worded after ``celltypes.WAVEFORM_PHENOTYPE_INTERPRETATION``: naming what the
#: labels are NOT matters more than naming what they are, because a two-level
#: label like ``W1-A2`` invites cell-type reading far more strongly than a bare
#: cluster index does — it LOOKS like a taxonomy, so a reader supplies the
#: missing biology themselves. The claim this view can make is narrow: units in
#: different taxa have different extracellular waveform shapes and/or different
#: baseline activity statistics. That is the whole claim, and it is stated on
#: every row rather than once in a README, because a downstream consumer
#: typically reads one parquet file and never sees the prose that qualified it.
HIERARCHICAL_TAXONOMY_INTERPRETATION = (
    "anonymous two-level stratum only: an extracellular waveform morphology "
    "stratum consumed verbatim from the waveform view, subdivided (only where "
    "depth was earned) by declared-baseline-only activity/dynamics fitted "
    "WITHIN that stratum. NOT a fast-spiking (FS) vs regular-spiking (RS) "
    "label; NOT an excitatory vs inhibitory label; NOT transmitter identity "
    "(GABAergic/glutamatergic/modulatory); NOT an intrinsic current-injection "
    "phenotype; NOT a treatment-response class (nothing after the declared "
    "baseline entered the fit). Labels are unnamed morphology-by-activity "
    "strata whose cell-type meaning is undetermined without molecular, "
    "optotagged, or intracellular ground truth."
)

#: One-line form of the same contract, for tables where a paragraph per row is
#: impractical. Same claim, same prohibitions, fewer bytes.
HIERARCHICAL_TAXONOMY_INTERPRETATION_SHORT = (
    "anonymous waveform-stratum x baseline-activity taxon; not FS/RS, not "
    "excitatory/inhibitory, not transmitter identity, not intrinsic "
    "phenotype, not a treatment-response class"
)

#: Level-1 provenance. ``refit`` is False and ``selected_method`` names the W
#: view's own validated solution: level 1 has no model of its own to select.
LEVEL1_REFIT = False
LEVEL1_SELECTED_METHOD = "waveform_view_validated_solution"
LEVEL1_SELECTION_REASON = (
    "level1_consumes_the_confirmatory_waveform_view_solution_verbatim_so_no_"
    "second_differently_gated_waveform_vocabulary_can_exist"
)

#: The declared fallback when the W view found no waveform structure. This is
#: NOT a parallel paradigm and NOT a hierarchy manufactured on top of a null:
#: the W view reported one continuum, so level 1 has exactly ONE stratum
#: containing every unit the W view placed, and any level-2 structure found
#: inside it is simply the flat A view refitted on that same population.
CONTINUUM_SELECTION_REASON = (
    "waveform_view_returned_single_waveform_continuum_declared_fallback_one_"
    "all_unit_stratum_not_a_parallel_paradigm"
)
WITHHELD_SELECTION_REASON = (
    "withheld_by_waveform_view_label_consumed_verbatim_not_re_adjudicated"
)
MISSING_SELECTION_REASON = (
    "unit_has_activity_features_but_no_row_in_the_waveform_view_table_so_it_"
    "has_no_stratum_and_is_never_silently_clustered"
)

#: Level-1 stratum statuses. Exactly four disjoint outcomes, mirroring the
#: reference pipeline.
STRATUM_STATUS_CLASS = "waveform_class_stratum"
STRATUM_STATUS_CONTINUUM = "single_waveform_continuum_all_unit_stratum"
STRATUM_STATUS_WITHHELD = "withheld_by_waveform_view"
STRATUM_STATUS_MISSING = "missing_from_waveform_view_not_clustered"

#: Label used for units that have activity features but no row at all in the
#: waveform table. It deliberately contains the token ``unassigned`` so that
#: even a generic accept-list (one that has never heard of this view) rejects
#: it; the precise machine-readable status lives in
#: ``hier_leaf_status`` / ``hier_waveform_stratum_status``.
MISSING_STRATUM_LABEL = "unassigned_missing_from_waveform_view"

#: Stratum code for the ``single_waveform_continuum`` fallback stratum. Chosen
#: so it can never collide with a ``waveform_class_N`` code (``W1``, ``W2``,
#: ...) and so a reader can see at a glance that this stratum is "all units",
#: not "class number all".
CONTINUUM_STRATUM_CODE = "Wall"

#: Accepted terminal-taxon labels of this view: a stratum that was not
#: subdivided (``W1``, ``Wall``) or a within-stratum activity leaf
#: (``W1-A2``). Deliberately disjoint from the flat A view's ``A\\d+``
#: namespace, so an integrated table can never confuse a nested leaf with a
#: whole-cohort activity cluster. ``cluster_downstream`` imports this pattern
#: rather than restating it, so there is one definition of "accepted here".
HIERARCHICAL_LEAF_PATTERN = r"^W(?:\d+|all)(?:-A\d+)?$"

_WAVEFORM_CLASS_PATTERN = re.compile(r"^waveform_class_(\d+)$")

#: Columns that may carry an experimental group / treatment / dose / response
#: annotation. They are dropped from the fitting frame before anything is
#: standardized, and the dropped names are reported in the manifest. Dropping
#: with disclosure (rather than raising) is deliberate: an upstream feature
#: table may legitimately carry annotation columns for joining, and what must
#: be guaranteed is that they cannot reach the fit — which a drop guarantees
#: and a promise does not.
GROUP_ANNOTATION_COLUMNS = (
    "group",
    "group_label",
    "groups",
    "arm",
    "cohort",
    "genotype",
    "treatment",
    "treatment_group",
    "drug",
    "dose",
    "concentration",
    "condition",
    "phase",
    "response",
    "responder",
    "activity_pattern",
)


@dataclass
class HierarchicalTaxonomyResult:
    """Every table the taxonomy stage writes, plus the group-blindness manifest.

    ``assignments``
        One row per unit in the activity-feature universe. Never fewer: a unit
        is always given an explicit stratum and leaf status, never dropped.
    ``stratum_summary``
        One row per level-1 stratum: sizes, subject coverage, leaf inventory.
    ``level2_model_diagnostics``
        The per-candidate diagnostics of every level-2 fit, concatenated with
        the stratum columns. Strata that were never fitted contribute no rows;
        their reason lives in ``selection_summary``, which is exhaustive.
    ``exclusions``
        Level-1 withholding and level-2 fit exclusions in one table, with
        ``excluded_from_taxonomy_membership`` distinguishing "not fitted" from
        "not a member" (see design decision 2).
    ``feature_manifest``
        The A-view feature/scaler contract, per stratum, disclosing that the
        scaler was fitted WITHIN the stratum.
    ``selection_summary``
        Exactly one row per stratum: the level-1 and level-2 audit trail.
    ``group_blindness_manifest``
        One row of machine-checkable leakage flags.
    """

    assignments: pd.DataFrame
    stratum_summary: pd.DataFrame
    level2_model_diagnostics: pd.DataFrame
    exclusions: pd.DataFrame
    feature_manifest: pd.DataFrame
    selection_summary: pd.DataFrame
    group_blindness_manifest: pd.DataFrame


def _require_columns(table: pd.DataFrame, required: set[str], context: str) -> None:
    missing = sorted(required - set(table))
    if missing:
        raise ValueError(f"{context} is missing: {missing}")


def _with_unit_key(table: pd.DataFrame, context: str) -> pd.DataFrame:
    """Normalize the unit key columns and (re)derive ``unit_key``.

    ``unit_key`` is always recomputed rather than trusted: two tables written by
    different stages must agree on the key, and a stale or differently-formatted
    key column would silently produce an all-NaN merge instead of a loud error.
    """
    _require_columns(table, {"recording_id", "unit_id"}, context)
    result = table.copy()
    result["recording_id"] = result["recording_id"].astype(str)
    result["unit_id"] = result["unit_id"].astype(str)
    result["unit_key"] = result["recording_id"] + "::" + result["unit_id"]
    return result


def waveform_stratum_code(label: str) -> str:
    """Map a level-1 stratum label to its short leaf-namespace code.

    ``waveform_class_3`` -> ``W3`` keeps the W view's OWN numbering (which is
    canonically ordered narrow-to-broad), so level 1 renames nothing.
    ``single_waveform_continuum`` -> ``Wall``.
    """
    match = _WAVEFORM_CLASS_PATTERN.match(str(label))
    if match is not None:
        return f"W{int(match.group(1))}"
    if str(label) == "single_waveform_continuum":
        return CONTINUUM_STRATUM_CODE
    raise ValueError(
        f"{label!r} is not a clusterable level-1 stratum; only accepted "
        "waveform_class_N labels and single_waveform_continuum have a code"
    )


def build_waveform_strata(
    activity_features: pd.DataFrame,
    waveform_classes: pd.DataFrame,
) -> pd.DataFrame:
    """Level 1: consume the accepted W assignments verbatim. NEVER refit.

    Four disjoint outcomes, mirroring the reference pipeline:

    ``waveform_class_N``
        Its own stratum, keeping the W view's own label and numbering.
    ``single_waveform_continuum``
        ONE all-unit stratum. This is the explicitly declared fallback for "the
        W view found no waveform structure", NOT a parallel paradigm: there is
        no second, differently-gated waveform vocabulary anywhere in this
        module, and no hierarchy is manufactured on top of the W null.
    ``waveform_ambiguous`` / ``waveform_invalid`` (and any other withheld W
    label, e.g. ``waveform_missing_template_pca``)
        Stay withheld EXACTLY as the W view left them. Their label is carried
        through verbatim; this module does not re-adjudicate a unit the
        confirmatory view refused to place.
    absent from the waveform table entirely
        Its own explicit status (:data:`STRATUM_STATUS_MISSING`). Such a unit is
        never silently dropped from the taxonomy and never silently clustered
        into someone else's stratum.

    Returns one row per unit of the ACTIVITY-feature universe (the taxonomy's
    universe), with the level-1 columns. Units present in the waveform table but
    absent from the activity features are not returned — they have no activity
    coordinates and therefore no place in an activity taxonomy — but the caller
    reports their count so the omission is auditable rather than invisible.
    """
    units = _with_unit_key(activity_features, "activity feature table")
    if units["unit_key"].duplicated().any():
        duplicated = sorted(
            units.loc[units["unit_key"].duplicated(), "unit_key"].unique()
        )[:5]
        raise ValueError(
            "activity feature table has duplicate recording_id/unit_id rows "
            f"(first offenders: {duplicated}); the taxonomy needs one row per unit"
        )
    waveform = _with_unit_key(waveform_classes, "waveform class table")
    _require_columns(waveform, {"waveform_cluster"}, "waveform class table")
    if waveform["unit_key"].duplicated().any():
        duplicated = sorted(
            waveform.loc[waveform["unit_key"].duplicated(), "unit_key"].unique()
        )[:5]
        raise ValueError(
            "waveform class table has duplicate recording_id/unit_id rows "
            f"(first offenders: {duplicated}); level 1 cannot consume an "
            "ambiguous waveform solution"
        )
    source_columns = ["unit_key", "waveform_cluster"]
    for optional in (
        "waveform_cluster_assignment_status",
        "waveform_cluster_probability",
    ):
        if optional in waveform:
            source_columns.append(optional)
    merged = units[["recording_id", "unit_id", "unit_key"]].merge(
        waveform[source_columns],
        on="unit_key",
        how="left",
        validate="one_to_one",
    )
    merged = merged.rename(
        columns={
            "waveform_cluster": "source_waveform_cluster",
            "waveform_cluster_assignment_status": (
                "source_waveform_cluster_assignment_status"
            ),
            "waveform_cluster_probability": "source_waveform_cluster_probability",
        }
    )
    if "source_waveform_cluster_assignment_status" not in merged:
        merged["source_waveform_cluster_assignment_status"] = pd.NA
    if "source_waveform_cluster_probability" not in merged:
        merged["source_waveform_cluster_probability"] = np.nan

    # ``present`` is membership in the W table, which is NOT the same question
    # as "does the W table give this unit a usable label". A unit can be present
    # with a NaN label (the W view's ``not_in_assignment_tier`` rows); that is a
    # withholding by the W view, not an absence, and it must not be reported as
    # the missing-unit outcome.
    present = merged["unit_key"].isin(set(waveform["unit_key"]))
    label = merged["source_waveform_cluster"]
    labelled = present & label.notna()
    label_text = label.where(labelled, other=pd.NA).astype("string")
    is_class = (
        labelled & label_text.str.match(r"^waveform_class_\d+$", na=False)
    ).fillna(False).astype(bool)
    is_continuum = (
        labelled & label_text.eq("single_waveform_continuum")
    ).fillna(False).astype(bool)
    is_withheld = present & ~(is_class | is_continuum)

    stratum = pd.Series(MISSING_STRATUM_LABEL, index=merged.index, dtype=object)
    stratum[is_class | is_continuum] = label_text[is_class | is_continuum]
    # A present-but-unlabelled row is withheld; keep the W view's own status
    # text when it has one so nothing is invented here.
    withheld_unlabelled = is_withheld & ~labelled
    stratum[is_withheld & labelled] = label_text[is_withheld & labelled]
    stratum[withheld_unlabelled] = (
        "waveform_unlabelled_"
        + merged.loc[withheld_unlabelled, "source_waveform_cluster_assignment_status"]
        .astype("string")
        .fillna("no_status_reported")
    )

    status = pd.Series(STRATUM_STATUS_MISSING, index=merged.index, dtype=object)
    status[is_class] = STRATUM_STATUS_CLASS
    status[is_continuum] = STRATUM_STATUS_CONTINUUM
    status[is_withheld] = STRATUM_STATUS_WITHHELD

    reason = pd.Series(MISSING_SELECTION_REASON, index=merged.index, dtype=object)
    reason[is_class] = LEVEL1_SELECTION_REASON
    reason[is_continuum] = CONTINUUM_SELECTION_REASON
    reason[is_withheld] = WITHHELD_SELECTION_REASON

    code = pd.Series("", index=merged.index, dtype=object)
    clusterable = is_class | is_continuum
    code[clusterable] = [
        waveform_stratum_code(value) for value in stratum[clusterable]
    ]

    merged["hier_waveform_stratum"] = stratum
    merged["hier_waveform_stratum_code"] = code
    merged["hier_waveform_stratum_status"] = status
    merged["hier_waveform_stratum_selection_reason"] = reason
    # Level 1 has no model of its own: it reports the W view's solution.
    merged["hier_waveform_stratum_refit"] = LEVEL1_REFIT
    merged["hier_waveform_stratum_selected_method"] = LEVEL1_SELECTED_METHOD
    return merged


def _drop_group_annotations(
    table: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Remove any column that could carry a group/treatment/response label.

    Returns the cleaned frame and the sorted names of what was removed, so the
    manifest can state exactly which annotations existed and were kept out of
    the fit. Nothing about this is silent: an empty list in the manifest means
    the inputs carried no such column, not that the check was skipped.
    """
    present = [column for column in table.columns if str(column) in GROUP_ANNOTATION_COLUMNS]
    if not present:
        return table, []
    return table.drop(columns=present), sorted(str(column) for column in present)


def _level2_config(config: dict[str, Any]) -> dict[str, Any]:
    """Config for one within-stratum activity fit.

    The A-view eligibility gates and acceptance thresholds are inherited
    verbatim (the level-2 fit IS the A view, applied to a subset), with only the
    candidate ceiling and the seed replaced by the taxonomy's own knobs. A
    smaller ``max_clusters`` is appropriate here because the population being
    partitioned is already one waveform stratum: the number of activity
    phenotypes plausibly hiding inside a single morphology stratum is smaller
    than the number plausibly present in the whole cohort.
    """
    level2 = dict(config)
    level2["max_clusters"] = int(config.get("level2_max_clusters", 3))
    level2["random_seed"] = int(
        config.get("random_seed", config.get("level2_random_seed", 0))
    )
    return level2


def _leaf_frame(
    stratum_units: pd.DataFrame,
    *,
    leaf: pd.Series | str,
    status: pd.Series | str,
    reason: str,
    probability: pd.Series | float,
    model_id: str,
) -> pd.DataFrame:
    frame = pd.DataFrame({"unit_key": stratum_units["unit_key"].to_numpy()})
    frame["hier_leaf"] = (
        leaf.to_numpy() if isinstance(leaf, pd.Series) else leaf
    )
    frame["hier_leaf_status"] = (
        status.to_numpy() if isinstance(status, pd.Series) else status
    )
    frame["hier_leaf_selection_reason"] = reason
    frame["hier_leaf_probability"] = (
        probability.to_numpy() if isinstance(probability, pd.Series) else probability
    )
    frame["hier_level2_model_id"] = model_id
    return frame


def _terminal_stratum_assignment(
    stratum_units: pd.DataFrame,
    *,
    code: str,
    status: str,
    reason: str,
    probability: float,
    model_id: str,
) -> pd.DataFrame:
    """Make the whole stratum ONE terminal taxon, keeping every member.

    DESIGN DECISION 2, and the easiest thing in this module to get wrong.

    ``stratum_units`` must be the stratum's FULL unit frame, not the
    fit-eligible subset returned by :func:`build_activity_feature_matrix`. When
    a stratum is not subdivided there is no activity partition to be eligible
    FOR, so activity-fit eligibility (>= N baseline spikes, >= N gap-safe ISI
    pairs, >= N ACG pairs) has no bearing on membership. Passing the eligible
    subset here would silently delete the sparsest units of every unsplit
    stratum — a deletion that is perfectly correlated with firing rate, and
    therefore with exactly the effects a pharmacology design is measuring.
    """
    return _leaf_frame(
        stratum_units,
        leaf=code,
        status=status,
        reason=reason,
        probability=probability,
        model_id=model_id,
    )


def _empty_diagnostics() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "hier_waveform_stratum",
            "hier_waveform_stratum_code",
            "model_id",
            "method",
            "n_clusters",
        ]
    )


def cluster_hierarchical_taxonomy(
    activity_features: pd.DataFrame,
    waveform_classes: pd.DataFrame,
    recordings: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    waveform_source: str = "unspecified",
) -> HierarchicalTaxonomyResult:
    """Fit the two-level taxonomy: W strata (verbatim) x within-stratum A leaves.

    ``activity_features``
        Output of ``activity_clusters.compute_baseline_activity_features``: one
        row per unit, declared-baseline-only, group-blind.
    ``waveform_classes``
        Either a per-recording ``putative_waveform_classes.parquet`` (or several
        concatenated) or the group ``global_waveform_cluster_assignments.parquet``.
        Both carry ``recording_id`` / ``unit_id`` / ``waveform_cluster``; the
        group table is preferred by the CLI because its labels share one fitted
        model across recordings.
    ``recordings``
        Supplies ``experimental_unit_id`` / ``subject_id`` for the subject-count
        depth gate and for the level-2 stability audits. The experimental
        ``group`` column is deliberately NOT read.
    ``waveform_source``
        Free-text provenance echoed into the manifest, so a reader of the
        parquet can tell which waveform solution level 1 consumed.
    """
    config = dict(config or {})
    min_stratum_units = int(config.get("min_stratum_units", 24))
    min_stratum_subjects = int(config.get("min_stratum_subjects", 3))
    level2_floor = int(config.get("level2_min_cluster_floor", 4))
    level2_fraction = float(config.get("level2_min_cluster_fraction", 0.08))
    level2_require_consensus = bool(
        config.get("level2_require_method_consensus", False)
    )
    if level2_floor < 2:
        # ``fit_activity_partition_grid`` rejects a minimum below 2 anyway; fail
        # here with the config key name so the operator knows what to change.
        raise ValueError(
            "level2_min_cluster_floor must be at least 2 to define a cluster; "
            f"got {level2_floor!r}"
        )
    if min_stratum_units < 2:
        raise ValueError(
            f"min_stratum_units must be at least 2; got {min_stratum_units!r}"
        )

    _require_columns(recordings, {"recording_id"}, "recordings table")
    metadata_columns = [
        column
        for column in ("recording_id", "experimental_unit_id", "subject_id")
        if column in recordings
    ]
    metadata = recordings[metadata_columns].drop_duplicates("recording_id").copy()
    metadata["recording_id"] = metadata["recording_id"].astype(str)

    strata = build_waveform_strata(activity_features, waveform_classes)
    waveform_units = _with_unit_key(waveform_classes, "waveform class table")
    n_waveform_units_absent_from_activity = int(
        (~waveform_units["unit_key"].isin(set(strata["unit_key"]))).sum()
    )

    features = _with_unit_key(activity_features, "activity feature table")
    # Group-blindness is enforced by construction, before any standardization.
    features, dropped_group_columns = _drop_group_annotations(features)
    merged = features.merge(
        strata.drop(columns=["recording_id", "unit_id"]),
        on="unit_key",
        how="left",
        validate="one_to_one",
    ).merge(
        metadata,
        on="recording_id",
        how="left",
        validate="many_to_one",
    )

    subject_column, subject_columns_skipped = _stability_group_column(merged, config)

    leaf_parts: list[pd.DataFrame] = []
    diagnostics_parts: list[pd.DataFrame] = []
    exclusion_parts: list[pd.DataFrame] = []
    manifest_parts: list[pd.DataFrame] = []
    selection_rows: list[dict[str, Any]] = []
    stratum_rows: list[dict[str, Any]] = []

    # Deterministic stratum order: clusterable strata first (W1, W2, ..., Wall),
    # then the W view's withheld labels, then the missing-unit bucket. Ordering
    # is by stratum identity only; no group label and no outcome influences it.
    stratum_order = sorted(
        strata["hier_waveform_stratum"].astype(str).unique(),
        key=lambda label: (
            0
            if _WAVEFORM_CLASS_PATTERN.match(label)
            else 1
            if label == "single_waveform_continuum"
            else 2
            if label != MISSING_STRATUM_LABEL
            else 3,
            int(_WAVEFORM_CLASS_PATTERN.match(label).group(1))
            if _WAVEFORM_CLASS_PATTERN.match(label)
            else 0,
            label,
        ),
    )

    for stratum_label in stratum_order:
        stratum_units = merged.loc[
            merged["hier_waveform_stratum"].astype(str).eq(stratum_label)
        ].copy()
        status = str(stratum_units["hier_waveform_stratum_status"].iloc[0])
        code = str(stratum_units["hier_waveform_stratum_code"].iloc[0])
        n_units = int(len(stratum_units))
        n_recordings = int(stratum_units["recording_id"].nunique())
        n_subjects = (
            int(stratum_units[subject_column].nunique())
            if subject_column is not None
            else 0
        )
        common = {
            "hier_waveform_stratum": stratum_label,
            "hier_waveform_stratum_code": code,
            "hier_waveform_stratum_status": status,
            "hier_waveform_stratum_selection_reason": str(
                stratum_units["hier_waveform_stratum_selection_reason"].iloc[0]
            ),
            "n_units_in_stratum": n_units,
            "n_recordings_in_stratum": n_recordings,
            "n_independent_subjects_in_stratum": n_subjects,
            "independent_subject_column": subject_column or "",
        }

        if status in (STRATUM_STATUS_WITHHELD, STRATUM_STATUS_MISSING):
            # Not a stratum this module fits: the label is carried through
            # exactly as it arrived (or as the missing-unit bucket), and the
            # units are recorded as excluded at LEVEL 1 rather than being
            # dropped from the table.
            leaf_status = (
                "withheld_by_waveform_view_not_subdivided"
                if status == STRATUM_STATUS_WITHHELD
                else STRATUM_STATUS_MISSING
            )
            leaf_parts.append(
                _leaf_frame(
                    stratum_units,
                    leaf=stratum_label,
                    status=leaf_status,
                    reason=str(
                        stratum_units[
                            "hier_waveform_stratum_selection_reason"
                        ].iloc[0]
                    ),
                    # No level-2 model was fitted, so there is no confidence to
                    # report. NaN, never 1.0: a fabricated certainty is worse
                    # than an honest absence.
                    probability=np.nan,
                    model_id="not_fitted",
                )
            )
            exclusion_parts.append(
                _exclusion_rows(
                    stratum_units,
                    stratum_label=stratum_label,
                    code=code,
                    level="level1_waveform_stratum",
                    reason=leaf_status,
                    excluded_from_membership=True,
                )
            )
            selection_rows.append(
                {
                    **common,
                    "stratum_subdivided": False,
                    "n_units_fit_eligible": 0,
                    "level2_outcome": "not_applicable_no_level2_fit_attempted",
                    "level2_selection_reason": leaf_status,
                    "level2_selected_model_id": "not_fitted",
                    "level2_selected_method": "none",
                    "level2_selected_k": 0,
                    "level2_n_leaves": 0,
                    "level2_required_minimum_cluster_size": 0,
                    "level2_max_clusters_allowed": 0,
                    "level2_method_agreement_ari": np.nan,
                    "level2_consensus_partner_status": pd.NA,
                    "level2_n_candidates_evaluated": 0,
                    "level2_stability_group_column": pd.NA,
                }
            )
            stratum_rows.append(
                {
                    **common,
                    "stratum_subdivided": False,
                    "n_units_fit_eligible": 0,
                    "n_units_terminal_members": 0,
                    "hier_leaf_labels": "",
                    "hier_leaf_unit_counts": "",
                }
            )
            continue

        # A clusterable stratum. The feature matrix is built even when the depth
        # gate will refuse to subdivide, because its exclusion table is what
        # makes design decision 2 auditable: it names the units an activity FIT
        # would have dropped and which are nevertheless MEMBERS of the terminal
        # taxon.
        built = build_activity_feature_matrix(stratum_units, config)
        n_eligible = int(len(built.kept))
        n_eligible_subjects = (
            int(built.kept[subject_column].dropna().astype(str).nunique())
            if (
                subject_column is not None
                and subject_column in built.kept.columns
                and not built.kept.empty
            )
            else 0
        )
        manifest = built.feature_manifest.copy()
        manifest.insert(0, "hier_waveform_stratum", stratum_label)
        manifest.insert(1, "hier_waveform_stratum_code", code)
        # The scaler was fitted on this stratum's rows only. Saying so on the
        # feature manifest is the point of the whole design: whole-cohort
        # medians would place a stratum off-center and make its internal
        # structure look like a shift rather than a split.
        manifest["scaler_fit_scope"] = "within_waveform_stratum"
        manifest["waveform_used_as_level1_stratum_only"] = True
        manifest_parts.append(manifest)

        if n_units < min_stratum_units or n_eligible < min_stratum_units:
            gate_reason = "stratum_not_subdivided_insufficient_units"
        elif subject_column is None:
            # Independence cannot be verified at all: there is no fully
            # annotated subject/recording column. Not subdividing is the only
            # honest outcome, and it gets its own reason rather than being
            # reported as "too few subjects" (which would imply we counted).
            gate_reason = "stratum_not_subdivided_no_independent_subject_column"
        elif n_subjects < min_stratum_subjects or n_eligible_subjects < min_stratum_subjects:
            gate_reason = "stratum_not_subdivided_insufficient_subjects"
        else:
            gate_reason = ""

        if gate_reason:
            leaf_parts.append(
                _terminal_stratum_assignment(
                    stratum_units,
                    code=code,
                    status="terminal_stratum_not_subdivided",
                    reason=gate_reason,
                    # No model was fitted; see the withheld branch above.
                    probability=np.nan,
                    model_id="not_fitted",
                )
            )
            exclusion_parts.append(
                _exclusion_rows(
                    built.exclusions,
                    stratum_label=stratum_label,
                    code=code,
                    level="level2_activity_fit",
                    reason=None,
                    # The stratum was NOT subdivided, so these units are full
                    # members of the terminal taxon despite being ineligible
                    # for an activity fit that never happened.
                    excluded_from_membership=False,
                )
            )
            selection_rows.append(
                {
                    **common,
                    "stratum_subdivided": False,
                    "n_units_fit_eligible": n_eligible,
                    "n_subjects_fit_eligible": n_eligible_subjects,
                    "level2_outcome": "stratum_not_subdivided",
                    "level2_selection_reason": gate_reason,
                    "level2_selected_model_id": "not_fitted",
                    "level2_selected_method": "none",
                    "level2_selected_k": 1,
                    "level2_n_leaves": 1,
                    "level2_required_minimum_cluster_size": 0,
                    "level2_max_clusters_allowed": 0,
                    "level2_method_agreement_ari": np.nan,
                    "level2_consensus_partner_status": pd.NA,
                    "level2_n_candidates_evaluated": 0,
                    "level2_stability_group_column": pd.NA,
                }
            )
            stratum_rows.append(
                {
                    **common,
                    "stratum_subdivided": False,
                    "n_units_fit_eligible": n_eligible,
                    "n_subjects_fit_eligible": n_eligible_subjects,
                    "n_units_terminal_members": n_units,
                    "hier_leaf_labels": code,
                    "hier_leaf_unit_counts": str(n_units),
                }
            )
            continue

        level2 = _level2_config(config)
        minimum_cluster_size = stratum_min_cluster_size(
            n_eligible,
            floor=level2_floor,
            fraction=level2_fraction,
        )
        fit = fit_activity_partition_grid(
            built.matrix,
            built.kept,
            level2,
            min_cluster_size=minimum_cluster_size,
            # Advisory, not gating: see design decision 3.
            require_method_consensus=level2_require_consensus,
        )
        diagnostics = fit.diagnostics.copy()
        if not diagnostics.empty:
            diagnostics.insert(0, "hier_waveform_stratum", stratum_label)
            diagnostics.insert(1, "hier_waveform_stratum_code", code)
            diagnostics_parts.append(diagnostics)

        selected = fit.selected
        selected_k = int(selected["n_clusters"]) if selected is not None else 0
        agreement = (
            float(selected["method_agreement_ari"])
            if selected is not None and "method_agreement_ari" in selected
            else np.nan
        )
        partner_status = (
            selected["consensus_partner_status"]
            if selected is not None and "consensus_partner_status" in selected
            else pd.NA
        )

        if fit.selected_model_id is None or selected_k <= 1:
            # Two different reasons for the same structural outcome: no
            # estimable model at all, or an estimable grid whose k=1 null was
            # not beaten. The stratum stays whole and becomes the terminal
            # taxon, and (design decision 2) every member stays a member. No
            # ``-A\\d+`` leaf label is minted on either path.
            not_estimable = fit.selected_model_id is None
            leaf_status = (
                "level2_not_estimable_stratum_is_terminal_taxon"
                if not_estimable
                else "single_activity_continuum_within_stratum"
            )
            leaf_parts.append(
                _terminal_stratum_assignment(
                    stratum_units,
                    code=code,
                    status=leaf_status,
                    reason=fit.selection_reason,
                    # A fitted k=1 null DID place every unit in one component
                    # with probability 1; a grid that never converged did not,
                    # and reports NaN. Mirrors the flat A view's convention.
                    probability=np.nan if not_estimable else 1.0,
                    model_id=str(fit.selected_model_id or "not_fitted"),
                )
            )
            exclusion_parts.append(
                _exclusion_rows(
                    built.exclusions,
                    stratum_label=stratum_label,
                    code=code,
                    level="level2_activity_fit",
                    reason=None,
                    excluded_from_membership=False,
                )
            )
            selection_rows.append(
                {
                    **common,
                    "stratum_subdivided": False,
                    "n_units_fit_eligible": n_eligible,
                    "n_subjects_fit_eligible": n_eligible_subjects,
                    "level2_outcome": (
                        "level2_not_estimable"
                        if not_estimable
                        else "single_activity_continuum_within_stratum"
                    ),
                    "level2_selection_reason": fit.selection_reason,
                    "level2_selected_model_id": str(
                        fit.selected_model_id or "not_fitted"
                    ),
                    "level2_selected_method": (
                        str(selected["method"]) if selected is not None else "none"
                    ),
                    "level2_selected_k": max(selected_k, 1),
                    "level2_n_leaves": 1,
                    "level2_required_minimum_cluster_size": int(
                        fit.minimum_cluster_size
                    ),
                    "level2_max_clusters_allowed": int(fit.max_k),
                    "level2_method_agreement_ari": agreement,
                    "level2_consensus_partner_status": partner_status,
                    "level2_n_candidates_evaluated": int(len(fit.diagnostics)),
                    "level2_stability_group_column": (
                        fit.stability_group_column or pd.NA
                    ),
                }
            )
            stratum_rows.append(
                {
                    **common,
                    "stratum_subdivided": False,
                    "n_units_fit_eligible": n_eligible,
                    "n_subjects_fit_eligible": n_eligible_subjects,
                    "n_units_terminal_members": n_units,
                    "hier_leaf_labels": code,
                    "hier_leaf_unit_counts": str(n_units),
                }
            )
            continue

        # Subdivided. Leaves are ordered by ascending median activity level
        # WITHIN the stratum, and carry a stratum-scoped prefix so they can
        # never collide with the flat A view's ``A\\d+`` namespace.
        labels = fit.partitions[str(fit.selected_model_id)]
        confidence = fit.confidences[str(fit.selected_model_id)]
        label_map = activity_cluster_label_map(
            built.kept, labels, prefix=f"{code}-A"
        )
        leaf = np.array(
            [
                label_map.get(int(value), f"{code}-activity_noise")
                if int(value) >= 0
                else f"{code}-activity_noise"
                for value in labels
            ],
            dtype=object,
        )
        leaf_status = np.full(len(leaf), "stable_within_stratum_activity_leaf", dtype=object)
        ambiguous = (
            (np.asarray(labels) < 0)
            | ~np.isfinite(confidence)
            | (confidence < fit.confidence_threshold)
        )
        # The selected model is always a GMM (only GMM candidates are eligible
        # for acceptance in the shared grid), so ``confidence_threshold`` is in
        # posterior units and can be applied directly.
        leaf[ambiguous] = f"{code}-activity_ambiguous"
        leaf_status[ambiguous] = "low_confidence_or_density_noise_not_assigned"
        leaf_parts.append(
            _leaf_frame(
                built.kept,
                leaf=pd.Series(leaf, index=built.kept.index),
                status=pd.Series(leaf_status, index=built.kept.index),
                reason=fit.selection_reason,
                probability=pd.Series(confidence, index=built.kept.index),
                model_id=str(fit.selected_model_id),
            )
        )
        # The asymmetric half of design decision 2: this stratum WAS
        # subdivided, so a unit with no activity coordinates cannot be placed in
        # any leaf. It keeps its stratum and gets an explicit not-assigned leaf
        # rather than being quietly assigned to the nearest one.
        ineligible = stratum_units.loc[
            ~stratum_units["unit_key"].isin(set(built.kept["unit_key"]))
        ]
        if len(ineligible):
            leaf_parts.append(
                _leaf_frame(
                    ineligible,
                    leaf=f"{code}-activity_invalid",
                    status=(
                        "insufficient_activity_data_not_assigned_within_"
                        "subdivided_stratum"
                    ),
                    reason=fit.selection_reason,
                    probability=np.nan,
                    model_id=str(fit.selected_model_id),
                )
            )
        exclusion_parts.append(
            _exclusion_rows(
                built.exclusions,
                stratum_label=stratum_label,
                code=code,
                level="level2_activity_fit",
                reason=None,
                excluded_from_membership=True,
            )
        )
        # Leaf inventory over EVERY unit of the stratum, so the summary shows
        # the unplaced ``-activity_invalid`` / ``-activity_ambiguous`` units
        # rather than only the ones the fit could place.
        leaf_counts = (
            pd.Series(
                np.r_[
                    leaf,
                    np.full(
                        len(ineligible),
                        f"{code}-activity_invalid",
                        dtype=object,
                    ),
                ]
            )
            .value_counts()
            .sort_index()
        )
        n_terminal_members = int(
            sum(
                int(count)
                for name, count in leaf_counts.items()
                if re.match(HIERARCHICAL_LEAF_PATTERN, str(name))
            )
        )
        selection_rows.append(
            {
                **common,
                "stratum_subdivided": True,
                "n_units_fit_eligible": n_eligible,
                "level2_outcome": (
                    "stable_multicluster_within_stratum_activity_phenotype"
                ),
                "level2_selection_reason": fit.selection_reason,
                "level2_selected_model_id": str(fit.selected_model_id),
                "level2_selected_method": str(selected["method"]),
                "level2_selected_k": selected_k,
                "level2_n_leaves": int(len(label_map)),
                "level2_required_minimum_cluster_size": int(
                    fit.minimum_cluster_size
                ),
                "level2_max_clusters_allowed": int(fit.max_k),
                "level2_method_agreement_ari": agreement,
                "level2_consensus_partner_status": partner_status,
                "level2_n_candidates_evaluated": int(len(fit.diagnostics)),
                "level2_stability_group_column": fit.stability_group_column or pd.NA,
            }
        )
        stratum_rows.append(
            {
                **common,
                "stratum_subdivided": True,
                "n_units_fit_eligible": n_eligible,
                "n_units_terminal_members": n_terminal_members,
                "hier_leaf_labels": ";".join(str(name) for name in leaf_counts.index),
                "hier_leaf_unit_counts": ";".join(
                    str(int(value)) for value in leaf_counts.to_numpy()
                ),
            }
        )

    leaves = (
        pd.concat(leaf_parts, ignore_index=True)
        if leaf_parts
        else pd.DataFrame(
            columns=[
                "unit_key",
                "hier_leaf",
                "hier_leaf_status",
                "hier_leaf_selection_reason",
                "hier_leaf_probability",
                "hier_level2_model_id",
            ]
        )
    )
    if leaves["unit_key"].duplicated().any():
        # An internal invariant, not a user error: every unit belongs to exactly
        # one stratum and is placed exactly once. Failing here beats emitting a
        # table in which some units are counted twice by every composition
        # statistic downstream.
        raise RuntimeError(
            "hierarchical taxonomy produced duplicate leaf assignments for "
            f"{int(leaves['unit_key'].duplicated().sum())} unit(s)"
        )
    assignments = merged.merge(
        leaves, on="unit_key", how="left", validate="one_to_one"
    )
    if len(assignments) != len(merged) or assignments["hier_leaf"].isna().any():
        raise RuntimeError(
            "hierarchical taxonomy lost units: "
            f"{int(assignments['hier_leaf'].isna().sum())} of {len(merged)} "
            "activity-feature rows received no leaf status"
        )
    assignments["hier_level2_method_consensus_required"] = level2_require_consensus
    assignments["hier_taxonomy_phase_scope"] = "declared_baseline_only"
    assignments["group_labels_used_for_clustering"] = False
    assignments["hier_taxonomy_interpretation"] = HIERARCHICAL_TAXONOMY_INTERPRETATION
    assignments["hier_taxonomy_interpretation_short"] = (
        HIERARCHICAL_TAXONOMY_INTERPRETATION_SHORT
    )

    selection_summary = pd.DataFrame(selection_rows)
    if not selection_summary.empty:
        selection_summary["level1_refit"] = LEVEL1_REFIT
        selection_summary["level1_selected_method"] = LEVEL1_SELECTED_METHOD
        selection_summary["level1_selection_reason"] = LEVEL1_SELECTION_REASON
        selection_summary["level2_method_consensus_required"] = (
            level2_require_consensus
        )
        # Winner's-curse disclosure, identical in meaning to the flat A view:
        # every level-2 gate statistic was computed in-sample and the selected
        # model is the maximum over that stratum's candidate grid.
        selection_summary["gate_statistics_scope"] = "in_sample_grid_maximum"
        selection_summary["min_stratum_units_applied"] = min_stratum_units
        selection_summary["min_stratum_subjects_applied"] = min_stratum_subjects
        selection_summary["level2_min_cluster_floor_applied"] = level2_floor
        selection_summary["level2_min_cluster_fraction_applied"] = level2_fraction
        selection_summary["phase_scope"] = "declared_baseline_only"
        selection_summary["group_labels_used"] = False
        selection_summary["waveform_source"] = str(waveform_source)
        selection_summary["independent_subject_columns_skipped_missing_values"] = (
            ";".join(subject_columns_skipped)
        )
        selection_summary["interpretation"] = HIERARCHICAL_TAXONOMY_INTERPRETATION_SHORT

    stratum_summary = pd.DataFrame(stratum_rows)
    if not stratum_summary.empty:
        stratum_summary["phase_scope"] = "declared_baseline_only"
        stratum_summary["group_labels_used"] = False
        stratum_summary["level1_refit"] = LEVEL1_REFIT
        stratum_summary["interpretation"] = HIERARCHICAL_TAXONOMY_INTERPRETATION_SHORT

    manifest = pd.DataFrame(
        [
            {
                # The four flags the reference pipeline demands be checkable by
                # a machine, not asserted in prose.
                "group_label_used": False,
                "response_or_treatment_features_used": False,
                "waveform_used_as_level1_stratum_only": True,
                "phase_scope": "declared_baseline_only",
                "level1_refit": LEVEL1_REFIT,
                "level1_selected_method": LEVEL1_SELECTED_METHOD,
                "level1_selection_reason": LEVEL1_SELECTION_REASON,
                "level2_features": ";".join(ACTIVITY_FEATURES),
                "level2_scaler": ACTIVITY_SCALER_NAME,
                "level2_scaler_fit_scope": "within_waveform_stratum",
                "level2_require_method_consensus": level2_require_consensus,
                "level2_max_clusters": int(config.get("level2_max_clusters", 3)),
                "level2_min_cluster_floor": level2_floor,
                "level2_min_cluster_fraction": level2_fraction,
                "min_stratum_units": min_stratum_units,
                "min_stratum_subjects": min_stratum_subjects,
                "independent_subject_column": subject_column or "",
                "independent_subject_columns_skipped_missing_values": ";".join(
                    subject_columns_skipped
                ),
                "group_annotation_columns_dropped_before_fitting": ";".join(
                    dropped_group_columns
                ),
                "n_group_annotation_columns_dropped": int(
                    len(dropped_group_columns)
                ),
                "waveform_source": str(waveform_source),
                "n_units_in_taxonomy": int(len(assignments)),
                "n_waveform_units_absent_from_activity_features": (
                    n_waveform_units_absent_from_activity
                ),
                "interpretation": HIERARCHICAL_TAXONOMY_INTERPRETATION,
            }
        ]
    )

    return HierarchicalTaxonomyResult(
        assignments=assignments,
        stratum_summary=stratum_summary,
        level2_model_diagnostics=(
            pd.concat(diagnostics_parts, ignore_index=True)
            if diagnostics_parts
            else _empty_diagnostics()
        ),
        exclusions=(
            pd.concat(exclusion_parts, ignore_index=True)
            if exclusion_parts
            else pd.DataFrame(
                columns=[
                    "unit_key",
                    "recording_id",
                    "unit_id",
                    "hier_waveform_stratum",
                    "hier_waveform_stratum_code",
                    "exclusion_level",
                    "exclusion_reason",
                    "excluded_from_level2_fit",
                    "excluded_from_taxonomy_membership",
                ]
            )
        ),
        feature_manifest=(
            pd.concat(manifest_parts, ignore_index=True)
            if manifest_parts
            else pd.DataFrame()
        ),
        selection_summary=selection_summary,
        group_blindness_manifest=manifest,
    )


def _exclusion_rows(
    table: pd.DataFrame,
    *,
    stratum_label: str,
    code: str,
    level: str,
    reason: str | None,
    excluded_from_membership: bool,
) -> pd.DataFrame:
    """One exclusion table for both levels, with membership stated explicitly.

    ``excluded_from_level2_fit`` and ``excluded_from_taxonomy_membership`` are
    NOT the same column, and conflating them is the failure mode design
    decision 2 exists to prevent: a unit excluded from an activity fit inside an
    UNSPLIT stratum is still a full member of that stratum's terminal taxon,
    while the same exclusion inside a SUBDIVIDED stratum really does leave the
    unit unplaced. Both cases appear here; the two booleans say which is which.
    """
    if table.empty:
        return pd.DataFrame(
            columns=[
                "unit_key",
                "recording_id",
                "unit_id",
                "hier_waveform_stratum",
                "hier_waveform_stratum_code",
                "exclusion_level",
                "exclusion_reason",
                "excluded_from_level2_fit",
                "excluded_from_taxonomy_membership",
            ]
        )
    carried = [
        column
        for column in (
            "unit_key",
            "recording_id",
            "unit_id",
            "baseline_activity_qc_reason",
            "baseline_valid_duration_s",
            "baseline_n_spikes",
            "n_isi_pairs_cv2",
            "acg_pair_count_2_100ms",
        )
        if column in table
    ]
    rows = table[carried].copy()
    rows["hier_waveform_stratum"] = stratum_label
    rows["hier_waveform_stratum_code"] = code
    rows["exclusion_level"] = level
    rows["exclusion_reason"] = (
        reason
        if reason is not None
        else rows.get(
            "baseline_activity_qc_reason",
            pd.Series("unspecified", index=rows.index),
        )
    )
    rows["excluded_from_level2_fit"] = True
    rows["excluded_from_taxonomy_membership"] = bool(excluded_from_membership)
    return rows
