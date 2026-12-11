from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy import stats

from .hierarchical_clusters import HIERARCHICAL_LEAF_PATTERN


UNASSIGNED = "unassigned_withheld"

VIEW_DEFINITIONS: dict[str, dict[str, Any]] = {
    "waveform": {
        "label_column": "waveform_cluster",
        "display_name": "Waveform morphology",
        "fit_type": "group_blind_unsupervised",
        "phase_scope": "phase_invariant_waveform",
        "model_role": "baseline_eligible",
    },
    # The FLAT baseline-activity view. It is retained as a registered view - and
    # must stay readable - even though the hierarchical taxonomy below supersedes
    # it scientifically: the flat fit is now the DECLARED FALLBACK (what the A
    # view reduces to when there is no usable waveform stratification), and a
    # reader comparing the two needs both tables, not a silently replaced one.
    "baseline_activity": {
        "label_column": "baseline_activity_cluster",
        "display_name": "Baseline activity/dynamics",
        "fit_type": "group_blind_unsupervised",
        "phase_scope": "declared_baseline_only",
        "model_role": "baseline_eligible",
    },
    # Two-level taxonomy: waveform stratum (consumed verbatim from the W view,
    # never refitted) x within-stratum baseline activity. This module's contract
    # is unchanged by its arrival: labels arrive FIXED and are never refitted or
    # renamed here, exactly like every other view.
    "hierarchical_taxonomy": {
        "label_column": "hier_leaf",
        "display_name": "Waveform-stratified baseline activity taxonomy",
        "fit_type": "group_blind_two_level_waveform_stratum_then_activity",
        "phase_scope": "declared_baseline_only",
        "model_role": "baseline_eligible",
    },
    "pharmacodynamic": {
        "label_column": "activity_pattern",
        "display_name": "Pharmacodynamic trajectory",
        "fit_type": "group_blind_rule_based_or_unsupervised",
        "phase_scope": "baseline_treatment_recovery",
        "model_role": "post_treatment_validation_only",
    },
    "evoked": {
        "label_column": "evoked_response_cluster",
        "display_name": "Evoked-response phenotype",
        "fit_type": "group_blind_unsupervised",
        "phase_scope": "declared_stimulus_windows",
        "model_role": "baseline_eligible_only_if_fit_from_baseline_stimulation",
    },
}


@dataclass
class ClusterDownstreamTables:
    cluster_view_catalog: pd.DataFrame
    integrated_units: pd.DataFrame
    composition_recording: pd.DataFrame
    composition_inference_unit: pd.DataFrame
    composition_contrasts: pd.DataFrame
    composition_permanova: pd.DataFrame
    phenotype_diversity: pd.DataFrame
    within_phenotype_inference_unit: pd.DataFrame
    within_phenotype_contrasts: pd.DataFrame
    cross_view_reorganization: pd.DataFrame
    cross_view_contrasts: pd.DataFrame
    network_by_phenotype: pd.DataFrame


def _unit_key(table: pd.DataFrame, context: str) -> pd.DataFrame:
    required = {"recording_id", "unit_id"}
    missing = sorted(required - set(table))
    if missing:
        raise ValueError(f"{context} lacks unit key columns: {missing}")
    result = table.copy()
    result["recording_id"] = result["recording_id"].astype(str)
    result["unit_id"] = result["unit_id"].astype(str)
    result["unit_key"] = (
        result["recording_id"] + "::" + result["unit_id"]
    )
    return result


def accepted_class_label(view: str, value: object) -> bool:
    if pd.isna(value):
        return False
    label = str(value).strip()
    if not label:
        return False
    if view == "waveform":
        if label in {UNASSIGNED, "not_fitted", "not_in_assignment_tier", "K1_null", "-1"}:
            return False
        lowered_w = label.lower()
        if any(
            tok in lowered_w
            for tok in (
                "ambiguous",
                "invalid",
                "unassigned",
                "unmapped",
                "missing",
                "continuum",
                "insufficient",
                "not_fitted",
                "not_clustered",
                "noise",
            )
        ):
            return False
        return label.startswith("waveform_") or re.match(r"^W\d+$", label) is not None
    if view == "baseline_activity":
        return len(label) >= 2 and label[0] == "A" and label[1:].isdigit()
    if view == "hierarchical_taxonomy":
        # Accepted terminal taxa only: an unsubdivided stratum (``W1``,
        # ``Wall``) or a within-stratum activity leaf (``W1-A2``). Everything
        # else the taxonomy emits is a withholding - ``waveform_ambiguous``
        # carried through verbatim from the W view, ``unassigned_missing_from_
        # waveform_view``, ``W1-activity_ambiguous``, ``W1-activity_invalid`` -
        # and lands in the explicit unassigned composition part instead.
        return re.match(HIERARCHICAL_LEAF_PATTERN, label) is not None
    if view == "pharmacodynamic":
        return label not in {
            UNASSIGNED,
            "insufficient_data",
            "uncertain",
            "uncertain_response",
            "activity_invalid",
            "activity_ambiguous",
        }
    lowered = label.lower()
    return not any(
        token in lowered
        for token in [
            "invalid",
            "ambiguous",
            "unassigned",
            "noise",
            "continuum",
            "insufficient",
        ]
    )


_accepted_label = accepted_class_label  # compatibility with earlier callers


def integrate_cluster_views(
    unit_features: pd.DataFrame,
    view_assignments: Mapping[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge fixed labels onto the all-candidate SUA universe."""
    features = _unit_key(unit_features, "unit feature table")
    units = features[
        ["recording_id", "unit_id", "unit_key"]
    ].drop_duplicates("unit_key")
    catalog_rows: list[dict[str, Any]] = []
    for view, assignments in view_assignments.items():
        if view not in VIEW_DEFINITIONS:
            raise ValueError(
                f"unknown cluster view {view!r}; choose from "
                f"{sorted(VIEW_DEFINITIONS)}"
            )
        definition = VIEW_DEFINITIONS[view]
        label_column = str(definition["label_column"])
        current = _unit_key(assignments, f"{view} assignment table")
        if label_column not in current:
            raise ValueError(
                f"{view} assignment table lacks {label_column}"
            )
        if current["unit_key"].duplicated().any():
            raise ValueError(f"{view} assignment table has duplicate units")
        source_columns = ["unit_key", label_column]
        for optional in [
            f"{label_column}_probability",
            "baseline_activity_cluster_probability",
            "waveform_cluster_probability",
        ]:
            if optional in current and optional not in source_columns:
                source_columns.append(optional)
        units = units.merge(
            current[source_columns],
            on="unit_key",
            how="left",
            validate="one_to_one",
        )
        labels = units[label_column].dropna().astype(str)
        accepted = sorted(
            label for label in labels.unique() if accepted_class_label(view, label)
        )
        catalog_rows.append(
            {
                "view": view,
                **definition,
                "n_candidate_units": int(len(units)),
                "n_labelled_units": int(labels.shape[0]),
                "n_accepted_phenotypes": int(len(accepted)),
                "accepted_phenotypes": ";".join(accepted),
                "available_for_fixed_phenotype_inference": len(accepted) >= 2,
                "group_labels_used_for_fitting": False,
                "primary_view_status": "pending_user_selection",
                "selection_must_not_use_group_difference": True,
            }
        )
    return units, pd.DataFrame(catalog_rows)


def select_primary_view(
    catalog: pd.DataFrame,
    primary_view: str = "none",
) -> pd.DataFrame:
    """Record a prespecified emphasis without refitting or dropping views."""
    result = catalog.copy()
    result["user_selected_primary"] = False
    if primary_view == "none":
        result["decision_status"] = "pending_user_selection"
        return result
    if primary_view == "auto":
        # Automatic emphasis would have to be decided by SOMETHING, and every
        # available criterion (largest effect, smallest p, most clusters) reads
        # the group contrast the emphasis is supposed to precede. Naming a view
        # is a prespecification; picking one is a garden of forking paths. The
        # registered hierarchical taxonomy is an explicit choice like any other
        # view - it does not get an automatic path either.
        raise ValueError(
            "primary view 'auto' is prohibited; explicitly name one of the "
            f"supplied views {sorted(set(result['view']))} or 'none'"
        )
    if primary_view not in set(result["view"]):
        raise ValueError(
            f"primary view {primary_view!r} is absent from supplied assignments"
        )
    available = bool(
        result.set_index("view").loc[
            primary_view, "available_for_fixed_phenotype_inference"
        ]
    )
    result["decision_status"] = "retained_secondary_view"
    target = result["view"].eq(primary_view)
    result.loc[target, "decision_status"] = (
        "user_selected_primary"
        if available
        else "requested_but_no_accepted_multicluster_view"
    )
    result.loc[target & available, "user_selected_primary"] = True
    return result


def _recording_metadata(recordings: pd.DataFrame) -> pd.DataFrame:
    required = {"recording_id", "experimental_unit_id"}
    missing = sorted(required - set(recordings))
    if missing:
        raise ValueError(f"recordings table is missing: {missing}")
    metadata = recordings.copy()
    metadata["recording_id"] = metadata["recording_id"].astype(str)
    metadata["experimental_unit_id"] = metadata["experimental_unit_id"].astype(str)
    if "subject_id" not in metadata.columns:
        metadata["subject_id"] = metadata["experimental_unit_id"]
    else:
        metadata["subject_id"] = metadata["subject_id"].where(
            metadata["subject_id"].notna() & (metadata["subject_id"].astype(str).str.strip() != ""),
            metadata["experimental_unit_id"],
        ).astype(str)
    if "group" not in metadata.columns:
        metadata["group"] = "ALL"
    else:
        metadata["group"] = metadata["group"].where(
            metadata["group"].notna() & (metadata["group"].astype(str).str.strip() != ""),
            "ALL",
        ).astype(str)
    metadata = metadata[["recording_id", "experimental_unit_id", "subject_id", "group"]].copy()
    if metadata["recording_id"].duplicated().any():
        raise ValueError("recordings table has duplicate recording_id")
    return metadata


def _add_inference_unit_id(
    table: pd.DataFrame,
    recordings: pd.DataFrame,
) -> tuple[pd.DataFrame, str]:
    multiple_units_per_subject = bool(
        (
            recordings.groupby("subject_id", observed=True)[
                "experimental_unit_id"
            ]
            .nunique()
            > 1
        ).any()
    )
    inference_type = (
        "subject_id" if multiple_units_per_subject else "experimental_unit_id"
    )
    result = table.copy()
    result["inference_unit_id"] = result[inference_type].astype(str)
    result["inference_unit_type"] = inference_type
    return result, inference_type


def composition_tables(
    units: pd.DataFrame,
    recordings: pd.DataFrame,
    *,
    view: str,
    label_column: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use all candidate SUA and retain withheld units as a composition part."""
    metadata = _recording_metadata(recordings)
    selected = units[
        ["recording_id", "unit_key", label_column]
    ].copy()
    selected["phenotype"] = [
        str(value) if accepted_class_label(view, value) else UNASSIGNED
        for value in selected[label_column]
    ]
    observed = (
        selected.groupby(
            ["recording_id", "phenotype"], observed=True
        )["unit_key"]
        .nunique()
        .rename("n_units")
        .reset_index()
    )
    totals = (
        selected.groupby("recording_id", observed=True)["unit_key"]
        .nunique()
        .rename("n_all_candidates")
        .reset_index()
    )
    phenotypes = sorted(
        set(selected["phenotype"].unique()).union({UNASSIGNED}),
        key=lambda value: (value == UNASSIGNED, value),
    )
    grid = metadata[["recording_id"]].assign(_key=1).merge(
        pd.DataFrame({"phenotype": phenotypes, "_key": 1}),
        on="_key",
    ).drop(columns="_key")
    recording = (
        grid.merge(
            observed,
            on=["recording_id", "phenotype"],
            how="left",
            validate="one_to_one",
        )
        .merge(
            totals,
            on="recording_id",
            how="left",
            validate="many_to_one",
        )
        .merge(
            metadata,
            on="recording_id",
            how="left",
            validate="many_to_one",
        )
    )
    recording["n_units"] = recording["n_units"].fillna(0).astype(int)
    recording["n_all_candidates"] = (
        recording["n_all_candidates"].fillna(0).astype(int)
    )
    recording["fraction_all_candidates"] = np.divide(
        recording["n_units"],
        recording["n_all_candidates"],
        out=np.full(len(recording), np.nan),
        where=recording["n_all_candidates"].to_numpy() > 0,
    )
    unassigned_fraction = (
        recording.loc[recording["phenotype"].eq(UNASSIGNED)]
        .set_index("recording_id")["fraction_all_candidates"]
    )
    recording["assignment_coverage"] = (
        1.0 - recording["recording_id"].map(unassigned_fraction)
    )
    recording["view"] = view
    recording, inference_type = _add_inference_unit_id(
        recording, metadata
    )
    experimental = (
        recording.groupby(
            [
                "experimental_unit_id",
                "subject_id",
                "group",
                "phenotype",
                "view",
            ],
            as_index=False,
            observed=True,
        )
        .agg(
            fraction_all_candidates=("fraction_all_candidates", "mean"),
            assignment_coverage=("assignment_coverage", "mean"),
            n_units=("n_units", "sum"),
            n_all_candidates=("n_all_candidates", "sum"),
            n_recordings=("recording_id", "nunique"),
        )
    )
    if inference_type == "subject_id":
        inference = (
            experimental.groupby(
                ["subject_id", "group", "phenotype", "view"],
                as_index=False,
                observed=True,
            )
            .agg(
                fraction_all_candidates=("fraction_all_candidates", "mean"),
                assignment_coverage=("assignment_coverage", "mean"),
                n_units=("n_units", "sum"),
                n_all_candidates=("n_all_candidates", "sum"),
                n_experimental_units=("experimental_unit_id", "nunique"),
                n_recordings=("n_recordings", "sum"),
            )
        )
        inference["experimental_unit_id"] = pd.NA
        inference["inference_unit_id"] = inference["subject_id"].astype(str)
    else:
        inference = experimental.copy()
        inference["inference_unit_id"] = inference[
            "experimental_unit_id"
        ].astype(str)
        inference["n_experimental_units"] = 1
    inference["inference_unit_type"] = inference_type
    inference["composition_includes_unassigned_part"] = True
    return recording, inference


def phenotype_diversity(
    composition: pd.DataFrame,
) -> pd.DataFrame:
    """Diversity conditional on accepted labels, with coverage kept explicit."""
    rows: list[dict[str, Any]] = []
    identifiers = [
        "inference_unit_id",
        "inference_unit_type",
        "subject_id",
        "experimental_unit_id",
        "group",
        "view",
    ]
    available_identifiers = [
        column for column in identifiers if column in composition
    ]
    for keys, subset in composition.groupby(
        available_identifiers,
        dropna=False,
        observed=True,
    ):
        keys = keys if isinstance(keys, tuple) else (keys,)
        identity = dict(zip(available_identifiers, keys))
        unassigned_values = subset.loc[
            subset["phenotype"].eq(UNASSIGNED),
            "fraction_all_candidates",
        ].to_numpy(float)
        if unassigned_values.size and not np.any(np.isfinite(unassigned_values)):
            # No candidate units at all (the composition table reports NaN
            # fractions there): coverage is undefined, not perfect. A plain
            # sum() would skip the NaNs and misreport assignment_coverage=1.0.
            unassigned = np.nan
        else:
            unassigned = float(np.nansum(unassigned_values))
        accepted = subset.loc[~subset["phenotype"].eq(UNASSIGNED)]
        values = accepted["fraction_all_candidates"].to_numpy(float)
        assigned_fraction = float(np.nansum(values))
        probabilities = (
            values / assigned_fraction
            if assigned_fraction > 0
            else np.asarray([], dtype=float)
        )
        positive = probabilities[
            np.isfinite(probabilities) & (probabilities > 0)
        ]
        shannon = (
            float(-np.sum(positive * np.log(positive)))
            if len(positive)
            else np.nan
        )
        n_possible = int(len(accepted))
        rows.append(
            {
                **identity,
                "assignment_coverage": 1.0 - unassigned,
                "n_possible_accepted_phenotypes": n_possible,
                "n_observed_accepted_phenotypes": int(len(positive)),
                "shannon_conditional_on_assigned": shannon,
                "effective_number_conditional_on_assigned": (
                    float(np.exp(shannon)) if np.isfinite(shannon) else np.nan
                ),
                "simpson_diversity_conditional_on_assigned": (
                    float(1.0 - np.sum(np.square(positive)))
                    if len(positive)
                    else np.nan
                ),
                "normalized_entropy_conditional_on_assigned": (
                    float(shannon / np.log(n_possible))
                    if np.isfinite(shannon) and n_possible > 1
                    else np.nan
                ),
                "unassigned_is_not_silently_renormalized": True,
            }
        )
    return pd.DataFrame(rows)


def cross_view_reorganization(
    units: pd.DataFrame,
    recordings: pd.DataFrame,
    catalog: pd.DataFrame,
) -> pd.DataFrame:
    """Animal-level P(view B phenotype | fixed view A phenotype)."""
    metadata = _recording_metadata(recordings)
    rows: list[pd.DataFrame] = []
    catalog_lookup = catalog.set_index("view")
    views = list(catalog["view"].astype(str))
    for view_a, view_b in combinations(views, 2):
        column_a = str(catalog_lookup.loc[view_a, "label_column"])
        column_b = str(catalog_lookup.loc[view_b, "label_column"])
        current = units[
            ["recording_id", "unit_key", column_a, column_b]
        ].copy()
        current["phenotype_a"] = [
            str(value) if accepted_class_label(view_a, value) else UNASSIGNED
            for value in current[column_a]
        ]
        current["phenotype_b"] = [
            str(value) if accepted_class_label(view_b, value) else UNASSIGNED
            for value in current[column_b]
        ]
        observed = (
            current.groupby(
                ["recording_id", "phenotype_a", "phenotype_b"],
                as_index=False,
                observed=True,
            )
            .agg(n_units=("unit_key", "nunique"))
        )
        levels_a = sorted(set(current["phenotype_a"]).union({UNASSIGNED}))
        levels_b = sorted(set(current["phenotype_b"]).union({UNASSIGNED}))
        grid = (
            metadata[["recording_id"]]
            .assign(_key=1)
            .merge(
                pd.DataFrame({"phenotype_a": levels_a, "_key": 1}),
                on="_key",
            )
            .merge(
                pd.DataFrame({"phenotype_b": levels_b, "_key": 1}),
                on="_key",
            )
            .drop(columns="_key")
        )
        observed = grid.merge(
            observed,
            on=["recording_id", "phenotype_a", "phenotype_b"],
            how="left",
            validate="one_to_one",
        )
        observed["n_units"] = observed["n_units"].fillna(0).astype(int)
        totals = (
            observed.groupby(
                ["recording_id", "phenotype_a"],
                as_index=False,
                observed=True,
            )["n_units"]
            .sum()
            .rename(columns={"n_units": "n_units_view_a"})
        )
        observed = observed.merge(
            totals,
            on=["recording_id", "phenotype_a"],
            how="left",
            validate="many_to_one",
        )
        observed["conditional_probability_b_given_a"] = (
            observed["n_units"] / observed["n_units_view_a"]
        )
        observed = observed.merge(
            metadata,
            on="recording_id",
            how="left",
            validate="many_to_one",
        )
        observed["view_a"] = view_a
        observed["view_b"] = view_b
        observed, inference_type = _add_inference_unit_id(
            observed, metadata
        )
        if "experimental_unit_id" in observed.columns and inference_type == "subject_id":
            eu_level = (
                observed.groupby(
                    [
                        "experimental_unit_id",
                        "inference_unit_id",
                        "subject_id",
                        "group",
                        "view_a",
                        "view_b",
                        "phenotype_a",
                        "phenotype_b",
                    ],
                    as_index=False,
                    observed=True,
                )
                .agg(
                    conditional_probability_b_given_a=(
                        "conditional_probability_b_given_a",
                        "mean",
                    ),
                    n_units=("n_units", "sum"),
                    n_recordings=("recording_id", "nunique"),
                )
            )
            inference = (
                eu_level.groupby(
                    [
                        "inference_unit_id",
                        "subject_id",
                        "group",
                        "view_a",
                        "view_b",
                        "phenotype_a",
                        "phenotype_b",
                    ],
                    as_index=False,
                    observed=True,
                )
                .agg(
                    conditional_probability_b_given_a=(
                        "conditional_probability_b_given_a",
                        "mean",
                    ),
                    n_units=("n_units", "sum"),
                    n_recordings=("n_recordings", "sum"),
                )
            )
        else:
            inference = (
                observed.groupby(
                    [
                        "inference_unit_id",
                        "subject_id",
                        "group",
                        "view_a",
                        "view_b",
                        "phenotype_a",
                        "phenotype_b",
                    ],
                    as_index=False,
                    observed=True,
                )
                .agg(
                    conditional_probability_b_given_a=(
                        "conditional_probability_b_given_a",
                        "mean",
                    ),
                    n_units=("n_units", "sum"),
                    n_recordings=("recording_id", "nunique"),
                )
            )
        inference["inference_unit_type"] = inference_type
        inference["labels_refit_for_cross_view_analysis"] = False
        rows.append(inference)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _validate_paired_design(
    pair_ids: np.ndarray,
    labels: np.ndarray,
    context: str,
) -> None:
    """Require every pair_id to appear exactly twice, once in each group.

    A paired analysis on a between-subject design silently degenerates: each
    pair_id then appears once per group only in genuinely paired designs, so
    restricted sign-flip/within-pair permutations reproduce the observed
    labeling every draw (p = 1.0) and paired merges collapse to zero rows.
    Fail loudly instead.
    """
    pair_ids = np.asarray(pair_ids).astype(str)
    labels = np.asarray(labels).astype(str)
    unique_labels = np.unique(labels)
    unpaired = 0
    for pair_id in np.unique(pair_ids):
        member_labels = labels[pair_ids == pair_id]
        if len(member_labels) != 2 or len(np.unique(member_labels)) != 2:
            unpaired += 1
    if len(unique_labels) != 2 or unpaired:
        raise ValueError(
            f"{context}: {unpaired} of {len(np.unique(pair_ids))} pair_ids do "
            "not appear exactly twice (once in each of two groups); "
            "`--paired` requires a within-subject design in which every "
            "inference unit is observed once per group"
        )


def _clr(values: np.ndarray, pseudocount: float = 1e-6) -> np.ndarray:
    values = np.asarray(values, dtype=float) + pseudocount
    values = values / values.sum(axis=1, keepdims=True)
    logged = np.log(values)
    return logged - logged.mean(axis=1, keepdims=True)


def aitchison_permanova(
    composition: pd.DataFrame,
    *,
    n_permutations: int = 2000,
    random_seed: int = 0,
    paired: bool = False,
) -> dict[str, Any]:
    """Group-blind composition test with restricted paired permutations."""
    design_expected_groups: set[str] | None = None
    if paired and not composition.empty:
        # Validate cohort design on pre-pivot unique (inference_unit_id, group) rows
        # so 0-candidate NaN rows cannot trigger spurious unpaired-design crashes, while
        # true between-subject designs still fail loudly.
        design_pairs = composition[["inference_unit_id", "group"]].drop_duplicates()
        design_expected_groups = set(design_pairs["group"].astype(str).unique())
        _validate_paired_design(
            design_pairs["inference_unit_id"].astype(str).to_numpy(),
            design_pairs["group"].astype(str).to_numpy(),
            "paired PERMANOVA",
        )
    # Drop zero-candidate / all-NaN rows BEFORE pivot_table(..., fill_value=0.0)
    # so slices with 0 sorted units are never fabricated into uniform 0-filled
    # compositions after pseudocount CLR closure.
    comp_valid = composition.copy()
    if "n_all_candidates" in comp_valid.columns:
        comp_valid = comp_valid.loc[
            pd.to_numeric(comp_valid["n_all_candidates"], errors="coerce").fillna(0) > 0
        ]
    if "fraction_all_candidates" in comp_valid.columns:
        comp_valid = comp_valid.loc[
            pd.to_numeric(comp_valid["fraction_all_candidates"], errors="coerce").notna()
        ]
    wide = comp_valid.pivot_table(
        index=["inference_unit_id", "group"],
        columns="phenotype",
        values="fraction_all_candidates",
        aggfunc="mean",
        fill_value=0.0,
    )
    if paired and not wide.empty:
        # Retain only inference units present in every pre-filter group after pivoting finite compositions.
        expected_groups = (
            design_expected_groups
            if design_expected_groups is not None
            else set(wide.index.get_level_values("group").astype(str).unique())
        )
        counts_per_unit = (
            wide.index.to_frame(index=False)
            .groupby("inference_unit_id")["group"]
            .nunique()
        )
        complete_units = set(counts_per_unit.loc[counts_per_unit == len(expected_groups)].index.astype(str))
        wide = wide.loc[wide.index.get_level_values("inference_unit_id").astype(str).isin(complete_units)]
    had_unassigned_part = bool(UNASSIGNED in wide.columns)
    if not wide.empty:
        nonzero_cols = (wide.to_numpy(float) > 0.0).any(axis=0)
        wide = wide.loc[:, nonzero_cols]
    labels = wide.index.get_level_values("group").astype(str).to_numpy()
    pair_ids = (
        wide.index.get_level_values("inference_unit_id")
        .astype(str)
        .to_numpy()
    )
    if paired and len(wide) > 0:
        _validate_paired_design(pair_ids, labels, "paired PERMANOVA")
    effective_n = int(len(np.unique(pair_ids))) if paired else int(len(wide))
    if effective_n < 4 or wide.shape[1] < 2 or len(np.unique(labels)) < 2:
        return {
            "pseudo_f": np.nan,
            "p_permutation": np.nan,
            "n_inference_units": effective_n,
            "n_composition_parts": int(wide.shape[1]),
            "includes_unassigned_part": had_unassigned_part,
        }
    if "n_all_candidates" in comp_valid.columns:
        med_cand = float(
            comp_valid.groupby(["inference_unit_id", "group"], observed=True)["n_all_candidates"]
            .first()
            .median()
        )
    else:
        med_cand = np.nan
    adaptive_pseudo = (
        min(0.005, 0.5 / max(med_cand, 1.0))
        if (np.isfinite(med_cand) and med_cand > 0.0)
        else 0.005
    )
    matrix = _clr(wide.to_numpy(float), pseudocount=adaptive_pseudo)
    if paired:
        # Remove per-pair subject intercepts so within-group residual variance reflects
        # pair-by-condition interaction rather than inter-subject baseline spread.
        for pid in np.unique(pair_ids):
            pmask = pair_ids == pid
            matrix[pmask] = matrix[pmask] - matrix[pmask].mean(axis=0, keepdims=True)

    def statistic(current: np.ndarray) -> float:
        overall = matrix.mean(axis=0)
        groups = np.unique(current)
        between = within = 0.0
        for label in groups:
            current_matrix = matrix[current == label]
            center = current_matrix.mean(axis=0)
            between += len(current_matrix) * float(
                np.sum(np.square(center - overall))
            )
            within += float(
                np.sum(np.square(current_matrix - center[None, :]))
            )
        df_between = len(groups) - 1
        df_within = (
            (effective_n - 1) * df_between if paired else (len(matrix) - len(groups))
        )
        if df_between <= 0 or df_within <= 0:
            return np.nan
        if within <= np.finfo(float).eps:
            return np.inf if between > 0 else 0.0
        return float((between / df_between) / (within / df_within))

    observed = statistic(labels)
    rng = np.random.default_rng(random_seed)
    null: list[float] = []
    for _ in range(max(0, n_permutations)):
        if paired:
            permuted = labels.copy()
            for pair_id in np.unique(pair_ids):
                index = np.flatnonzero(pair_ids == pair_id)
                if len(index) == 2 and rng.random() < 0.5:
                    permuted[index] = permuted[index[::-1]]
        else:
            permuted = rng.permutation(labels)
        null.append(statistic(permuted))
    # Keep infinite null draws: an infinite permutation statistic exceeds any
    # finite observation, so excluding it would be anti-conservative. Only
    # NaN draws (degenerate df) carry no information and are dropped.
    null_arr = np.asarray(null, dtype=float)
    valid = null_arr[~np.isnan(null_arr)]
    pvalue = (
        (1.0 + float(np.sum(valid >= observed)))
        / (1.0 + len(valid))
        if len(valid) and not np.isnan(observed)
        else np.nan
    )
    return {
        "pseudo_f": observed,
        "p_permutation": pvalue,
        "n_inference_units": effective_n,
        "n_composition_parts": int(wide.shape[1]),
        "includes_unassigned_part": had_unassigned_part,
    }


def _hedges_g(first: np.ndarray, second: np.ndarray) -> float:
    """Hedges g for second - first with the small-sample correction.

    Local helper (same formula pattern as ``signatures._hedges_g``) kept here
    to avoid cross-module coupling.
    """
    if len(first) < 2 or len(second) < 2:
        return np.nan
    numerator = (len(first) - 1) * np.var(first, ddof=1) + (
        len(second) - 1
    ) * np.var(second, ddof=1)
    degrees = len(first) + len(second) - 2
    pooled = float(np.sqrt(numerator / degrees)) if degrees > 0 else np.nan
    if not np.isfinite(pooled) or pooled <= 0:
        return np.nan
    raw = (float(np.mean(second)) - float(np.mean(first))) / pooled
    correction = 1.0 - 3.0 / (4.0 * degrees - 1.0) if degrees > 1 else 1.0
    return float(raw * correction)


def _paired_cohen_d(differences: np.ndarray) -> float:
    """Standardized paired effect: mean(diff) / sd(diff)."""
    if len(differences) < 2:
        return np.nan
    spread = float(np.std(differences, ddof=1))
    if not np.isfinite(spread) or spread <= 0:
        return np.nan
    return float(np.mean(differences) / spread)


def _bh(values: pd.Series) -> pd.Series:
    output = pd.Series(np.nan, index=values.index, dtype=float)
    valid = values.dropna().astype(float)
    if valid.empty:
        return output
    order = valid.sort_values().index
    ranked = valid.loc[order].to_numpy()
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    output.loc[order] = np.clip(adjusted, 0.0, 1.0)
    return output


def pairwise_inference_contrasts(
    table: pd.DataFrame,
    *,
    value_column: str,
    family_columns: list[str],
    bh_family_columns: list[str] | tuple[str, ...] | None = None,
    paired: bool = False,
    minimum_n_for_test: int = 5,
    group_column: str = "group",
    is_proportion: bool | None = None,
) -> pd.DataFrame:
    min_n = max(2, int(minimum_n_for_test))
    resolved_is_proportion = (
        any(
            tok in str(value_column).lower()
            for tok in ("fraction", "proportion", "probability", "coverage")
        )
        if is_proportion is None
        else bool(is_proportion)
    )
    rows: list[dict[str, Any]] = []
    groupby: str | list[str] = (
        family_columns[0] if len(family_columns) == 1 else family_columns
    )
    for keys, subset in table.groupby(groupby, dropna=False, observed=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        identity = dict(zip(family_columns, keys))
        groups = sorted(subset[group_column].dropna().astype(str).unique())
        for first, second in combinations(groups, 2):
            first_raw = subset.loc[
                subset[group_column].astype(str).eq(first),
                ["inference_unit_id", value_column],
            ]
            second_raw = subset.loc[
                subset[group_column].astype(str).eq(second),
                ["inference_unit_id", value_column],
            ]
            first_table = first_raw.dropna()
            second_table = second_raw.dropna()
            p_logit_ttest = np.nan
            if paired:
                # Validate cohort design on the pre-dropna inference_unit_id roster
                # so true between-subject designs fail loudly, while complete-case
                # NaN missingness on one condition (e.g. 0/0 unassigned fraction or
                # <5 spikes for CV2) intersects cleanly on finite paired subjects.
                raw_first_ids = set(first_raw["inference_unit_id"].astype(str))
                raw_second_ids = set(second_raw["inference_unit_id"].astype(str))
                if raw_first_ids ^ raw_second_ids:
                    unpaired_ids = raw_first_ids ^ raw_second_ids
                    raise ValueError(
                        f"paired contrast {second}_minus_{first} "
                        f"(family {identity}): {len(unpaired_ids)} of "
                        f"{len(raw_first_ids | raw_second_ids)} pair_ids appear in "
                        "only one group; `--paired` requires a within-subject "
                        "design in which every inference unit is observed "
                        "once in each group"
                    )
                paired_values = first_table.merge(
                    second_table,
                    on="inference_unit_id",
                    how="inner",
                    suffixes=("_first", "_second"),
                    validate="one_to_one",
                )
                a = paired_values[f"{value_column}_first"].to_numpy(float)
                b = paired_values[f"{value_column}_second"].to_numpy(float)
                if len(a) >= min_n:
                    from .downstream.inference import _wilcoxon_two_sided_exact_ties

                    diffs = b - a
                    scale_ab = max(
                        float(np.max(np.abs(a))) if len(a) else 0.0,
                        float(np.max(np.abs(b))) if len(b) else 0.0,
                        1e-30,
                    )
                    tol_ab = 1e-12 * scale_ab
                    all_equal = bool(np.all(np.abs(diffs) <= tol_ab))
                    p_secondary = (
                        _wilcoxon_two_sided_exact_ties(diffs, zero_tol=tol_ab)
                        if not all_equal
                        else 1.0
                    )
                    if all_equal:
                        p_primary = 1.0
                    elif float(np.std(diffs, ddof=1)) <= tol_ab:
                        p_primary = p_secondary
                    else:
                        p_primary = float(stats.ttest_rel(a, b).pvalue)
                    if (
                        resolved_is_proportion
                        and np.all((a >= 0.0) & (a <= 1.0))
                        and np.all((b >= 0.0) & (b <= 1.0))
                    ):
                        la = np.log(np.clip(a, 0.005, 0.995) / (1.0 - np.clip(a, 0.005, 0.995)))
                        lb = np.log(np.clip(b, 0.005, 0.995) / (1.0 - np.clip(b, 0.005, 0.995)))
                        ldiffs = lb - la
                        if np.allclose(la, lb):
                            p_logit_ttest = 1.0
                        elif np.isclose(float(np.std(ldiffs, ddof=1)), 0.0):
                            p_logit_ttest = p_secondary
                        else:
                            p_logit_ttest = float(stats.ttest_rel(la, lb).pvalue)
                    test_status = "tested_paired"
                else:
                    p_primary = np.nan
                    p_secondary = np.nan
                    test_status = f"descriptive_underpowered_n<{min_n}"
                effect = float(np.mean(b - a)) if len(a) else np.nan
                effect_hedges_g = np.nan
                effect_paired_d = _paired_cohen_d(b - a)
                n_pairs = len(a)
            else:
                a = first_table[value_column].to_numpy(float)
                b = second_table[value_column].to_numpy(float)
                if len(a) >= min_n and len(b) >= min_n:
                    p_secondary = float(stats.mannwhitneyu(a, b).pvalue)
                    scale_ab = max(
                        float(np.max(np.abs(a))) if len(a) else 0.0,
                        float(np.max(np.abs(b))) if len(b) else 0.0,
                        1e-30,
                    )
                    tol_ab = 1e-12 * scale_ab
                    if float(np.std(a, ddof=1)) <= tol_ab and float(np.std(b, ddof=1)) <= tol_ab:
                        p_primary = 1.0 if abs(float(np.mean(a)) - float(np.mean(b))) <= tol_ab else p_secondary
                    else:
                        p_primary = float(
                            stats.ttest_ind(
                                a, b, equal_var=False, nan_policy="omit"
                            ).pvalue
                        )
                    if (
                        resolved_is_proportion
                        and np.all((a >= 0.0) & (a <= 1.0))
                        and np.all((b >= 0.0) & (b <= 1.0))
                    ):
                        la = np.log(np.clip(a, 0.005, 0.995) / (1.0 - np.clip(a, 0.005, 0.995)))
                        lb = np.log(np.clip(b, 0.005, 0.995) / (1.0 - np.clip(b, 0.005, 0.995)))
                        if np.isclose(float(np.std(la, ddof=1)), 0.0) and np.isclose(float(np.std(lb, ddof=1)), 0.0):
                            p_logit_ttest = 1.0 if np.isclose(float(np.mean(la)), float(np.mean(lb))) else p_secondary
                        else:
                            p_logit_ttest = float(
                                stats.ttest_ind(la, lb, equal_var=False, nan_policy="omit").pvalue
                            )
                    test_status = "tested_independent"
                else:
                    p_primary = np.nan
                    p_secondary = np.nan
                    test_status = f"descriptive_underpowered_n<{min_n}"
                effect = (
                    float(np.mean(b) - np.mean(a))
                    if len(a) and len(b)
                    else np.nan
                )
                effect_hedges_g = _hedges_g(a, b)
                effect_paired_d = np.nan
                n_pairs = 0
            rows.append(
                {
                    **identity,
                    "contrast": f"{second}_minus_{first}",
                    "group_first": first,
                    "group_second": second,
                    "n_first": int(len(a)),
                    "n_second": int(len(b)),
                    "n_pairs": int(n_pairs),
                    "effect_raw": effect,
                    # Standardized effect sizes alongside the raw effect:
                    # Hedges g (small-sample corrected, second minus first)
                    # for unpaired contrasts, Cohen's d of the within-pair
                    # differences for paired ones.
                    "effect_hedges_g": effect_hedges_g,
                    "effect_paired_d": effect_paired_d,
                    "p_primary": p_primary,
                    "p_secondary": p_secondary,
                    "p_logit_ttest": p_logit_ttest,
                    "test_status": test_status,
                    "analysis_level": "inference_unit",
                    "experimental_design": (
                        "paired" if paired else "independent"
                    ),
                }
            )
    result = pd.DataFrame(rows)
    if not result.empty:
        # BH within the declared multiplicity scope (`bh_family_columns` when
        # supplied, else `family_columns` for backward compatibility).
        scope_columns = (
            list(family_columns)
            if bh_family_columns is None
            else list(bh_family_columns)
        )
        family_keys = [
            column for column in scope_columns if column in result
        ]
        if family_keys:
            grouped = result.groupby(
                family_keys, dropna=False, observed=True
            )
            result["q_primary_bh"] = grouped["p_primary"].transform(_bh)
            result["q_secondary_bh"] = grouped["p_secondary"].transform(_bh)
        else:
            result["q_primary_bh"] = _bh(result["p_primary"])
            result["q_secondary_bh"] = _bh(result["p_secondary"])
        result["bh_family_scope"] = ";".join(family_keys) or "all_rows"
    return result


def within_phenotype_summary(
    unit_features: pd.DataFrame,
    units: pd.DataFrame,
    recordings: pd.DataFrame,
    *,
    view: str,
    label_column: str,
    metrics: list[str] | None = None,
    analysis_label_column: str = "phase",
) -> pd.DataFrame:
    features = _unit_key(unit_features, "unit feature table")
    phenotype = units[["unit_key", label_column]].copy()
    phenotype["phenotype"] = [
        str(value) if accepted_class_label(view, value) else pd.NA
        for value in phenotype[label_column]
    ]
    merged = features.merge(
        phenotype[["unit_key", "phenotype"]],
        on="unit_key",
        how="left",
        validate="many_to_one",
    ).dropna(subset=["phenotype"])
    metadata = _recording_metadata(recordings)
    merged = merged.merge(
        metadata,
        on="recording_id",
        how="left",
        validate="many_to_one",
    )
    if analysis_label_column not in merged:
        analysis_label_column = (
            "condition" if "condition" in merged else "event_id"
        )
    requested = metrics or [
        "firing_rate_hz",
        "isi_cv",
        "cv2",
        "burst_isi_fraction",
    ]
    available = [
        metric
        for metric in requested
        if metric in merged
        and pd.to_numeric(merged[metric], errors="coerce").notna().any()
    ]
    rows: list[pd.DataFrame] = []
    for metric in available:
        current = merged.copy()
        current["value"] = pd.to_numeric(current[metric], errors="coerce")
        recording_summary = (
            current.groupby(
                [
                    "recording_id",
                    "experimental_unit_id",
                    "subject_id",
                    "group",
                    analysis_label_column,
                    "phenotype",
                ],
                as_index=False,
                observed=True,
            )
            .agg(
                value=("value", "median"),
                n_units=("value", lambda s: int(s.notna().sum())),
            )
        )
        recording_summary["metric"] = metric
        rows.append(recording_summary)
    recording_level = (
        pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    )
    if recording_level.empty:
        return recording_level
    recording_level, inference_type = _add_inference_unit_id(
        recording_level, metadata
    )
    group_columns = [
        "inference_unit_id",
        "inference_unit_type",
        "subject_id",
        "group",
        analysis_label_column,
        "phenotype",
        "metric",
    ]
    if "experimental_unit_id" in recording_level.columns and inference_type == "subject_id":
        eu_cols = ["experimental_unit_id", *group_columns]
        eu_level = (
            recording_level.groupby(eu_cols, as_index=False, observed=True)
            .agg(
                value=("value", "mean"),
                n_units=("n_units", "sum"),
                n_recordings=("recording_id", "nunique"),
            )
        )
        inference = (
            eu_level.groupby(group_columns, as_index=False, observed=True)
            .agg(
                value=("value", "mean"),
                n_units=("n_units", "sum"),
                n_recordings=("n_recordings", "sum"),
            )
        )
    else:
        inference = (
            recording_level.groupby(
                group_columns,
                as_index=False,
                observed=True,
            )
            .agg(
                value=("value", "mean"),
                n_units=("n_units", "sum"),
                n_recordings=("recording_id", "nunique"),
            )
        )
    # Complete the (inference_unit_id, group, analysis_label_column, phenotype, metric) grid
    # so longitudinal/paired contrasts intersect finite pairs cleanly instead of crashing when
    # one well has 0 sorted units of a given subtype in one phase.
    unit_slots = (
        inference[["inference_unit_id", "inference_unit_type", "subject_id", "group", analysis_label_column]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    pm_slots = inference[["phenotype", "metric"]].drop_duplicates().reset_index(drop=True)
    full_grid = (
        unit_slots.assign(_k=1)
        .merge(pm_slots.assign(_k=1), on="_k")
        .drop(columns="_k")
    )
    inference = full_grid.merge(
        inference,
        on=group_columns,
        how="left",
        validate="one_to_one",
    )
    inference["n_units"] = inference["n_units"].fillna(0).astype(int)
    inference["n_recordings"] = inference["n_recordings"].fillna(0).astype(int)
    inference["view"] = view
    inference["inference_role"] = np.where(
        view in {"pharmacodynamic", "evoked"},
        "exploratory_post_selection",
        np.where(
            view == "baseline_activity",
            "fixed_baseline_phenotype_baseline_metrics_are_post_selection",
            np.where(
                view == "hierarchical_taxonomy",
                "fixed_hierarchical_phenotype_level2_baseline_activity_metrics_are_post_selection",
                "fixed_group_blind_phenotype",
            ),
        ),
    )
    inference["inference_unit_type"] = inference_type
    return inference


def _one_sample_t(differences: np.ndarray) -> np.ndarray:
    n = np.sum(np.isfinite(differences), axis=0)
    mean = np.nanmean(differences, axis=0)
    sd = np.nanstd(differences, axis=0, ddof=1)
    denominator = sd / np.sqrt(n)
    estimable = (n >= 2) & np.isfinite(denominator)
    t_values = np.divide(
        mean,
        denominator,
        out=np.zeros_like(mean, dtype=float),
        where=estimable & (denominator > 0),
    )
    # A zero denominator with a nonzero mean is a perfectly consistent effect,
    # not a null one: report signed infinity so the cluster stage treats it as
    # exceeding any finite threshold. The permuted statistics go through this
    # same path, so infinite observed masses are only beaten/tied by
    # permutations that also achieve a zero-spread nonzero mean, which keeps
    # the permutation p-value exact. Zero mean with zero spread stays 0.
    degenerate = estimable & (denominator == 0) & (mean != 0)
    t_values[degenerate] = np.sign(mean[degenerate]) * np.inf
    return t_values


def _welch_t(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    n_first = np.sum(np.isfinite(first), axis=0)
    n_second = np.sum(np.isfinite(second), axis=0)
    denominator = np.sqrt(
        np.nanvar(first, axis=0, ddof=1) / n_first
        + np.nanvar(second, axis=0, ddof=1) / n_second
    )
    numerator = np.nanmean(second, axis=0) - np.nanmean(first, axis=0)
    estimable = (n_first >= 2) & (n_second >= 2) & np.isfinite(denominator)
    t_values = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=estimable & (denominator > 0),
    )
    # Same convention as _one_sample_t: two internally constant groups with
    # different means are an infinitely consistent effect, not a zero one.
    degenerate = estimable & (denominator == 0) & (numerator != 0)
    t_values[degenerate] = np.sign(numerator[degenerate]) * np.inf
    return t_values


def _welch_satterthwaite_df(
    first: np.ndarray, second: np.ndarray
) -> np.ndarray:
    """Per-bin Welch-Satterthwaite degrees of freedom for the Welch t."""
    n_first = np.sum(np.isfinite(first), axis=0).astype(float)
    n_second = np.sum(np.isfinite(second), axis=0).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        variance_first = np.nanvar(first, axis=0, ddof=1) / n_first
        variance_second = np.nanvar(second, axis=0, ddof=1) / n_second
        numerator = np.square(variance_first + variance_second)
        denominator = np.square(variance_first) / np.maximum(
            n_first - 1, 1.0
        ) + np.square(variance_second) / np.maximum(n_second - 1, 1.0)
        df = np.divide(
            numerator,
            denominator,
            out=np.full_like(numerator, np.nan),
            where=denominator > 0,
        )
    # Zero-variance bins (denominator == 0) have a degenerate Welch t of
    # 0 or +/-inf; any finite fallback df leaves the activation decision
    # unchanged there, so use the most conservative estimable bound.
    fallback = np.maximum(np.minimum(n_first, n_second) - 1.0, 1.0)
    return np.where(np.isfinite(df), df, fallback)


def _clusters(
    t_values: np.ndarray,
    threshold: float | np.ndarray,
) -> list[tuple[int, int, float, float]]:
    """Contiguous suprathreshold runs, formed SEPARATELY per sign.

    Merging positive and negative suprathreshold bins into one cluster (the
    old behavior) produced clusters whose ``direction`` could match neither
    sub-effect and diluted power on bipolar effects. Standard practice forms
    positive and negative clusters independently; the permutation null must
    take the max mass over BOTH signs, which follows automatically because
    every signed cluster is returned here. Returns
    ``(start, stop, mass, sign)`` tuples ordered by start index, with
    ``mass = sum(|t|)`` within the run.

    NaN marks a non-estimable bin and never activates; +/-inf marks a
    zero-spread nonzero effect and always activates for its own sign
    (np.isfinite would silently drop it, turning a perfectly consistent
    effect into no cluster). ``threshold`` may be a scalar or a per-bin
    array (Welch-Satterthwaite df varies per bin).
    """
    rows: list[tuple[int, int, float, float]] = []
    for sign in (1.0, -1.0):
        active = ~np.isnan(t_values) & (sign * t_values >= threshold)
        start: int | None = None
        for index, value in enumerate(np.r_[active, False]):
            if value and start is None:
                start = index
            elif not value and start is not None:
                rows.append(
                    (
                        start,
                        index,
                        float(np.sum(np.abs(t_values[start:index]))),
                        sign,
                    )
                )
                start = None
    rows.sort(key=lambda row: (row[0], -row[3]))
    return rows


def trajectory_cluster_permutation_test(
    curves: pd.DataFrame,
    *,
    first: str,
    second: str,
    design: str = "independent",
    time_column: str = "time_bin_center_s",
    value_column: str = "value",
    pair_id_column: str = "inference_unit_id",
    n_permutations: int = 2000,
    random_seed: int = 0,
    minimum_bin_coverage: float = 0.80,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mask-aware independent or paired cluster-mass permutation.

    Paired designs use aligned within-pair differences, a one-sample t
    statistic, and one sign flip per pair across the entire trajectory.
    Missing bins are retained when the declared coverage gate is met.
    """
    if design not in {"independent", "paired"}:
        raise ValueError("design must be independent or paired")
    required = {pair_id_column, "group", time_column, value_column}
    missing = sorted(required - set(curves))
    if missing:
        raise ValueError(f"curve table is missing: {missing}")
    first, second = str(first), str(second)
    selected = curves.loc[
        curves["group"].astype(str).isin([first, second])
    ].copy()
    selected["group"] = selected["group"].astype(str)
    selected[value_column] = pd.to_numeric(
        selected[value_column], errors="coerce"
    )
    selected[time_column] = pd.to_numeric(
        selected[time_column], errors="coerce"
    )
    selected = selected.dropna(subset=[time_column])
    times = np.sort(selected[time_column].unique())
    if len(times) < 2:
        return pd.DataFrame(), pd.DataFrame()
    rng = np.random.default_rng(random_seed)

    if design == "paired":
        pair_summary = selected[[pair_id_column, "group"]].drop_duplicates()
        _validate_paired_design(
            pair_summary[pair_id_column].to_numpy(),
            pair_summary["group"].to_numpy(),
            f"trajectory {second}_minus_{first}",
        )
        wide = selected.pivot_table(
            index=pair_id_column,
            columns=["group", time_column],
            values=value_column,
            aggfunc="mean",
        )
        first_matrix = wide.reindex(
            columns=pd.MultiIndex.from_product([[first], times])
        ).to_numpy(float)
        second_matrix = wide.reindex(
            columns=pd.MultiIndex.from_product([[second], times])
        ).to_numpy(float)
        differences = second_matrix - first_matrix
        coverage = np.mean(np.isfinite(differences), axis=0)
        keep = coverage >= minimum_bin_coverage
        if not np.any(keep):
            return pd.DataFrame(), pd.DataFrame()
        counts_all = np.sum(np.isfinite(differences), axis=0)
        counts_kept = counts_all[keep]
        minimum_n = int(np.min(counts_kept))
        if minimum_n < 2:
            return pd.DataFrame(), pd.DataFrame()
        # Preserve the full sorted time grid and set low-coverage gap bins to NaN so
        # `_clusters` never splices disjoint episodes across masked gaps; use per-bin df.
        threshold_full = np.full(len(times), np.inf, dtype=float)
        threshold_full[keep] = stats.t.ppf(0.975, np.maximum(counts_kept - 1, 1))
        observed_t = _one_sample_t(differences)
        observed_t[~keep] = np.nan
        null_max = np.zeros(max(0, n_permutations), dtype=float)
        for iteration in range(len(null_max)):
            signs = rng.choice([-1.0, 1.0], size=(len(differences), 1))
            permuted_t = _one_sample_t(differences * signs)
            permuted_t[~keep] = np.nan
            null_max[iteration] = max(
                (row[2] for row in _clusters(permuted_t, threshold_full)),
                default=0.0,
            )
        threshold = threshold_full
        coverage_table = pd.DataFrame(
            {
                time_column: times[keep],
                "n_paired_inference_units": counts_kept,
                "coverage_fraction": coverage[keep],
            }
        )
        n_first = n_second = minimum_n
    else:
        wide = selected.pivot_table(
            index=[pair_id_column, "group"],
            columns=time_column,
            values=value_column,
            aggfunc="mean",
        ).reindex(columns=times)
        labels = wide.index.get_level_values("group").astype(str).to_numpy()
        matrix = wide.to_numpy(float)
        first_matrix = matrix[labels == first]
        second_matrix = matrix[labels == second]
        first_coverage = np.mean(np.isfinite(first_matrix), axis=0)
        second_coverage = np.mean(np.isfinite(second_matrix), axis=0)
        keep = (
            (first_coverage >= minimum_bin_coverage)
            & (second_coverage >= minimum_bin_coverage)
        )
        if not np.any(keep):
            return pd.DataFrame(), pd.DataFrame()
        minimum_n = min(
            int(np.min(np.sum(np.isfinite(first_matrix[:, keep]), axis=0))),
            int(np.min(np.sum(np.isfinite(second_matrix[:, keep]), axis=0))),
        )
        if minimum_n < 2:
            return pd.DataFrame(), pd.DataFrame()
        observed_t = _welch_t(first_matrix, second_matrix)
        observed_t[~keep] = np.nan
        # The statistic is a Welch t, so the cluster-forming threshold uses
        # the per-bin Welch-Satterthwaite df rather than the pooled df.
        # Keep the full time grid with NaN on ~keep bins so gaps break clusters.
        threshold_full = np.full(len(times), np.inf, dtype=float)
        threshold_full[keep] = stats.t.ppf(
            0.975,
            _welch_satterthwaite_df(first_matrix[:, keep], second_matrix[:, keep]),
        )
        null_max = np.zeros(max(0, n_permutations), dtype=float)
        for iteration in range(len(null_max)):
            permuted = rng.permutation(labels)
            permuted_t = _welch_t(
                matrix[permuted == first],
                matrix[permuted == second],
            )
            permuted_t[~keep] = np.nan
            null_max[iteration] = max(
                (row[2] for row in _clusters(permuted_t, threshold_full)),
                default=0.0,
            )
        threshold = threshold_full
        coverage_table = pd.DataFrame(
            {
                time_column: times[keep],
                f"coverage_{first}": first_coverage[keep],
                f"coverage_{second}": second_coverage[keep],
                f"n_{first}": np.sum(
                    np.isfinite(first_matrix[:, keep]), axis=0
                ),
                f"n_{second}": np.sum(
                    np.isfinite(second_matrix[:, keep]), axis=0
                ),
            }
        )
        n_first = len(first_matrix)
        n_second = len(second_matrix)

    rows: list[dict[str, Any]] = []
    for cluster_index, (start, stop, mass, sign) in enumerate(
        _clusters(observed_t, threshold), start=1
    ):
        pvalue = (
            (1.0 + float(np.sum(null_max >= mass)))
            / (1.0 + len(null_max))
            if len(null_max)
            else np.nan
        )
        rows.append(
            {
                "cluster_index": cluster_index,
                "start_s": float(times[start]),
                "stop_s": float(times[stop - 1]),
                "cluster_mass": mass,
                # Clusters are formed separately per sign, so the direction is
                # the sign of the cluster's own suprathreshold t-values, never
                # an average across opposite-signed sub-effects.
                "cluster_sign": "positive" if sign > 0 else "negative",
                "direction": second if sign > 0 else first,
                "p_cluster_permutation": pvalue,
                "design": design,
                "statistic": (
                    "paired_difference_one_sample_t"
                    if design == "paired"
                    else "welch_t"
                ),
                "cluster_forming_rule": "signed_suprathreshold_runs",
                "threshold_df_method": (
                    "min_pairs_minus_1"
                    if design == "paired"
                    else "welch_satterthwaite_per_bin"
                ),
                "permutation": (
                    "pairwise_sign_flip"
                    if design == "paired"
                    else "inference_unit_label_permutation"
                ),
                "n_first": n_first,
                "n_second": n_second,
                "minimum_bin_coverage": minimum_bin_coverage,
            }
        )
    return pd.DataFrame(rows), coverage_table


def network_summary_by_explicit_view(
    edges: pd.DataFrame,
    assignments: pd.DataFrame,
    *,
    view: str,
    label_column: str,
) -> pd.DataFrame:
    """Stratify STTC only after the caller explicitly names a view."""
    if view in {"", "none", "auto"}:
        raise ValueError(
            "network phenotype view must be explicitly selected; "
            "auto selection is prohibited"
        )
    required = {"recording_id", "source", "target", "value"}
    missing = sorted(required - set(edges))
    if missing:
        raise ValueError(f"network edge table is missing: {missing}")
    current = _unit_key(assignments, f"{view} assignment table")
    if label_column not in current:
        raise ValueError(f"assignment table lacks {label_column}")
    lookup = current.set_index("unit_key")[label_column]
    table = edges.copy()
    table["recording_id"] = table["recording_id"].astype(str)
    table["source_key"] = (
        table["recording_id"] + "::" + table["source"].astype(str)
    )
    table["target_key"] = (
        table["recording_id"] + "::" + table["target"].astype(str)
    )
    table["source_phenotype"] = table["source_key"].map(lookup)
    table["target_phenotype"] = table["target_key"].map(lookup)
    accepted = [
        accepted_class_label(view, source)
        and accepted_class_label(view, target)
        for source, target in zip(
            table["source_phenotype"],
            table["target_phenotype"],
            strict=True,
        )
    ]
    table = table.loc[accepted].copy()
    table["phenotype_pair"] = [
        "__".join(sorted([str(source), str(target)]))
        for source, target in zip(
            table["source_phenotype"],
            table["target_phenotype"],
            strict=True,
        )
    ]
    identifiers = [
        column
        for column in [
            "recording_id",
            "event_id",
            "condition",
            "phenotype_pair",
        ]
        if column in table
    ]
    summary = (
        table.groupby(identifiers, as_index=False, observed=True)
        .agg(
            median_sttc=("value", "median"),
            mean_sttc=("value", "mean"),
            n_estimable_pairs=("value", "count"),
        )
    )
    summary["view"] = view
    summary["network_view_selection"] = "explicit_user_selection"
    summary["interpretation"] = (
        "mask-aware temporal coupling; not direct or synaptic connectivity"
    )
    return summary


def run_cluster_downstream(
    recordings: pd.DataFrame,
    unit_features: pd.DataFrame,
    view_assignments: Mapping[str, pd.DataFrame],
    *,
    primary_view: str = "none",
    paired: bool = False,
    n_permutations: int = 2000,
    random_seed: int = 0,
    network_edges: pd.DataFrame | None = None,
    network_view: str = "none",
    minimum_n_for_test: int = 5,
    analysis_label_column: str = "phase",
) -> ClusterDownstreamTables:
    units, catalog = integrate_cluster_views(
        unit_features, view_assignments
    )
    catalog = select_primary_view(catalog, primary_view)
    rec_meta_check = _recording_metadata(recordings)
    n_groups_total = int(rec_meta_check["group"].dropna().astype(str).nunique())
    # Detect longitudinal within-subject designs (e.g. single group or distinct groups across
    # subjects where pairing occurs across phases/conditions rather than across `group`).
    subj_groups_max = int(
        rec_meta_check.groupby("subject_id", observed=True)["group"].nunique().max()
    ) if not rec_meta_check.empty else 0
    phase_col_check = (
        analysis_label_column
        if analysis_label_column in unit_features.columns
        else ("condition" if "condition" in unit_features.columns else None)
    )
    n_phases_total = (
        int(unit_features[phase_col_check].dropna().astype(str).nunique())
        if phase_col_check is not None and not unit_features.empty
        else 0
    )
    pair_across_phases = bool(paired and subj_groups_max <= 1 and n_phases_total >= 2)

    composition_recording_parts: list[pd.DataFrame] = []
    composition_inference_parts: list[pd.DataFrame] = []
    composition_contrast_parts: list[pd.DataFrame] = []
    permanova_rows: list[dict[str, Any]] = []
    within_parts: list[pd.DataFrame] = []
    within_contrast_parts: list[pd.DataFrame] = []
    for row in catalog.itertuples(index=False):
        view = str(row.view)
        label_column = str(row.label_column)
        recording, inference = composition_tables(
            units,
            recordings,
            view=view,
            label_column=label_column,
        )
        composition_recording_parts.append(recording)
        composition_inference_parts.append(inference)
        if not (pair_across_phases and n_groups_total < 2):
            composition_contrast_parts.append(
                pairwise_inference_contrasts(
                    inference,
                    value_column="fraction_all_candidates",
                    family_columns=["view", "phenotype"],
                    bh_family_columns=["view"],
                    paired=paired and not pair_across_phases,
                    minimum_n_for_test=minimum_n_for_test,
                    is_proportion=True,
                )
            )
            permanova_rows.append(
                {
                    "view": view,
                    "test": "Aitchison_PERMANOVA_with_unassigned_part",
                    **aitchison_permanova(
                        inference,
                        n_permutations=n_permutations,
                        random_seed=random_seed,
                        paired=paired and not pair_across_phases,
                    ),
                }
            )
        else:
            permanova_rows.append(
                {
                    "view": view,
                    "test": "Aitchison_PERMANOVA_with_unassigned_part",
                    "pseudo_f": np.nan,
                    "p_permutation": np.nan,
                    "n_inference_units": int(inference["inference_unit_id"].nunique()) if not inference.empty else 0,
                    "n_composition_parts": int(inference["phenotype"].nunique()) if not inference.empty else 0,
                    "includes_unassigned_part": UNASSIGNED in set(inference["phenotype"]) if not inference.empty else False,
                }
            )
        within = within_phenotype_summary(
            unit_features,
            units,
            recordings,
            view=view,
            label_column=label_column,
            analysis_label_column=analysis_label_column,
        )
        if not within.empty:
            within_parts.append(within)
            resolved_label = (
                analysis_label_column
                if analysis_label_column in within
                else (
                    "phase"
                    if "phase" in within
                    else ("condition" if "condition" in within else "event_id")
                )
            )
            if pair_across_phases and within[resolved_label].dropna().astype(str).nunique() >= 2:
                within_contrast_parts.append(
                    pairwise_inference_contrasts(
                        within,
                        value_column="value",
                        family_columns=["view", "group", "phenotype", "metric"],
                        bh_family_columns=["view", "group", "metric"],
                        paired=True,
                        minimum_n_for_test=minimum_n_for_test,
                        group_column=resolved_label,
                    )
                )
            else:
                within_contrast_parts.append(
                    pairwise_inference_contrasts(
                        within,
                        value_column="value",
                        family_columns=[
                            "view",
                            "phenotype",
                            "metric",
                            resolved_label,
                        ],
                        bh_family_columns=["view", "metric", resolved_label],
                        paired=paired and not pair_across_phases,
                        minimum_n_for_test=minimum_n_for_test,
                    )
                )
    network = pd.DataFrame()
    if network_edges is not None and not network_edges.empty:
        if network_view not in view_assignments:
            raise ValueError(
                "network edges were supplied, but --network-view was not "
                "an explicitly supplied cluster view"
            )
        network = network_summary_by_explicit_view(
            network_edges,
            view_assignments[network_view],
            view=network_view,
            label_column=str(
                VIEW_DEFINITIONS[network_view]["label_column"]
            ),
        )
    composition_inference = (
        pd.concat(composition_inference_parts, ignore_index=True)
        if composition_inference_parts
        else pd.DataFrame()
    )
    cross_view = cross_view_reorganization(units, recordings, catalog)
    cross_view_contrasts = (
        pairwise_inference_contrasts(
            cross_view,
            value_column="conditional_probability_b_given_a",
            family_columns=[
                "view_a",
                "view_b",
                "phenotype_a",
                "phenotype_b",
            ],
            bh_family_columns=["view_a", "view_b"],
            paired=paired and not pair_across_phases,
            minimum_n_for_test=minimum_n_for_test,
        )
        if (not cross_view.empty and not (pair_across_phases and n_groups_total < 2))
        else pd.DataFrame()
    )
    return ClusterDownstreamTables(
        cluster_view_catalog=catalog,
        integrated_units=units,
        composition_recording=pd.concat(
            composition_recording_parts, ignore_index=True
        )
        if composition_recording_parts
        else pd.DataFrame(),
        composition_inference_unit=composition_inference,
        composition_contrasts=pd.concat(
            composition_contrast_parts, ignore_index=True
        )
        if composition_contrast_parts
        else pd.DataFrame(),
        composition_permanova=pd.DataFrame(permanova_rows),
        phenotype_diversity=phenotype_diversity(composition_inference)
        if not composition_inference.empty
        else pd.DataFrame(),
        within_phenotype_inference_unit=pd.concat(
            within_parts, ignore_index=True
        )
        if within_parts
        else pd.DataFrame(),
        within_phenotype_contrasts=pd.concat(
            within_contrast_parts, ignore_index=True
        )
        if within_contrast_parts
        else pd.DataFrame(),
        cross_view_reorganization=cross_view,
        cross_view_contrasts=cross_view_contrasts,
        network_by_phenotype=network,
    )
