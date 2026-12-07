"""Guarantees the two-level taxonomy inherits from the reference pipeline.

Every test here corresponds to a property the reference (ephysflow) design
depends on for the nesting to be safe. They are written as assertions on the
EXPORTED tables rather than on internal state, because the parquet files are
what a downstream consumer actually reads.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from maxone_mea.activity_clusters import ACTIVITY_FEATURES
from maxone_mea.cluster_downstream import (
    VIEW_DEFINITIONS,
    _accepted_label,
    integrate_cluster_views,
    network_summary_by_explicit_view,
    select_primary_view,
)
from maxone_mea.clustering import stratum_min_cluster_size
from maxone_mea.hierarchical_clusters import (
    CONTINUUM_STRATUM_CODE,
    HIERARCHICAL_LEAF_PATTERN,
    LEVEL1_SELECTED_METHOD,
    MISSING_STRATUM_LABEL,
    STRATUM_STATUS_CONTINUUM,
    STRATUM_STATUS_MISSING,
    STRATUM_STATUS_WITHHELD,
    build_waveform_strata,
    cluster_hierarchical_taxonomy,
)


CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"


def _taxonomy_config(**overrides: object) -> dict[str, object]:
    """A cheap but otherwise realistic taxonomy config.

    The A-view gates are relaxed and the stability repeats reduced so the tests
    run in seconds; the STRUCTURE of the contract (k=1 null, gates, depth gate,
    advisory consensus) is exactly the production one.
    """
    config: dict[str, object] = {
        # Inherited A-view eligibility + acceptance contract.
        "min_baseline_spikes": 100,
        "min_gap_safe_isi_pairs": 50,
        "min_acg_pairs": 1,
        "min_units_per_candidate_cluster": 4,
        "min_cluster_fraction": 0.05,
        "minimum_assignment_probability": 0.60,
        "minimum_silhouette": 0.10,
        "minimum_bic_improvement_vs_k1": 1.0,
        "minimum_subsample_ari": 0.50,
        "minimum_leave_one_group_out_ari": 0.50,
        "minimum_method_agreement_ari": 0.50,
        "minimum_groups_per_cluster": 2,
        "maximum_single_group_fraction": 0.80,
        "minimum_assigned_fraction": 0.80,
        "gmm_covariance_types": ["diag"],
        "bootstrap_repeats": 3,
        "run_hdbscan": False,
        # Taxonomy knobs.
        "min_stratum_units": 10,
        "min_stratum_subjects": 3,
        "level2_min_cluster_floor": 4,
        "level2_min_cluster_fraction": 0.08,
        "level2_max_clusters": 3,
        "level2_require_method_consensus": False,
        "random_seed": 3,
    }
    config.update(overrides)
    return config


def _activity_features(
    unit_specs: list[dict[str, object]],
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build an A-feature table from explicit per-unit specifications.

    Each spec supplies ``recording_id``, ``unit_id``, ``center`` (the location
    of the unit in every activity feature) and optionally ``n_spikes`` /
    ``n_pairs`` so a test can make a unit INELIGIBLE for the activity fit while
    leaving it a perfectly real member of its waveform stratum.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    recording_ids: list[str] = []
    for spec in unit_specs:
        recording_id = str(spec["recording_id"])
        unit_id = str(spec["unit_id"])
        recording_ids.append(recording_id)
        center = float(spec["center"])
        row: dict[str, object] = {
            "recording_id": recording_id,
            "unit_id": unit_id,
            "unit_key": f"{recording_id}::{unit_id}",
            "baseline_label": "baseline",
            "baseline_scope": "declared_baseline_only",
            "baseline_valid_duration_s": 600.0,
            "baseline_n_clean_intervals": 1,
            "baseline_n_spikes": int(spec.get("n_spikes", 500)),
            "n_isi_pairs_cv2": int(spec.get("n_pairs", 450)),
            "acg_pair_count_2_100ms": int(spec.get("acg_pairs", 300)),
        }
        for index, feature in enumerate(ACTIVITY_FEATURES):
            row[feature] = center + index * 0.01 + rng.normal(0.0, 0.08)
        rows.append(row)
    recordings = pd.DataFrame(
        [
            {
                "recording_id": recording_id,
                "experimental_unit_id": f"slice_{recording_id}",
                "subject_id": f"animal_{recording_id}",
                # Present in the metadata and NEVER read by the taxonomy.
                "group": "healthy" if recording_id.endswith(("0", "2")) else "disease",
            }
            for recording_id in sorted(set(recording_ids))
        ]
    )
    return pd.DataFrame(rows), recordings


def _waveform_table(
    features: pd.DataFrame,
    labels: dict[str, str],
    *,
    drop: list[str] | None = None,
) -> pd.DataFrame:
    """A W-view assignment table for the supplied units.

    ``labels`` maps unit_key -> waveform_cluster; ``drop`` removes unit_keys
    from the table entirely (the "absent from the waveform view" case).
    """
    table = features[["recording_id", "unit_id", "unit_key"]].copy()
    table["waveform_cluster"] = table["unit_key"].map(labels)
    table["waveform_cluster_assignment_status"] = np.where(
        table["waveform_cluster"].astype(str).str.startswith("waveform_class_"),
        "assigned",
        "withheld",
    )
    if drop:
        table = table.loc[~table["unit_key"].isin(set(drop))]
    return table.drop(columns="unit_key")


def _two_class_cohort(
    *,
    n_recordings: int = 4,
    n_per_class: int = 5,
    separable: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """One waveform stratum whose activity is (or is not) internally separable."""
    specs: list[dict[str, object]] = []
    labels: dict[str, str] = {}
    for recording_index in range(n_recordings):
        recording_id = f"r{recording_index}"
        for unit_index in range(2 * n_per_class):
            high = unit_index >= n_per_class
            specs.append(
                {
                    "recording_id": recording_id,
                    "unit_id": f"u{unit_index}",
                    "center": (3.0 if high and separable else -1.0),
                }
            )
            labels[f"{recording_id}::u{unit_index}"] = "waveform_class_1"
    features, recordings = _activity_features(specs)
    return features, recordings, labels


def test_level1_consumes_the_waveform_solution_verbatim_and_never_refits() -> None:
    """Level 1 has no model: the W labels arrive fixed and stay fixed.

    Three failure modes in one test, because they share a root cause (a second,
    differently-gated waveform vocabulary being invented here):
    ``refit`` must be False, a unit the W view WITHHELD must stay withheld under
    the W view's own label, and a unit with no W row at all must get its own
    explicit status rather than being dropped or absorbed into a stratum.
    """
    features, recordings, labels = _two_class_cohort()
    withheld_ambiguous = "r0::u0"
    withheld_invalid = "r0::u1"
    missing = "r1::u0"
    labels[withheld_ambiguous] = "waveform_ambiguous"
    labels[withheld_invalid] = "waveform_invalid"
    waveform = _waveform_table(features, labels, drop=[missing])

    result = cluster_hierarchical_taxonomy(
        features, waveform, recordings, _taxonomy_config()
    )
    assignments = result.assignments.set_index("unit_key")
    manifest = result.group_blindness_manifest.iloc[0]

    # Level 1 reports the W view's solution; it does not fit one.
    assert bool(manifest["level1_refit"]) is False
    assert not result.assignments["hier_waveform_stratum_refit"].any()
    assert str(manifest["level1_selected_method"]) == LEVEL1_SELECTED_METHOD
    assert "verbatim" in str(manifest["level1_selection_reason"])
    assert (
        set(result.selection_summary["level1_selected_method"])
        == {LEVEL1_SELECTED_METHOD}
    )

    # Withheld stays withheld, under the W view's OWN label.
    for unit_key, label in (
        (withheld_ambiguous, "waveform_ambiguous"),
        (withheld_invalid, "waveform_invalid"),
    ):
        row = assignments.loc[unit_key]
        assert row["hier_waveform_stratum"] == label
        assert row["hier_waveform_stratum_status"] == STRATUM_STATUS_WITHHELD
        assert row["hier_leaf"] == label
        assert _accepted_label("hierarchical_taxonomy", row["hier_leaf"]) is False

    # Absent from the W table: its own status, neither dropped nor clustered.
    missing_row = assignments.loc[missing]
    assert missing_row["hier_waveform_stratum_status"] == STRATUM_STATUS_MISSING
    assert missing_row["hier_leaf_status"] == STRATUM_STATUS_MISSING
    assert missing_row["hier_waveform_stratum"] == MISSING_STRATUM_LABEL
    assert _accepted_label("hierarchical_taxonomy", missing_row["hier_leaf"]) is False
    # Not dropped: the taxonomy table still covers every activity-feature row.
    assert len(result.assignments) == len(features)
    assert set(result.assignments["unit_key"]) == set(features["unit_key"])
    # Not clustered: it never appears in any level-2 fit.
    assert missing not in set(
        result.assignments.loc[
            result.assignments["hier_leaf"].str.match(r"^W\d+-A\d+$", na=False),
            "unit_key",
        ]
    )


def test_waveform_continuum_degrades_to_one_declared_fallback_stratum() -> None:
    """A W null must not be dressed up as a one-class hierarchy.

    When the W view reports ``single_waveform_continuum`` there is exactly ONE
    stratum containing every unit it placed, and the metadata must say the
    stratum is the declared fallback rather than a discovered waveform class.
    """
    features, recordings, labels = _two_class_cohort()
    labels = {key: "single_waveform_continuum" for key in labels}
    waveform = _waveform_table(features, labels)

    result = cluster_hierarchical_taxonomy(
        features, waveform, recordings, _taxonomy_config()
    )

    assert set(result.assignments["hier_waveform_stratum"]) == {
        "single_waveform_continuum"
    }
    assert set(result.assignments["hier_waveform_stratum_code"]) == {
        CONTINUUM_STRATUM_CODE
    }
    assert set(result.assignments["hier_waveform_stratum_status"]) == {
        STRATUM_STATUS_CONTINUUM
    }
    # One stratum, containing everything: no parallel "class" was manufactured.
    assert len(result.selection_summary) == 1
    summary = result.selection_summary.iloc[0]
    assert int(summary["n_units_in_stratum"]) == len(features)
    reason = str(summary["hier_waveform_stratum_selection_reason"])
    assert "declared_fallback" in reason
    assert "not_a_parallel_paradigm" in reason
    # Level 1 still did not refit anything on the fallback path.
    assert bool(result.group_blindness_manifest.iloc[0]["level1_refit"]) is False


def test_unsplit_stratum_keeps_every_member_including_fit_ineligible_units() -> None:
    """Depth is earned, and an unsplit stratum loses nobody.

    The dangerous version of this bug is silent: using the fit-ELIGIBLE subset
    as the terminal taxon's membership deletes the sparsest units of every
    unsplit stratum, a deletion perfectly correlated with firing rate and
    therefore with the drug effect under study.
    """
    specs: list[dict[str, object]] = []
    labels: dict[str, str] = {}
    for recording_index in range(4):
        recording_id = f"r{recording_index}"
        for unit_index in range(2):
            unit_key = f"{recording_id}::u{unit_index}"
            specs.append(
                {
                    "recording_id": recording_id,
                    "unit_id": f"u{unit_index}",
                    "center": 1.0,
                    # One unit per recording is far below the activity-fit
                    # spike/ISI-pair gates and would be dropped from any FIT.
                    **({"n_spikes": 12, "n_pairs": 3} if unit_index else {}),
                }
            )
            labels[unit_key] = "waveform_class_2"
    features, recordings = _activity_features(specs)
    waveform = _waveform_table(features, labels)

    # 8 units is below the configured depth gate of 24.
    result = cluster_hierarchical_taxonomy(
        features, waveform, recordings, _taxonomy_config(min_stratum_units=24)
    )
    summary = result.selection_summary.iloc[0]

    assert bool(summary["stratum_subdivided"]) is False
    assert (
        str(summary["level2_selection_reason"])
        == "stratum_not_subdivided_insufficient_units"
    )
    # The stratum IS the terminal taxon and every member is still a member.
    stratum_units = features.loc[
        features["unit_key"].isin(
            {key for key, label in labels.items() if label == "waveform_class_2"}
        )
    ]
    assignments = result.assignments
    assert len(assignments) == len(stratum_units) == 8
    assert set(assignments["hier_leaf"]) == {"W2"}
    assert set(assignments["hier_leaf_status"]) == {"terminal_stratum_not_subdivided"}
    # Only 4 of the 8 were eligible for a fit; all 8 are members anyway.
    assert int(summary["n_units_fit_eligible"]) == 4
    assert int(summary["n_units_in_stratum"]) == 8
    # ...and the exclusions table says so explicitly rather than implying the
    # ineligible units left the taxonomy.
    exclusions = result.exclusions
    assert len(exclusions) == 4
    assert exclusions["excluded_from_level2_fit"].all()
    assert not exclusions["excluded_from_taxonomy_membership"].any()


def test_insufficient_subjects_blocks_subdivision_even_with_many_units() -> None:
    """A split supported by one animal is one animal's idiosyncrasy."""
    specs: list[dict[str, object]] = []
    labels: dict[str, str] = {}
    for recording_index in range(2):
        recording_id = f"r{recording_index}"
        for unit_index in range(12):
            specs.append(
                {
                    "recording_id": recording_id,
                    "unit_id": f"u{unit_index}",
                    "center": 3.0 if unit_index >= 6 else -1.0,
                }
            )
            labels[f"{recording_id}::u{unit_index}"] = "waveform_class_1"
    features, recordings = _activity_features(specs)
    waveform = _waveform_table(features, labels)

    result = cluster_hierarchical_taxonomy(
        features,
        waveform,
        recordings,
        _taxonomy_config(min_stratum_units=10, min_stratum_subjects=3),
    )
    summary = result.selection_summary.iloc[0]

    assert int(summary["n_units_in_stratum"]) == 24
    assert int(summary["n_independent_subjects_in_stratum"]) == 2
    assert bool(summary["stratum_subdivided"]) is False
    assert (
        str(summary["level2_selection_reason"])
        == "stratum_not_subdivided_insufficient_subjects"
    )
    # The activity structure is blatant, and it is STILL not reported as taxa.
    assert set(result.assignments["hier_leaf"]) == {"W1"}


def test_separable_stratum_subdivides_with_activity_ordered_leaves() -> None:
    """Leaves are named by ascending median activity, in a stratum-scoped
    namespace that cannot collide with the flat A view's ``A\\d+`` labels."""
    features, recordings, labels = _two_class_cohort()
    waveform = _waveform_table(features, labels)

    result = cluster_hierarchical_taxonomy(
        features, waveform, recordings, _taxonomy_config()
    )
    summary = result.selection_summary.iloc[0]

    assert bool(summary["stratum_subdivided"]) is True
    assert int(summary["level2_selected_k"]) == 2
    assert set(result.assignments["hier_leaf"]) == {"W1-A1", "W1-A2"}
    # Stratum-scoped namespace: no bare A1/A2 can appear.
    assert not result.assignments["hier_leaf"].str.fullmatch(r"A\d+").any()

    medians = result.assignments.groupby("hier_leaf")["log1p_firing_rate_hz"].median()
    assert medians["W1-A1"] < medians["W1-A2"]

    # Advisory-not-gating consensus is REPORTED, not skipped.
    assert bool(summary["level2_method_consensus_required"]) is False
    diagnostics = result.level2_model_diagnostics
    assert set(diagnostics["hier_waveform_stratum"]) == {"waveform_class_1"}
    assert "method_agreement_ari" in diagnostics
    assert "consensus_partner_status" in diagnostics
    assert not diagnostics["method_consensus_required"].any()


def test_level2_minimum_cluster_size_scales_with_the_stratum() -> None:
    """A pure floor lets a 600-unit stratum be split 590 + 10; a pure fraction
    makes a 20-unit stratum need 2. The nested fit uses the scaled rule."""
    assert stratum_min_cluster_size(30, floor=4, fraction=0.08) == 4
    assert stratum_min_cluster_size(100, floor=4, fraction=0.08) == 8
    assert stratum_min_cluster_size(200, floor=4, fraction=0.08) == 16

    features, recordings, labels = _two_class_cohort(
        n_recordings=5, n_per_class=10
    )
    waveform = _waveform_table(features, labels)
    result = cluster_hierarchical_taxonomy(
        features, waveform, recordings, _taxonomy_config()
    )
    summary = result.selection_summary.iloc[0]

    n_eligible = int(summary["n_units_fit_eligible"])
    assert n_eligible == 100
    expected = stratum_min_cluster_size(n_eligible, floor=4, fraction=0.08)
    assert expected == 8
    assert int(summary["level2_required_minimum_cluster_size"]) == expected
    # The injected minimum is the one the candidate grid actually applied.
    assert set(
        result.level2_model_diagnostics["required_minimum_cluster_size"]
    ) == {expected}


def test_group_labels_never_reach_the_fit_and_the_manifest_is_checkable() -> None:
    """The leakage flags are a contract, not decoration.

    Two assertions, because the flags alone could be a lie: the manifest must
    declare group-blindness, AND adding a real group column to the input must
    leave every fitted label bit-identical.
    """
    features, recordings, labels = _two_class_cohort()
    waveform = _waveform_table(features, labels)
    config = _taxonomy_config()

    blind = cluster_hierarchical_taxonomy(features, waveform, recordings, config)
    manifest = blind.group_blindness_manifest.iloc[0]
    assert bool(manifest["group_label_used"]) is False
    assert bool(manifest["response_or_treatment_features_used"]) is False
    assert bool(manifest["waveform_used_as_level1_stratum_only"]) is True
    assert str(manifest["phase_scope"]) == "declared_baseline_only"
    assert not blind.feature_manifest["group_label_used"].any()
    assert not blind.feature_manifest["waveform_feature_used"].any()
    assert set(blind.feature_manifest["scaler_fit_scope"]) == {
        "within_waveform_stratum"
    }
    assert not blind.selection_summary["group_labels_used"].any()

    # Now hand the SAME data a group/treatment/response annotation.
    annotated = features.copy()
    annotated["group"] = np.where(
        annotated["log1p_firing_rate_hz"] > 1.0, "disease", "healthy"
    )
    annotated["treatment"] = "DRUG"
    annotated["activity_pattern"] = "sustained_suppression"
    leaky = cluster_hierarchical_taxonomy(annotated, waveform, recordings, config)

    dropped = str(
        leaky.group_blindness_manifest.iloc[0][
            "group_annotation_columns_dropped_before_fitting"
        ]
    ).split(";")
    assert set(dropped) == {"activity_pattern", "group", "treatment"}
    for column in ("group", "treatment", "activity_pattern"):
        assert column not in leaky.assignments.columns
    # The strongest form of the claim: a group label that perfectly predicts the
    # activity split changed nothing about the fit.
    pd.testing.assert_series_equal(
        blind.assignments.set_index("unit_key")["hier_leaf"],
        leaky.assignments.set_index("unit_key")["hier_leaf"],
    )


def test_level2_k1_null_never_leaks_an_activity_leaf_label() -> None:
    """No structure means no taxa. ``-A\\d+`` must not appear anywhere."""
    features, recordings, labels = _two_class_cohort(separable=False)
    waveform = _waveform_table(features, labels)

    result = cluster_hierarchical_taxonomy(
        features, waveform, recordings, _taxonomy_config()
    )
    summary = result.selection_summary.iloc[0]

    assert bool(summary["stratum_subdivided"]) is False
    assert int(summary["level2_selected_k"]) == 1
    assert int(summary["level2_n_leaves"]) == 1
    assert (
        str(summary["level2_outcome"]) == "single_activity_continuum_within_stratum"
    )
    # Every path a reader could take to a leaf label.
    leaf_pattern = r"-A\d+"
    assert not result.assignments["hier_leaf"].str.contains(leaf_pattern).any()
    assert not (
        result.stratum_summary["hier_leaf_labels"]
        .astype(str)
        .str.contains(leaf_pattern)
        .any()
    )
    assert set(result.assignments["hier_leaf"]) == {"W1"}
    assert set(result.assignments["hier_leaf_status"]) == {
        "single_activity_continuum_within_stratum"
    }
    # A k=1 null still placed every unit, so the stratum keeps all its members.
    assert len(result.assignments) == len(features)


def test_downstream_registry_exposes_the_taxonomy_and_refuses_auto() -> None:
    """The taxonomy is a view like any other: registered, fixed, never 'auto'."""
    definition = VIEW_DEFINITIONS["hierarchical_taxonomy"]
    assert definition["label_column"] == "hier_leaf"
    assert definition["phase_scope"] == "declared_baseline_only"
    # The flat A view stays registered: it is the declared fallback, not a
    # replaced stage, and both tables must stay readable.
    assert VIEW_DEFINITIONS["baseline_activity"]["label_column"] == (
        "baseline_activity_cluster"
    )

    for accepted in ("W1", "W12", CONTINUUM_STRATUM_CODE, "W1-A1", "Wall-A2"):
        assert _accepted_label("hierarchical_taxonomy", accepted) is True
    for rejected in (
        "W1-activity_ambiguous",
        "W1-activity_invalid",
        "W1-activity_noise",
        "waveform_ambiguous",
        "waveform_invalid",
        MISSING_STRATUM_LABEL,
        # A flat A-view label is NOT a taxon of this view.
        "A1",
        "single_waveform_continuum",
    ):
        assert _accepted_label("hierarchical_taxonomy", rejected) is False

    features, recordings, labels = _two_class_cohort()
    waveform = _waveform_table(features, labels)
    result = cluster_hierarchical_taxonomy(
        features, waveform, recordings, _taxonomy_config()
    )
    units, catalog = integrate_cluster_views(
        features[["recording_id", "unit_id"]],
        {"hierarchical_taxonomy": result.assignments},
    )
    # Registered, and its labels arrive fixed: the downstream stage neither
    # refits nor renames them.
    assert set(catalog["view"]) == {"hierarchical_taxonomy"}
    assert int(catalog.iloc[0]["n_accepted_phenotypes"]) == 2
    assert sorted(catalog.iloc[0]["accepted_phenotypes"].split(";")) == [
        "W1-A1",
        "W1-A2",
    ]
    pd.testing.assert_series_equal(
        units.set_index("unit_key")["hier_leaf"].sort_index(),
        result.assignments.set_index("unit_key")["hier_leaf"].sort_index(),
    )
    # The per-unit level-2 confidence travelled with the label.
    assert "hier_leaf_probability" in units

    with pytest.raises(ValueError, match="auto"):
        select_primary_view(catalog, "auto")
    with pytest.raises(ValueError, match="auto selection is prohibited"):
        network_summary_by_explicit_view(
            pd.DataFrame(
                {
                    "recording_id": ["r0"],
                    "source": ["u0"],
                    "target": ["u1"],
                    "value": [0.1],
                }
            ),
            result.assignments,
            view="auto",
            label_column="hier_leaf",
        )
    # An explicit choice still works, exactly like every other view.
    selected = select_primary_view(catalog, "hierarchical_taxonomy")
    assert bool(
        selected.loc[
            selected["view"].eq("hierarchical_taxonomy"), "user_selected_primary"
        ].iloc[0]
    )


def test_build_waveform_strata_rejects_an_ambiguous_waveform_solution() -> None:
    """Two W rows for one unit means level 1 has no verbatim solution to consume."""
    features, _, labels = _two_class_cohort(n_recordings=1, n_per_class=2)
    waveform = _waveform_table(features, labels)
    doubled = pd.concat([waveform, waveform.iloc[:1]], ignore_index=True)

    with pytest.raises(ValueError, match="duplicate"):
        build_waveform_strata(features, doubled)


def test_default_config_declares_the_taxonomy_and_the_duplicate_screen() -> None:
    """The knobs this stage reads must exist in the shipped config."""
    config = yaml.safe_load((CONFIG_ROOT / "default.yaml").read_text(encoding="utf-8"))

    taxonomy = config["hierarchical_taxonomy"]
    assert taxonomy["min_stratum_units"] == 24
    assert taxonomy["min_stratum_subjects"] == 3
    assert taxonomy["level2_min_cluster_floor"] == 4
    assert taxonomy["level2_min_cluster_fraction"] == 0.08
    assert taxonomy["level2_max_clusters"] == 3
    # Advisory at level 2, by declaration and not by accident.
    assert taxonomy["level2_require_method_consensus"] is False

    waveform = config["waveform_clustering"]
    # A duplicate pair co-clusters by construction and inflates exactly the
    # statistics used to decide k, so it must not vote on k.
    assert waveform["exclude_duplicate_candidates"] is True
    assert waveform["report_feature_modality_diagnostics"] is True

    duplicates = config["postprocessing"]["duplicate_detection"]
    assert duplicates["duplicate_min_overlap_s"] == 60.0
    assert duplicates["duplicate_min_pair_spikes"] == 50
    assert duplicates["duplicate_neighbor_radius_um"] == 50.0


def test_hierarchical_leaf_pattern_is_disjoint_from_the_flat_activity_namespace() -> None:
    """The two views' accepted labels must never be confusable in one table."""
    import re

    for flat_label in ("A1", "A2", "A10", "activity_ambiguous"):
        assert re.match(HIERARCHICAL_LEAF_PATTERN, flat_label) is None
    for taxon in ("W1", "W1-A1", "Wall", "Wall-A3"):
        assert re.match(HIERARCHICAL_LEAF_PATTERN, taxon) is not None
        assert _accepted_label("baseline_activity", taxon) is False
