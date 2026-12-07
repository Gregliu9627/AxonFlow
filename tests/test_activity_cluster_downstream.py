from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from maxone_mea.activity_clusters import (
    ACTIVITY_BLOCKS,
    ACTIVITY_FEATURES,
    ACTIVITY_SCALER_NAME,
    _activity_matrix,
    _stability_group_column,
    blocked_activity_transform,
    build_activity_feature_matrix,
    cluster_baseline_activity,
    compute_baseline_activity_features,
    fit_activity_partition_grid,
)
from maxone_mea.clustering import standardize
from maxone_mea.cluster_downstream import (
    UNASSIGNED,
    _accepted_label,
    _welch_satterthwaite_df,
    aitchison_permanova,
    composition_tables,
    integrate_cluster_views,
    network_summary_by_explicit_view,
    pairwise_inference_contrasts,
    phenotype_diversity,
    run_cluster_downstream,
    trajectory_cluster_permutation_test,
)
from maxone_mea.signatures import (
    _class_is_accepted,
    _resolve_model_features,
    build_phenotype_matrix,
)


def test_baseline_activity_features_exclude_treatment_and_mask_gaps() -> None:
    baseline_first = np.arange(0.0, 1.0, 0.02)
    baseline_second = np.arange(2.0, 3.0, 0.02)
    treatment = np.arange(10.0, 11.0, 0.001)
    spikes = pd.DataFrame(
        {
            "recording_id": "r1",
            "unit_id": "u1",
            "time_s": np.r_[
                baseline_first,
                baseline_second,
                treatment,
            ],
            "time_is_good": True,
        }
    )
    events = pd.DataFrame(
        {
            "recording_id": ["r1", "r1"],
            "event_id": ["b", "t"],
            "phase": ["baseline", "treatment"],
            "start_s": [0.0, 10.0],
            "stop_s": [3.0, 11.0],
        }
    )
    bad = pd.DataFrame(
        {
            "recording_id": ["r1"],
            "start_s": [1.0],
            "stop_s": [2.0],
        }
    )
    result = compute_baseline_activity_features(
        spikes,
        events,
        baseline_label="baseline",
        bad_intervals=bad,
        config={
            "burst_isi_s": 0.1,
            "baseline_stationarity_windows": 4,
        },
    ).iloc[0]
    assert result["baseline_scope"] == "declared_baseline_only"
    assert result["baseline_valid_duration_s"] == pytest.approx(2.0)
    assert result["baseline_n_spikes"] == 100
    assert result["firing_rate_hz"] == pytest.approx(50.0)
    assert result["n_isi_activity"] == 98
    assert (
        result["baseline_stationarity_status"]
        == "audited_not_used_for_clustering"
    )


def _activity_feature_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    rows = []
    recordings = []
    for recording_index in range(4):
        recording_id = f"r{recording_index}"
        recordings.append(
            {
                "recording_id": recording_id,
                "experimental_unit_id": f"slice_{recording_id}",
                "subject_id": f"animal_{recording_index}",
                "group": "hidden_from_clustering",
            }
        )
        for unit_index in range(10):
            high = unit_index >= 5
            center = 3.0 if high else -1.0
            row = {
                "recording_id": recording_id,
                "unit_id": f"u{unit_index}",
                "unit_key": f"{recording_id}::u{unit_index}",
                "baseline_label": "baseline",
                "baseline_scope": "declared_baseline_only",
                "baseline_valid_duration_s": 600.0,
                "baseline_n_clean_intervals": 1,
                "baseline_n_spikes": 500,
                "n_isi_pairs_cv2": 450,
                "baseline_stationarity_n_windows": 4,
                "baseline_rate_window_cv": 0.1,
                "baseline_rate_first_last_abs_log2fc": 0.1,
                "baseline_stationarity_status": (
                    "audited_not_used_for_clustering"
                ),
            }
            for feature_index, feature in enumerate(ACTIVITY_FEATURES):
                row[feature] = (
                    center
                    + feature_index * 0.01
                    + rng.normal(0.0, 0.08)
                )
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(recordings)


def test_activity_clustering_explores_methods_and_accepts_stable_k() -> None:
    features, recordings = _activity_feature_table()
    result = cluster_baseline_activity(
        features,
        recordings,
        {
            "min_baseline_spikes": 100,
            "min_gap_safe_isi_pairs": 50,
            "max_clusters": 3,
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
            "require_method_consensus": True,
            "gmm_covariance_types": ["diag"],
            "bootstrap_repeats": 4,
            "run_hdbscan": True,
            "hdbscan_min_samples": 2,
            "random_seed": 3,
        },
    )
    assert {"gmm", "kmeans", "ward", "hdbscan"}.issubset(
        set(result.model_diagnostics["method"])
    )
    assert result.selection_summary.iloc[0]["selected_k"] == 2
    assert set(
        result.assignments["baseline_activity_cluster"]
    ) == {"A1", "A2"}
    assert not result.feature_manifest["group_label_used"].any()
    assert set(result.feature_manifest["phase_scope"]) == {
        "declared_baseline_only"
    }


def _recordings() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "recording_id": ["r1", "r2"],
            "recording_path": ["/data/r1.h5", "/data/r2.h5"],
            "experimental_unit_id": ["s1", "s2"],
            "subject_id": ["a1", "a2"],
            "group": ["healthy", "disease"],
        }
    )


def test_composition_retains_unassigned_as_formal_part() -> None:
    features = pd.DataFrame(
        {
            "recording_id": ["r1", "r1", "r1", "r2", "r2"],
            "unit_id": ["u1", "u2", "u3", "u1", "u2"],
            "event_id": "baseline",
            "firing_rate_hz": 1.0,
        }
    )
    assignments = pd.DataFrame(
        {
            "recording_id": ["r1", "r1", "r1", "r2", "r2"],
            "unit_id": ["u1", "u2", "u3", "u1", "u2"],
            "baseline_activity_cluster": [
                "A1",
                "A1",
                "activity_ambiguous",
                "A2",
                "activity_invalid",
            ],
        }
    )
    units, _ = integrate_cluster_views(
        features, {"baseline_activity": assignments}
    )
    recording, inference = composition_tables(
        units,
        _recordings(),
        view="baseline_activity",
        label_column="baseline_activity_cluster",
    )
    r1 = recording.loc[recording["recording_id"].eq("r1")]
    assert r1["fraction_all_candidates"].sum() == pytest.approx(1.0)
    assert r1.set_index("phenotype").loc[
        UNASSIGNED, "fraction_all_candidates"
    ] == pytest.approx(1 / 3)
    assert UNASSIGNED in set(inference["phenotype"])
    assert inference["composition_includes_unassigned_part"].all()


def test_fixed_view_downstream_writes_diversity_and_cross_view_tables() -> None:
    feature_rows = []
    for recording_id in ["r1", "r2"]:
        for unit_id in ["u1", "u2", "u3"]:
            feature_rows.append(
                {
                    "recording_id": recording_id,
                    "unit_id": unit_id,
                    "event_id": f"{recording_id}_baseline",
                    "phase": "baseline",
                    "firing_rate_hz": 1.0 + (unit_id == "u3"),
                    "isi_cv": 1.0,
                    "cv2": 1.0,
                    "burst_isi_fraction": 0.1,
                }
            )
    activity = pd.DataFrame(
        {
            "recording_id": ["r1"] * 3 + ["r2"] * 3,
            "unit_id": ["u1", "u2", "u3"] * 2,
            "baseline_activity_cluster": [
                "A1",
                "A2",
                "activity_ambiguous",
                "A1",
                "A2",
                "A2",
            ],
        }
    )
    waveform = activity[
        ["recording_id", "unit_id"]
    ].copy()
    waveform["waveform_cluster"] = [
        "waveform_class_0",
        "waveform_class_1",
        "waveform_class_1",
        "waveform_class_0",
        "waveform_class_1",
        "waveform_class_1",
    ]
    result = run_cluster_downstream(
        _recordings(),
        pd.DataFrame(feature_rows),
        {
            "waveform": waveform,
            "baseline_activity": activity,
        },
        n_permutations=9,
        random_seed=2,
    )
    assert not result.phenotype_diversity.empty
    assert not result.cross_view_reorganization.empty
    assert result.composition_permanova[
        "includes_unassigned_part"
    ].all()
    assert not result.cluster_view_catalog[
        "user_selected_primary"
    ].any()


def test_paired_trajectory_uses_differences_sign_flip_and_keeps_covered_bins() -> None:
    rng = np.random.default_rng(12)
    rows = []
    for pair_index in range(8):
        pair_id = f"a{pair_index}"
        for time in range(4):
            baseline = rng.normal(0.0, 0.1)
            effect = (
                rng.normal(1.5, 0.15) if time in {1, 2} else rng.normal(0, 0.05)
            )
            rows.append(
                {
                    "inference_unit_id": pair_id,
                    "group": "before",
                    "time_bin_center_s": float(time),
                    "value": baseline,
                }
            )
            if not (pair_index == 0 and time == 2):
                rows.append(
                    {
                        "inference_unit_id": pair_id,
                        "group": "after",
                        "time_bin_center_s": float(time),
                        "value": baseline + effect,
                    }
                )
    result, coverage = trajectory_cluster_permutation_test(
        pd.DataFrame(rows),
        first="before",
        second="after",
        design="paired",
        n_permutations=127,
        random_seed=4,
        minimum_bin_coverage=0.80,
    )
    assert not result.empty
    assert set(result["statistic"]) == {"paired_difference_one_sample_t"}
    assert set(result["permutation"]) == {"pairwise_sign_flip"}
    assert coverage.set_index("time_bin_center_s").loc[
        2.0, "n_paired_inference_units"
    ] == 7


def test_perfectly_consistent_paired_effect_yields_a_detected_cluster() -> None:
    # Regression: identical nonzero within-pair differences give sd == 0, and
    # the old t statistic forced t = 0 there, so the strongest possible paired
    # effect produced zero clusters. It must now surface as an infinite t.
    rows = []
    for pair_index in range(6):
        pair_id = f"a{pair_index}"
        # Integer offsets keep (baseline + 2.0) - baseline exact in floating
        # point, so every within-pair difference is identically 2.0 (sd == 0).
        baseline = float(pair_index)
        for time in range(4):
            effect = 2.0 if time in {1, 2} else 0.0
            rows.append(
                {
                    "inference_unit_id": pair_id,
                    "group": "before",
                    "time_bin_center_s": float(time),
                    "value": baseline,
                }
            )
            rows.append(
                {
                    "inference_unit_id": pair_id,
                    "group": "after",
                    "time_bin_center_s": float(time),
                    "value": baseline + effect,
                }
            )
    result, coverage = trajectory_cluster_permutation_test(
        pd.DataFrame(rows),
        first="before",
        second="after",
        design="paired",
        n_permutations=400,
        random_seed=11,
        minimum_bin_coverage=0.80,
    )
    assert not result.empty
    assert len(result) == 1
    cluster = result.iloc[0]
    assert cluster["start_s"] == pytest.approx(1.0)
    assert cluster["stop_s"] == pytest.approx(2.0)
    assert np.isinf(cluster["cluster_mass"])
    assert cluster["direction"] == "after"
    # Only the two all-same-sign flips (2 / 2^6 of permutations) reproduce an
    # infinite mass, so the cluster is detected with a small p-value.
    assert cluster["p_cluster_permutation"] < 0.1
    assert len(coverage) == 4


def test_all_nan_composition_reports_nan_coverage_not_perfect() -> None:
    # Regression: an inference unit whose fractions are all NaN (a recording
    # with zero candidate units) reported assignment_coverage = 1.0 because
    # NaN.sum() == 0.0, contradicting the composition table's NaN.
    recordings = pd.DataFrame(
        {
            "recording_id": ["r1", "r2"],
            "recording_path": ["/data/r1.h5", "/data/r2.h5"],
            "experimental_unit_id": ["s1", "s2"],
            "subject_id": ["a1", "a2"],
            "group": ["healthy", "disease"],
        }
    )
    features = pd.DataFrame(
        {
            "recording_id": ["r1", "r1", "r1"],
            "unit_id": ["u1", "u2", "u3"],
            "event_id": "baseline",
            "firing_rate_hz": 1.0,
        }
    )
    assignments = pd.DataFrame(
        {
            "recording_id": ["r1", "r1", "r1"],
            "unit_id": ["u1", "u2", "u3"],
            "baseline_activity_cluster": ["A1", "A2", "activity_ambiguous"],
        }
    )
    units, _ = integrate_cluster_views(
        features, {"baseline_activity": assignments}
    )
    recording, inference = composition_tables(
        units,
        recordings,
        view="baseline_activity",
        label_column="baseline_activity_cluster",
    )
    # r2 has no candidate units: the composition table already reports NaN.
    r2 = recording.loc[recording["recording_id"].eq("r2")]
    assert r2["assignment_coverage"].isna().all()

    diversity = phenotype_diversity(inference).set_index("inference_unit_id")
    assert np.isnan(diversity.loc["s2", "assignment_coverage"])
    # A populated inference unit keeps its real coverage (2 of 3 assigned).
    assert diversity.loc["s1", "assignment_coverage"] == pytest.approx(2 / 3)


def test_network_view_must_be_explicit() -> None:
    edges = pd.DataFrame(
        {
            "recording_id": ["r1"],
            "source": ["u1"],
            "target": ["u2"],
            "value": [0.2],
        }
    )
    assignments = pd.DataFrame(
        {
            "recording_id": ["r1", "r1"],
            "unit_id": ["u1", "u2"],
            "baseline_activity_cluster": ["A1", "A2"],
        }
    )
    with pytest.raises(ValueError, match="explicitly selected"):
        network_summary_by_explicit_view(
            edges,
            assignments,
            view="auto",
            label_column="baseline_activity_cluster",
        )


def test_signatures_accept_baseline_A_but_forbid_post_treatment_P() -> None:
    recordings = _recordings()
    events = pd.DataFrame(
        {
            "recording_id": ["r1", "r1", "r2", "r2"],
            "event_id": ["r1b", "r1t", "r2b", "r2t"],
            "start_s": [0.0, 10.0, 0.0, 10.0],
            "stop_s": [10.0, 20.0, 10.0, 20.0],
            "condition": ["baseline", "drug", "baseline", "drug"],
            "phase": ["baseline", "drug", "baseline", "drug"],
        }
    )
    rows = []
    for recording_id in ["r1", "r2"]:
        for event_id, condition in [
            (f"{recording_id}b", "baseline"),
            (f"{recording_id}t", "drug"),
        ]:
            for unit_id in ["u1", "u2"]:
                rows.append(
                    {
                        "recording_id": recording_id,
                        "event_id": event_id,
                        "condition": condition,
                        "unit_id": unit_id,
                        "n_spikes": 100,
                        "firing_rate_hz": (
                            1.0
                            + (recording_id == "r2")
                            + (unit_id == "u2") * 0.2
                        ),
                        "isi_cv": 1.0,
                        "cv2": 1.0,
                        "burst_isi_fraction": 0.1,
                        "valid_duration_s": 10.0,
                    }
                )
    activity = pd.DataFrame(
        {
            "recording_id": ["r1", "r1", "r2", "r2"],
            "unit_id": ["u1", "u2", "u1", "u2"],
            "baseline_activity_cluster": ["A1", "A2", "A1", "A2"],
        }
    )
    pharmacodynamic = activity.rename(
        columns={"baseline_activity_cluster": "activity_pattern"}
    )
    pharmacodynamic["activity_pattern"] = [
        "stable_mixed",
        "treatment_activated_persistent",
        "stable_mixed",
        "treatment_suppressed_recovered",
    ]
    tables = build_phenotype_matrix(
        recordings,
        events,
        pd.DataFrame(rows),
        baseline_activity_classes=activity,
        pharmacodynamic_patterns=pharmacodynamic,
        label_column="phase",
    )
    catalog = tables.feature_catalog.set_index("feature")
    a_feature = "sua_baseline_activity_class_a1_fraction"
    p_feature = "sua_pharmacodynamic_pattern_stable_mixed_fraction"
    assert bool(catalog.loc[a_feature, "recommended_for_model"])
    assert not bool(catalog.loc[p_feature, "recommended_for_model"])
    for forbidden in [
        p_feature,
        # Counts and coverage are derived from the same post-treatment labels
        # even though their catalog role is a QC role rather than a descriptor.
        "sua_pharmacodynamic_pattern_stable_mixed_n_units",
        "sua_pharmacodynamic_pattern_assignment_coverage",
    ]:
        assert forbidden in tables.inference_unit_level.columns
        with pytest.raises(ValueError, match="cannot enter the baseline disease axis"):
            _resolve_model_features(
                tables.inference_unit_level,
                tables.feature_catalog,
                {"model_features": [forbidden]},
                {"feature_missing_fraction_max": 1.0},
            )
    # An uncatalogued column has no declared provenance and is denied by default.
    with pytest.raises(ValueError, match="not in the feature catalog"):
        _resolve_model_features(
            tables.inference_unit_level.assign(user_invented_endpoint=1.0),
            tables.feature_catalog,
            {"model_features": ["user_invented_endpoint"]},
            {"feature_missing_fraction_max": 1.0},
        )
    # The leakage guard must not fire on the baseline-derived counterparts
    # (they may still drop out for unrelated eligibility reasons).
    with pytest.raises(ValueError) as excinfo:
        _resolve_model_features(
            tables.inference_unit_level,
            tables.feature_catalog,
            {"model_features": ["sua_baseline_activity_class_a1_n_units"]},
            {"feature_missing_fraction_max": 1.0},
        )
    assert "cannot enter the baseline disease axis" not in str(excinfo.value)


def test_uncertain_response_is_not_an_accepted_pharmacodynamic_label() -> None:
    """The classifier emits 'uncertain_response'; both accept-lists must reject it."""
    for accepted in (_accepted_label, _class_is_accepted):
        assert accepted("pharmacodynamic", "uncertain_response") is False
        assert accepted("pharmacodynamic", "insufficient_data") is False
        assert accepted("pharmacodynamic", "activity_ambiguous") is False
        # Real phenotypes stay accepted.
        assert accepted("pharmacodynamic", "sustained_suppression") is True
        assert accepted("pharmacodynamic", "baseline_silent") is True


def test_permanova_counts_infinite_null_draws() -> None:
    """Zero within-group dispersion gives an infinite statistic that must not be dropped."""
    rows = []
    for unit_id, group, first in [
        ("u1", "healthy", 0.8),
        ("u2", "healthy", 0.8),
        ("u3", "disease", 0.2),
        ("u4", "disease", 0.2),
    ]:
        rows.append(
            {
                "inference_unit_id": unit_id,
                "group": group,
                "phenotype": "p1",
                "fraction_all_candidates": first,
            }
        )
        rows.append(
            {
                "inference_unit_id": unit_id,
                "group": group,
                "phenotype": "p2",
                "fraction_all_candidates": 1.0 - first,
            }
        )
    composition = pd.DataFrame(rows)

    result = aitchison_permanova(composition, n_permutations=200, random_seed=0)

    # Both groups are internally identical, so the observed statistic is infinite.
    assert np.isinf(result["pseudo_f"])
    # The p-value must be defined (not NaN) and reflect that ~1/3 of the label
    # permutations reproduce a zero-dispersion partition and are also infinite.
    assert np.isfinite(result["p_permutation"])
    assert 0.2 < result["p_permutation"] < 0.5


def test_zero_acg_pair_units_are_excluded_not_collapsed_to_fixed_point() -> None:
    """Regression: a sparse regular train (120 spikes at 1 s ISI passes the
    spike/ISI-pair gates) has ZERO pairs in the 2-100 ms ACG window. The old
    Jeffreys half-count collapsed every such unit onto the exact burst-side
    point log((0.5/0.018)/(0.5/0.060)) = +1.204 / fraction 0.5, forming a
    zero-variance point mass that GMM isolates as a fake phenotype. The ACG
    features must now be NaN and the unit excluded with an explicit reason."""
    old_fixed_ratio = float(np.log((0.5 / 0.018) / (0.5 / 0.060)))
    assert old_fixed_ratio == pytest.approx(1.2040, abs=1e-3)

    sparse_times = np.arange(0.0, 120.0, 1.0)  # 120 spikes, 5xx-safe gates
    dense_times = np.arange(0.0, 120.0, 0.05)
    spikes = pd.DataFrame(
        {
            "recording_id": "r1",
            "unit_id": np.r_[
                np.full(len(sparse_times), "sparse"),
                np.full(len(dense_times), "dense"),
            ],
            "time_s": np.r_[sparse_times, dense_times],
        }
    )
    events = pd.DataFrame(
        {
            "recording_id": ["r1"],
            "event_id": ["b"],
            "phase": ["baseline"],
            "start_s": [0.0],
            "stop_s": [120.0],
        }
    )
    features = compute_baseline_activity_features(
        spikes, events, baseline_label="baseline"
    ).set_index("unit_id", drop=False)

    sparse = features.loc["sparse"]
    assert sparse["baseline_n_spikes"] == 120
    assert sparse["acg_pair_count_2_100ms"] == 0
    assert np.isnan(sparse["acg_log_short_to_long_ratio"])
    assert np.isnan(sparse["acg_short_pair_fraction"])
    # The dense unit keeps a real, measured autocorrelogram.
    dense = features.loc["dense"]
    assert dense["acg_pair_count_2_100ms"] > 0
    assert np.isfinite(dense["acg_log_short_to_long_ratio"])

    _, kept, exclusions, _ = _activity_matrix(
        features.reset_index(drop=True),
        {"min_baseline_spikes": 100, "min_gap_safe_isi_pairs": 50},
    )
    assert "dense" in set(kept["unit_id"])
    excluded = exclusions.set_index("unit_id")
    assert (
        excluded.loc["sparse", "baseline_activity_qc_reason"]
        == "insufficient_acg_pairs"
    )
    assert excluded.loc["sparse", "acg_pair_count_2_100ms"] == 0


def test_zero_spike_curated_units_are_excluded_with_reason() -> None:
    """A curated unit with zero spikes must appear in the exclusions table
    with reason ``no_baseline_spikes`` when the curated unit list is given,
    instead of being silently absent from every output."""
    spikes = pd.DataFrame(
        {
            "recording_id": "r1",
            "unit_id": "active",
            "time_s": np.arange(0.0, 60.0, 0.05),
        }
    )
    events = pd.DataFrame(
        {
            "recording_id": ["r1"],
            "event_id": ["b"],
            "phase": ["baseline"],
            "start_s": [0.0],
            "stop_s": [60.0],
        }
    )
    curated = pd.DataFrame(
        {"recording_id": ["r1", "r1"], "unit_id": ["active", "ghost"]}
    )
    features = compute_baseline_activity_features(
        spikes, events, baseline_label="baseline", curated_units=curated
    )
    assert set(features["unit_id"]) == {"active", "ghost"}
    ghost = features.set_index("unit_id").loc["ghost"]
    assert ghost["baseline_n_spikes"] == 0

    _, kept, exclusions, _ = _activity_matrix(
        features, {"min_baseline_spikes": 100, "min_gap_safe_isi_pairs": 50}
    )
    assert (
        exclusions.set_index("unit_id").loc[
            "ghost", "baseline_activity_qc_reason"
        ]
        == "no_baseline_spikes"
    )


def test_paired_permanova_rejects_between_subject_design() -> None:
    """Regression: on a between-subject design every pair_id appears once,
    the restricted permutation reproduces the labels every draw, and the old
    code silently reported p = 1.0. It must raise instead."""
    rows = []
    for index, group in enumerate(
        ["healthy"] * 4 + ["disease"] * 4
    ):
        for phenotype, fraction in (("p1", 0.6), ("p2", 0.4)):
            rows.append(
                {
                    "inference_unit_id": f"u{index}",
                    "group": group,
                    "phenotype": phenotype,
                    "fraction_all_candidates": fraction
                    + 0.02 * index * (1 if phenotype == "p1" else -1),
                }
            )
    with pytest.raises(ValueError, match="within-subject"):
        aitchison_permanova(
            pd.DataFrame(rows), n_permutations=50, paired=True
        )


def test_paired_permanova_accepts_genuinely_paired_design() -> None:
    rng = np.random.default_rng(3)
    rows = []
    for subject in range(6):
        for group, p1 in (("before", 0.7), ("after", 0.3)):
            fraction = float(np.clip(p1 + rng.normal(0, 0.03), 0.01, 0.99))
            for phenotype, value in (("p1", fraction), ("p2", 1.0 - fraction)):
                rows.append(
                    {
                        "inference_unit_id": f"s{subject}",
                        "group": group,
                        "phenotype": phenotype,
                        "fraction_all_candidates": value,
                    }
                )
    result = aitchison_permanova(
        pd.DataFrame(rows), n_permutations=99, random_seed=1, paired=True
    )
    assert np.isfinite(result["pseudo_f"])
    assert np.isfinite(result["p_permutation"])
    assert result["p_permutation"] < 0.5


def test_paired_contrasts_reject_between_subject_design_and_score_paired() -> None:
    def _table(second_ids: list[str]) -> pd.DataFrame:
        rows = []
        for index, unit in enumerate(["s0", "s1", "s2", "s3", "s4"]):
            rows.append(
                {
                    "view": "baseline_activity",
                    "phenotype": "p1",
                    "group": "before",
                    "inference_unit_id": unit,
                    "value": 0.2 + 0.01 * index,
                }
            )
        for index, unit in enumerate(second_ids):
            rows.append(
                {
                    "view": "baseline_activity",
                    "phenotype": "p1",
                    "group": "after",
                    "inference_unit_id": unit,
                    "value": 0.6 + 0.03 * index,
                }
            )
        return pd.DataFrame(rows)

    # Regression: this merged to 0 rows silently (NaN everything). Now loud.
    with pytest.raises(ValueError, match="within-subject"):
        pairwise_inference_contrasts(
            _table(["t0", "t1", "t2", "t3", "t4"]),
            value_column="value",
            family_columns=["view", "phenotype"],
            paired=True,
        )

    result = pairwise_inference_contrasts(
        _table(["s0", "s1", "s2", "s3", "s4"]),
        value_column="value",
        family_columns=["view", "phenotype"],
        paired=True,
    )
    assert len(result) == 1
    row = result.iloc[0]
    assert row["n_pairs"] == 5
    # Groups sort alphabetically, so the contrast is before_minus_after.
    assert row["contrast"] == "before_minus_after"
    assert row["effect_raw"] == pytest.approx(-0.44)
    assert np.isfinite(row["effect_paired_d"]) and row["effect_paired_d"] < 0
    assert np.isnan(row["effect_hedges_g"])
    assert row["p_primary"] < 0.05


def test_bh_correction_is_applied_within_declared_family() -> None:
    """Regression: q_primary_bh was computed over the ENTIRE frame while
    family_columns declared the family. With one contrast per family, q must
    equal p within each family instead of being inflated by other families."""
    rng = np.random.default_rng(0)
    rows = []
    for phenotype, healthy_shift in (("p1", 1.0), ("p2", 0.0)):
        for index in range(6):
            rows.append(
                {
                    "view": "waveform",
                    "phenotype": phenotype,
                    "group": "disease",
                    "inference_unit_id": f"d{phenotype}{index}",
                    "value": float(rng.normal(0.0, 0.05)),
                }
            )
            rows.append(
                {
                    "view": "waveform",
                    "phenotype": phenotype,
                    "group": "healthy",
                    "inference_unit_id": f"h{phenotype}{index}",
                    "value": float(healthy_shift + rng.normal(0.0, 0.05)),
                }
            )
    result = pairwise_inference_contrasts(
        pd.DataFrame(rows),
        value_column="value",
        family_columns=["view", "phenotype"],
        paired=False,
    ).set_index("phenotype")

    assert set(result["bh_family_scope"]) == {"view;phenotype"}
    for phenotype in ("p1", "p2"):
        assert result.loc[phenotype, "q_primary_bh"] == pytest.approx(
            result.loc[phenotype, "p_primary"]
        )
    # Standardized effect sizes accompany the raw effect for unpaired rows.
    assert result.loc["p1", "effect_hedges_g"] > 2.0
    assert abs(result.loc["p2", "effect_hedges_g"]) < 2.0
    assert result["effect_paired_d"].isna().all()


def test_welch_satterthwaite_df_matches_manual_formula() -> None:
    rng = np.random.default_rng(5)
    first = rng.normal(0.0, 0.2, (4, 1))
    second = rng.normal(0.0, 3.0, (12, 1))
    v1 = np.var(first[:, 0], ddof=1) / 4
    v2 = np.var(second[:, 0], ddof=1) / 12
    expected = (v1 + v2) ** 2 / (v1**2 / 3 + v2**2 / 11)
    df = _welch_satterthwaite_df(first, second)
    assert df[0] == pytest.approx(expected)
    # Far below the pooled df the old threshold used, so the effective
    # cluster-forming threshold was too lax for the Welch statistic.
    assert df[0] < 4 + 12 - 2


def test_bipolar_effect_forms_separate_signed_clusters() -> None:
    """Regression: positive and negative suprathreshold runs were merged into
    ONE cluster whose direction matched neither sub-effect. They must now be
    formed separately per sign with the null taking the max over both signs."""
    rng = np.random.default_rng(0)
    rows = []
    for group in ("g1", "g2"):
        for unit in range(8):
            for time in range(6):
                effect = 0.0
                if group == "g2" and time in {1, 2}:
                    effect = 3.0
                elif group == "g2" and time in {3, 4}:
                    effect = -3.0
                rows.append(
                    {
                        "inference_unit_id": f"{group}_{unit}",
                        "group": group,
                        "time_bin_center_s": float(time),
                        "value": effect + rng.normal(0.0, 0.15),
                    }
                )
    result, _ = trajectory_cluster_permutation_test(
        pd.DataFrame(rows),
        first="g1",
        second="g2",
        design="independent",
        n_permutations=199,
        random_seed=2,
    )
    assert len(result) == 2
    result = result.sort_values("start_s")
    positive = result.iloc[0]
    negative = result.iloc[1]
    assert (positive["start_s"], positive["stop_s"]) == (1.0, 2.0)
    assert positive["cluster_sign"] == "positive"
    assert positive["direction"] == "g2"
    assert (negative["start_s"], negative["stop_s"]) == (3.0, 4.0)
    assert negative["cluster_sign"] == "negative"
    assert negative["direction"] == "g1"
    assert (result["p_cluster_permutation"] < 0.05).all()
    assert set(result["threshold_df_method"]) == {"welch_satterthwaite_per_bin"}
    assert set(result["cluster_forming_rule"]) == {"signed_suprathreshold_runs"}


def test_partial_activity_stability_column_is_skipped_and_disclosed() -> None:
    features, recordings = _activity_feature_table()
    # Annotate subject_id on only one recording: the fillna'd pseudo-group of
    # the old behavior must not be fabricated; the resolver falls through to
    # the fully populated experimental_unit_id and the skip is disclosed.
    recordings.loc[recordings["recording_id"].ne("r0"), "subject_id"] = None
    column, skipped = _stability_group_column(
        features.merge(recordings, on="recording_id", how="left"), {}
    )
    assert column == "experimental_unit_id"
    assert skipped == ["subject_id"]

    result = cluster_baseline_activity(
        features,
        recordings,
        {
            "min_baseline_spikes": 100,
            "min_gap_safe_isi_pairs": 50,
            "max_clusters": 3,
            "min_units_per_candidate_cluster": 4,
            "min_cluster_fraction": 0.05,
            "minimum_assignment_probability": 0.60,
            "minimum_silhouette": 0.10,
            "minimum_bic_improvement_vs_k1": 1.0,
            "minimum_subsample_ari": 0.50,
            "minimum_leave_one_group_out_ari": 0.50,
            "minimum_method_agreement_ari": 0.50,
            "gmm_covariance_types": ["diag"],
            "bootstrap_repeats": 3,
            "run_hdbscan": False,
            "random_seed": 3,
        },
    )
    summary = result.selection_summary.iloc[0]
    assert summary["stability_group_column"] == "experimental_unit_id"
    assert (
        summary["stability_group_column_skipped_missing_values"]
        == "subject_id"
    )
    # Winner's-curse disclosure fields (A view).
    assert summary["gate_statistics_scope"] == "in_sample_grid_maximum"
    assert int(summary["n_candidates_evaluated"]) == len(
        result.model_diagnostics
    )


def _fast_activity_config(**overrides: object) -> dict[str, object]:
    """A cheap but otherwise realistic A-view clustering config."""
    config: dict[str, object] = {
        "min_baseline_spikes": 100,
        "min_gap_safe_isi_pairs": 50,
        "max_clusters": 3,
        "min_units_per_candidate_cluster": 4,
        "min_cluster_fraction": 0.05,
        "minimum_assignment_probability": 0.60,
        "minimum_silhouette": 0.10,
        "minimum_bic_improvement_vs_k1": 1.0,
        "minimum_subsample_ari": 0.50,
        "minimum_leave_one_group_out_ari": 0.50,
        "minimum_method_agreement_ari": 0.50,
        "gmm_covariance_types": ["diag"],
        "bootstrap_repeats": 3,
        "run_hdbscan": False,
        "random_seed": 3,
    }
    config.update(overrides)
    return config


def test_gap_safe_isi_is_never_formed_across_a_masked_gap() -> None:
    """Two clean intervals of N1 and N2 spikes must yield exactly N1+N2-2 ISIs.

    This is the most regression-prone line in the module: refactoring the
    per-segment ``np.diff`` into a single ``np.diff(all_times)`` would still
    satisfy every rate/count assertion while inventing one enormous ISI per
    artifact gap, silently corrupting isi_cv/cv2/Lv/pause and the burst
    detector in exactly the artifact-heavy recordings the masking exists for.
    """
    first = np.arange(0.0, 1.5, 0.05)  # 30 spikes inside the first clean block
    second = np.arange(20.0, 21.0, 0.05)  # 20 spikes inside the second
    assert (len(first), len(second)) == (30, 20)
    spikes = pd.DataFrame(
        {
            "recording_id": "r1",
            "unit_id": "u1",
            "time_s": np.r_[first, second],
        }
    )
    events = pd.DataFrame(
        {
            "recording_id": ["r1"],
            "event_id": ["b"],
            "phase": ["baseline"],
            "start_s": [0.0],
            "stop_s": [30.0],
        }
    )
    bad = pd.DataFrame(
        {"recording_id": ["r1"], "start_s": [2.0], "stop_s": [20.0]}
    )
    row = compute_baseline_activity_features(
        spikes,
        events,
        baseline_label="baseline",
        bad_intervals=bad,
    ).iloc[0]

    assert row["baseline_n_clean_intervals"] == 2
    assert row["baseline_n_spikes"] == 50
    # N1 + N2 - 2, NOT N1 + N2 - 1: no ISI spans the 18 s masked gap.
    assert row["n_isi_activity"] == len(first) + len(second) - 2 == 48
    # The CV2/Lv pairs lose one more interval per segment for the same reason.
    assert row["n_isi_pairs_cv2"] == (len(first) - 2) + (len(second) - 2) == 46
    # Both trains are perfectly regular, so a single cross-gap ISI of ~18.5 s
    # would blow the CV up to ~2.4; it must stay at zero.
    assert row["isi_cv"] == pytest.approx(0.0, abs=1e-6)
    assert row["pause_fraction_gt_3x_median_isi"] == pytest.approx(0.0)


def test_block_weights_square_to_one_and_match_the_applied_transform() -> None:
    """The manifest must describe the transform that was actually applied."""
    features, _ = _activity_feature_table()
    built = build_activity_feature_matrix(
        features, {"min_baseline_spikes": 100, "min_gap_safe_isi_pairs": 50}
    )
    manifest = built.feature_manifest
    assert set(manifest["feature"]) == set(ACTIVITY_FEATURES)
    assert set(manifest["scaler"]) == {ACTIVITY_SCALER_NAME}
    assert set(manifest["scaler_fit_n_units"]) == {len(built.kept)}

    for block, group in manifest.groupby("feature_block"):
        assert set(group["feature"]) == set(ACTIVITY_BLOCKS[str(block)])
        weights = group["block_weight_per_feature"].to_numpy(float)
        # Equal-variance block weighting: the squared weights sum to 1.0 per
        # block, so a four-feature block cannot outvote a one-feature block.
        assert float(np.sum(weights**2)) == pytest.approx(1.0)

    raw = built.kept[ACTIVITY_FEATURES].to_numpy(float)
    applied = blocked_activity_transform()(raw)
    assert applied.shape == (len(built.kept), len(ACTIVITY_FEATURES))
    assert np.allclose(applied, built.matrix)
    weight_by_feature = manifest.set_index("feature")[
        "block_weight_per_feature"
    ]
    position = 0
    for block, columns in ACTIVITY_BLOCKS.items():
        expected = standardize(
            raw[:, [ACTIVITY_FEATURES.index(column) for column in columns]]
        )
        for offset, column in enumerate(columns):
            # Column order of the fitted matrix must follow ACTIVITY_FEATURES,
            # otherwise the manifest describes a different column than the one
            # the model saw.
            assert ACTIVITY_FEATURES[position] == column
            assert applied[:, position] == pytest.approx(
                expected[:, offset] * float(weight_by_feature[column])
            )
            position += 1
    assert position == applied.shape[1]


def test_activity_transform_clips_extreme_leverage_like_the_waveform_view() -> None:
    """Regression: a bare RobustScaler is unbounded, so ONE pathological unit
    could dominate a Ward/K-means A-view partition while the same unit stayed
    clipped in the W view. The A view now uses clustering.standardize."""
    features, _ = _activity_feature_table()
    outlier = features.index[0]
    for feature in ACTIVITY_FEATURES:
        features.loc[outlier, feature] = 1.0e6
    built = build_activity_feature_matrix(
        features, {"min_baseline_spikes": 100, "min_gap_safe_isi_pairs": 50}
    )
    raw = built.kept[ACTIVITY_FEATURES].to_numpy(float)
    column = ACTIVITY_FEATURES.index("log1p_firing_rate_hz")
    center = float(np.median(raw[:, column]))
    q25, q75 = np.percentile(raw[:, column], [25, 75])
    unbounded = abs(1.0e6 - center) / ((q75 - q25) / 1.349)
    # Unclipped, that one unit would sit thousands of robust units from the
    # median and define the partition by itself.
    assert unbounded > 1000.0
    # The heaviest block weight is 1.0 (the single-feature activity block), so
    # +/-8 is the tightest bound the clip can produce.
    assert float(np.max(np.abs(built.matrix))) <= 8.0 + 1e-9


def test_activity_feature_manifest_declares_and_matches_no_leakage() -> None:
    """The leakage flags are a contract, not decoration: assert them."""
    features, recordings = _activity_feature_table()
    result = cluster_baseline_activity(features, recordings, _fast_activity_config())
    manifest = result.feature_manifest
    for flag in (
        "group_label_used",
        "treatment_or_washout_features_used",
        "waveform_feature_used",
    ):
        assert flag in manifest, f"feature manifest lost the {flag!r} flag"
        assert not manifest[flag].any()
    assert set(manifest["phase_scope"]) == {"declared_baseline_only"}
    # The literals above must agree with the features that were actually
    # fitted, otherwise they are only a comment: no A-view feature may be named
    # after a waveform morphology, a treatment/washout phase, or a group.
    forbidden = (
        "waveform",
        "trough",
        "half_width",
        "amplitude",
        "spatial",
        "footprint",
        "treatment",
        "drug",
        "washout",
        "recovery",
        "group",
    )
    for feature in ACTIVITY_FEATURES:
        assert not any(token in feature for token in forbidden), feature
    summary = result.selection_summary.iloc[0]
    assert summary["phase_scope"] == "declared_baseline_only"
    assert not summary["group_labels_used"]
    assert not summary["treatment_or_washout_features_used"]
    assert not summary["waveform_feature_used"]
    assert not summary["stationarity_metrics_used_for_clustering"]
    assert summary["feature_scaler"] == ACTIVITY_SCALER_NAME
    assert not result.assignments["group_labels_used_for_clustering"].any()
    assert set(result.assignments["baseline_activity_phase_scope"]) == {
        "declared_baseline_only"
    }


def test_k1_null_never_leaks_an_a_label_through_any_path() -> None:
    """Degenerate identical features are one continuum by construction.

    Every method still gets fitted, so this pins that no ``A\\d+`` name can
    escape from the labelling branch, the model column, or the centers table
    when the selected model is the k=1 null.
    """
    features, recordings = _activity_feature_table()
    for feature in ACTIVITY_FEATURES:
        features[feature] = 1.0
    result = cluster_baseline_activity(
        features,
        recordings,
        _fast_activity_config(run_hdbscan=True, hdbscan_min_samples=2),
    )
    summary = result.selection_summary.iloc[0]
    assert summary["outcome"] == "single_activity_continuum"
    assert int(summary["selected_k"]) == 1
    assert set(result.assignments["baseline_activity_cluster"]) == {
        "single_activity_continuum"
    }
    assert set(result.assignments["baseline_activity_cluster_model"]) == {
        "K1_null"
    }
    assert set(result.assignments["baseline_activity_assignment_status"]) == {
        "single_activity_continuum"
    }
    for column in (
        "baseline_activity_cluster",
        "baseline_activity_cluster_model",
    ):
        assert not (
            result.assignments[column].astype(str).str.match(r"^A\d+$").any()
        ), f"an A-label leaked through {column} under the k=1 null"
    assert result.centers.empty


def test_non_bursting_unit_reports_nan_burst_means_and_stays_eligible() -> None:
    """A tonic unit has no bursts to average over, so the REPORTED
    conditional-on-bursting means are NaN (0.0 would assert "bursts of zero
    length" and drag every across-unit mean toward zero by the non-bursting
    fraction, which is itself condition-dependent). Only the dense log1p
    clustering encoding fills the gap, and the unit stays ELIGIBLE."""
    # The raw conditional means must never be clustering features, or the
    # finiteness mask would silently delete every tonic unit.
    assert "mean_burst_duration_ms" not in ACTIVITY_FEATURES
    assert "mean_spikes_per_burst" not in ACTIVITY_FEATURES

    tonic = np.arange(0.0, 120.0, 0.05)
    bursty = np.concatenate(
        [second + 0.002 * np.arange(5) for second in np.arange(0.0, 120.0, 1.0)]
    )
    spikes = pd.DataFrame(
        {
            "recording_id": "r1",
            "unit_id": np.r_[
                np.full(len(tonic), "tonic"), np.full(len(bursty), "bursty")
            ],
            "time_s": np.r_[tonic, bursty],
        }
    )
    events = pd.DataFrame(
        {
            "recording_id": ["r1"],
            "event_id": ["b"],
            "phase": ["baseline"],
            "start_s": [0.0],
            "stop_s": [120.0],
        }
    )
    features = compute_baseline_activity_features(
        spikes,
        events,
        baseline_label="baseline",
        config={"burst_isi_s": 0.01, "min_burst_spikes": 3},
    )
    indexed = features.set_index("unit_id")

    tonic_row = indexed.loc["tonic"]
    assert tonic_row["n_bursts"] == 0
    assert np.isnan(tonic_row["mean_burst_duration_ms"])
    assert np.isnan(tonic_row["mean_spikes_per_burst"])
    assert tonic_row["fraction_spikes_in_bursts"] == pytest.approx(0.0)
    # The dense encoding stays finite at log1p(0) = 0 so the unit can be fitted.
    assert tonic_row["log1p_mean_burst_duration_ms"] == pytest.approx(0.0)
    assert tonic_row["log1p_mean_spikes_per_burst"] == pytest.approx(0.0)
    assert np.isfinite(
        tonic_row[ACTIVITY_FEATURES].to_numpy(float)
    ).all()

    # A unit that DID burst reports the real conditional means, so the NaN
    # above is a genuine "no bursts", not a broken burst detector.
    bursty_row = indexed.loc["bursty"]
    assert bursty_row["n_bursts"] == 120
    assert bursty_row["mean_spikes_per_burst"] == pytest.approx(5.0)
    assert bursty_row["mean_burst_duration_ms"] == pytest.approx(8.0, abs=1e-6)

    built = build_activity_feature_matrix(
        features, {"min_baseline_spikes": 100, "min_gap_safe_isi_pairs": 50}
    )
    assert set(built.kept["unit_id"]) == {"tonic", "bursty"}
    assert built.exclusions.empty
    assert set(built.kept["baseline_activity_qc_reason"]) == {"eligible"}
    assert np.isfinite(built.matrix).all()


def test_feature_matrix_and_grid_are_reusable_on_a_subset() -> None:
    """The nested (level-2) taxonomy fits activity WITHIN one waveform
    stratum: the same feature builder must standardize inside the subset, and
    the same grid must accept an injected minimum cluster size and a demoted
    (advisory-only) cross-method consensus."""
    features, recordings = _activity_feature_table()
    merged = features.merge(recordings, on="recording_id", how="left")
    stratum = merged.loc[
        merged["unit_id"].isin([f"u{index}" for index in range(5)])
    ].reset_index(drop=True)

    built = build_activity_feature_matrix(
        stratum, {"min_baseline_spikes": 100, "min_gap_safe_isi_pairs": 50}
    )
    assert len(built.kept) == 20
    assert int(built.feature_manifest["scaler_fit_n_units"].iloc[0]) == 20
    # Standardized WITHIN the stratum: the subset's own median is the origin,
    # not the whole-cohort median (which would offset the entire stratum).
    assert np.allclose(np.median(built.matrix, axis=0), 0.0, atol=1e-8)
    whole = build_activity_feature_matrix(
        merged, {"min_baseline_spikes": 100, "min_gap_safe_isi_pairs": 50}
    )
    assert not np.allclose(
        np.median(whole.matrix[: len(built.matrix)], axis=0), 0.0, atol=1e-8
    )

    config = _fast_activity_config()
    advisory = fit_activity_partition_grid(
        built.matrix,
        built.kept,
        config,
        min_cluster_size=4,
        require_method_consensus=False,
    )
    assert advisory.minimum_cluster_size == 4
    assert (
        advisory.diagnostics["required_minimum_cluster_size"] == 4
    ).all()
    assert advisory.require_method_consensus is False
    assert not advisory.diagnostics["method_consensus_required"].any()
    # Demoted to a diagnostic: still scored and reported, never a gate.
    assert advisory.diagnostics["passes_method_consensus"].all()
    for column in (
        "method_agreement_ari",
        "agreement_model_id",
        "consensus_partner_status",
    ):
        assert column in advisory.diagnostics

    # The full-cohort default is untouched: consensus still gates there.
    gated = fit_activity_partition_grid(whole.matrix, whole.kept, config)
    assert gated.require_method_consensus is True
    assert gated.diagnostics["method_consensus_required"].all()
    assert gated.minimum_cluster_size == max(
        4, int(np.ceil(0.05 * len(whole.kept)))
    )
    with pytest.raises(ValueError, match="at least 2"):
        fit_activity_partition_grid(
            built.matrix, built.kept, config, min_cluster_size=1
        )
