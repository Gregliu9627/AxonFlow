"""Shared clustering-engine contract: cross-family k=1 null and method-aware
confidence semantics (regression tests for the audited C1/M1 defects)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from maxone_mea.activity_clusters import ACTIVITY_FEATURES, cluster_baseline_activity
from maxone_mea.celltypes import cluster_waveform_features_detailed
from maxone_mea.clustering import (
    BIMODALITY_COEFFICIENT_REFERENCE,
    GateThresholds,
    SubsampleStabilityResult,
    annotate_method_consensus,
    best_k1_null_bic,
    coassignment_probability_frame,
    confidence_threshold_for_method,
    fit_partition,
    modality_diagnostics,
    modality_diagnostics_frame,
    partition_subsample_stability,
    stratum_min_cluster_size,
)


def test_confidence_threshold_is_method_appropriate() -> None:
    posterior = confidence_threshold_for_method(
        "gmm", minimum_assignment_probability=0.80, minimum_silhouette=0.25
    )
    density = confidence_threshold_for_method(
        "hdbscan", minimum_assignment_probability=0.80, minimum_silhouette=0.25
    )
    silhouette_based = confidence_threshold_for_method(
        "kmeans", minimum_assignment_probability=0.80, minimum_silhouette=0.25
    )
    assert posterior == 0.80
    assert density == 0.80
    # (silhouette + 1) / 2 on the remapped confidence scale, NOT the posterior
    # threshold (which would silently demand silhouette >= 0.6).
    assert np.isclose(silhouette_based, 0.625)
    assert confidence_threshold_for_method(
        "ward", minimum_assignment_probability=0.80, minimum_silhouette=0.25
    ) == silhouette_based


def test_best_k1_null_always_includes_full_family() -> None:
    rng = np.random.default_rng(3)
    latent = rng.normal(0.0, 1.0, 400)
    values = np.column_stack([latent, latent + rng.normal(0.0, 0.2, 400)])
    best_bic, best_family, per_family = best_k1_null_bic(
        values, covariance_types=["diag"], seed=0
    )
    assert "full" in per_family
    assert best_family == "full"
    assert best_bic == per_family["full"]
    assert per_family["full"] < per_family["diag"]


def _correlated_waveform_fixture(n_units: int = 120) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(21)
    latent = rng.normal(0.0, 1.0, n_units)
    features = pd.DataFrame(
        {
            "unit_id": [str(index) for index in range(n_units)],
            "trough_to_peak_ms": 0.55 + 0.20 * latent + rng.normal(0.0, 0.02, n_units),
            "half_width_ms": 0.28 + 0.10 * latent + rng.normal(0.0, 0.01, n_units),
            "repolarization_slope_per_ms": 2.5 - 1.0 * latent + rng.normal(0.0, 0.10, n_units),
        }
    )
    quality = pd.DataFrame(
        {
            "unit_id": features["unit_id"],
            "quality_tier": ["SUA_strict"] * n_units,
        }
    )
    return features, quality


def test_correlated_waveform_continuum_survives_a_diagonal_only_grid() -> None:
    """A single correlated population must NOT be split when the configured
    covariance grid cannot express correlation: the engine now benchmarks every
    candidate against the best cross-family k=1 null (always including full)."""
    features, quality = _correlated_waveform_fixture()
    config = {
        "primary_feature_set": "shape",
        "feature_sets": {
            "shape": [
                "trough_to_peak_ms",
                "half_width_ms",
                "repolarization_slope_per_ms",
            ]
        },
        "primary_fit_quality_tiers": ["SUA_strict"],
        "fallback_fit_quality_tiers": ["SUA_strict"],
        "assignment_quality_tiers": ["SUA_strict"],
        "max_clusters": 3,
        "min_units_per_candidate_cluster": 10,
        "min_cluster_fraction": 0.05,
        "minimum_assignment_probability": 0.8,
        "gmm_covariance_types": ["diag"],
        "bootstrap_repeats": 3,
        "run_hdbscan": False,
        "random_seed": 7,
    }

    result = cluster_waveform_features_detailed(features, quality, config)
    diagnostics = result.model_diagnostics

    full_null = diagnostics.loc[
        diagnostics["method"].eq("gmm")
        & diagnostics["covariance_type"].eq("full")
        & diagnostics["n_clusters"].eq(1)
    ]
    assert not full_null.empty, "full k=1 null must be fitted even for a diag-only grid"
    multi = diagnostics.loc[
        diagnostics["method"].eq("gmm") & diagnostics["n_clusters"].gt(1)
    ]
    assert (multi["null_bic_covariance_type"].dropna() == "full").all()
    assert not multi["passes_model_evidence"].fillna(False).any(), (
        "no diagonal multi-cluster candidate may beat the full-covariance k=1 null "
        "on a correlated single continuum"
    )
    assert result.selection_summary.iloc[0]["outcome"] == "single_waveform_continuum"


def test_correlated_activity_continuum_stays_single_with_diag_candidates() -> None:
    rng = np.random.default_rng(5)
    n_units = 200
    latent = rng.normal(0.0, 1.0, n_units)
    features = pd.DataFrame({"unit_id": [str(index) for index in range(n_units)]})
    features["recording_id"] = np.where(np.arange(n_units) % 2 == 0, "recA", "recB")
    features["unit_key"] = features["recording_id"] + "::" + features["unit_id"]
    for offset, column in enumerate(ACTIVITY_FEATURES):
        scale = 0.5 + 0.1 * offset
        features[column] = (
            offset * 0.3
            + scale * latent
            + rng.normal(0.0, 0.05 * scale, n_units)
        )
    features["baseline_n_spikes"] = 500
    features["n_isi_pairs_cv2"] = 200
    features["baseline_valid_duration_s"] = 300.0
    recordings = pd.DataFrame(
        {
            "recording_id": ["recA", "recB"],
            "subject_id": ["s1", "s2"],
            "experimental_unit_id": ["s1_slice", "s2_slice"],
        }
    )
    config = {
        "min_baseline_spikes": 100,
        "min_gap_safe_isi_pairs": 50,
        "max_clusters": 3,
        "min_units_per_candidate_cluster": 10,
        "min_cluster_fraction": 0.05,
        "minimum_assignment_probability": 0.80,
        "gmm_covariance_types": ["diag"],
        "bootstrap_repeats": 3,
        "run_hdbscan": False,
        "random_seed": 13,
    }

    result = cluster_baseline_activity(features, recordings, config)
    diagnostics = result.model_diagnostics

    assert (
        diagnostics["method"].eq("gmm")
        & diagnostics["covariance_type"].eq("full")
        & diagnostics["n_clusters"].eq(1)
    ).any(), "full k=1 null must be fitted even for a diag-only candidate grid"
    multi = diagnostics.loc[
        diagnostics["method"].eq("gmm") & diagnostics["n_clusters"].gt(1)
    ]
    assert not multi.empty
    assert not multi["passes_model_evidence"].fillna(False).any()
    assert (
        result.selection_summary.iloc[0]["outcome"] == "single_activity_continuum"
    )
    assert set(
        result.assignments["baseline_activity_cluster"].unique()
    ) == {"single_activity_continuum"}


def test_consensus_distinguishes_missing_partner_from_disagreement() -> None:
    """A same-k partner that failed its OWN gates is not evidence of
    disagreement: the candidate must be marked as lacking a qualified partner,
    not as having low method-agreement ARI."""
    labels = np.array([0, 0, 0, 1, 1, 1])
    diagnostics = pd.DataFrame(
        [
            {
                "model_id": "gmm__k2",
                "method": "gmm",
                "n_clusters": 2,
                "accepted_without_method_consensus": True,
            },
            {
                # Agrees perfectly with the GMM but failed its own gates.
                "model_id": "kmeans__k2",
                "method": "kmeans",
                "n_clusters": 2,
                "accepted_without_method_consensus": False,
            },
        ]
    )
    partitions = {
        "gmm__k2": (0, labels),
        "kmeans__k2": (0, labels.copy()),
    }
    out = annotate_method_consensus(
        diagnostics, partitions, GateThresholds()
    ).set_index("model_id")
    gmm_row = out.loc["gmm__k2"]
    assert (
        gmm_row["consensus_partner_status"]
        == "no_qualified_independent_method_partner"
    )
    assert pd.isna(gmm_row["method_agreement_ari"])
    assert not bool(gmm_row["accepted"])

    # When the partner IS qualified but genuinely disagrees, the status says
    # the comparison was scored and the low ARI is real disagreement.
    diagnostics.loc[1, "accepted_without_method_consensus"] = True
    partitions["kmeans__k2"] = (0, np.array([0, 1, 0, 1, 0, 1]))
    scored = annotate_method_consensus(
        diagnostics, partitions, GateThresholds()
    ).set_index("model_id")
    assert (
        scored.loc["gmm__k2", "consensus_partner_status"]
        == "independent_partner_agreement_scored"
    )
    assert scored.loc["gmm__k2", "method_agreement_ari"] < 0.5


def test_hdbscan_stability_refits_scale_min_cluster_size(monkeypatch) -> None:
    """Subsample refits must scale HDBSCAN's absolute min_cluster_size by the
    subsample fraction (floor 2) instead of demanding a systematically larger
    cluster fraction than the reference fit; other methods keep it as-is."""
    import maxone_mea.clustering as clustering

    rng = np.random.default_rng(0)
    values = np.vstack(
        [rng.normal(0.0, 0.1, (30, 2)), rng.normal(5.0, 0.1, (30, 2))]
    )
    recorded: list[int] = []
    original = clustering.fit_partition

    def spy(fold_values, **kwargs):
        recorded.append(int(kwargs.get("min_cluster_size")))
        return original(fold_values, **kwargs)

    hdbscan_labels, _ = fit_partition(
        values, method="hdbscan", n_clusters=None, seed=0, min_cluster_size=10
    )
    gmm_labels, _ = fit_partition(values, method="gmm", n_clusters=2, seed=0)

    monkeypatch.setattr(clustering, "fit_partition", spy)
    partition_subsample_stability(
        values,
        hdbscan_labels,
        method="hdbscan",
        n_clusters=None,
        repeats=3,
        seed=0,
        min_cluster_size=10,
    )
    # 80% subsample of 60 rows keeps 48; round(10 * 48 / 60) == 8.
    assert set(recorded) == {8}

    recorded.clear()
    partition_subsample_stability(
        values,
        gmm_labels,
        method="gmm",
        n_clusters=2,
        repeats=3,
        seed=0,
        min_cluster_size=10,
    )
    assert set(recorded) == {10}


def _two_blob_fixture(n_per_blob: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Two well-separated blobs: rows 0..n-1 blob A, rows n..2n-1 blob B."""
    rng = np.random.default_rng(4)
    values = np.vstack(
        [
            rng.normal(0.0, 0.1, (n_per_blob, 2)),
            rng.normal(8.0, 0.1, (n_per_blob, 2)),
        ]
    )
    labels, _ = fit_partition(values, method="gmm", n_clusters=2, seed=0)
    return values, labels


def test_subsample_stability_keeps_the_legacy_three_tuple_by_default() -> None:
    """celltypes.py / activity_clusters.py unpack a 3-tuple; collecting the
    pairwise counts must stay opt-in and must not change the ARI summary."""
    values, labels = _two_blob_fixture()

    legacy = partition_subsample_stability(
        values, labels, method="gmm", n_clusters=2, repeats=20, seed=0
    )
    assert isinstance(legacy, tuple)
    mean, p10, successes = legacy
    assert successes == 20

    detailed = partition_subsample_stability(
        values,
        labels,
        method="gmm",
        n_clusters=2,
        repeats=20,
        seed=0,
        collect_coassignment=True,
    )
    assert isinstance(detailed, SubsampleStabilityResult)
    # Same seed, same refits: the co-assignment accumulation is a by-product of
    # the fits the stability audit already runs, not a second set of fits.
    assert detailed.as_tuple() == (mean, p10, successes)
    assert detailed.n_repeats_both_retained.shape == (len(values), len(values))
    assert detailed.n_repeats_coassigned.shape == (len(values), len(values))


def test_coassignment_probability_is_one_together_and_zero_apart() -> None:
    values, labels = _two_blob_fixture()

    result = partition_subsample_stability(
        values,
        labels,
        method="gmm",
        n_clusters=2,
        repeats=30,
        seed=0,
        collect_coassignment=True,
    )
    frame = coassignment_probability_frame(
        result.n_repeats_both_retained,
        result.n_repeats_coassigned,
        minimum_joint_retentions=5,
    ).set_index(["sample_index_a", "sample_index_b"])

    # Two units from the same blob travel together in every refit that retained
    # both of them.
    same_blob = frame.loc[(0, 1)]
    assert same_blob["n_repeats_both_retained"] > 5
    assert same_blob["n_repeats_coassigned"] == same_blob["n_repeats_both_retained"]
    assert same_blob["coassignment_probability"] == 1.0

    # Two units from opposite blobs never land in the same cluster.
    across_blobs = frame.loc[(0, 30)]
    assert across_blobs["n_repeats_both_retained"] > 5
    assert across_blobs["n_repeats_coassigned"] == 0
    assert across_blobs["coassignment_probability"] == 0.0

    # Every pair is reported exactly once, upper triangle only (no diagonal).
    assert len(frame) == len(values) * (len(values) - 1) // 2


def test_both_noise_pairs_are_never_counted_as_coassigned(monkeypatch) -> None:
    """HDBSCAN's -1 is the absence of an assignment, not a cluster: two units
    both dumped in the noise bin must not be reported as travelling together."""
    import maxone_mea.clustering as clustering

    # Row i carries its own original index in column 0, so the stub can label
    # each fold deterministically by original row: 0-3 -> cluster 0,
    # 4-5 -> cluster 1, 6-7 -> noise, in every single refit.
    values = np.column_stack([np.arange(8.0), np.zeros(8)])
    reference_labels = np.array([0, 0, 0, 0, 1, 1, -1, -1])

    def stub_fit(fold_values, **kwargs):
        original = fold_values[:, 0].astype(int)
        labels = np.where(original < 4, 0, np.where(original < 6, 1, -1))
        return labels, np.ones(len(labels), dtype=float)

    monkeypatch.setattr(clustering, "fit_partition", stub_fit)
    result = clustering.partition_subsample_stability(
        values,
        reference_labels,
        method="hdbscan",
        n_clusters=None,
        repeats=25,
        seed=0,
        collect_coassignment=True,
    )
    both = result.n_repeats_both_retained
    together = result.n_repeats_coassigned

    # The two noise units were jointly retained many times and co-assigned zero
    # times, even though they carried an identical label in every refit.
    assert both[6, 7] > 0
    assert together[6, 7] == 0
    # A noise unit is not co-assigned with a clustered unit either.
    assert together[0, 6] == 0
    # Real clusters still accumulate: same-cluster pairs count every joint
    # retention, cross-cluster pairs none.
    assert together[0, 1] == both[0, 1] > 0
    assert together[0, 4] == 0

    frame = coassignment_probability_frame(
        both, together, minimum_joint_retentions=1
    ).set_index(["sample_index_a", "sample_index_b"])
    assert frame.loc[(6, 7), "coassignment_probability"] == 0.0
    assert frame.loc[(0, 1), "coassignment_probability"] == 1.0


def test_coassignment_frame_reports_nan_with_the_count_when_evidence_is_thin() -> None:
    """A pair seen together twice must not be summarized as a 0.5 probability;
    it is NaN, and the denominator that made it NaN is still in the table."""
    both = np.array(
        [
            [20, 18, 2],
            [18, 20, 0],
            [2, 0, 20],
        ],
        dtype=np.int64,
    )
    together = np.array(
        [
            [20, 15, 1],
            [15, 20, 0],
            [1, 0, 20],
        ],
        dtype=np.int64,
    )

    frame = coassignment_probability_frame(
        both, together, minimum_joint_retentions=10
    ).set_index(["sample_index_a", "sample_index_b"])

    thin = frame.loc[(0, 2)]
    assert np.isnan(thin["coassignment_probability"])
    assert thin["n_repeats_both_retained"] == 2
    assert thin["n_repeats_coassigned"] == 1
    assert not bool(thin["sufficient_joint_retentions"])
    assert thin["minimum_joint_retentions_applied"] == 10

    never_seen_together = frame.loc[(1, 2)]
    assert np.isnan(never_seen_together["coassignment_probability"])
    assert never_seen_together["n_repeats_both_retained"] == 0

    supported = frame.loc[(0, 1)]
    assert np.isclose(supported["coassignment_probability"], 15.0 / 18.0)
    assert bool(supported["sufficient_joint_retentions"])


def test_coassignment_frame_carries_sample_ids_and_fails_loudly_on_bad_input() -> None:
    both = np.array([[3, 3], [3, 3]], dtype=np.int64)
    together = np.array([[3, 2], [2, 3]], dtype=np.int64)

    frame = coassignment_probability_frame(
        both, together, minimum_joint_retentions=1, sample_ids=["recA::1", "recA::2"]
    )
    assert frame.loc[0, "sample_id_a"] == "recA::1"
    assert frame.loc[0, "sample_id_b"] == "recA::2"

    # Mismatched matrices mean two different fits were mixed up; that must not
    # be silently reindexed into a plausible-looking table.
    for bad_call in (
        lambda: coassignment_probability_frame(both, np.zeros((3, 3), dtype=np.int64)),
        lambda: coassignment_probability_frame(both, both + 1),
        lambda: coassignment_probability_frame(
            both, together, sample_ids=["only-one-id"]
        ),
    ):
        try:
            bad_call()
        except ValueError:
            continue
        raise AssertionError("malformed co-assignment input must raise")


def test_bimodality_coefficient_separates_bimodal_from_unimodal() -> None:
    rng = np.random.default_rng(11)
    bimodal = np.concatenate([rng.normal(-3.0, 0.5, 300), rng.normal(3.0, 0.5, 300)])
    unimodal = rng.normal(0.0, 1.0, 600)

    bimodal_row = modality_diagnostics(bimodal, feature="trough_to_peak_ms")
    unimodal_row = modality_diagnostics(unimodal, feature="half_width_ms")

    assert np.isclose(BIMODALITY_COEFFICIENT_REFERENCE, 5.0 / 9.0)
    assert bimodal_row["bimodality_coefficient"] > BIMODALITY_COEFFICIENT_REFERENCE
    assert bool(bimodal_row["bimodality_coefficient_exceeds_reference"])
    assert unimodal_row["bimodality_coefficient"] < BIMODALITY_COEFFICIENT_REFERENCE
    assert not bool(unimodal_row["bimodality_coefficient_exceeds_reference"])
    assert bimodal_row["n"] == 600
    assert bimodal_row["bimodality_coefficient_reference"] == BIMODALITY_COEFFICIENT_REFERENCE

    # The coefficient is recomputable from the reported moments (audit trail).
    n = unimodal_row["n"]
    expected = (unimodal_row["skewness"] ** 2 + 1.0) / (
        unimodal_row["excess_kurtosis"] + 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    )
    assert np.isclose(unimodal_row["bimodality_coefficient"], expected)


def test_dip_columns_are_clean_nan_when_diptest_is_absent(monkeypatch) -> None:
    """No hand-rolled dip: without the package the dip is NaN and the status
    says the package is missing, so nobody reads it as 'tested, unimodal'."""
    import sys

    # Forces ImportError on `import diptest` regardless of the environment.
    monkeypatch.setitem(sys.modules, "diptest", None)
    rng = np.random.default_rng(2)
    row = modality_diagnostics(rng.normal(0.0, 1.0, 200), feature="firing_rate_hz")

    assert np.isnan(row["dip_statistic"])
    assert np.isnan(row["dip_p_value"])
    assert row["modality_test_status"] == "diptest_package_not_installed"
    # The rest of the row is still populated; a missing optional package must
    # not take the bimodality coefficient down with it.
    assert np.isfinite(row["bimodality_coefficient"])


def test_modality_diagnostics_degenerate_inputs_are_named_not_guessed() -> None:
    constant = modality_diagnostics(np.full(50, 1.25), feature="constant")
    assert constant["modality_test_status"] == "zero_variance"
    assert np.isnan(constant["bimodality_coefficient"])

    tiny = modality_diagnostics(np.array([1.0, 2.0, 3.0]), feature="tiny")
    assert tiny["modality_test_status"] == "insufficient_finite_samples"
    assert np.isnan(tiny["bimodality_coefficient"])

    with_nans = modality_diagnostics(
        np.array([1.0, 2.0, np.nan, 4.0, np.inf, 6.0, 7.0, 8.0]), feature="gappy"
    )
    assert with_nans["n"] == 6
    assert with_nans["n_non_finite_dropped"] == 2


def test_modality_diagnostics_frame_is_tidy_and_fails_on_missing_columns() -> None:
    rng = np.random.default_rng(12)
    frame = pd.DataFrame(
        {
            "trough_to_peak_ms": np.concatenate(
                [rng.normal(0.3, 0.03, 150), rng.normal(0.9, 0.03, 150)]
            ),
            "half_width_ms": rng.normal(0.3, 0.05, 300),
        }
    )

    table = modality_diagnostics_frame(frame, ["trough_to_peak_ms", "half_width_ms"])

    assert list(table["feature"]) == ["trough_to_peak_ms", "half_width_ms"]
    assert len(table) == 2
    for column in (
        "n",
        "bimodality_coefficient",
        "bimodality_coefficient_reference",
        "dip_statistic",
        "dip_p_value",
        "modality_test_status",
    ):
        assert column in table.columns
    assert (
        table.set_index("feature").loc["trough_to_peak_ms", "bimodality_coefficient"]
        > BIMODALITY_COEFFICIENT_REFERENCE
    )

    try:
        modality_diagnostics_frame(frame, ["trough_to_peak_ms", "not_a_feature"])
    except KeyError as error:
        assert "not_a_feature" in str(error)
    else:
        raise AssertionError("absent diagnostic columns must fail loudly")


def test_stratum_min_cluster_size_scales_with_the_stratum() -> None:
    # Small stratum: the floor keeps it splittable at all.
    assert stratum_min_cluster_size(30, floor=4, fraction=0.08) == 4
    # Larger strata: the fraction takes over, so a 200-unit stratum cannot be
    # split into 184 + 16... below 16, i.e. no big-class-plus-sliver leaves.
    assert stratum_min_cluster_size(100, floor=4, fraction=0.08) == 8
    assert stratum_min_cluster_size(200, floor=4, fraction=0.08) == 16
    # Ceiling, not rounding: 0.08 * 55 = 4.4 -> 5.
    assert stratum_min_cluster_size(55, floor=4, fraction=0.08) == 5
    assert stratum_min_cluster_size(0, floor=4, fraction=0.08) == 4

    for bad_kwargs in (
        {"n_units": -1, "floor": 4, "fraction": 0.08},
        {"n_units": 100, "floor": 0, "fraction": 0.08},
        {"n_units": 100, "floor": 4, "fraction": 1.5},
        {"n_units": 100, "floor": 4, "fraction": float("nan")},
    ):
        n_units = bad_kwargs.pop("n_units")
        try:
            stratum_min_cluster_size(n_units, **bad_kwargs)
        except ValueError:
            continue
        raise AssertionError("invalid stratum sizing arguments must raise")
