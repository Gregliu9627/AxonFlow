from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from maxone_mea.celltypes import (
    _fit_partition,
    _leave_one_group_out_stability,
    _partition_subsample_stability,
    _resolve_stability_group_column,
    _waveform_shape_features,
    cluster_waveform_features_detailed,
    pool_waveform_tables,
    refit_pooled_waveform_pca,
)

#: The conventional bimodality-coefficient landmark (5/9 = 0.5556, the BC of a
#: uniform distribution). Spelled as the literal the audit asked for, so these
#: tests fail if the reported reference ever drifts away from it.
BC_REFERENCE = 0.555


def _diptest_is_installed() -> bool:
    """Whether Hartigan's dip can actually be computed in this environment.

    ``diptest`` is an OPTIONAL dependency and is absent here. The pipeline must
    report NaN dip columns plus a status naming the missing package rather than
    a hand-rolled approximation, and these tests assert that honest-NaN
    contract without breaking in an environment that does have the package.
    """
    try:
        import diptest  # noqa: F401
    except ImportError:
        return False
    return True


def test_repolarization_shape_slope_is_amplitude_invariant() -> None:
    waveform = np.array([0.0, 0.05, -0.2, -1.0, -0.3, 0.45, 0.2, 0.0])
    first = _waveform_shape_features(waveform, 20_000.0)
    second = _waveform_shape_features(7.0 * waveform, 20_000.0)

    assert np.isclose(
        first["repolarization_slope_per_ms"],
        second["repolarization_slope_per_ms"],
    )
    assert np.isclose(
        second["repolarization_slope_native_per_ms"],
        7.0 * first["repolarization_slope_native_per_ms"],
    )
    assert first["waveform_metric_valid"]
    assert np.isclose(
        first["trough_to_peak_ms_upsampled"],
        second["trough_to_peak_ms_upsampled"],
    )
    assert np.isclose(
        first["negative_half_width_ms_upsampled"],
        second["negative_half_width_ms_upsampled"],
    )
    assert np.isclose(
        first["peak_to_trough_ratio_upsampled"],
        second["peak_to_trough_ratio_upsampled"],
    )


def test_waveform_clustering_explores_k_covariance_and_alternatives() -> None:
    rng = np.random.default_rng(4)
    n_units = 40
    features = pd.DataFrame(
        {
            "unit_id": [str(index) for index in range(n_units)],
            "trough_to_peak_ms": np.r_[
                rng.normal(0.30, 0.02, n_units // 2),
                rng.normal(0.80, 0.03, n_units // 2),
            ],
            "half_width_ms": np.r_[
                rng.normal(0.15, 0.01, n_units // 2),
                rng.normal(0.40, 0.02, n_units // 2),
            ],
            "repolarization_slope_per_ms": np.r_[
                rng.normal(4.0, 0.15, n_units // 2),
                rng.normal(1.5, 0.15, n_units // 2),
            ],
        }
    )
    quality = pd.DataFrame(
        {
            "unit_id": features["unit_id"],
            "quality_tier": ["SUA_strict"] * 32 + ["SUA_lenient"] * 8,
        }
    )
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
        "fallback_fit_quality_tiers": ["SUA_strict", "SUA_lenient"],
        "assignment_quality_tiers": ["SUA_strict", "SUA_lenient"],
        "max_clusters": 4,
        "min_units_per_candidate_cluster": 5,
        "min_cluster_fraction": 0.05,
        "minimum_assignment_probability": 0.8,
        "gmm_covariance_types": ["full", "diag"],
        "bootstrap_repeats": 2,
        "run_hdbscan": True,
        "hdbscan_min_samples": 3,
        "random_seed": 11,
    }

    result = cluster_waveform_features_detailed(features, quality, config)

    assert result.model_diagnostics["selected_primary"].fillna(False).sum() == 1
    assert {"gmm", "kmeans", "ward", "hdbscan"}.issubset(set(result.model_diagnostics["method"]))
    assert (
        result.model_diagnostics.loc[result.model_diagnostics["method"] == "gmm", "n_clusters"].nunique() >= 2
    )
    assert (
        result.model_diagnostics.loc[result.model_diagnostics["method"] == "gmm", "covariance_type"].nunique()
        == 2
    )
    assert set(result.assignments["waveform_cluster"].dropna()) == {
        "waveform_class_0",
        "waveform_class_1",
    }
    centers = result.centers.set_index("waveform_cluster")
    assert (
        centers.loc["waveform_class_0", "median_trough_to_peak_ms"]
        < centers.loc["waveform_class_1", "median_trough_to_peak_ms"]
    )
    assert result.selection_summary.iloc[0]["selected_k"] == 2
    assert result.selection_summary.iloc[0]["outcome"] == "stable_multicluster_waveform_phenotype"
    # Winner's-curse disclosure: gate statistics are in-sample maxima over the
    # candidate grid, and the summary must say so with the grid size.
    summary = result.selection_summary.iloc[0]
    assert summary["gate_statistics_scope"] == "in_sample_grid_maximum"
    assert int(summary["n_candidates_evaluated"]) == len(result.model_diagnostics)
    assert summary["stability_group_column_skipped_missing_values"] == ""
    # The interpolation backend is recorded and no feature is mislabeled
    # gain-dependent (the spatial block is gain-invariant by construction).
    assert set(result.feature_manifest["interpolation_backend"]) == {
        "cubic_spline_10x"
    }
    assert result.feature_manifest["gain_independent"].all()


def test_waveform_clustering_keeps_explicit_k1_continuum() -> None:
    rng = np.random.default_rng(10)
    n_units = 36
    features = pd.DataFrame(
        {
            "unit_id": [str(index) for index in range(n_units)],
            "trough_to_peak_ms": rng.normal(0.55, 0.04, n_units),
            "half_width_ms": rng.normal(0.27, 0.02, n_units),
            "repolarization_slope_per_ms": rng.normal(2.4, 0.15, n_units),
        }
    )
    quality = pd.DataFrame(
        {
            "unit_id": features["unit_id"],
            "quality_tier": ["SUA_strict"] * n_units,
        }
    )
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
        "max_clusters": 4,
        "min_units_per_candidate_cluster": 5,
        "min_cluster_fraction": 0.05,
        "minimum_silhouette": 0.90,
        "gmm_covariance_types": ["full", "diag"],
        "bootstrap_repeats": 3,
        "run_hdbscan": True,
        "random_seed": 5,
    }

    result = cluster_waveform_features_detailed(features, quality, config)

    assert result.selection_summary.iloc[0]["selected_k"] == 1
    assert result.selection_summary.iloc[0]["outcome"] == "single_waveform_continuum"
    assert set(result.assignments["waveform_cluster"].dropna()) == {"single_waveform_continuum"}
    assert result.model_diagnostics["selected_primary"].fillna(False).sum() == 1


def test_recording_dominated_waveform_split_fails_group_coverage_gate() -> None:
    rng = np.random.default_rng(21)
    n_per_recording = 20
    features = pd.DataFrame(
        {
            "unit_id": [str(index) for index in range(2 * n_per_recording)],
            "recording_id": (["recording_a"] * n_per_recording + ["recording_b"] * n_per_recording),
            "trough_to_peak_ms": np.r_[
                rng.normal(0.30, 0.01, n_per_recording),
                rng.normal(0.82, 0.01, n_per_recording),
            ],
            "half_width_ms": np.r_[
                rng.normal(0.15, 0.01, n_per_recording),
                rng.normal(0.42, 0.01, n_per_recording),
            ],
            "repolarization_slope_per_ms": np.r_[
                rng.normal(4.0, 0.08, n_per_recording),
                rng.normal(1.4, 0.08, n_per_recording),
            ],
        }
    )
    quality = pd.DataFrame(
        {
            "unit_id": features["unit_id"],
            "quality_tier": ["SUA_strict"] * len(features),
        }
    )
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
        "min_units_per_candidate_cluster": 5,
        "min_cluster_fraction": 0.05,
        "minimum_groups_per_cluster": 2,
        "maximum_single_group_fraction": 0.80,
        "gmm_covariance_types": ["full", "diag"],
        "bootstrap_repeats": 3,
        "run_hdbscan": True,
        "random_seed": 9,
    }

    result = cluster_waveform_features_detailed(features, quality, config)

    assert result.selection_summary.iloc[0]["selected_k"] == 1
    multi = result.model_diagnostics.loc[
        result.model_diagnostics["method"].eq("gmm")
        & result.model_diagnostics["n_clusters"].gt(1)
        & result.model_diagnostics["feature_set"].eq("shape")
        & result.model_diagnostics["fit_cohort"].eq("strict")
    ]
    assert not multi["passes_group_coverage"].fillna(False).any()


def _collapse_prone_fixture() -> tuple[np.ndarray, np.ndarray]:
    """One tight blob plus a lone outlier that some subsamples drop entirely."""
    rng = np.random.default_rng(0)
    values = np.vstack([rng.normal(0.0, 0.05, size=(59, 2)), np.array([[50.0, 50.0]])])
    labels, _ = _fit_partition(values, method="gmm", n_clusters=2, seed=0)
    assert sorted(np.bincount(labels).tolist()) == [1, 59]
    return values, labels


def test_collapsed_stability_refits_score_zero_instead_of_being_dropped() -> None:
    values, labels = _collapse_prone_fixture()

    mean, p10, successes = _partition_subsample_stability(
        values, labels, method="gmm", n_clusters=2, repeats=40, seed=0
    )

    # Every refit is scored: the subsamples that lose the outlier collapse to a
    # single occupied cluster, which is evidence of instability (ARI = 0), not a
    # missing observation to be excluded from the mean.
    assert successes == 40
    assert p10 == 0.0
    assert 0.5 < mean < 0.95


def test_leave_one_group_out_scores_collapsed_folds_as_zero() -> None:
    values, labels = _collapse_prone_fixture()
    # The outlier is the only member of its recording, so holding that recording
    # out leaves a single blob and the refit must collapse.
    groups = np.array(["r1"] * 59 + ["r2"])

    score = _leave_one_group_out_stability(
        values, labels, groups, method="gmm", n_clusters=2, seed=0
    )

    assert score == 0.0


def test_stability_folds_rescale_using_only_the_retained_rows() -> None:
    values, labels = _collapse_prone_fixture()
    raw_values = values * 100.0  # arbitrary unscaled space
    seen_row_counts: list[int] = []

    def fold_transform(raw: np.ndarray) -> np.ndarray:
        seen_row_counts.append(len(raw))
        return raw / 100.0

    _partition_subsample_stability(
        values,
        labels,
        method="gmm",
        n_clusters=2,
        repeats=5,
        seed=0,
        raw_values=raw_values,
        fold_transform=fold_transform,
    )

    # 80% subsample of 60 rows; the held-out rows never reach the transform.
    assert len(seen_row_counts) == 5
    assert set(seen_row_counts) == {48}


def _template_table(recording_id: str, unit_ids: list[str], curves: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for unit_id in unit_ids:
        curve = curves[unit_id]
        for sample_index, value in enumerate(curve):
            rows.append(
                {
                    "recording_id": recording_id,
                    "unit_id": unit_id,
                    "sample_index": sample_index,
                    "time_ms": sample_index * 0.05,
                    "normalized_value": float(value),
                    "sampling_rate_hz": 20_000.0,
                }
            )
    return pd.DataFrame(rows)


def test_pooled_pca_gives_one_basis_across_recordings() -> None:
    time_ms = np.linspace(0.0, 2.0, 40)
    narrow = -np.exp(-((time_ms - 0.6) ** 2) / 0.02)
    broad = -np.exp(-((time_ms - 0.9) ** 2) / 0.20)
    curves = {"u1": narrow, "u2": broad, "u3": 0.5 * (narrow + broad)}

    tables = []
    for index, recording_id in enumerate(["r1", "r2"]):
        table = pd.DataFrame(
            {
                "recording_id": recording_id,
                "unit_id": ["u1", "u2", "u3"],
                "quality_tier": "SUA_strict",
                "trough_to_peak_ms": [0.3, 0.9, 0.6],
                # Per-recording PCA bases: r2's stored scores are sign-flipped.
                "waveform_pc1": np.array([1.0, -1.0, 0.0]) * (1.0 if index == 0 else -1.0),
                "waveform_pc2": 0.0,
                "waveform_pc3": 0.0,
                "waveform_pc4": 0.0,
                "waveform_pc5": 0.0,
            }
        )
        tables.append(table)

    combined = pool_waveform_tables(tables)
    assert list(combined["unit_id"]) == [f"{rec}::{u}" for rec in ("r1", "r2") for u in ("u1", "u2", "u3")]
    # The stored per-recording scores disagree for identical waveforms.
    assert combined.loc[0, "waveform_pc1"] == -combined.loc[3, "waveform_pc1"]

    templates = pd.concat(
        [_template_table(rec, ["u1", "u2", "u3"], curves) for rec in ("r1", "r2")],
        ignore_index=True,
    )
    refit, diagnostics = refit_pooled_waveform_pca(combined, templates)

    scores = refit.set_index("unit_id")["waveform_pc1"]
    for unit_id in ("u1", "u2", "u3"):
        assert np.isclose(scores[f"r1::{unit_id}"], scores[f"r2::{unit_id}"])
    assert set(diagnostics["waveform_pca_basis"]) == {"pooled_refit"}
    assert diagnostics["explained_variance_fraction"].iloc[0] > 0.5


def test_pooled_pca_drops_the_block_when_templates_are_missing() -> None:
    combined = pool_waveform_tables(
        [
            pd.DataFrame(
                {
                    "recording_id": "r1",
                    "unit_id": ["u1", "u2"],
                    "quality_tier": "SUA_strict",
                    "trough_to_peak_ms": [0.3, 0.9],
                    "waveform_pc1": [1.0, -1.0],
                }
            )
        ]
    )

    refit, diagnostics = refit_pooled_waveform_pca(combined, None)

    # Clustering on incomparable PCA axes is worse than falling back to the
    # scalar morphology feature set, which the missing columns trigger.
    assert "waveform_pc1" not in refit.columns
    assert diagnostics.empty


def test_pool_waveform_tables_rejects_duplicate_keys() -> None:
    duplicated = pd.DataFrame(
        {
            "recording_id": "r1",
            "unit_id": ["u1", "u1"],
            "quality_tier": "SUA_strict",
        }
    )

    with pytest.raises(ValueError, match="not unique"):
        pool_waveform_tables([duplicated])


def test_pool_waveform_tables_never_rebadges_preconcatenated_tables() -> None:
    """A table that already spans multiple recordings must not be silently
    relabeled with a scalar fallback recording_id; per-row values are kept
    when the column is present and the fallback fills only an ABSENT column."""
    multi = pd.DataFrame(
        {
            "recording_id": ["rA", "rA", "rB"],
            "unit_id": ["u1", "u2", "u1"],
            "quality_tier": "SUA_strict",
        }
    )
    with pytest.raises(ValueError, match="pre-concatenated"):
        pool_waveform_tables([multi], fallback_recording_ids=["r_scalar"])

    # No scalar fallback claim: per-row recording ids are kept as-is.
    combined = pool_waveform_tables([multi])
    assert sorted(combined["unit_id"]) == ["rA::u1", "rA::u2", "rB::u1"]

    # Column present with a single value: the table's own id wins, per-row.
    single = pd.DataFrame(
        {
            "recording_id": ["rC", "rC"],
            "unit_id": ["u1", "u2"],
            "quality_tier": "SUA_strict",
        }
    )
    combined = pool_waveform_tables([single], fallback_recording_ids=["r_other"])
    assert set(combined["recording_id"]) == {"rC"}

    # Column absent: the fallback fills it.
    absent = pd.DataFrame(
        {"unit_id": ["u1", "u2"], "quality_tier": "SUA_strict"}
    )
    combined = pool_waveform_tables([absent], fallback_recording_ids=["rD"])
    assert set(combined["recording_id"]) == {"rD"}
    assert sorted(combined["unit_id"]) == ["rD::u1", "rD::u2"]


def test_positive_dominant_waveform_inversion_is_recorded() -> None:
    negative_first = np.array([0.0, 0.05, -0.2, -1.0, -0.3, 0.45, 0.2, 0.0])
    positive_first = -negative_first

    canonical = _waveform_shape_features(negative_first, 20_000.0)
    flipped = _waveform_shape_features(positive_first, 20_000.0)

    assert canonical["waveform_was_inverted"] is False
    assert flipped["waveform_was_inverted"] is True
    # The flip canonicalizes the shape, so the measured morphology matches.
    assert np.isclose(
        canonical["trough_to_peak_ms_upsampled"],
        flipped["trough_to_peak_ms_upsampled"],
    )


def test_partially_annotated_stability_group_column_is_skipped() -> None:
    """3 of 40 units annotated must NOT become a fillna'd pseudo-group that
    satisfies the >=2-groups gate; the column is skipped and reported."""
    table = pd.DataFrame(
        {
            "animal_id": ["a1", "a2", "a1"] + [None] * 37,
            "recording_id": ["r1", "r2"] * 20,
        }
    )
    column, skipped = _resolve_stability_group_column(table, {})
    assert column == "recording_id"
    assert skipped == ["animal_id"]

    # A fully annotated first choice is still preferred, with nothing skipped.
    full = table.assign(animal_id=["a1", "a2"] * 20)
    column, skipped = _resolve_stability_group_column(full, {})
    assert column == "animal_id"
    assert skipped == []

    # An entirely empty column is simply unavailable (not "skipped for
    # missing values"), preserving the previous semantics for absent metadata.
    empty = table.assign(animal_id=None)
    column, skipped = _resolve_stability_group_column(empty, {})
    assert column == "recording_id"
    assert skipped == []


def _mixed_modality_fixture() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """One clearly bimodal marginal, two unimodal ones, plus a bimodal PC score.

    The PC score is deliberately bimodal: template-PCA scores are projections
    onto a fitted basis, not measured morphology, so they must be reported but
    must NOT be counted by ``n_features_bc_above_reference``. If they ever were,
    the expected count below would read 2 instead of 1.
    """
    rng = np.random.default_rng(3)
    n_units = 40
    half = n_units // 2
    features = pd.DataFrame(
        {
            "unit_id": [str(index) for index in range(n_units)],
            "trough_to_peak_ms": np.r_[
                rng.normal(0.30, 0.02, half),
                rng.normal(0.85, 0.02, half),
            ],
            "half_width_ms": rng.normal(0.27, 0.02, n_units),
            "repolarization_slope_per_ms": rng.normal(2.4, 0.15, n_units),
            "waveform_pc1": np.r_[
                rng.normal(-1.0, 0.05, half),
                rng.normal(1.0, 0.05, half),
            ],
        }
    )
    quality = pd.DataFrame(
        {
            "unit_id": features["unit_id"],
            "quality_tier": ["SUA_strict"] * n_units,
        }
    )
    config = {
        "primary_feature_set": "shape_plus_waveform_pca",
        "feature_sets": {
            "shape_plus_waveform_pca": [
                "trough_to_peak_ms",
                "half_width_ms",
                "repolarization_slope_per_ms",
                "waveform_pc1",
            ]
        },
        "primary_fit_quality_tiers": ["SUA_strict"],
        "fallback_fit_quality_tiers": ["SUA_strict"],
        "assignment_quality_tiers": ["SUA_strict"],
        "max_clusters": 3,
        "min_units_per_candidate_cluster": 5,
        "min_cluster_fraction": 0.05,
        "gmm_covariance_types": ["full", "diag"],
        "bootstrap_repeats": 3,
        "run_hdbscan": False,
        "random_seed": 7,
    }
    return features, quality, config


def test_modality_diagnostics_report_one_row_per_feature_and_never_gate() -> None:
    features, quality, config = _mixed_modality_fixture()

    result = cluster_waveform_features_detailed(features, quality, config)
    modality = result.feature_modality_diagnostics

    # One row per feature of the feature set the selected model actually used.
    assert list(modality["feature_name"]) == config["feature_sets"]["shape_plus_waveform_pca"]
    assert set(modality["feature_set"]) == {"shape_plus_waveform_pca"}
    assert set(modality["model_id"]) == {
        str(result.selection_summary.iloc[0]["selected_model_id"])
    }
    scalar = modality.loc[modality["is_scalar_morphology_feature"]]
    assert list(scalar["feature_name"]) == [
        "trough_to_peak_ms",
        "half_width_ms",
        "repolarization_slope_per_ms",
    ]
    # BC is a moment ratio and is always computable on finite, non-constant data.
    assert np.isfinite(scalar["bimodality_coefficient"].to_numpy(float)).all()
    assert (scalar["n"] == 40).all()

    # The dip is the real unimodality test and is reported only when the
    # optional package exists; otherwise NaN plus a status that names why, so
    # "not installed" can never be misread as "tested and unimodal".
    if _diptest_is_installed():
        assert set(modality["modality_test_status"]) == {"dip_computed"}
        assert np.isfinite(modality["dip_statistic"].to_numpy(float)).all()
    else:
        assert set(modality["modality_test_status"]) == {"diptest_package_not_installed"}
        assert modality["dip_statistic"].isna().all()
        assert modality["dip_p_value"].isna().all()

    # Report-only, and machine-checkably so: the audit flag is False on every
    # row and no modality statistic leaks into the gate/diagnostics table.
    assert not modality["used_in_acceptance_gate"].any()
    assert result.selection_summary.iloc[0]["modality_diagnostics_gate_role"] == (
        "report_only_never_gated"
    )
    leaked = [
        column
        for column in result.model_diagnostics.columns
        if "bimodal" in column or column.startswith("dip_")
    ]
    assert leaked == []

    # The framing travels with the numbers: reference value plus the plain
    # statement that exceeding it is a hint, not a test.
    interpretation = str(modality["interpretation"].iloc[0])
    assert interpretation.strip()
    assert modality["interpretation"].map(lambda text: bool(str(text).strip())).all()
    assert "0.5556" in interpretation
    assert "heuristic" in interpretation
    assert "not a hypothesis" in interpretation
    assert np.allclose(
        modality["bimodality_coefficient_reference"].to_numpy(float), 5.0 / 9.0
    )


def test_bimodal_and_unimodal_marginals_straddle_the_reference() -> None:
    features, quality, config = _mixed_modality_fixture()

    result = cluster_waveform_features_detailed(features, quality, config)
    coefficients = result.feature_modality_diagnostics.set_index("feature_name")[
        "bimodality_coefficient"
    ]

    assert coefficients["trough_to_peak_ms"] > BC_REFERENCE
    assert coefficients["half_width_ms"] < BC_REFERENCE
    assert coefficients["repolarization_slope_per_ms"] < BC_REFERENCE

    exceeds = result.feature_modality_diagnostics.set_index("feature_name")[
        "bimodality_coefficient_exceeds_reference"
    ]
    assert exceeds["trough_to_peak_ms"] is True or bool(exceeds["trough_to_peak_ms"])
    assert not bool(exceeds["half_width_ms"])

    # Exactly one SCALAR MORPHOLOGY marginal is above the reference; the equally
    # bimodal template-PC score is reported but not counted.
    summary = result.selection_summary.iloc[0]
    assert int(summary["n_features_bc_above_reference"]) == 1
    assert int(summary["n_scalar_morphology_features_assessed"]) == 3
    assert bool(
        result.feature_modality_diagnostics.set_index("feature_name")[
            "bimodality_coefficient_exceeds_reference"
        ]["waveform_pc1"]
    )


def test_selection_summary_reports_modality_context_for_the_k1_continuum() -> None:
    """The k=1 null must still say how the marginals looked, and say it is a
    report: the continuum verdict came from the multivariate test, not from BC."""
    rng = np.random.default_rng(10)
    n_units = 36
    features = pd.DataFrame(
        {
            "unit_id": [str(index) for index in range(n_units)],
            "trough_to_peak_ms": rng.normal(0.55, 0.04, n_units),
            "half_width_ms": rng.normal(0.27, 0.02, n_units),
            "repolarization_slope_per_ms": rng.normal(2.4, 0.15, n_units),
        }
    )
    quality = pd.DataFrame(
        {
            "unit_id": features["unit_id"],
            "quality_tier": ["SUA_strict"] * n_units,
        }
    )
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
        "max_clusters": 4,
        "min_units_per_candidate_cluster": 5,
        "min_cluster_fraction": 0.05,
        "minimum_silhouette": 0.90,
        "gmm_covariance_types": ["full", "diag"],
        "bootstrap_repeats": 3,
        "run_hdbscan": True,
        "random_seed": 5,
    }

    result = cluster_waveform_features_detailed(features, quality, config)
    summary = result.selection_summary.iloc[0]

    assert summary["outcome"] == "single_waveform_continuum"
    assert "n_features_bc_above_reference" in result.selection_summary.columns
    assert int(summary["n_features_bc_above_reference"]) == 0
    assert summary["bimodality_coefficient_reference"] == pytest.approx(5.0 / 9.0)
    assert summary["modality_diagnostics_gate_role"] == "report_only_never_gated"
    if not _diptest_is_installed():
        assert summary["modality_dip_test_status"] == "diptest_package_not_installed"
    # The null model's own feature set is the one described.
    assert len(result.feature_modality_diagnostics) == 3
    assert set(result.feature_modality_diagnostics["feature_set"]) == {"shape"}


def test_interpretation_contract_is_on_assignment_and_sensitivity_rows() -> None:
    """The anonymity caveat must reach a consumer who opens EITHER table, and
    must name the specific misreadings rather than gesturing at them."""
    features, quality, config = _mixed_modality_fixture()

    result = cluster_waveform_features_detailed(features, quality, config)

    for table_name, table in (
        ("assignments", result.assignments),
        ("sensitivity_assignments", result.sensitivity_assignments),
    ):
        assert len(table), f"{table_name} fixture produced no rows to check"
        for column in (
            "waveform_phenotype_interpretation",
            "waveform_phenotype_interpretation_short",
        ):
            assert column in table.columns, f"{column} missing from {table_name}"
            values = table[column].astype(str)
            assert values.map(lambda text: bool(text.strip())).all()
            assert values.nunique() == 1

        long_text = str(table["waveform_phenotype_interpretation"].iloc[0])
        short_text = str(table["waveform_phenotype_interpretation_short"].iloc[0])
        # Each named misreading, spelled out, on both tables.
        assert "fast-spiking (FS)" in long_text
        assert "regular-spiking (RS)" in long_text
        assert "excitatory" in long_text and "inhibitory" in long_text
        assert "transmitter identity" in long_text
        assert "intrinsic" in long_text
        assert "FS/RS" in short_text
        assert "transmitter identity" in short_text


def test_pca_basis_is_invariant_to_excluded_templates():
    from maxone_mea.celltypes import waveform_eligible_mask

    x = np.arange(40) - 12
    ids = ["a", "b", "c", "dup", "noise"]
    curves = {unit: -np.exp(-x**2 / width) for unit, width in zip(ids, [4, 9, 20, 16, 25])}
    combined = pool_waveform_tables([pd.DataFrame({
        "recording_id": "001", "unit_id": ids, "duplicate_candidate_exclude": [False] * 3 + [True, False],
        "quality_tier": ["SUA_strict"] * 4 + ["multi_unit_or_noise"],
    })])
    fit = set(combined.loc[waveform_eligible_mask(combined, {"exclude_duplicate_candidates": True}), "unit_id"])
    assert fit == {"001::a", "001::b", "001::c"}
    fits = []
    for variation in (0, 4):
        curves["dup"] = -np.exp(-(x - variation)**2 / (3 + variation))
        scores, diagnostics = refit_pooled_waveform_pca(combined, _template_table("001", ids, curves), fit_unit_ids=fit)
        assert diagnostics.n_pca_fit_units.eq(3).all()
        fits.append(scores.loc[scores.unit_id.isin(fit), ["waveform_pc1", "waveform_pc2"]].to_numpy())
    np.testing.assert_allclose(*fits)


def test_waveform_loro_matches_continuum_and_excludes_duplicates(tmp_path):
    from typer.testing import CliRunner
    from maxone_mea.cli import app
    from maxone_mea.clustering import PhenotypeScaler, standardize

    train = np.array([[1.], [2.], [3.]])
    scaler = PhenotypeScaler()
    np.testing.assert_allclose(scaler.fit_transform(train), standardize(train))
    np.testing.assert_allclose(scaler.transform([[10000.], [-10000.]]), [[8.], [-8.]])
    config = tmp_path / "config.yaml"
    config.write_text("waveform_clustering:\n  max_clusters: 1\n  exclude_duplicate_candidates: true\n"
                      "  feature_sets:\n    shape: [trough_to_peak_ms, half_width_ms]\n")
    args = ["cluster-waveforms-group", "--ignore-manual-curation", "--config", str(config),
            "--output-dir", str(tmp_path / "group")]
    for rec in ["001", "002"]:
        table = pd.DataFrame({"recording_id": rec, "unit_id": [str(i) for i in range(6)],
                              "quality_tier": "SUA_strict", "duplicate_candidate_exclude": [False]*5 + [True],
                              "trough_to_peak_ms": [.2, .3, .4, .5, .6, 99], "half_width_ms": [.1, .2, .1, .2, .3, 9]})
        path = tmp_path / f"{rec}.parquet"
        table.to_parquet(path)
        args.extend(["--waveform-table", str(path)])
    result = CliRunner().invoke(app, args, catch_exceptions=False)
    assert result.exit_code == 0, result.output
    held = pd.read_parquet(tmp_path / "group" / "leave_one_recording_out_waveform_assignments.parquet")
    assert len(held) == 10 and not held.cluster_unit_key.str.endswith("::5").any()
    assert set(held.leave_one_recording_out_waveform_cluster) == {"single_waveform_continuum"}
    assert held.leave_one_recording_out_waveform_cluster.equals(held.global_waveform_cluster)
