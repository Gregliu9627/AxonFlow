from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from maxone_mea.signatures import (
    _auc_bootstrap,
    _permute_labels_by_subject,
    _welch_test,
    build_phenotype_matrix,
    fit_disease_signature,
    score_external_signature,
    screen_reversible_features,
)


def _signature_inputs(
    n_per_group: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    phases = ("baseline_vehicle", "drug_ketamine")
    offsets = {"baseline_vehicle": 0.0, "drug_ketamine": 1200.0}
    recording_rows = []
    event_rows = []
    feature_rows = []
    for group, baseline_center in (("healthy", 2.0), ("depression", 6.0)):
        for subject_index in range(n_per_group):
            recording_id = f"{group}_{subject_index}"
            recording_rows.append(
                {
                    "recording_id": recording_id,
                    "recording_path": f"/data/{recording_id}.h5",
                    "experimental_unit_id": f"slice_{recording_id}",
                    "subject_id": f"{group}_subject_{subject_index}",
                    "group": group,
                }
            )
            subject_shift = rng.normal(0.0, 0.15)
            for phase in phases:
                center = (
                    baseline_center
                    if phase == "baseline_vehicle"
                    else 2.1
                    if group == "depression"
                    else 2.0
                )
                event_id = f"{recording_id}_{phase}"
                start = offsets[phase]
                event_rows.append(
                    {
                        "recording_id": recording_id,
                        "event_id": event_id,
                        "start_s": start,
                        "stop_s": start + 1200.0,
                        "condition": phase,
                        "phase": phase,
                    }
                )
                for unit_id in range(4):
                    firing_rate = float(
                        rng.normal(center + subject_shift, 0.10)
                    )
                    feature_rows.append(
                        {
                            "recording_id": recording_id,
                            "event_id": event_id,
                            "unit_id": str(unit_id),
                            "n_spikes": int(max(0, round(firing_rate * 1200))),
                            "firing_rate_hz": firing_rate,
                            "isi_cv": 0.8 + 0.05 * firing_rate,
                            "cv2": 0.7 + 0.03 * firing_rate,
                            "burst_isi_fraction": 0.1 + 0.02 * firing_rate,
                            "valid_duration_s": 1200.0,
                        }
                    )
    return (
        pd.DataFrame(recording_rows),
        pd.DataFrame(event_rows),
        pd.DataFrame(feature_rows),
    )


def _signature_plan() -> dict:
    return {
        "label_column": "phase",
        "healthy_group": "healthy",
        "disease_group": "depression",
        "baseline_label": "baseline_vehicle",
        "interventions": [
            {
                "label": "drug_ketamine",
                "name": "ketamine",
                "reference_signature": True,
            }
        ],
    }


def _mua_table(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, event in events.iterrows():
        for channel_id in ("c0", "c1"):
            rows.append(
                {
                    "recording_id": event["recording_id"],
                    "event_id": event["event_id"],
                    "channel_id": channel_id,
                    "n_spikes": 10,
                    "firing_rate_hz": 1.0,
                }
            )
    return pd.DataFrame(rows)


def _lfp_table(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, event in events.iterrows():
        for channel_id in ("c0", "c1"):
            rows.append(
                {
                    "recording_id": event["recording_id"],
                    "event_id": event["event_id"],
                    "channel_id": channel_id,
                    "delta_power": 1.0,
                    "delta_relative": 0.5,
                }
            )
    return pd.DataFrame(rows)


def test_welch_test_on_two_constant_groups_is_undefined_not_zero() -> None:
    left = np.zeros(4)
    right = np.ones(4)

    # A t statistic with zero within-group variance is undefined; returning 0.0
    # would clear every FDR threshold unconditionally.
    assert np.isnan(_welch_test(left, right))
    # Identical constant groups are honest evidence of no difference.
    assert _welch_test(left, left.copy()) == 1.0
    # The ordinary path is untouched.
    ordinary = _welch_test(
        np.array([1.0, 2.0, 3.0, 4.0]), np.array([5.0, 6.0, 7.0, 8.0])
    )
    assert 0.0 < ordinary < 0.05


def test_permutation_keeps_labels_constant_within_subject() -> None:
    subjects = np.array(["s1", "s1", "s2", "s2", "s3", "s4"])
    y = np.array([0, 0, 0, 0, 1, 1])
    rng = np.random.default_rng(0)
    seen = set()

    for _ in range(50):
        shuffled = _permute_labels_by_subject(y, subjects, rng)
        subject_labels = []
        for subject in np.unique(subjects):
            rows = subjects == subject
            labels = np.unique(shuffled[rows])
            assert len(labels) == 1, "a subject must not carry two labels"
            subject_labels.append(int(labels[0]))
        # Subject-level class balance is what the design fixes; row counts
        # follow whichever subjects received which label.
        assert sorted(subject_labels) == [0, 0, 1, 1]
        seen.add(tuple(subject_labels))

    assert len(seen) > 1, "the permutation must actually reassign labels"


def test_permutation_rejects_subjects_with_mixed_labels() -> None:
    subjects = np.array(["s1", "s1"])
    y = np.array([0, 1])

    with pytest.raises(ValueError, match="multiple class labels"):
        _permute_labels_by_subject(y, subjects, np.random.default_rng(0))


def test_auc_bootstrap_resamples_whole_subjects() -> None:
    # Four subjects per class, two near-identical slices each. A row-wise
    # bootstrap treats the sixteen correlated rows as independent evidence and
    # reports a narrower interval than the eight-subject design can support.
    subjects = np.array(
        ["h1", "h1", "h2", "h2", "h3", "h3", "h4", "h4"]
        + ["d1", "d1", "d2", "d2", "d3", "d3", "d4", "d4"]
    )
    truth = np.array([0] * 8 + [1] * 8)
    probability = np.array(
        [0.150, 0.155, 0.350, 0.355, 0.550, 0.555, 0.750, 0.755]
        + [0.250, 0.255, 0.450, 0.455, 0.650, 0.655, 0.850, 0.855]
    )

    cluster_low, cluster_high = _auc_bootstrap(
        truth, probability, repeats=1000, random_seed=0, groups=subjects
    )
    row_low, row_high = _auc_bootstrap(
        truth, probability, repeats=1000, random_seed=0
    )

    assert cluster_high - cluster_low > row_high - row_low
    assert 0.0 <= cluster_low <= cluster_high <= 1.0


def test_auc_bootstrap_without_groups_treats_each_row_as_its_own_cluster() -> None:
    truth = np.array([0, 0, 0, 1, 1, 1])
    probability = np.array([0.2, 0.4, 0.6, 0.5, 0.7, 0.9])

    assert _auc_bootstrap(truth, probability, repeats=200, random_seed=3) == (
        _auc_bootstrap(
            truth,
            probability,
            repeats=200,
            random_seed=3,
            groups=np.arange(len(truth)),
        )
    )


def test_phenotype_matrix_rejects_unit_grid_missing_zero_firing_rows() -> None:
    recordings, events, unit_features = _signature_inputs(2)

    # The complete grid passes.
    build_phenotype_matrix(recordings, events, unit_features, label_column="phase")

    # An "active units only" export drops one unit's zero-firing row for one
    # event; that must be rejected instead of silently biasing rate features.
    victim = unit_features.index[
        (unit_features["recording_id"] == "healthy_0")
        & (unit_features["unit_id"] == "0")
        & (unit_features["event_id"] == "healthy_0_drug_ketamine")
    ]
    pruned = unit_features.drop(index=victim).reset_index(drop=True)
    with pytest.raises(ValueError, match="zero-firing rows must be explicit"):
        build_phenotype_matrix(recordings, events, pruned, label_column="phase")


def test_phenotype_matrix_rejects_mua_grid_missing_zero_rows() -> None:
    recordings, events, unit_features = _signature_inputs(2)
    mua = _mua_table(events)

    tables = build_phenotype_matrix(
        recordings, events, unit_features, mua_rates=mua, label_column="phase"
    )
    assert "mua_firing_rate_hz_mean" in tables.recording_level

    with pytest.raises(ValueError, match="zero-firing rows must be explicit"):
        build_phenotype_matrix(
            recordings,
            events,
            unit_features,
            mua_rates=mua.iloc[1:].reset_index(drop=True),
            label_column="phase",
        )


def test_lfp_residual_audit_tables_cannot_enter_phenotype_features() -> None:
    recordings, events, unit_features = _signature_inputs(2)
    lfp = _lfp_table(events)

    # A table without output_class cannot prove it is not 300 Hz-HPF residual
    # audit output; the column is the sole in-data safeguard, so its absence
    # is refused instead of silently passing.
    with pytest.raises(ValueError, match="regenerate the table"):
        build_phenotype_matrix(
            recordings,
            events,
            unit_features,
            lfp_band_power=lfp,
            label_column="phase",
        )

    # Tables declared standard_lfp on every row pass.
    declared = lfp.assign(output_class="standard_lfp")
    tables = build_phenotype_matrix(
        recordings,
        events,
        unit_features,
        lfp_band_power=declared,
        label_column="phase",
    )
    assert "lfp_delta_power_mean" in tables.recording_level

    # A single 300 Hz-HPF residual audit row poisons the whole table.
    residual = lfp.assign(output_class="standard_lfp")
    residual.loc[residual.index[0], "output_class"] = "300hz_hpf_residual"
    with pytest.raises(ValueError, match="must not enter"):
        build_phenotype_matrix(
            recordings,
            events,
            unit_features,
            lfp_band_power=residual,
            label_column="phase",
        )


def _reversal_inputs(
    healthy_baseline: list[float],
    disease_paired_baseline: list[float],
    disease_after: list[float],
    extra_disease_baseline: list[float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows = []
    for index, value in enumerate(healthy_baseline):
        rows.append(
            {
                "inference_unit_id": f"h{index}",
                "subject_id": f"h{index}",
                "group": "healthy",
                "analysis_label": "baseline",
                "f": value,
            }
        )
    for index, (before, after) in enumerate(
        zip(disease_paired_baseline, disease_after, strict=True)
    ):
        for analysis_label, value in (("baseline", before), ("drug", after)):
            rows.append(
                {
                    "inference_unit_id": f"d{index}",
                    "subject_id": f"d{index}",
                    "group": "disease",
                    "analysis_label": analysis_label,
                    "f": value,
                }
            )
    for index, value in enumerate(extra_disease_baseline or []):
        rows.append(
            {
                "inference_unit_id": f"x{index}",
                "subject_id": f"x{index}",
                "group": "disease",
                "analysis_label": "baseline",
                "f": value,
            }
        )
    catalog = pd.DataFrame({"feature": ["f"], "recommended_for_model": [True]})
    plan = {
        "healthy_group": "healthy",
        "disease_group": "disease",
        "baseline_label": "baseline",
        "interventions": ["drug"],
        "features": ["f"],
    }
    return pd.DataFrame(rows), catalog, plan


def test_reversal_fraction_uses_the_paired_bootstrap_subset() -> None:
    healthy = [0.0, 0.1, -0.1, 0.05]
    paired_before = [10.0, 10.2, 9.8, 10.1]
    paired_after = [5.0, 5.1, 4.9, 5.05]
    unpaired = [1000.0, 1001.0, 999.0, 1000.5]
    phenotype, catalog, plan = _reversal_inputs(
        healthy, paired_before, paired_after, unpaired
    )

    result = screen_reversible_features(
        phenotype, catalog, plan, {"bootstrap_repeats": 400, "random_seed": 0}
    )
    row = result.iloc[0]
    healthy_mean = float(np.mean(healthy))
    paired_effect = float(np.mean(paired_before)) - healthy_mean
    expected = 1.0 - abs(float(np.mean(paired_after)) - healthy_mean) / abs(
        paired_effect
    )
    all_effect = float(np.mean(paired_before + unpaired)) - healthy_mean

    assert row["disease_effect"] == pytest.approx(paired_effect)
    assert row["disease_effect_all_baseline"] == pytest.approx(all_effect)
    assert row["reversal_fraction"] == pytest.approx(expected, abs=1e-9)
    # Set consistency: the point estimate sits inside its own bootstrap CI.
    assert (
        row["bootstrap_reversal_fraction_ci_low"]
        <= row["reversal_fraction"]
        <= row["bootstrap_reversal_fraction_ci_high"]
    )
    # The old mixed-set estimate (all-baseline denominator, paired numerator)
    # falls outside that interval on this construction.
    mixed = 1.0 - abs(float(np.mean(paired_after)) - healthy_mean) / abs(all_effect)
    assert not (
        row["bootstrap_reversal_fraction_ci_low"]
        <= mixed
        <= row["bootstrap_reversal_fraction_ci_high"]
    )


def test_reversal_bootstrap_ci_is_clipped_like_the_point_estimate() -> None:
    phenotype, catalog, plan = _reversal_inputs(
        [0.0, 0.02, -0.02, 0.01],
        [1.0, 1.02, 0.98, 1.01],
        [10.0, 10.1, 9.9, 10.05],
    )

    result = screen_reversible_features(
        phenotype, catalog, plan, {"bootstrap_repeats": 200, "random_seed": 1}
    )
    row = result.iloc[0]

    assert row["reversal_fraction"] < -1.0
    assert row["reversal_fraction_clipped"] == -1.0
    assert row["bootstrap_reversal_fraction_ci_low"] < -1.0
    assert row["bootstrap_reversal_fraction_ci_low_clipped"] == -1.0
    assert (
        -1.0
        <= row["bootstrap_reversal_fraction_ci_low_clipped"]
        <= row["bootstrap_reversal_fraction_ci_high_clipped"]
        <= 1.0
    )


def test_reversal_near_zero_denominator_reports_nan_and_flag() -> None:
    phenotype, catalog, plan = _reversal_inputs(
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        [5.0, 5.0, 5.0, 5.0],
    )

    result = screen_reversible_features(
        phenotype, catalog, plan, {"bootstrap_repeats": 50, "random_seed": 2}
    )
    row = result.iloc[0]

    assert bool(row["reversal_fraction_denominator_near_zero"])
    assert np.isnan(row["reversal_fraction"])
    assert np.isnan(row["reversal_fraction_clipped"])
    assert not bool(row["selected_reversible_feature"])


def test_bootstrap_reversal_ci_excludes_near_zero_denominator_replicates() -> None:
    # The healthy baseline is exactly constant and three of four paired
    # disease baselines equal it, so a resample drawing only those three
    # values has a resampled disease effect of exactly zero. Without the
    # point-estimate guard those replicates divide by ~eps and contribute
    # astronomically large values to the percentile CI.
    phenotype, catalog, plan = _reversal_inputs(
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 3.0],
        [0.5, 0.5, 0.5, 0.5],
    )

    result = screen_reversible_features(
        phenotype, catalog, plan, {"bootstrap_repeats": 200, "random_seed": 0}
    )
    row = result.iloc[0]

    # (3/4)^4 of replicates resample only the shared value; a solid count
    # must be excluded rather than exploding the interval.
    assert row["bootstrap_reversal_excluded_replicates"] > 0
    assert row["bootstrap_reversal_excluded_replicates"] < 200
    assert np.isfinite(row["bootstrap_reversal_fraction_ci_low"])
    assert np.isfinite(row["bootstrap_reversal_fraction_ci_high"])
    # Un-guarded replicates would put the lower bound near -1e15.
    assert row["bootstrap_reversal_fraction_ci_low"] > -1e6
    assert (
        row["bootstrap_reversal_fraction_ci_low"]
        <= row["bootstrap_reversal_fraction_ci_high"]
    )


def test_bootstrap_reversal_ci_without_zero_straddle_excludes_nothing() -> None:
    phenotype, catalog, plan = _reversal_inputs(
        [0.0, 0.1, -0.1, 0.05],
        [10.0, 10.2, 9.8, 10.1],
        [5.0, 5.1, 4.9, 5.05],
    )

    result = screen_reversible_features(
        phenotype, catalog, plan, {"bootstrap_repeats": 200, "random_seed": 0}
    )

    assert result.iloc[0]["bootstrap_reversal_excluded_replicates"] == 0


def test_tost_equivalence_alpha_is_configurable_and_recorded() -> None:
    phenotype, catalog, plan = _reversal_inputs(
        [0.0, 0.1, -0.1, 0.05],
        [1.0, 1.1, 0.9, 1.05],
        [0.3, 0.35, 0.25, 0.32],
    )
    base_config = {"bootstrap_repeats": 50, "random_seed": 0}

    default = screen_reversible_features(phenotype, catalog, plan, base_config)
    row = default.iloc[0]
    assert row["equivalence_tost_alpha"] == 0.05
    p_value = float(row["equivalence_tost_p"])
    assert 0.0 < p_value < 1.0

    # The same data flips the equivalence verdict when alpha crosses the
    # observed p value, proving the threshold is no longer hardcoded.
    above = screen_reversible_features(
        phenotype,
        catalog,
        plan,
        {**base_config, "tost_alpha": float(np.nextafter(p_value, 1.0))},
    )
    below = screen_reversible_features(
        phenotype, catalog, plan, {**base_config, "tost_alpha": p_value}
    )
    assert bool(above.iloc[0]["equivalent_to_healthy_within_margin"])
    assert not bool(below.iloc[0]["equivalent_to_healthy_within_margin"])
    assert above.iloc[0]["equivalence_tost_alpha"] == pytest.approx(
        float(np.nextafter(p_value, 1.0))
    )


def test_within_disease_drug_effect_gate_defaults_off_and_can_be_required() -> None:
    # Strong, consistent reversal in four pairs: every other criterion
    # passes, but the exact two-sided Wilcoxon with n=4 pairs bottoms out at
    # p = 0.125 > fdr_alpha = 0.10, so the drug-effect criterion fails.
    phenotype, catalog, plan = _reversal_inputs(
        [0.0, 0.1, -0.1, 0.05],
        [10.0, 10.2, 9.8, 10.1],
        [2.0, 2.1, 1.9, 2.05],
    )
    base_config = {
        "bootstrap_repeats": 200,
        "random_seed": 0,
        "require_disease_specificity": False,
    }

    default = screen_reversible_features(phenotype, catalog, plan, base_config)
    row = default.iloc[0]
    assert not bool(row["within_disease_drug_effect_significant"])
    # Default preserves current behavior: bootstrap direction alone selects.
    assert bool(row["selected_reversible_feature"])

    gated = screen_reversible_features(
        phenotype,
        catalog,
        plan,
        {**base_config, "require_within_disease_drug_effect": True},
    )
    gated_row = gated.iloc[0]
    assert not bool(gated_row["within_disease_drug_effect_significant"])
    assert not bool(gated_row["selected_reversible_feature"])


def _axis_inputs(
    seed: int, n_noise: int = 8
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """High-dimensional, weakly separable phenotype that overfits in-sample."""
    rng = np.random.default_rng(seed)
    rows = []
    for group in ("healthy", "disease"):
        for index in range(8):
            unit = f"{group}_{index}"
            row = {
                "inference_unit_id": unit,
                "subject_id": unit,
                "group": group,
                "analysis_label": "baseline",
                "signal_a": rng.normal(
                    0.0 if group == "healthy" else 0.9, 1.0
                ),
                "signal_b": rng.normal(
                    0.0 if group == "healthy" else 0.9, 1.0
                ),
            }
            for noise_index in range(n_noise):
                row[f"noise_{noise_index}"] = rng.normal(0.0, 1.0)
            rows.append(row)
            if group == "disease":
                drug = dict(row)
                drug["analysis_label"] = "drug"
                drug["signal_a"] = rng.normal(0.2, 1.0)
                drug["signal_b"] = rng.normal(0.2, 1.0)
                for noise_index in range(n_noise):
                    drug[f"noise_{noise_index}"] = rng.normal(0.0, 1.0)
                rows.append(drug)
    features = ["signal_a", "signal_b"] + [
        f"noise_{noise_index}" for noise_index in range(n_noise)
    ]
    catalog = pd.DataFrame(
        {
            "feature": features,
            "recommended_for_model": [True] * len(features),
            "role": ["biological_endpoint"] * len(features),
        }
    )
    plan = {
        "healthy_group": "healthy",
        "disease_group": "disease",
        "baseline_label": "baseline",
        "interventions": ["drug"],
    }
    return pd.DataFrame(rows), catalog, plan


_AXIS_CONFIG = {
    "minimum_training_units_per_group": 4,
    "outer_cv_folds": 4,
    "inner_cv_folds": 2,
    "c_values": [1000.0],
    "l1_ratios": [0.1],
    "auc_bootstrap_repeats": 10,
    "permutation_repeats": 0,
    "random_seed": 5,
}


def test_rescue_anchors_are_out_of_fold_not_insample() -> None:
    phenotype, catalog, plan = _axis_inputs(1)

    result = fit_disease_signature(phenotype, catalog, plan, _AXIS_CONFIG)
    artifact = result.model_artifact
    predictions = result.cv_predictions

    oof_healthy = float(
        predictions.loc[
            predictions["truth_disease"] == 0, "oof_disease_probability"
        ].median()
    )
    oof_disease = float(
        predictions.loc[
            predictions["truth_disease"] == 1, "oof_disease_probability"
        ].median()
    )
    # The operative anchors are the out-of-fold medians the CV already
    # computed, not the refit model's in-sample predictions.
    assert artifact["healthy_baseline_probability_median"] == pytest.approx(
        oof_healthy
    )
    assert artifact["disease_baseline_probability_median"] == pytest.approx(
        oof_disease
    )
    assert (
        artifact["baseline_probability_median_source"]
        == "out_of_fold_cross_validation"
    )
    assert artifact["rescue_anchors_degenerate"] is False

    # The weakly regularized refit is overfit: in-sample medians sit near
    # 0/1 while the honest out-of-fold medians do not.
    insample_healthy = artifact["healthy_baseline_probability_median_insample"]
    insample_disease = artifact["disease_baseline_probability_median_insample"]
    assert insample_healthy < 0.05
    assert insample_disease > 0.95
    assert oof_healthy > insample_healthy
    assert oof_disease < insample_disease
    assert (insample_disease - insample_healthy) > (
        oof_disease - oof_healthy
    ) + 0.10

    # The rescue score therefore changes: it uses the OOF denominator.
    scored = result.sample_scores
    finite = scored.loc[np.isfinite(scored["phenotypic_rescue_score"])]
    assert len(finite)
    row = finite.iloc[0]
    probability = float(row["disease_probability"])
    expected = (oof_disease - probability) / (oof_disease - oof_healthy)
    insample_version = (insample_disease - probability) / (
        insample_disease - insample_healthy
    )
    assert row["phenotypic_rescue_score"] == pytest.approx(expected)
    assert row["phenotypic_rescue_score"] != pytest.approx(insample_version)
    assert not bool(row["rescue_anchors_degenerate"])


def test_degenerate_oof_anchors_yield_nan_rescue_with_flag() -> None:
    # Pure chance-level OOF ordering: with this seed the OOF disease median
    # falls below the OOF healthy median even though the in-sample refit
    # separates almost perfectly, so rescue is undefined.
    phenotype, catalog, plan = _axis_inputs(4)

    result = fit_disease_signature(phenotype, catalog, plan, _AXIS_CONFIG)
    artifact = result.model_artifact

    assert (
        artifact["disease_baseline_probability_median"]
        <= artifact["healthy_baseline_probability_median"]
    )
    assert artifact["rescue_anchors_degenerate"] is True
    assert result.sample_scores["phenotypic_rescue_score"].isna().all()
    assert result.sample_scores["rescue_anchors_degenerate"].all()


def _frozen_artifact(healthy_median: float, disease_median: float) -> dict:
    return {
        "validation_scope": "frozen_test_artifact",
        "features": ["f"],
        "imputer_medians": [0.0],
        "scaler_center": [0.0],
        "scaler_scale": [1.0],
        "coefficients": [1.0],
        "intercept": 0.0,
        "healthy_centroid_transformed": [0.0],
        "healthy_baseline_probability_median": healthy_median,
        "disease_baseline_probability_median": disease_median,
    }


def test_frozen_external_scoring_uses_artifact_anchors_and_degenerate_guard() -> None:
    phenotype = pd.DataFrame(
        {
            "inference_unit_id": ["u0", "u1"],
            "subject_id": ["s0", "s1"],
            "group": ["disease", "disease"],
            "analysis_label": ["drug", "drug"],
            "f": [0.0, 1.0],
        }
    )

    scored, _ = score_external_signature(
        phenotype, _frozen_artifact(0.2, 0.8)
    )
    expected = (0.8 - scored["disease_probability"]) / (0.8 - 0.2)
    assert scored["phenotypic_rescue_score"].to_numpy() == pytest.approx(
        expected.to_numpy()
    )
    assert not scored["rescue_anchors_degenerate"].any()

    # Disease median at or below the healthy median: rescue is undefined and
    # must never be emitted with a flipped sign.
    degenerate, _ = score_external_signature(
        phenotype, _frozen_artifact(0.6, 0.4)
    )
    assert degenerate["phenotypic_rescue_score"].isna().all()
    assert degenerate["rescue_anchors_degenerate"].all()

    # An artifact that declares its anchors degenerate is honored even if the
    # stored medians happen to be ordered.
    flagged_artifact = _frozen_artifact(0.2, 0.8)
    flagged_artifact["rescue_anchors_degenerate"] = True
    flagged, _ = score_external_signature(phenotype, flagged_artifact)
    assert flagged["phenotypic_rescue_score"].isna().all()


def test_cv_feature_eligibility_is_rederived_per_outer_training_fold() -> None:
    phenotype, catalog, plan = _axis_inputs(1, n_noise=2)
    # A feature that is constant except on one healthy subject's baseline
    # row: the full-data filter keeps it, but the one outer fold holding
    # that subject out sees a constant training column and must drop it.
    phenotype["spike"] = 0.0
    phenotype.loc[
        (phenotype["inference_unit_id"] == "healthy_0")
        & (phenotype["analysis_label"] == "baseline"),
        "spike",
    ] = 5.0
    catalog = pd.concat(
        [
            catalog,
            pd.DataFrame(
                {
                    "feature": ["spike"],
                    "recommended_for_model": [True],
                    "role": ["biological_endpoint"],
                }
            ),
        ],
        ignore_index=True,
    )

    result = fit_disease_signature(phenotype, catalog, plan, _AXIS_CONFIG)
    artifact = result.model_artifact

    # The final frozen model legitimately filters on all baseline rows.
    assert "spike" in artifact["features"]
    assert artifact["final_model_feature_eligibility_filter"] == (
        "full_baseline_data"
    )
    # Each outer fold re-derived eligibility from its own TRAIN rows:
    # exactly the fold testing healthy_0 lacks the spike feature.
    fold_lists = artifact["outer_fold_features"]
    assert len(fold_lists) == _AXIS_CONFIG["outer_cv_folds"]
    without_spike = [
        fold for fold in fold_lists if "spike" not in fold
    ]
    assert len(without_spike) == 1
    assert all(
        "signal_a" in fold and "signal_b" in fold for fold in fold_lists
    )
    assert artifact["cv_feature_eligibility_filter"] == "outer_train_fold_only"
    performance = result.model_performance.iloc[0]
    assert performance["cv_feature_eligibility_filter"] == (
        "outer_train_fold_only"
    )


def test_disease_signature_smoke_with_nested_tuning_permutations() -> None:
    recordings, events, unit_features = _signature_inputs(8)
    tables = build_phenotype_matrix(
        recordings, events, unit_features, label_column="phase"
    )

    result = fit_disease_signature(
        tables.inference_unit_level,
        tables.feature_catalog,
        _signature_plan(),
        {
            "minimum_training_units_per_group": 4,
            "outer_cv_folds": 3,
            "inner_cv_folds": 2,
            "c_values": [0.1, 1.0],
            "l1_ratios": [0.5],
            "auc_bootstrap_repeats": 20,
            "permutation_repeats": 3,
            "random_seed": 13,
        },
    )

    performance = result.model_performance.iloc[0]
    assert performance["permutation_repeats"] == 3
    assert 0.0 < performance["permutation_p"] <= 1.0
    # The null distribution replays nested tuning, and the outputs say so.
    assert bool(performance["permutation_null_replays_nested_tuning"])
    assert (
        result.model_artifact["permutation_null_replays_nested_tuning"] is True
    )


def test_taxonomy_has_baseline_descriptive_features_and_excludes_withheld_leaves():
    recordings, events, features = _signature_inputs(2)
    taxonomy = features[["recording_id", "unit_id"]].drop_duplicates().copy()
    taxonomy["hier_leaf"] = taxonomy.unit_id.map({"0": "W1-A1", "1": "W1-A1", "2": "W2", "3": "W2-activity_invalid"})
    tables = build_phenotype_matrix(recordings, events, features, hierarchical_taxonomy_classes=taxonomy)
    rows = tables.recording_level
    assert rows.sua_hierarchical_taxonomy_assignment_coverage.eq(.75).all()
    assert rows.sua_hierarchical_taxonomy_w1_a1_fraction.eq(.5).all()
    catalog = tables.feature_catalog.query("source == 'sua_hierarchical_taxonomy'")
    assert len(catalog) and catalog.phase_scope.eq("declared_baseline_only").all()
    assert not catalog.recommended_for_model.any()
