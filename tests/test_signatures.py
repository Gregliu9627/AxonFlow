from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from maxone_mea.cli import app
from maxone_mea.signatures import (
    build_phenotype_matrix,
    fit_disease_signature,
    score_external_signature,
    screen_reversible_features,
)


def _synthetic_signature_inputs(
    n_per_group: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    recording_rows = []
    event_rows = []
    feature_rows = []
    network_rows = []
    phases = ("baseline_vehicle", "drug_ketamine", "drug_candidate")
    event_offsets = {
        "baseline_vehicle": 0.0,
        "drug_ketamine": 1200.0,
        "drug_candidate": 2400.0,
    }
    for group, baseline_center in (("healthy", 2.0), ("depression", 6.0)):
        for subject_index in range(n_per_group):
            recording_id = f"{group}_{subject_index}"
            subject_id = f"{group}_subject_{subject_index}"
            recording_rows.append(
                {
                    "recording_id": recording_id,
                    "recording_path": f"/data/{recording_id}.h5",
                    "experimental_unit_id": f"slice_{recording_id}",
                    "subject_id": subject_id,
                    "group": group,
                }
            )
            subject_shift = rng.normal(0.0, 0.15)
            for phase in phases:
                if phase == "baseline_vehicle":
                    center = baseline_center
                elif phase == "drug_ketamine":
                    center = 2.1 if group == "depression" else 2.0
                else:
                    center = 5.2 if group == "depression" else 2.1
                event_id = f"{recording_id}_{phase}"
                start = event_offsets[phase]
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
                unit_rates = rng.normal(center + subject_shift, 0.10, size=6)
                for unit_id, firing_rate in enumerate(unit_rates):
                    feature_rows.append(
                        {
                            "recording_id": recording_id,
                            "event_id": event_id,
                            "condition": phase,
                            "unit_id": str(unit_id),
                            "n_spikes": int(max(0, round(firing_rate * 1200))),
                            "firing_rate_hz": firing_rate,
                            "isi_cv": 0.8 + 0.05 * firing_rate,
                            "cv2": 0.7 + 0.03 * firing_rate,
                            "burst_isi_fraction": 0.1 + 0.02 * firing_rate,
                            "valid_duration_s": 1200.0,
                        }
                    )
                network_rows.append(
                    {
                        "recording_id": recording_id,
                        "event_id": event_id,
                        "median_sttc": 0.05 + 0.02 * center + subject_shift / 20,
                        "network_bursts_per_min": 1.0 + center,
                        "valid_duration_s": 1200.0,
                    }
                )
    return (
        pd.DataFrame(recording_rows),
        pd.DataFrame(event_rows),
        pd.DataFrame(feature_rows),
        pd.DataFrame(network_rows),
    )


def _plan() -> dict:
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
            },
            {
                "label": "drug_candidate",
                "name": "candidate",
                "reference_signature": False,
            },
        ],
    }


def test_phenotype_matrix_aggregates_units_to_biological_replicates() -> None:
    recordings, events, unit_features, network = _synthetic_signature_inputs(4)
    waveform_classes = unit_features[
        ["recording_id", "unit_id"]
    ].drop_duplicates()
    waveform_classes["waveform_cluster"] = np.where(
        waveform_classes["unit_id"].astype(int) < 3,
        "waveform_narrow",
        "waveform_broad",
    )
    tables = build_phenotype_matrix(
        recordings,
        events,
        unit_features,
        network_summary=network,
        waveform_classes=waveform_classes,
        label_column="phase",
    )
    assert len(tables.recording_level) == 8 * 3
    assert len(tables.inference_unit_level) == 8 * 3
    assert tables.inference_unit_level["inference_unit_type"].eq(
        "experimental_unit_id"
    ).all()
    assert "sua_firing_rate_hz_median" in tables.inference_unit_level
    assert "network_median_sttc" in tables.inference_unit_level
    assert "sua_class_waveform_narrow_fraction" in tables.inference_unit_level
    assert np.allclose(
        tables.inference_unit_level["sua_class_waveform_narrow_fraction"],
        0.5,
    )
    catalog = tables.feature_catalog.set_index("feature")
    assert bool(catalog.loc["phenotype_valid_duration_s", "recommended_for_model"]) is False
    assert bool(catalog.loc["network_median_sttc", "recommended_for_model"]) is True


def test_reversal_screen_distinguishes_ketamine_from_weak_candidate() -> None:
    recordings, events, unit_features, network = _synthetic_signature_inputs(8)
    tables = build_phenotype_matrix(
        recordings,
        events,
        unit_features,
        network_summary=network,
        label_column="phase",
    )
    reversal = screen_reversible_features(
        tables.inference_unit_level,
        tables.feature_catalog,
        _plan(),
        {
            "minimum_inference_units_per_group": 4,
            "bootstrap_repeats": 50,
            "fdr_alpha": 0.10,
            "minimum_reversal_fraction": 0.50,
            "minimum_bootstrap_reversal_probability": 0.80,
            "random_seed": 9,
        },
    )
    firing = reversal.loc[
        reversal["feature"] == "sua_firing_rate_hz_median"
    ].set_index("intervention_label")
    assert bool(firing.loc["drug_ketamine", "direction_reversed"])
    assert firing.loc["drug_ketamine", "reversal_fraction"] > 0.8
    assert bool(firing.loc["drug_ketamine", "selected_reversible_feature"])
    assert firing.loc["drug_candidate", "reversal_fraction"] < 0.5
    assert not bool(
        firing.loc["drug_candidate", "selected_reversible_feature"]
    )


def test_single_class_group_folds_repaired_without_losing_subjects(monkeypatch):
    from sklearn.model_selection import StratifiedGroupKFold
    from maxone_mea.signatures import _subject_folds

    groups = np.repeat(np.arange(6), [5, 1, 1, 3, 1, 2])
    y = (groups >= 3).astype(int)
    a, b = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    monkeypatch.setattr(StratifiedGroupKFold, "split", lambda *args: iter([(a, b), (b, a)]))
    folds = _subject_folds(y, groups, 2, seed=13)
    np.testing.assert_array_equal(np.sort(np.concatenate([test for _, test in folds])), np.arange(len(y)))
    for train, test in folds:
        assert not set(groups[train]).intersection(groups[test])
        assert set(y[train]) == set(y[test]) == {0, 1}


def test_disease_axis_uses_grouped_cv_and_frozen_external_scoring() -> None:
    recordings, events, unit_features, network = _synthetic_signature_inputs(8)
    tables = build_phenotype_matrix(
        recordings,
        events,
        unit_features,
        network_summary=network,
        label_column="phase",
    )
    result = fit_disease_signature(
        tables.inference_unit_level,
        tables.feature_catalog,
        _plan(),
        {
            "minimum_training_units_per_group": 4,
            "feature_missing_fraction_max": 0.20,
            "outer_cv_folds": 4,
            "inner_cv_folds": 2,
            "c_values": [0.1, 1.0],
            "l1_ratios": [0.5],
            "auc_bootstrap_repeats": 30,
            "permutation_repeats": 3,
            "random_seed": 13,
            "off_axis_weight": 0.25,
        },
    )
    assert result.model_performance.loc[0, "roc_auc"] > 0.95
    assert result.model_artifact["external_validation_required"] is True
    assert result.cv_predictions["outer_fold"].nunique() == 4
    intervention = result.intervention_scores.set_index("intervention_label")
    assert (
        intervention.loc["drug_ketamine", "median_phenotypic_rescue_score"]
        > intervention.loc["drug_candidate", "median_phenotypic_rescue_score"]
    )

    external_scores, external_summary = score_external_signature(
        tables.inference_unit_level,
        result.model_artifact,
        intervention_plan=_plan(),
    )
    assert external_scores["model_application_scope"].eq(
        "frozen_external_application"
    ).all()
    assert not external_summary.empty
    with pytest.raises(ValueError, match="missing model features"):
        score_external_signature(
            tables.inference_unit_level.drop(
                columns=result.model_artifact["features"][0]
            ),
            result.model_artifact,
        )


def test_phenotype_matrix_auto_aggregates_sibling_slices_to_subject() -> None:
    recordings, events, unit_features, network = _synthetic_signature_inputs(4)
    duplicate_recording = recordings.iloc[[0]].copy()
    duplicate_recording["recording_id"] = "healthy_extra_slice"
    duplicate_recording["recording_path"] = "/data/healthy_extra_slice.h5"
    duplicate_recording["experimental_unit_id"] = "slice_healthy_extra"
    source_recording = str(recordings.iloc[0]["recording_id"])
    duplicate_events = events.loc[
        events["recording_id"] == source_recording
    ].copy()
    event_mapping = {}
    duplicate_events["recording_id"] = "healthy_extra_slice"
    for index, event_id in duplicate_events["event_id"].items():
        replacement = str(event_id).replace(
            source_recording, "healthy_extra_slice"
        )
        event_mapping[str(event_id)] = replacement
        duplicate_events.loc[index, "event_id"] = replacement
    duplicate_features = unit_features.loc[
        unit_features["recording_id"] == source_recording
    ].copy()
    duplicate_features["recording_id"] = "healthy_extra_slice"
    duplicate_features["event_id"] = duplicate_features["event_id"].map(
        event_mapping
    )
    duplicate_network = network.loc[
        network["recording_id"] == source_recording
    ].copy()
    duplicate_network["recording_id"] = "healthy_extra_slice"
    duplicate_network["event_id"] = duplicate_network["event_id"].map(
        event_mapping
    )
    tables = build_phenotype_matrix(
        pd.concat([recordings, duplicate_recording], ignore_index=True),
        pd.concat([events, duplicate_events], ignore_index=True),
        pd.concat([unit_features, duplicate_features], ignore_index=True),
        network_summary=pd.concat(
            [network, duplicate_network], ignore_index=True
        ),
        label_column="phase",
    )
    assert tables.inference_unit_level["inference_unit_type"].eq(
        "subject_id"
    ).all()
    assert (
        tables.inference_unit_level["inference_unit_id"].nunique()
        == recordings["subject_id"].nunique()
    )


def test_phenotype_signature_cli_writes_auditable_outputs(
    tmp_path: Path,
) -> None:
    recordings, events, unit_features, network = _synthetic_signature_inputs(6)
    recordings_path = tmp_path / "recordings.csv"
    events_path = tmp_path / "events.csv"
    features_path = tmp_path / "unit_features.parquet"
    network_path = tmp_path / "network.parquet"
    taxonomy_path = tmp_path / "taxonomy.parquet"
    lfp_path = tmp_path / "lfp.parquet"
    classes = unit_features[["recording_id", "unit_id"]].drop_duplicates()
    classes.assign(hier_leaf="W1").to_parquet(taxonomy_path)
    events[["recording_id", "event_id"]].assign(channel_id="1", delta_power=3.0,
                                                output_class="standard_lfp").to_parquet(lfp_path)
    plan_path = tmp_path / "signature_plan.yaml"
    config_path = tmp_path / "config.yaml"
    output_dir = tmp_path / "signature"
    recordings.to_csv(recordings_path, index=False)
    events.to_csv(events_path, index=False)
    unit_features.to_parquet(features_path, index=False)
    network.to_parquet(network_path, index=False)
    plan_path.write_text(yaml.safe_dump(_plan()), encoding="utf-8")
    default_config = (
        Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    )
    config_path.write_text(
        yaml.safe_dump(
            {
                "extends": str(default_config),
                "phenotype_signatures": {
                    "minimum_inference_units_per_group": 4,
                    "minimum_training_units_per_group": 4,
                    "bootstrap_repeats": 20,
                    "outer_cv_folds": 3,
                    "inner_cv_folds": 2,
                    "c_values": [0.1, 1.0],
                    "l1_ratios": [0.5],
                    "auc_bootstrap_repeats": 20,
                    "permutation_repeats": 2,
                },
            }
        ),
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        app,
        [
            "phenotype-signatures",
            "--recordings",
            str(recordings_path),
            "--events",
            str(events_path),
            "--features",
            str(features_path),
            "--network-summary",
            str(network_path),
            "--hierarchical-taxonomy-classes", str(taxonomy_path),
            "--lfp-band-power", str(lfp_path),
            "--signature-plan",
            str(plan_path),
            "--output-dir",
            str(output_dir),
            "--config",
            str(config_path),
        ],
    )
    if result.exit_code != 0:
        raise result.exception
    expected = {
        "phenotype_inference_unit_level.parquet",
        "phenotype_feature_catalog.parquet",
        "feature_reversal_statistics.parquet",
        "signature_cv_predictions.parquet",
        "signature_model_performance.parquet",
        "signature_model_coefficients.parquet",
        "sample_disease_scores.parquet",
        "compound_screen_scores.parquet",
        "disease_signature_model.json",
        "run_manifest.json",
    }
    assert not expected.difference(path.name for path in output_dir.iterdir())
    manifest = json.loads((output_dir / "run_manifest.json").read_text())
    assert {str(taxonomy_path), str(lfp_path)} <= manifest["input_fingerprints"].keys()
    catalog = pd.read_parquet(output_dir / "phenotype_feature_catalog.parquet")
    assert {"sua_hierarchical_taxonomy", "lfp"} <= set(catalog.source)
    artifact = json.loads(
        (output_dir / "disease_signature_model.json").read_text(
            encoding="utf-8"
        )
    )
    assert artifact["validation_scope"] == (
        "nested_subject_grouped_internal_cross_validation"
    )
    assert artifact["external_validation_required"] is True
