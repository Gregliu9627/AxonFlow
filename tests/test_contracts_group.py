from __future__ import annotations

import numpy as np
import pandas as pd

from maxone_mea.contracts import validate_analysis_contracts
from maxone_mea.group import summarize_experiment


def _contracts() -> tuple[pd.DataFrame, pd.DataFrame]:
    recordings = pd.DataFrame(
        {
            "recording_id": ["r1", "r2", "r3"],
            "recording_path": ["r1.json", "r2.json", "r3.json"],
            "experimental_unit_id": ["slice1", "slice1", "slice2"],
            "subject_id": ["animal1", "animal1", "animal2"],
            "group": ["treated", "treated", "treated"],
        }
    )
    rows = []
    for recording_id in recordings["recording_id"]:
        rows.extend(
            [
                {
                    "recording_id": recording_id,
                    "event_id": "e1",
                    "start_s": 0.0,
                    "stop_s": 10.0,
                    "condition": "vehicle",
                    "phase": "baseline",
                },
                {
                    "recording_id": recording_id,
                    "event_id": "e2",
                    "start_s": 10.0,
                    "stop_s": 20.0,
                    "condition": "compound",
                    "phase": "treatment",
                },
            ]
        )
    return recordings, pd.DataFrame(rows)


def test_contract_requires_nonoverlapping_events() -> None:
    recordings, events = _contracts()
    events.loc[events["event_id"] == "e2", "start_s"] = 9.0

    _, _, issues, report = validate_analysis_contracts(
        recordings, events, require_source_files=False
    )

    assert not report["valid"]
    assert issues["message"].str.contains("overlap").any()


def test_group_summary_uses_experimental_units_not_recordings() -> None:
    recordings, events = _contracts()
    feature_rows = []
    for recording_index, recording_id in enumerate(recordings["recording_id"], start=1):
        for event_id, multiplier in [("e1", 1.0), ("e2", 0.5)]:
            for unit_id, rate in [("u1", 2.0), ("u2", 0.0)]:
                value = recording_index * rate * multiplier
                feature_rows.append(
                    {
                        "recording_id": recording_id,
                        "event_id": event_id,
                        "unit_id": unit_id,
                        "n_spikes": int(value * 10),
                        "firing_rate_hz": value,
                        "valid_duration_s": 10.0,
                    }
                )

    tables = summarize_experiment(
        recordings,
        events,
        pd.DataFrame(feature_rows),
        contrasts=[{"name": "drug", "reference": "baseline", "comparison": "treatment"}],
        minimum_n_for_test=2,
    )

    unit_level = tables["experimental_unit_level"]
    assert unit_level["experimental_unit_id"].nunique() == 2
    descriptive = tables["group_descriptive"]
    selected = descriptive.loc[
        (descriptive["analysis_label"] == "baseline")
        & (descriptive["metric"] == "mean_unit_rate_hz")
    ]
    assert selected.iloc[0]["n_experimental_units"] == 2
    contrast = tables["paired_contrasts"]
    rate_contrast = contrast.loc[contrast["metric"] == "mean_unit_rate_hz"].iloc[0]
    assert rate_contrast["n_paired_experimental_units"] == 2
    assert rate_contrast["mean_paired_difference"] < 0
    assert np.isfinite(rate_contrast["wilcoxon_p"])
    diagnostics = tables["contrast_diagnostics"]
    assert (diagnostics["status"] == "ok").all()


def test_group_summary_accepts_matching_condition_in_unit_features() -> None:
    recordings, events, features = _minimal_experiment()
    condition_map = events.set_index(["recording_id", "event_id"])["condition"]
    features["condition"] = [
        condition_map.loc[(row.recording_id, row.event_id)]
        for row in features.itertuples(index=False)
    ]

    tables = summarize_experiment(recordings, events, features)

    assert "condition" in tables["recording_level"]
    assert set(tables["recording_level"]["condition"]) == {"vehicle", "compound"}


def _minimal_experiment() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    recordings, events = _contracts()
    feature_rows = []
    for recording_index, recording_id in enumerate(recordings["recording_id"], start=1):
        # e1 (baseline) and e2 (treatment) differ so paired differences are non-zero.
        for event_id, bump in (("e1", 0.0), ("e2", 1.0)):
            for unit_id in ("u1", "u2"):
                feature_rows.append(
                    {
                        "recording_id": recording_id,
                        "event_id": event_id,
                        "unit_id": unit_id,
                        "n_spikes": 10 * recording_index,
                        "firing_rate_hz": float(recording_index) + bump,
                        "valid_duration_s": 10.0,
                    }
                )
    return recordings, events, pd.DataFrame(feature_rows)


def test_group_summary_flags_unknown_contrast_labels() -> None:
    recordings, events, features = _minimal_experiment()

    tables = summarize_experiment(
        recordings,
        events,
        features,
        # "treatment" exists as a phase; "basline" is a typo that never occurs.
        contrasts=[{"name": "typo", "reference": "basline", "comparison": "treatment"}],
        minimum_n_for_test=2,
    )

    assert tables["paired_contrasts"].empty
    diagnostics = tables["contrast_diagnostics"]
    assert len(diagnostics) == 1
    row = diagnostics.iloc[0]
    assert row["status"] == "label_not_in_data"
    assert "basline" in row["detail"]


def test_group_summary_marks_underpowered_contrast() -> None:
    recordings, events, features = _minimal_experiment()

    tables = summarize_experiment(
        recordings,
        events,
        features,
        contrasts=[{"name": "drug", "reference": "baseline", "comparison": "treatment"}],
        minimum_n_for_test=2,
    )

    rate_contrast = tables["paired_contrasts"]
    rate_contrast = rate_contrast.loc[rate_contrast["metric"] == "mean_unit_rate_hz"].iloc[0]
    # Two experimental units can never reach a two-sided p < 0.05 by design.
    assert rate_contrast["n_paired_experimental_units"] == 2
    assert rate_contrast["min_achievable_two_sided_p"] == 0.5
    assert bool(rate_contrast["underpowered_by_design"]) is True


def test_group_summary_auto_aggregates_multiple_slices_to_subject() -> None:
    recordings, events, features = _minimal_experiment()
    # animal1 contributes slice1 and slice2; those slices must not become two N.
    recordings.loc[recordings["experimental_unit_id"] == "slice2", "subject_id"] = (
        "animal1"
    )

    tables = summarize_experiment(recordings, events, features)

    inference = tables["inference_unit_level"]
    assert set(inference["inference_unit_type"]) == {"subject_id"}
    assert inference["inference_unit_id"].nunique() == 1
    descriptive = tables["group_descriptive"]
    assert descriptive["n_inference_units"].max() == 1


def test_csv_identifiers_keep_leading_zeros(tmp_path):
    from maxone_mea.contracts import read_table
    path = tmp_path / "events.csv"
    path.write_text("recording_id,event_id,subject_id,start_s\n001,002,NA,1.5\n")
    assert read_table(path).iloc[0].tolist() == ["001", "002", "NA", 1.5]
