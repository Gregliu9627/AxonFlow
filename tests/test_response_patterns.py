from __future__ import annotations

import pandas as pd
import pytest

from maxone_mea.response_patterns import (
    activity_pattern_sensitivity,
    classify_activity_patterns,
)


def _tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    events = pd.DataFrame(
        {
            "event_id": ["b", "t", "r"],
            "phase": ["baseline", "treatment", "recovery"],
        }
    )
    rates = {
        "recovered": [10.0, 2.0, 9.0],
        "persistent": [10.0, 2.0, 3.0],
        "silent": [0.0, 10.0, 8.0],
    }
    rows = []
    for unit_id, unit_rates in rates.items():
        for event_id, rate in zip(events["event_id"], unit_rates, strict=True):
            rows.append(
                {
                    "unit_id": unit_id,
                    "event_id": event_id,
                    "n_spikes": int(rate * 100),
                    "valid_duration_s": 100.0,
                    "firing_rate_hz": rate,
                }
            )
    assignments = pd.DataFrame(
        {
            "unit_id": list(rates),
            "waveform_cluster": "waveform_class_0",
            "cluster_label": "Waveform class 0",
            "quality_tier": "SUA_strict",
        }
    )
    return pd.DataFrame(rows), assignments, events


def _config() -> dict:
    return {
        "rate_floor_hz": 0.001,
        "response_threshold_abs_log2fc": 0.5,
        "recovery_tolerance_abs_log2fc": 0.5,
        "baseline_silent_spike_max": 4,
        "minimum_total_phase_spikes": 15,
        "require_credible_direction": True,
        "credible_interval_level": 0.95,
        "sensitivity_rate_floors_hz": [0.0001, 0.001],
        "sensitivity_thresholds_abs_log2fc": [0.5, 1.0],
    }


def test_recovery_is_defined_against_baseline() -> None:
    features, assignments, events = _tables()
    result = classify_activity_patterns(
        features,
        assignments,
        events,
        baseline_phase="baseline",
        treatment_phase="treatment",
        recovery_phase="recovery",
        config=_config(),
    ).set_index("unit_id")

    assert (
        result.loc["recovered", "activity_pattern"]
        == "treatment_suppressed_recovered"
    )
    assert (
        result.loc["persistent", "activity_pattern"]
        == "treatment_suppressed_persistent"
    )
    assert (
        result.loc["silent", "activity_pattern"]
        == "baseline_silent_treatment_recruited"
    )


def test_activity_pattern_sensitivity_writes_full_grid() -> None:
    features, assignments, events = _tables()
    result = activity_pattern_sensitivity(
        features,
        assignments,
        events,
        baseline_phase="baseline",
        treatment_phase="treatment",
        recovery_phase="recovery",
        config=_config(),
    )

    assert len(result) == 3 * 2 * 2
    assert result["sensitivity_threshold_abs_log2fc"].nunique() == 2
    assert result["sensitivity_rate_floor_hz"].nunique() == 2


def test_multi_recording_tables_key_on_recording_id() -> None:
    """Regression: bare unit_id keys silently pooled different neurons that
    share a unit_id across recordings. With recording_id present in both
    tables it must join every key and be carried through the output."""
    events = pd.DataFrame(
        {
            "event_id": ["b", "t", "r"],
            "phase": ["baseline", "treatment", "recovery"],
        }
    )
    rates = {
        "r1": [10.0, 2.0, 9.0],  # -> treatment_suppressed_recovered
        "r2": [10.0, 2.0, 3.0],  # -> treatment_suppressed_persistent
    }
    rows = []
    for recording_id, unit_rates in rates.items():
        for event_id, rate in zip(events["event_id"], unit_rates, strict=True):
            rows.append(
                {
                    "recording_id": recording_id,
                    "unit_id": "u1",
                    "event_id": event_id,
                    "n_spikes": int(rate * 100),
                    "valid_duration_s": 100.0,
                    "firing_rate_hz": rate,
                }
            )
    features = pd.DataFrame(rows)
    assignments = pd.DataFrame(
        {
            "recording_id": ["r1", "r2"],
            "unit_id": "u1",
            "waveform_cluster": "waveform_class_0",
            "cluster_label": "Waveform class 0",
            "quality_tier": "SUA_strict",
        }
    )
    result = classify_activity_patterns(
        features,
        assignments,
        events,
        baseline_phase="baseline",
        treatment_phase="treatment",
        recovery_phase="recovery",
        config=_config(),
    ).set_index(["recording_id", "unit_id"])
    assert (
        result.loc[("r1", "u1"), "activity_pattern"]
        == "treatment_suppressed_recovered"
    )
    assert (
        result.loc[("r2", "u1"), "activity_pattern"]
        == "treatment_suppressed_persistent"
    )

    # Multi-recording features with an assignments table lacking recording_id
    # cannot be disambiguated and must fail loudly.
    with pytest.raises(ValueError, match="recording_id"):
        classify_activity_patterns(
            features,
            assignments.drop(columns="recording_id"),
            events,
            baseline_phase="baseline",
            treatment_phase="treatment",
            recovery_phase="recovery",
            config=_config(),
        )


def test_single_recording_results_are_unchanged_plus_recording_id() -> None:
    features, assignments, events = _tables()
    baseline = classify_activity_patterns(
        features,
        assignments,
        events,
        baseline_phase="baseline",
        treatment_phase="treatment",
        recovery_phase="recovery",
        config=_config(),
    )
    assert "recording_id" not in baseline.columns

    with_recording = classify_activity_patterns(
        features.assign(recording_id="r1"),
        assignments,
        events,
        baseline_phase="baseline",
        treatment_phase="treatment",
        recovery_phase="recovery",
        config=_config(),
    )
    # The single-recording identifier is carried through even when only the
    # features table declares it, without altering any classification.
    assert set(with_recording["recording_id"]) == {"r1"}
    pd.testing.assert_frame_equal(
        baseline,
        with_recording.drop(columns="recording_id"),
    )


def test_sensitivity_keeps_configured_tolerance_and_primary_cell() -> None:
    """Regression: the grid overwrote recovery_tolerance_abs_log2fc with the
    varied threshold, so no grid cell reproduced the primary analysis when
    tolerance != threshold; it also dropped the credible-interval columns."""
    features, assignments, events = _tables()
    config = _config()
    config["recovery_tolerance_abs_log2fc"] = 0.25
    config["sensitivity_thresholds_abs_log2fc"] = [1.0]
    config["sensitivity_rate_floors_hz"] = [0.001]

    grid = activity_pattern_sensitivity(
        features,
        assignments,
        events,
        baseline_phase="baseline",
        treatment_phase="treatment",
        recovery_phase="recovery",
        config=config,
    )
    # The primary (configured threshold) cell is added even though the
    # declared sweep omitted it, and the tolerance never follows the sweep.
    assert set(grid["sensitivity_threshold_abs_log2fc"]) == {1.0, 0.5}
    assert set(grid["sensitivity_recovery_tolerance_abs_log2fc"]) == {0.25}
    primary = grid.loc[grid["sensitivity_is_primary_cell"]]
    assert set(primary["sensitivity_threshold_abs_log2fc"]) == {0.5}
    assert set(primary["sensitivity_rate_floor_hz"]) == {0.001}

    expected = classify_activity_patterns(
        features,
        assignments,
        events,
        baseline_phase="baseline",
        treatment_phase="treatment",
        recovery_phase="recovery",
        config=config,
    ).set_index("unit_id")["activity_pattern"]
    assert (
        primary.set_index("unit_id")["activity_pattern"].to_dict()
        == expected.to_dict()
    )
    # Credible-interval columns stay in the exported sensitivity table.
    for comparison in (
        "treatment_vs_baseline",
        "recovery_vs_treatment",
        "recovery_vs_baseline",
    ):
        for suffix in (
            "posterior_mean_log2fc",
            "credible_low_log2fc",
            "credible_high_log2fc",
        ):
            assert f"{comparison}_{suffix}" in grid.columns
    assert grid["treatment_vs_baseline_credible_low_log2fc"].notna().any()
