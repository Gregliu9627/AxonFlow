from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from maxone_mea.network import (
    compute_sttc_edges,
    _prepare_sttc_node,
    _sttc_prepared_pair,
    detect_network_bursts,
    sttc,
    sttc_intervals,
    summarize_network,
)


def test_sttc_identical_is_one() -> None:
    spikes = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    assert np.isclose(sttc(spikes, spikes, dt=0.005, start=0.0, stop=1.0), 1.0)


def test_sttc_empty_is_nan() -> None:
    assert np.isnan(sttc(np.array([]), np.array([0.2]), dt=0.01, start=0.0, stop=1.0))


def test_sttc_does_not_bridge_masked_gap() -> None:
    spikes_a = np.array([0.49])
    spikes_b = np.array([0.51])
    unmasked = sttc(spikes_a, spikes_b, dt=0.03, start=0.0, stop=1.0)
    masked = sttc_intervals(spikes_a, spikes_b, dt=0.03, valid_intervals=[(0.0, 0.495), (0.505, 1.0)])
    assert unmasked > 0.9
    assert masked < 0.0


def test_prepared_sttc_matches_interval_implementation() -> None:
    intervals = [(0.0, 1.0), (2.0, 4.0)]
    spikes_a = np.array([0.1, 0.4, 2.2, 3.8])
    spikes_b = np.array([0.11, 0.7, 2.5, 3.79])
    dt = 0.02
    expected = sttc_intervals(spikes_a, spikes_b, dt, intervals)
    prepared_a = _prepare_sttc_node(spikes_a, dt, intervals, duration=3.0)
    prepared_b = _prepare_sttc_node(spikes_b, dt, intervals, duration=3.0)
    assert np.isclose(_sttc_prepared_pair(prepared_a, prepared_b, dt), expected)


def test_network_summary_marks_threshold_as_descriptive() -> None:
    edges = pd.DataFrame(
        {
            "recording_id": ["r1", "r1", "r1"],
            "event_id": ["e1", "e1", "e1"],
            "condition": ["VEH", "VEH", "VEH"],
            "source": ["a", "a", "b"],
            "target": ["b", "c", "c"],
            "value": [0.2, 0.01, -0.1],
            "valid_duration_s": [60.0, 60.0, 60.0],
        }
    )
    bursts = pd.DataFrame(
        columns=["recording_id", "event_id", "duration_s", "n_participants"]
    )
    summary, nodes = summarize_network(edges, bursts, descriptive_threshold=0.05)
    assert summary.loc[0, "n_edges_at_descriptive_threshold"] == 1
    assert np.isclose(summary.loc[0, "density_at_descriptive_threshold"], 1 / 3)
    assert set(nodes["unit_id"]) == {"a", "b", "c"}


def test_no_network_bursts_preserves_output_schema() -> None:
    spikes = pd.DataFrame(
        {
            "recording_id": ["r1"],
            "unit_id": ["u1"],
            "time_s": [0.5],
        }
    )
    events = pd.DataFrame(
        {
            "recording_id": ["r1"],
            "event_id": ["e1"],
            "condition": ["VEH"],
            "start_s": [0.0],
            "stop_s": [1.0],
        }
    )
    config = {
        "bin_s": 0.1,
        "burst_threshold_mad": 100.0,
        "burst_min_duration_s": 0.2,
        "burst_merge_gap_s": 0.0,
        "burst_min_participants": 2,
    }

    bursts = detect_network_bursts(spikes, events, config)

    assert bursts.empty
    assert {"recording_id", "event_id", "duration_s", "n_participants"}.issubset(
        bursts.columns
    )


def test_empty_sttc_edges_keep_schema_and_summary_emits_nan_event_rows() -> None:
    # Regression: 1 unit / 1 spike / min_spikes=20 leaves no event with >= 2
    # eligible nodes. compute_sttc_edges used to return a column-less empty
    # DataFrame and summarize_network crashed with a KeyError on its groupby.
    spikes = pd.DataFrame(
        {
            "recording_id": ["r1"],
            "unit_id": ["u1"],
            "time_s": [0.5],
        }
    )
    events = pd.DataFrame(
        {
            "recording_id": ["r1"],
            "event_id": ["e1"],
            "condition": ["VEH"],
            "start_s": [0.0],
            "stop_s": [1.0],
        }
    )
    config = {
        "sttc_dt_s": 0.01,
        "sttc_min_spikes": 20,
        "max_pairs": 100,
    }

    edges = compute_sttc_edges(spikes, events, config)

    assert edges.empty
    assert {
        "recording_id",
        "event_id",
        "condition",
        "node_type",
        "source",
        "target",
        "metric",
        "value",
        "dt_s",
        "valid_duration_s",
        "source_n_spikes",
        "target_n_spikes",
        "estimable",
        "node_universe_scope",
        "n_nodes_universe",
    }.issubset(edges.columns)

    summary, nodes = summarize_network(edges, pd.DataFrame(), 0.05, events=events)

    assert nodes.empty
    row = summary.set_index("event_id").loc["e1"]
    assert row["n_nodes"] == 0
    assert row["n_estimable_pairs"] == 0
    assert np.isnan(row["mean_sttc"])
    assert np.isnan(row["density_at_descriptive_threshold"])

    # A legacy column-less edge table must degrade the same way, not crash.
    legacy_summary, _ = summarize_network(pd.DataFrame(), pd.DataFrame(), 0.05, events=events)
    assert legacy_summary.set_index("event_id").loc["e1", "n_nodes"] == 0


def test_network_event_filter_includes_recording_id() -> None:
    spikes = pd.DataFrame(
        {
            "recording_id": ["r1", "r1", "r2", "r2"],
            "unit_id": ["a", "b", "c", "d"],
            "time_s": [0.2, 0.201, 0.2, 0.201],
        }
    )
    events = pd.DataFrame(
        {
            "recording_id": ["r1"],
            "event_id": ["e1"],
            "condition": ["baseline"],
            "start_s": [0.0],
            "stop_s": [1.0],
        }
    )
    config = {
        "sttc_dt_s": 0.01,
        "sttc_min_spikes": 1,
        "sttc_node_scope": "event",
        "max_pairs": 100,
    }

    edges = compute_sttc_edges(spikes, events, config)

    assert len(edges) == 1
    assert {edges.loc[0, "source"], edges.loc[0, "target"]} == {"a", "b"}


def test_recording_node_universe_stays_fixed_across_events() -> None:
    spikes = pd.DataFrame(
        {
            "recording_id": ["r1"] * 5,
            "unit_id": ["a", "b", "a", "b", "a"],
            "time_s": [0.2, 0.21, 0.4, 0.41, 1.2],
            "time_is_good": [True] * 5,
        }
    )
    events = pd.DataFrame(
        {
            "recording_id": ["r1", "r1"],
            "event_id": ["e1", "e2"],
            "condition": ["baseline", "treatment"],
            "start_s": [0.0, 1.0],
            "stop_s": [1.0, 2.0],
        }
    )
    config = {
        "sttc_dt_s": 0.02,
        "sttc_min_spikes": 1,
        "sttc_min_spikes_total": 1,
        "sttc_min_spikes_per_event": 1,
        "sttc_node_scope": "recording",
        "max_pairs": 100,
    }

    edges = compute_sttc_edges(spikes, events, config)
    summary, _ = summarize_network(edges, pd.DataFrame(), 0.05, events=events)

    assert edges.groupby("event_id").size().to_dict() == {"e1": 1, "e2": 1}
    assert np.isnan(edges.loc[edges["event_id"] == "e2", "value"]).all()
    e2 = summary.set_index("event_id").loc["e2"]
    assert e2["n_nodes"] == 2
    assert e2["n_estimable_pairs"] == 0


def _burst_reference_fixture() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    spikes = pd.DataFrame(
        {
            "recording_id": ["r1"] * 6,
            "unit_id": ["a", "b", "c", "a", "b", "c"],
            "time_s": [0.20, 0.21, 0.22, 1.20, 1.21, 1.22],
        }
    )
    events = pd.DataFrame(
        {
            "recording_id": ["r1", "r1"],
            "event_id": ["e1", "e2"],
            "condition": ["VEH", "KET"],
            "phase": ["baseline_VEH", "drug_KET"],
            "start_s": [0.0, 1.0],
            "stop_s": [1.0, 2.0],
        }
    )
    config = {
        "bin_s": 0.05,
        "burst_threshold_mad": 3.0,
        "burst_min_duration_s": 0.0,
        "burst_merge_gap_s": 0.0,
        "burst_min_participants": 2,
        "burst_threshold_scope": "recording",
    }
    return spikes, events, config


def test_burst_reference_phase_mismatch_raises_instead_of_pooling_drug_phases() -> None:
    spikes, events, config = _burst_reference_fixture()
    config["burst_reference_phases"] = ["baseline_VEHICLE"]  # typo vs the events table

    with pytest.raises(ValueError, match="burst_reference_phases"):
        detect_network_bursts(spikes, events, config)


def test_burst_reference_phase_match_calibrates_on_that_phase_only() -> None:
    spikes, events, config = _burst_reference_fixture()
    config["burst_reference_phases"] = ["baseline_VEH"]

    bursts = detect_network_bursts(spikes, events, config)

    assert set(bursts["threshold_reference"]) <= {"phases:baseline_VEH"}


def test_partial_trailing_bin_cannot_host_a_burst() -> None:
    # Event length 1.03 s with 0.1 s bins leaves a 0.03 s partial trailing bin.
    # Its spikes must not form a burst: detection stops at the last full-bin
    # edge, exactly as at an event boundary.
    spikes = pd.DataFrame(
        {
            "recording_id": ["r1"] * 4,
            "unit_id": ["a", "b", "a", "b"],
            "time_s": [1.005, 1.010, 1.015, 1.020],
        }
    )
    events = pd.DataFrame(
        {
            "recording_id": ["r1"],
            "event_id": ["e1"],
            "condition": ["VEH"],
            "start_s": [0.0],
            "stop_s": [1.03],
        }
    )
    config = {
        "bin_s": 0.1,
        "burst_threshold_mad": 3.0,
        "burst_min_duration_s": 0.0,
        "burst_merge_gap_s": 0.0,
        "burst_min_participants": 2,
    }

    bursts = detect_network_bursts(spikes, events, config)

    assert bursts.empty


def test_partial_bins_are_excluded_from_threshold_reference_statistics() -> None:
    # Bad intervals chop the reference phase into 0.15 s valid intervals; with
    # 0.1 s bins each contributes one full bin (count 4) and one 0.05 s partial
    # bin (count 0). Deflated partial counts used to enter the pooled
    # median/MAD (median 2, MAD ~2.97, threshold ~10.9); with only full bins
    # the pooled counts are all 4 (median 4, MAD 0 -> threshold 4 + 3*1 = 7),
    # so a drug-phase bin of 8 spikes is a detectable burst.
    reference_starts = [0.0, 0.2, 0.4, 0.6, 0.8]
    reference_rows = []
    for start in reference_starts:
        for offset, unit in zip([0.01, 0.03, 0.05, 0.07], ["a", "b", "a", "b"]):
            reference_rows.append(("r1", unit, start + offset))
    drug_rows = [
        ("r1", unit, time)
        for unit, time in zip(
            ["a", "b"] * 4,
            [2.005, 2.015, 2.025, 2.035, 2.045, 2.055, 2.065, 2.075],
        )
    ]
    spikes = pd.DataFrame(
        reference_rows + drug_rows, columns=["recording_id", "unit_id", "time_s"]
    )
    events = pd.DataFrame(
        {
            "recording_id": ["r1", "r1"],
            "event_id": ["e1", "e2"],
            "condition": ["VEH", "KET"],
            "phase": ["baseline_VEH", "drug_KET"],
            "start_s": [0.0, 2.0],
            "stop_s": [1.0, 3.0],
        }
    )
    bad_intervals = pd.DataFrame(
        {
            "recording_id": ["r1"] * 5,
            "start_s": [0.15, 0.35, 0.55, 0.75, 0.95],
            "stop_s": [0.20, 0.40, 0.60, 0.80, 1.00],
        }
    )
    config = {
        "bin_s": 0.1,
        "burst_threshold_mad": 3.0,
        "burst_min_duration_s": 0.0,
        "burst_merge_gap_s": 0.0,
        "burst_min_participants": 2,
        "burst_threshold_scope": "recording",
        "burst_reference_phases": ["baseline_VEH"],
    }

    bursts = detect_network_bursts(
        spikes, events, config, bad_intervals=bad_intervals
    )

    drug_bursts = bursts.loc[bursts["event_id"] == "e2"]
    assert len(drug_bursts) == 1
    assert drug_bursts["threshold_bin_count"].iloc[0] == pytest.approx(7.0)
    assert drug_bursts["peak_bin_count"].iloc[0] == 8


def test_zero_pair_events_still_report_burst_rate_from_event_window() -> None:
    # Regression: events with zero eligible STTC pairs inherited NaN
    # valid_duration_s from the (empty) edge table, so network_bursts_per_min
    # was NaN exactly when bursts existed but no pairs did. The event's valid
    # duration must come from the event window minus bad intervals.
    events = pd.DataFrame(
        {
            "recording_id": ["r1"],
            "event_id": ["e1"],
            "condition": ["VEH"],
            "start_s": [0.0],
            "stop_s": [120.0],
        }
    )
    bad_intervals = pd.DataFrame(
        {"recording_id": ["r1"], "start_s": [0.0], "stop_s": [60.0]}
    )
    bursts = pd.DataFrame(
        {
            "recording_id": ["r1", "r1"],
            "event_id": ["e1", "e1"],
            "duration_s": [0.2, 0.3],
            "n_participants": [3, 4],
        }
    )

    summary, _ = summarize_network(
        pd.DataFrame(), bursts, 0.05, events=events, bad_intervals=bad_intervals
    )

    row = summary.set_index("event_id").loc["e1"]
    assert row["n_nodes"] == 0
    assert row["valid_duration_s"] == 60.0
    assert row["n_network_bursts"] == 2
    assert row["network_bursts_per_min"] == pytest.approx(2.0)
