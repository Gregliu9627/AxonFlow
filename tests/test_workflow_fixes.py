"""Function-level tests for the audited workflow-script fixes.

Run from scripts/pipeline with:
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python -m pytest tests/test_workflow_fixes.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PIPELINE_DIR = Path(__file__).resolve().parents[1]
for entry in (PIPELINE_DIR / "src", PIPELINE_DIR / "workflows"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import analyze_sua_detailed as ana  # noqa: E402
import plot_sua_detailed as plot  # noqa: E402
import run_mea_pipeline as driver  # noqa: E402


def make_events(phases: list[tuple[str, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "event_id": [f"ev{i}" for i in range(len(phases))],
            "phase": [p[0] for p in phases],
            "condition": [p[0] for p in phases],
            "start_s": [p[1] for p in phases],
            "stop_s": [p[2] for p in phases],
        }
    )


THREE_PHASE = [("baseline_a", 0.0, 400.0), ("drug_b", 400.0, 700.0), ("washout_after_b", 700.0, 1600.0)]


# ---------------------------------------------------------------- FIX 1

@pytest.mark.parametrize("module", [ana, plot])
def test_resolve_phase_roles_three_distinct(module):
    roles = module.resolve_phase_roles(make_events(THREE_PHASE))
    assert roles == ("baseline_a", "drug_b", "washout_after_b")


@pytest.mark.parametrize("module", [ana, plot])
def test_resolve_phase_roles_collision_is_error(module):
    events = make_events([("drug_b", 0.0, 600.0), ("washout_after_b", 600.0, 1200.0)])
    with pytest.raises(ValueError) as excinfo:
        module.resolve_phase_roles(events)
    message = str(excinfo.value)
    assert "drug_b" in message and "washout_after_b" in message


@pytest.mark.parametrize("module", [ana, plot])
def test_resolve_phase_roles_missing_prefix_is_error(module):
    events = make_events([("baseline_a", 0.0, 600.0)])
    with pytest.raises(ValueError) as excinfo:
        module.resolve_phase_roles(events)
    assert "baseline_a" in str(excinfo.value)


@pytest.mark.parametrize("module", [ana, plot])
def test_resolve_phase_roles_multiple_prefix_warns(module, capsys):
    events = make_events(
        [
            ("baseline_a", 0.0, 300.0),
            ("drug_b", 300.0, 600.0),
            ("drug_c", 600.0, 900.0),
            ("washout_after_b", 900.0, 1200.0),
            ("washout_after_c", 1200.0, 1500.0),
        ]
    )
    roles = module.resolve_phase_roles(events)
    assert roles == ("baseline_a", "drug_b", "washout_after_b")
    err = capsys.readouterr().err
    assert "multiple 'drug_'" in err
    assert "multiple 'washout_after_'" in err


@pytest.mark.parametrize("module", [ana, plot])
def test_resolve_phase_roles_distinct_fallback_baseline(module, capsys):
    events = make_events(
        [("pre_x", 0.0, 300.0), ("drug_b", 300.0, 600.0), ("washout_after_b", 600.0, 900.0)]
    )
    roles = module.resolve_phase_roles(events)
    assert roles == ("pre_x", "drug_b", "washout_after_b")
    assert "falling back" in capsys.readouterr().err


# ---------------------------------------------------------------- FIX 2

@pytest.mark.parametrize("module", [ana, plot])
def test_waveform_class_sort_key_numeric(module):
    values = ["waveform_class_10", "waveform_class_2", "waveform_class_1"]
    assert sorted(values, key=module.waveform_class_sort_key) == [
        "waveform_class_1",
        "waveform_class_2",
        "waveform_class_10",
    ]


def test_resolve_clusters_numeric_order_and_labels():
    waveforms = pd.DataFrame(
        {
            "unit_id": ["1", "2", "3", "4"],
            "quality_tier": ["SUA_strict"] * 4,
            "waveform_cluster": [
                "waveform_class_10",
                "waveform_class_2",
                None,
                "waveform_class_10",
            ],
        }
    )
    clusters = ana.resolve_clusters(waveforms)
    assert clusters == ["waveform_class_2", "waveform_class_10", "waveform_unclassified"]
    # Labels come from the id suffix, never from the enumerate position: a
    # recording holding only classes {2, 10} keeps the global numbering.
    labels = [ana.waveform_display_name(cluster) for cluster in clusters]
    assert labels == ["Waveform class 2", "Waveform class 10", "Waveform unclassified"]
    # Analysis-table and figure labels agree.
    assert [plot.waveform_display_name(c) for c in clusters] == labels


# ---------------------------------------------------------------- FIX 3

def test_clip_transition_window_segments():
    onset = 400.0
    pre, post, rec = (0.0, 400.0), (400.0, 700.0), (0.0, 1600.0)
    clip = ana.clip_transition_window
    assert clip(onset, -10.0, 0.0, pre, post, rec) == [(390.0, 400.0)]
    assert clip(onset, 290.0, 300.0, pre, post, rec) == [(690.0, 700.0)]
    # Beyond the post phase (crosses into washout): no in-bounds time.
    assert clip(onset, 300.0, 310.0, pre, post, rec) == []
    # Before the recording start: no in-bounds time.
    assert clip(onset, -410.0, -400.0, pre, post, rec) == []
    # Full window is split at the onset and clipped to both phases.
    assert clip(onset, -300.0, 900.0, pre, post, rec) == [(100.0, 400.0), (400.0, 700.0)]


# ---------------------------------------------------------------- FIX 4

@pytest.mark.parametrize("module", [ana, plot])
def test_transition_mask_window_from_bad_intervals(module):
    bad = pd.DataFrame(
        {
            "start_s": [100.0, 390.0, 455.0],
            "stop_s": [110.0, 460.0, 470.0],
            "reason": ["saturation", "condition_transition", "saturation;condition_transition"],
        }
    )
    assert module.transition_mask_window(400.0, bad) == (390.0, 470.0)
    # No condition_transition interval covering this onset.
    assert module.transition_mask_window(700.0, bad) is None
    assert module.transition_mask_window(400.0, bad.iloc[0:1]) is None


# ------------------------------------------------- FIX 3 + 4 integration

def test_waveform_transition_data_clipping_and_masks(monkeypatch, capsys):
    monkeypatch.setattr(ana, "CLUSTERS", ["waveform_class_2"])
    monkeypatch.setattr(
        ana, "CLUSTER_LABELS", {"waveform_class_2": "Waveform class 2"}
    )
    events = make_events(THREE_PHASE)
    transitions = ana.build_transitions(events)
    order = pd.DataFrame(
        {
            "unit_id": ["u1"],
            "waveform_cluster": ["waveform_class_2"],
            "cluster_label": ["Waveform class 2"],
            "cluster_raster_row": [0],
            "full_raster_row": [0],
        }
    )
    spikes = pd.DataFrame(
        {
            "unit_id": ["u1", "u1", "u1"],
            "time_s": [395.0, 465.0, 750.0],
            "time_is_good": [True, True, True],
        }
    )
    bad = pd.DataFrame(
        {
            "start_s": [390.0, 690.0],
            "stop_s": [460.0, 760.0],
            "reason": ["condition_transition", "condition_transition"],
        }
    )
    raster, psth, epochs, masks = ana.waveform_transition_data(
        spikes, order, bad, transitions, events, True
    )

    # Mask windows come from bad_intervals, not literals.
    assert masks["treatment_onset"]["mask_relative_start_s"] == pytest.approx(-10.0)
    assert masks["treatment_onset"]["mask_relative_stop_s"] == pytest.approx(60.0)
    assert masks["treatment_onset"]["source"] == "artifacts_bad_intervals_condition_transition"
    assert masks["recovery_onset"]["mask_relative_start_s"] == pytest.approx(-10.0)

    t1 = psth.loc[psth.transition == "treatment_onset"].set_index("relative_bin_start_s")
    # Bins beyond the treatment phase (rel >= 300 s: crosses into washout) have
    # zero in-bounds time and NaN rates instead of rate=0.
    beyond = t1.loc[t1.index >= 300.0]
    assert (beyond.in_bounds_duration_s == 0).all()
    assert beyond.population_rate_hz_per_unit.isna().all()
    assert beyond.clipped_relative_start_s.isna().all()
    # The washout spike at t=750 s (rel +350) is not counted for this transition.
    assert int(beyond.n_spikes.sum()) == 0
    # An in-bounds, unmasked baseline bin keeps a defined 0.0 rate.
    assert t1.loc[-300.0, "population_rate_hz_per_unit"] == pytest.approx(0.0)
    assert t1.loc[-300.0, "valid_duration_s"] == pytest.approx(10.0)
    # A fully masked bin is NaN even though it lies inside the phase.
    assert np.isnan(t1.loc[0.0, "population_rate_hz_per_unit"])
    # The masked spike at 395 s is excluded from valid-rate bins but the
    # in-phase spike at 465 s (rel +65) is counted.
    assert t1.loc[60.0, "n_spikes"] == 1

    # Raster keeps only spikes inside the clipped windows of each transition.
    t1_raster = raster.loc[raster.transition == "treatment_onset"]
    assert set(t1_raster.time_s) == {395.0, 465.0}

    # Epoch boundaries follow the artifact mask and report realized windows.
    t1_epochs = epochs.loc[epochs.transition == "treatment_onset"].set_index("epoch")
    assert t1_epochs.loc["pre", "relative_stop_s"] == pytest.approx(-10.0)
    assert t1_epochs.loc["early_post", "relative_start_s"] == pytest.approx(60.0)
    assert t1_epochs.loc["pre", "realized_relative_start_s"] == pytest.approx(-300.0)
    assert t1_epochs.loc["pre", "realized_relative_stop_s"] == pytest.approx(-10.0)
    assert t1_epochs.loc["pre", "total_valid_duration_s"] == pytest.approx(290.0)
    assert (t1_epochs["mask_source"] == "artifacts_bad_intervals_condition_transition").all()
    # late_post (600..900 s) lies entirely beyond the 300-s treatment phase.
    assert np.isnan(t1_epochs.loc["late_post", "population_rate_hz_per_unit"])
    assert t1_epochs.loc["late_post", "total_valid_duration_s"] == pytest.approx(0.0)
    assert np.isnan(t1_epochs.loc["late_post", "realized_relative_start_s"])

    # recovery_onset: masked bin holds the spike but has no valid time -> NaN.
    t2 = psth.loc[psth.transition == "recovery_onset"].set_index("relative_bin_start_s")
    assert t2.loc[50.0, "n_spikes"] == 1
    assert np.isnan(t2.loc[50.0, "population_rate_hz_per_unit"])
    capsys.readouterr()


def test_waveform_transition_data_short_baseline_not_diluted(monkeypatch, capsys):
    monkeypatch.setattr(ana, "CLUSTERS", ["waveform_class_2"])
    monkeypatch.setattr(ana, "CLUSTER_LABELS", {"waveform_class_2": "Waveform class 2"})
    events = make_events(
        [("baseline_a", 0.0, 120.0), ("drug_b", 120.0, 1200.0), ("washout_after_b", 1200.0, 2400.0)]
    )
    transitions = ana.build_transitions(events)
    order = pd.DataFrame(
        {
            "unit_id": ["u1"],
            "waveform_cluster": ["waveform_class_2"],
            "cluster_label": ["Waveform class 2"],
            "cluster_raster_row": [0],
            "full_raster_row": [0],
        }
    )
    spikes = pd.DataFrame({"unit_id": ["u1"], "time_s": [60.0], "time_is_good": [True]})
    bad = pd.DataFrame(
        {"start_s": [110.0], "stop_s": [180.0], "reason": ["condition_transition"]}
    )
    _, psth, epochs, _ = ana.waveform_transition_data(
        spikes, order, bad, transitions, events, True
    )
    pre = epochs.loc[
        (epochs.transition == "treatment_onset") & (epochs.epoch == "pre")
    ].iloc[0]
    # Only the 120-s baseline can contribute: realized window is clipped and the
    # pre rate is computed over 110 s, not the nominal 290 s.
    assert pre["realized_relative_start_s"] == pytest.approx(-120.0)
    assert pre["realized_relative_stop_s"] == pytest.approx(-10.0)
    assert pre["total_valid_duration_s"] == pytest.approx(110.0)
    assert pre["population_rate_hz_per_unit"] == pytest.approx(1.0 / 110.0)
    t1 = psth.loc[psth.transition == "treatment_onset"].set_index("relative_bin_start_s")
    assert np.isnan(t1.loc[-300.0, "population_rate_hz_per_unit"])
    capsys.readouterr()


def test_waveform_transition_data_literal_fallback_without_bad_table(monkeypatch, capsys):
    monkeypatch.setattr(ana, "CLUSTERS", ["waveform_class_2"])
    monkeypatch.setattr(ana, "CLUSTER_LABELS", {"waveform_class_2": "Waveform class 2"})
    events = make_events(THREE_PHASE)
    transitions = ana.build_transitions(events)
    order = pd.DataFrame(
        {
            "unit_id": ["u1"],
            "waveform_cluster": ["waveform_class_2"],
            "cluster_label": ["Waveform class 2"],
            "cluster_raster_row": [0],
            "full_raster_row": [0],
        }
    )
    spikes = pd.DataFrame({"unit_id": ["u1"], "time_s": [200.0], "time_is_good": [True]})
    empty_bad = pd.DataFrame(columns=["start_s", "stop_s", "reason"])
    _, _, epochs, masks = ana.waveform_transition_data(
        spikes, order, empty_bad, transitions, events, False
    )
    assert masks["treatment_onset"]["source"] == "literal_fallback_bad_intervals_absent"
    pre = epochs.loc[
        (epochs.transition == "treatment_onset") & (epochs.epoch == "pre")
    ].iloc[0]
    assert pre["relative_stop_s"] == pytest.approx(-10.0)
    capsys.readouterr()


# ---------------------------------------------------------------- FIX 5

def test_resolve_stage_input_provenance(tmp_path, capsys):
    existing = tmp_path / "artifact.parquet"
    existing.write_bytes(b"")
    missing = tmp_path / "missing.parquet"

    assert driver.resolve_stage_input("--x", existing, "producer", []) == existing
    assert "picked up existing on-disk artifact" in capsys.readouterr().out

    assert driver.resolve_stage_input("--x", missing, "producer", ["producer"]) == missing
    assert "freshly produced by selected stage" in capsys.readouterr().out

    assert driver.resolve_stage_input("--x", missing, "producer", []) is None
    assert "absent" in capsys.readouterr().out


def test_sua_workflows_use_the_recordings_mask_union(monkeypatch):
    import plot_summary as summary

    monkeypatch.setattr(ana, "REC_NAME", "001")
    monkeypatch.setattr(summary, "REC_NAME", "001")
    bad = pd.DataFrame({
        "recording_id": ["001", "002", "001", "001"],
        "channel_id": ["c1", None, None, "c2"],
        "start_s": [2, 0, 1, 1], "stop_s": [4, 10, 3, 3],
    })
    assert ana.bin_valid_duration(0, 10, bad) == 7
    np.testing.assert_allclose(summary.valid_duration_per_bin(np.array([0, 2, 5, 10]), bad), [1, 1, 5])
    bins = ana.build_bin_template(make_events([("baseline", 0, 10)]), bad)
    assert bins.valid_duration_s.sum() == 7


def test_coupling_counts_only_pairs_in_one_continuous_clean_segment(monkeypatch):
    import analyze_sua_functional_coupling as coupling

    monkeypatch.setattr(coupling, "PHASE_WINDOWS", {"baseline": (0.0, 1.0), "masked": (.5, .501)})
    monkeypatch.setattr(coupling, "MATCHED_WINDOWS", {})
    monkeypatch.setattr(coupling, "SPLIT_WINDOWS", {})
    pairs = pd.DataFrame({"source_unit_id": ["a"], "target_unit_id": ["b"],
                          "is_disinhibition_motif_pair": [False]})
    spikes = {"a": np.array([.2, .499]), "b": np.array([.203, .502])}
    masks = pd.DataFrame({"start_s": [.5], "stop_s": [.501]})
    result, _ = coupling.compute_pair_metrics(pairs, spikes, masks)
    assert result.baseline_causal_observed.item() == 1
    assert result.baseline_valid_duration_s.item() == pytest.approx(.999)
    assert result.masked_valid_duration_s.item() == 0
    assert np.isnan(result.masked_causal_inhibitory_p.item())
