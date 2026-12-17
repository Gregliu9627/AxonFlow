"""Independent evidence must leave review and tier decisions to their existing owners."""

import json

import numpy as np
import pytest

from maxone_mea import review_diagnostics as d
from maxone_mea.review_evidence import joint_pca


def test_signed_shape_retains_polarity_and_gain_invariance():
    x = np.arange(60)
    y = sum(size * np.exp(-(((x - center) / 2) ** 2)) for center, size in [(13, 9), (20, -6), (30, 3)])
    a = d.signed_shape(y, 20, 20000)
    b = d.signed_shape(30 + 3 * y, 20, 20000)
    assert a["asymmetry"] == pytest.approx(-0.5, abs=1e-3)
    assert a["landmarks"] == [13, 20, 30] and a["trace"][13] > 0
    assert a["recovery_ms"] == 0.5 and a["half_width_ms"] > 0
    assert a["asymmetry"] == b["asymmetry"]
    assert b["depth"] == pytest.approx(3 * a["depth"], abs=0.0001)
    assert a["base_n"] == 6


def test_signed_shape_does_not_measure_flat_clipped_or_nonfinite_peaks():
    for y in (np.ones(60), np.arange(60), np.full(60, np.nan), np.r_[np.zeros(20), -2, np.arange(39)]):
        a = d.signed_shape(y, 20, 20000)
        assert "reason" in a and "asymmetry" not in a
        json.dumps(a, allow_nan=False)


def test_spline_overshoot_and_baseline_fluctuations_are_not_positive_peaks():
    y = np.zeros(60)
    y[20] = -1
    assert d.signed_shape(y, 20, 20000)["reason"] == "missing_positive_peak"
    y[3], y[30] = 0.8, 0.6
    assert d.signed_shape(y, 20, 20000)["reason"] == "peak_in_baseline"


def test_stability_uses_recording_time_no_realigning_or_flipping():
    frames = np.r_[np.arange(30), np.arange(100, 120)]
    waves = np.r_[np.tile([[0, -2, 1, 0]], (30, 1)), np.tile([[0, 4, -2, 0]], (20, 1))]
    a = d.time_halves(waves, frames, 100)
    assert a["counts"] == [30, 20] and a["correlation"] == -1 and a["ptp_ratio"] == 2
    assert d.time_halves(waves, frames, 101) == {"counts": [31, 19]}
    assert "correlation" not in d.time_halves(np.zeros_like(waves), frames, 100)


def test_balanced_neighbor_agreement_uses_shared_features_and_fractional_ties():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((120, 12))
    e = {}
    cloud = joint_pca(a, a[:31] + 20, evidence=e)
    assert np.shape(cloud) == (2, 31, 2) and e["agreement"] == 1
    joint_pca(a, a[:19] + 20, evidence=e)
    assert e["agreement"] is None
    assert d.neighbor_agreement(np.zeros((40, 6))) == pytest.approx(19 / 39, abs=1e-5)


def test_dead_time_requires_matching_saved_parameters(tmp_path):
    path = tmp_path / "sorting_provenance.json"
    assert d.saved_dead_ms(path, 20000) is None
    path.write_text("{}")
    assert d.saved_dead_ms(path, 20000) is None
    info = {
        "params": {"sorter_name": "kilosort4", "sorter_params": {"duplicate_spike_ms": 0.29}},
        "recording": {"kwargs": {"sampling_frequency": 20000}},
    }
    path.write_text(json.dumps({"annotations": {"__sorting_info__": info}}))
    assert d.saved_dead_ms(path, 30000) is None
    assert d.saved_dead_ms(path, 20000) == 0.25
    info["params"]["sorter_name"] = "other"
    path.write_text(json.dumps({"annotations": {"__sorting_info__": info}}))
    assert d.saved_dead_ms(path, 20000) is None


def test_refractory_status_depends_on_opportunity_and_observations():
    clean = np.arange(1216) * 2000
    spans = [(0, 180)]
    a = d.refractory(clean[:-1], 20000, spans, 0.25)
    assert a["minimum"] == 1216 and a["status"] == "insufficient"
    assert a["pairs"] == [0] * 4 and a["upper"] > 0.10
    b = d.refractory(clean, 20000, spans, 0.25)
    assert b["status"] == "supported" and b["upper"] <= 0.10
    assert b["best"] == 3
    clean[1] = 10
    assert d.refractory(clean, 20000, spans, 0.25)["status"] == "not_supported"
    assert d.refractory(clean, 20000, spans, None)["status"] == "unavailable"
    for spans, dead in [([], 0), ([(0, 0.0001)], 0.25), ([(0, 1)], 2.5)]:
        a = d.refractory(clean, 20000, spans, dead)
        assert a["status"] == "insufficient" and "upper" not in a


def test_forward_pairs_include_simultaneous_and_nonadjacent_but_no_cross_gap_pairs():
    # 0, 0, 0.5 and 1 ms. Exclude 21 (masked) and never link 20 to 22 across the gap.
    frames = np.array([0, 0, 10, 20, 21, 22])
    a = d.refractory(frames, 20000, [(0, 21 / 20000), (22 / 20000, 1)], 0.25)
    assert a["n"] == 5 and a["pairs"] == [4, 6, 6, 6]
    json.dumps(a, allow_nan=False)
