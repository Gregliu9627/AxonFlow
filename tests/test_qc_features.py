from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from maxone_mea.features import _isi_features, assign_quality_tiers, unit_condition_features
from maxone_mea.qc import robust_z


class _FakeSorting:
    sampling_frequency = 1000.0
    unit_ids = ["u1"]

    def get_unit_spike_train(self, unit_id, segment_index=0):
        return np.array([100, 200, 300, 400])  # 0.1-0.4 s


def _clip_events() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "recording_id": ["rec"] * 3,
            "event_id": ["e1", "e2", "e3"],
            "condition": ["baseline", "drug", "washout"],
            "start_s": [0.0, 0.5, 1.2],
            "stop_s": [0.5, 2.0, 3.0],
        }
    )


_FEATURE_CONFIG = {"burst_isi_s": 0.02, "min_spikes_for_isi": 2}


def test_unit_condition_rates_clip_event_windows_to_recording() -> None:
    # The sorting lasts 1.0 s: e2 is declared past the end, e3 entirely beyond.
    features, _ = unit_condition_features(
        _FakeSorting(), _clip_events(), _FEATURE_CONFIG, "rec", sorting_duration_s=1.0
    )
    by_event = features.set_index("event_id")

    assert by_event.loc["e1", "firing_rate_hz"] == pytest.approx(8.0)

    # Partially truncated event: denominator is the in-recording 0.5 s, not the
    # declared 1.5 s.
    assert by_event.loc["e2", "valid_duration_s"] == pytest.approx(0.5)
    assert by_event.loc["e2", "in_recording_duration_s"] == pytest.approx(0.5)
    assert by_event.loc["e2", "declared_duration_s"] == pytest.approx(1.5)
    assert by_event.loc["e2", "firing_rate_hz"] == pytest.approx(0.0)
    assert not bool(by_event.loc["e2", "event_outside_recording"])

    # Event entirely beyond the end: retained, flagged, NaN instead of 0.0.
    assert bool(by_event.loc["e3", "event_outside_recording"])
    assert np.isnan(by_event.loc["e3", "firing_rate_hz"])
    assert by_event.loc["e3", "valid_duration_s"] == 0.0
    assert by_event.loc["e3", "in_recording_duration_s"] == 0.0


def test_unit_condition_rates_trust_declared_endpoints_when_duration_unknown() -> None:
    # sorting_duration_s=None: the documented fallback trusts the declared
    # endpoints (max stop = 3.0 s), so nothing is truncated or flagged.
    features, _ = unit_condition_features(
        _FakeSorting(), _clip_events(), _FEATURE_CONFIG, "rec", sorting_duration_s=None
    )
    by_event = features.set_index("event_id")

    assert by_event.loc["e3", "in_recording_duration_s"] == pytest.approx(1.8)
    assert not by_event["event_outside_recording"].any()
    assert by_event.loc["e3", "firing_rate_hz"] == pytest.approx(0.0)


def test_robust_z_flags_large_outlier() -> None:
    values = np.array([1.0, 1.1, 0.9, 1.0, 20.0])
    assert robust_z(values)[-1] > 10


def test_quality_tiers_are_transparent() -> None:
    metrics = pd.DataFrame(
        {
            "unit_id": ["a", "b", "c"],
            "num_spikes": [600, 200, 20],
            "snr": [6.0, 4.0, 2.0],
            "isi_violations_ratio": [0.001, 0.02, 0.2],
            "amplitude_cutoff": [0.05, 0.2, 0.4],
        }
    )
    config = {
        "strict": {
            "num_spikes_min": 500,
            "snr_min": 5.0,
            "isi_violations_ratio_max": 0.01,
            "amplitude_cutoff_max": 0.15,
        },
        "lenient": {
            "num_spikes_min": 100,
            "snr_min": 3.0,
            "isi_violations_ratio_max": 0.05,
        },
    }
    result = assign_quality_tiers(metrics, config)
    assert result["quality_tier"].tolist() == ["SUA_strict", "SUA_lenient", "multi_unit_or_noise"]
    assert "fail:snr" in result.loc[2, "quality_tier_reason"]
    assert "fail:num_spikes" in result.loc[2, "quality_tier_reason"]


def test_enhanced_quality_tier_never_silently_passes_missing_metrics() -> None:
    metrics = pd.DataFrame(
        {
            "unit_id": ["complete", "missing"],
            "num_spikes": [800, 800],
            "snr": [8.0, 8.0],
            "isi_violations_ratio": [0.001, 0.001],
            "amplitude_cutoff": [0.05, 0.05],
            "presence_ratio": [0.95, np.nan],
            "nn_hit_rate": [0.96, np.nan],
        }
    )
    config = {
        "strict": {"num_spikes_min": 500, "snr_min": 5.0},
        "lenient": {"num_spikes_min": 100, "snr_min": 3.0},
        "enhanced_strict": {
            "num_spikes_min": 500,
            "presence_ratio_min": 0.8,
            "nn_hit_rate_min": 0.9,
        },
    }

    result = assign_quality_tiers(metrics, config).set_index("unit_id")

    assert (
        result.loc["complete", "quality_tier_enhanced"]
        == "SUA_high_confidence_sensitivity"
    )
    assert result.loc["missing", "quality_tier_enhanced"] == "not_high_confidence"
    assert "missing:presence_ratio" in result.loc[
        "missing", "quality_tier_enhanced_reason"
    ]


def test_cv2_never_pairs_isis_across_a_masked_gap() -> None:
    # Two clean intervals, each internally regular but with very different
    # rates. The splice between them is not an adjacent ISI pair.
    fast = np.arange(0.0, 0.10, 0.01)
    slow = np.arange(100.0, 105.0, 1.0)

    features = _isi_features([fast, slow], burst_isi_s=0.02, min_spikes=2)

    assert features["cv2"] == pytest.approx(0.0, abs=1e-12)

    # A single interval is unaffected: same values, no gap, same result.
    single = _isi_features([fast], burst_isi_s=0.02, min_spikes=2)
    assert single["cv2"] == pytest.approx(0.0, abs=1e-12)


def test_cv2_is_finite_with_duplicated_spike_timestamps() -> None:
    # Duplicated timestamps produce zero ISIs; two adjacent zero ISIs form a
    # 0/0 pair. The pair must be excluded (as in activity_clusters.py), not
    # propagate NaN into the unit's whole CV2 and silently drop the unit from
    # downstream medians.
    times = np.array([0.0, 0.5, 0.5, 0.5, 1.0, 1.5])

    features = _isi_features([times], burst_isi_s=0.02, min_spikes=2)

    assert np.isfinite(features["cv2"])
    # Valid pairs are (0.5, 0) -> 2, (0, 0.5) -> 2, (0.5, 0.5) -> 0.
    assert features["cv2"] == pytest.approx(4.0 / 3.0)


def test_cv2_still_reports_irregularity_inside_an_interval() -> None:
    irregular = np.array([0.0, 0.01, 1.01, 1.02, 2.02])

    features = _isi_features([irregular], burst_isi_s=0.02, min_spikes=2)

    assert features["cv2"] > 0.9


def test_background_noise_ratios_and_electrode_identity(monkeypatch):
    import spikeinterface as si
    from maxone_mea.qc import compute_sampled_qc
    from maxone_mea.io import recording_channel_table

    rng = np.random.default_rng(84)
    traces = rng.normal(0, 8, (8000, 14))
    traces[:, 0] *= 10
    traces[:, 1] *= 3
    traces[:, 2] *= .12
    traces[::40, 3] -= 400  # high RMS on a channel with normal background MAD
    traces[:, 4] = 0
    rec = si.NumpyRecording(traces.astype("float32"), sampling_frequency=1000)
    assert recording_channel_table(rec).electrode_id.isna().all()
    rec.set_property("electrode", np.arange(14) + 8900)
    monkeypatch.setattr("maxone_mea.qc.load_recording", lambda *a, **kw: rec)
    cfg = dict(chunk_duration_s=1, n_uniform_chunks=5, noisy_log_rms_robust_z=6,
               dead_log_rms_robust_z=-6, flat_fraction_max=.98, saturation_fraction_max=.001)
    qc, _, summary = compute_sampled_qc("r", cfg)
    assert qc.iloc[0].qc_label == "noisy"
    assert qc.iloc[1].qc_label == "noisy" or qc.iloc[1].noise_review
    assert qc.iloc[2].qc_label == "dead"
    assert qc.iloc[3].is_good and qc.iloc[3].noise_review
    assert "flat" in qc.iloc[4].qc_label
    assert qc.iloc[3].electrode_id == 8903
    assert summary["sampled_fraction"] == pytest.approx(5 / 8)
