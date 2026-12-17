from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from maxone_mea.artifacts import candidate_requires_hard_mask, merge_intervals, scan_artifacts


def test_only_configured_artifact_reasons_are_hard_masked() -> None:
    hard = {"saturation"}
    assert not candidate_requires_hard_mask("cross_channel_voltage;common_median", hard)
    assert candidate_requires_hard_mask("cross_channel_voltage;saturation", hard)


def test_merge_reasons_are_split_and_deduplicated() -> None:
    intervals = pd.DataFrame(
        {
            "start_s": [1.0, 1.05],
            "stop_s": [1.1, 1.2],
            "reason": ["common_median;cross_channel_voltage", "cross_channel_voltage;saturation"],
            "source": ["voltage_scan", "voltage_scan"],
        }
    )
    merged = merge_intervals(intervals, duration_s=2.0, merge_gap_s=0.0)
    assert merged.loc[0, "reason"] == "common_median;cross_channel_voltage;saturation"


class _FakeRecording:
    """Minimal stand-in for the spikeinterface recording scan_artifacts reads."""

    def __init__(self, traces: np.ndarray, fs: float, channel_ids=None) -> None:
        self._traces = np.asarray(traces)
        self.sampling_frequency = fs
        self.channel_ids = (
            np.arange(self._traces.shape[1]) if channel_ids is None else np.asarray(channel_ids)
        )

    def get_total_duration(self) -> float:
        return self._traces.shape[0] / self.sampling_frequency

    def get_num_frames(self) -> int:
        return self._traces.shape[0]

    def get_num_channels(self) -> int:
        return self._traces.shape[1]

    def select_channels(self, ids) -> "_FakeRecording":
        index = {str(channel): position for position, channel in enumerate(self.channel_ids)}
        columns = [index[str(channel)] for channel in ids]
        return _FakeRecording(
            self._traces[:, columns], self.sampling_frequency, channel_ids=list(ids)
        )

    def get_traces(self, start_frame=None, end_frame=None, return_in_uV=False) -> np.ndarray:
        return self._traces[start_frame:end_frame]


def _scan_channel_qc() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "channel_id": ["0", "1", "2", "3"],
            "is_good": [True] * 4,
            "x_um": [0.0, 17.5, 35.0, 52.5],
            "y_um": [0.0] * 4,
            "mad_sigma_count": [3.0] * 4,
        }
    )


def _scan_config(**overrides) -> dict:
    config = {
        "reader": "auto",
        "channel_count": 4,
        "scan_chunk_duration_s": 0.5,
        "metric_bin_s": 0.1,
        "voltage_threshold_sigma": 8.0,
        "channel_occupancy_threshold": 0.9,
        "common_median_threshold_sigma": 1e9,
        "saturation_occupancy_threshold": 0.5,
        "pad_before_s": 0.0,
        "pad_after_s": 0.0,
        "merge_gap_s": 0.0,
        "include_condition_transitions": False,
        "hard_mask_candidate_reasons": ["saturation"],
        "adc_min_count": 0,
        "adc_max_count": 1023,
    }
    config.update(overrides)
    return config


def _saturated_recording() -> _FakeRecording:
    traces = np.full((1000, 4), 512, dtype=np.int64)
    traces[100:200, :] = 1023  # 0.1 s pinned at the ADC ceiling on all channels
    return _FakeRecording(traces, fs=1000.0)


@pytest.mark.parametrize("adc_max, near", [(1023, 0), (65535, 4)])
def test_narrow_adc_in_uint16_preserves_clipping_without_baseline_seeds(monkeypatch, adc_max, near):
    # Idle ADC plateaus lie wholly inside the nominal 16-bit low-rail band.
    traces = np.full((1000, 4), 512, dtype=np.uint16)
    traces[492:509, 0] = 590  # an actual analog plateau straddles a scan boundary
    traces[700:730, 1] = 0  # genuine digital saturation
    rec = _FakeRecording(traces, fs=1000.0)
    monkeypatch.setattr("maxone_mea.artifacts.load_recording", lambda *a, **kw: rec)
    config = _scan_config(adc_max_count=adc_max, flat_top_min_s=0.008)
    qc = _scan_channel_qc().assign(median_count=512)
    _, candidates, summary = scan_artifacts("sample.nwb", qc, config)
    assert summary["n_baselines_near_adc_rail"] == near
    flat = candidates[candidates.reason == "flat_top_clipping"]
    assert flat.channel_id.tolist() == ["0"]
    assert flat.iloc[0].start_s == pytest.approx(0.492)
    assert flat.iloc[0].stop_s == pytest.approx(0.509)
    assert "saturation" in set(candidates.reason)


@pytest.mark.parametrize("frames", [1, 10, 11, 12, 18, 22, 23, 40])
def test_chunk_aligned_reads_preserve_exact_analysis_windows(frames):
    from types import SimpleNamespace
    from maxone_mea.artifacts import _scan_read_frames, _scan_windows

    traces = np.arange(4 * frames, dtype=np.uint16).reshape(frames, 4)
    reads = []

    class Recording(_FakeRecording):
        def get_traces(self, start_frame, end_frame, return_in_uV):
            reads.append((start_frame, end_frame))
            return traces[start_frame:end_frame]

    rec = Recording(traces, 1000)
    assert _scan_read_frames(rec, 5) == 5
    dataset = SimpleNamespace(chunks=(11, 2), dtype=traces.dtype)
    rec._recording_segments = [SimpleNamespace(electrical_series_data=dataset)]
    windows = list(_scan_windows(rec, frames, 5, _scan_read_frames(rec, 5)))
    assert reads == [(i, min(i + 11, frames)) for i in range(0, frames, 11)]
    assert [i for i, _ in windows] == list(range(0, frames, 5))
    for i, window in windows:
        np.testing.assert_array_equal(window, traces[i : i + 5])
    columns = [3, 0, 2]
    routed = list(_scan_windows(rec, frames, 5, 11, columns))
    np.testing.assert_array_equal(np.concatenate([w for _, w in routed]), traces[:, columns])
    dataset.chunks = (100_000_000, 2)
    assert _scan_read_frames(rec, 5) == 5


def test_scan_summary_discloses_saturation_detection_enabled(monkeypatch) -> None:
    monkeypatch.setattr(
        "maxone_mea.artifacts.load_recording", lambda *args, **kwargs: _saturated_recording()
    )

    merged, candidates, summary = scan_artifacts(
        Path("fake.h5"), _scan_channel_qc(), _scan_config()
    )

    assert summary["saturation_detection_enabled"] is True
    assert candidates["reason"].str.contains("saturation").any()
    assert not merged.empty


def test_scan_summary_discloses_disabled_saturation_detection(monkeypatch) -> None:
    monkeypatch.setattr(
        "maxone_mea.artifacts.load_recording", lambda *args, **kwargs: _saturated_recording()
    )

    _, candidates, summary = scan_artifacts(
        Path("fake.h5"),
        _scan_channel_qc(),
        _scan_config(adc_min_count=None, adc_max_count=None, hard_mask_candidate_reasons=[]),
    )

    assert summary["saturation_detection_enabled"] is False
    assert not candidates["reason"].str.contains("saturation").any()


def _common_mode_recording() -> _FakeRecording:
    traces = np.full((1000, 4), 512, dtype=np.int64)
    # 0.1 s common-mode deflection of 18 counts = 6 single-channel sigma
    # (mad_sigma_count = 3.0) on every channel simultaneously.
    traces[100:200, :] += 18
    return _FakeRecording(traces, fs=1000.0)


def test_common_median_detector_flags_moderate_common_mode(monkeypatch) -> None:
    # The thresholded statistic is the cross-channel median of 4 channels whose
    # sd is ~1.2533*3/sqrt(4) ~= 1.88 counts, so an 18-count deflection is
    # ~9.6 sigma of the statistic. Under the old per-single-channel-sigma
    # normalization it read as only 6 "sigma" and a threshold of 8 could never
    # fire on it; other test configs disable the detector with 1e9 on purpose.
    monkeypatch.setattr(
        "maxone_mea.artifacts.load_recording", lambda *args, **kwargs: _common_mode_recording()
    )

    merged, candidates, summary = scan_artifacts(
        Path("fake.h5"),
        _scan_channel_qc(),
        _scan_config(common_median_threshold_sigma=8.0),
    )

    flagged = candidates.loc[candidates["reason"].str.contains("common_median")]
    assert not flagged.empty
    assert flagged["start_s"].min() == pytest.approx(0.1)
    assert (flagged["max_common_median_sigma"] >= 8.0).all()
    # common_median stays a diagnostic candidate: it never hard-masks on its own.
    assert merged.empty
    assert summary["n_hard_mask_candidate_bins"] == 0


def test_saturation_mask_reason_with_null_adc_limits_raises() -> None:
    # Default config ships hard_mask_candidate_reasons=[saturation] with null
    # ADC limits: the mask would be silently empty, so it must fail loudly
    # (before any recording I/O).
    with pytest.raises(ValueError, match="adc_min_count"):
        scan_artifacts(
            Path("fake.h5"),
            _scan_channel_qc(),
            _scan_config(adc_min_count=None, adc_max_count=None),
        )


def test_local_rails_on_electrode_outside_common_subset_cross_chunk_boundary(monkeypatch):
    from maxone_mea.intervals import bad_for_recording

    traces = np.full((1000, 25), 512)
    traces[460:560, 13] = 1023
    traces[700, 13] = 1023
    rec = _FakeRecording(traces, 1000)
    qc = pd.DataFrame({"channel_id": list(map(str, range(25))), "is_good": True,
                       "x_um": np.arange(25), "y_um": 0, "mad_sigma_count": 3.0})
    monkeypatch.setattr("maxone_mea.artifacts.load_recording", lambda *a, **k: rec)
    intervals, candidates, summary = scan_artifacts("r.h5", qc, _scan_config(channel_count=2))
    assert summary["shared_bad_fraction"] == 0
    assert summary["additional_local_bad_fraction"] == pytest.approx(.1)
    assert summary["bad_fraction"] == pytest.approx(.1)
    assert summary["rail_duration_s_by_channel"]["13"] == .101
    assert (summary["n_scan_channels"], summary["n_saturation_scan_channels"]) == (2, 25)
    assert list(intervals.channel_id) == ["13"]
    assert intervals.iloc[0].start_s == .46
    assert intervals.iloc[0].stop_s == .56
    assert candidates.iloc[0].source == "channel_rail_scan"
    assert bad_for_recording(intervals, "r", ("12",)).empty


def test_late_noise_on_unselected_channel_is_reviewed_without_blanking(monkeypatch):
    traces = np.tile(np.array([-3, 3])[:, None], (500, 4))
    traces[500:, 1] *= 4
    rec = _FakeRecording(traces, 1000)
    qc = _scan_channel_qc().assign(rms_count=3)
    monkeypatch.setattr("maxone_mea.artifacts.load_recording", lambda *a, **kw: rec)
    mask, candidates, summary = scan_artifacts(
        "r.h5", qc, _scan_config(channel_count=2, adc_min_count=None, adc_max_count=None,
                                 hard_mask_candidate_reasons=[])
    )
    flagged = candidates.loc[candidates.source == "channel_noise_review"]
    assert flagged[["channel_id", "start_s", "stop_s", "rms_ratio"]].values.tolist() == [["1", .5, 1., 4.]]
    assert summary["n_rms_scan_channels"] == 4 and mask.empty


def test_integer_common_median_one_count_is_not_diagnostic_of_motion(monkeypatch):
    raw = np.full((500, 4), 512, dtype=np.uint16)
    raw[100:200] += 1
    raw[300:400] += 2
    monkeypatch.setattr("maxone_mea.artifacts.load_recording", lambda *args, **kw: _FakeRecording(raw, 1000))
    qc = _scan_channel_qc()
    qc["mad_sigma_count"] = 0.12
    config = _scan_config(common_median_threshold_sigma=12, voltage_threshold_sigma=50)
    merged, bins, summary = scan_artifacts(Path("fake.h5"), qc, config)
    assert merged.empty
    assert summary["voltage_scan_hpf_applied_s"] == 0.0
    assert summary["n_adc_resolution_limited_bins"] == 1
    assert list(bins.triage_class) == ["adc_resolution_limited", "likely_non_biological_artifact"]
    assert list(bins.reason) == ["common_median", "common_median"]
    assert np.allclose(bins.max_common_median_sigma * summary["common_median_sd_count"], [1.0, 2.0])
