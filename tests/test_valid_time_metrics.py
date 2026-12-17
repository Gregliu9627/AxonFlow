"""Valid-time (mask-aware) quality-metric companions and their tier gating.

The SpikeInterface originals span the full recording including artifact-masked
(zeroed) time; the corrected columns recompute the duration-sensitive
denominators on valid time only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from maxone_mea.features import assign_quality_tiers
from maxone_mea.postprocessing import (
    append_valid_time_quality_metrics,
    compute_valid_noise_levels,
    merged_valid_intervals,
    presence_ratio_valid_time,
)


class _FakeRecording:
    """Just enough of a recording for the noise/duration helpers."""

    def __init__(self, traces: np.ndarray, fs: float) -> None:
        self._traces = np.asarray(traces, dtype=float)
        self.sampling_frequency = float(fs)

    def get_num_frames(self) -> int:
        return len(self._traces)

    def get_num_channels(self) -> int:
        return self._traces.shape[1]

    def get_traces(self, start_frame: int, end_frame: int, **_: object) -> np.ndarray:
        return self._traces[start_frame:end_frame]


def _bad_intervals(rows: list[tuple[float, float]], recording_id: str = "r1") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "recording_id": [recording_id] * len(rows),
            "start_s": [start for start, _ in rows],
            "stop_s": [stop for _, stop in rows],
        }
    )


def _masked_recording(
    total_s: float, fs: float, bad: list[tuple[float, float]], seed: int = 0
) -> _FakeRecording:
    rng = np.random.default_rng(seed)
    traces = rng.normal(0.0, 1.0, size=(int(total_s * fs), 2))
    for start_s, stop_s in bad:
        traces[int(start_s * fs) : int(stop_s * fs)] = 0.0  # the artifact mask
    return _FakeRecording(traces, fs)


def test_merged_valid_intervals_merges_and_clips() -> None:
    bad = _bad_intervals([(10.0, 20.0), (15.0, 30.0), (95.0, 200.0)])
    intervals = merged_valid_intervals(100.0, bad, "r1")
    assert intervals == [(0.0, 10.0), (30.0, 95.0)]
    # Another recording's artifacts must not mask this one.
    assert merged_valid_intervals(100.0, bad, "other") == [(0.0, 100.0)]


def test_valid_noise_excludes_zeroed_spans() -> None:
    fs = 1000.0
    bad = [(20.0, 70.0)]
    recording = _masked_recording(100.0, fs, bad)
    valid = merged_valid_intervals(100.0, _bad_intervals(bad), "r1")

    valid_noise = compute_valid_noise_levels(
        recording, valid, num_chunks=20, chunk_duration_s=1.0, seed=0
    )
    # Naive full-duration MAD (what a whole-recording sampler converges to)
    # is deflated by the 50% zeroed span.
    full = recording.get_traces(0, recording.get_num_frames())
    full_noise = 1.4826 * np.median(np.abs(full - np.median(full, axis=0)), axis=0)

    assert np.all(valid_noise > full_noise)
    assert valid_noise == pytest.approx(np.ones(2), rel=0.15)


@pytest.mark.parametrize("n_chunks, frames", [(1, 15), (4, 25), (3, 18)])
def test_channel_major_mad_preserves_original_samples_and_exact_estimator(n_chunks, frames):
    source = np.random.default_rng(1023).normal(size=(200, 9))
    before = source.copy()
    sampled = []

    class Views(_FakeRecording):
        def get_traces(self, start_frame, end_frame, **kwargs):
            sampled.append(before[start_frame:end_frame])
            return source[start_frame:end_frame]

    noise = compute_valid_noise_levels(
        Views(source, 1000), [(0.0, 0.09), (0.11, 0.2)],
        num_chunks=n_chunks, chunk_duration_s=frames / 1000, seed=17,
    )
    all_samples = np.concatenate(sampled)
    ref = 1.4826 * np.median(np.abs(all_samples - np.median(all_samples, axis=0)), axis=0)
    np.testing.assert_array_equal(source, before)
    np.testing.assert_array_equal(noise, ref)


def test_valid_noise_refuses_a_fully_masked_recording() -> None:
    recording = _masked_recording(10.0, 1000.0, [(0.0, 10.0)])
    with pytest.raises(ValueError, match="no artifact-free time"):
        compute_valid_noise_levels(recording, [], seed=0)


def test_presence_ratio_valid_time_excludes_mostly_masked_bins() -> None:
    valid = [(0.0, 50.0)]
    spikes = np.arange(0.5, 50.0, 0.5)  # occupies every valid bin
    corrected = presence_ratio_valid_time(spikes, 100.0, valid, bin_duration_s=10.0)
    assert corrected == 1.0
    # The plain full-duration ratio would have been 0.5 (5 of 10 bins).
    plain = presence_ratio_valid_time(
        spikes, 100.0, [(0.0, 100.0)], bin_duration_s=10.0
    )
    assert plain == 0.5


def test_append_valid_time_metrics_scales_isi_by_valid_over_total() -> None:
    fs = 1000.0
    bad = [(40.0, 60.0)]
    recording = _masked_recording(100.0, fs, bad)
    metrics = pd.DataFrame(
        {
            "unit_id": ["1", "2"],
            "isi_violations_ratio": [0.05, 0.2],
            "snr": [5.0, 3.0],
        }
    )
    result = append_valid_time_quality_metrics(
        metrics,
        recording=recording,
        spike_times_s_by_unit={
            "1": np.arange(0.5, 40.0, 0.5),
            "2": np.arange(60.5, 100.0, 0.5),
        },
        extremum_amplitude_by_unit={"1": 10.0, "2": 6.0},
        extremum_channel_index_by_unit={"1": 0, "2": 1},
        bad_intervals=_bad_intervals(bad),
        recording_id="r1",
        postprocessing_config={"quality_metric_seed": 0},
    )
    assert result["total_duration_s"].iloc[0] == pytest.approx(100.0)
    assert result["valid_duration_s"].iloc[0] == pytest.approx(80.0)
    assert result["masked_fraction"].iloc[0] == pytest.approx(0.2)
    # Hill's ratio is linear in T, so the correction is exactly valid/total.
    assert result["isi_violations_ratio_valid_time"].tolist() == pytest.approx(
        [0.05 * 0.8, 0.2 * 0.8]
    )
    # Noise from valid chunks is ~1.0, so SNR is ~ the template amplitude.
    assert result["snr_valid_noise"].tolist() == pytest.approx([10.0, 6.0], rel=0.15)
    assert result["presence_ratio_valid_time"].notna().all()
    # SpikeInterface originals are left untouched.
    assert result["isi_violations_ratio"].tolist() == [0.05, 0.2]
    assert result["snr"].tolist() == [5.0, 3.0]


def test_append_valid_time_metrics_matches_originals_without_a_mask() -> None:
    fs = 1000.0
    recording = _masked_recording(60.0, fs, [])
    metrics = pd.DataFrame({"unit_id": ["1"], "isi_violations_ratio": [0.07]})
    result = append_valid_time_quality_metrics(
        metrics,
        recording=recording,
        spike_times_s_by_unit={"1": np.arange(0.5, 60.0, 1.0)},
        extremum_amplitude_by_unit={"1": 8.0},
        extremum_channel_index_by_unit={"1": 0},
        bad_intervals=None,
        recording_id="r1",
        postprocessing_config={},
    )
    assert result["masked_fraction"].iloc[0] == 0.0
    assert result["isi_violations_ratio_valid_time"].iloc[0] == pytest.approx(0.07)
    assert result["snr_valid_noise"].iloc[0] == pytest.approx(8.0, rel=0.15)
    assert result["presence_ratio_valid_time"].iloc[0] == 1.0


def test_tier_gate_prefers_the_corrected_columns() -> None:
    config = {
        "lenient": {"num_spikes_min": 100, "snr_min": 3.0, "isi_violations_ratio_max": 0.5},
        "strict": {"num_spikes_min": 500, "snr_min": 5.0, "isi_violations_ratio_max": 0.1},
    }
    corrected = pd.DataFrame(
        {
            "unit_id": ["1", "2"],
            "num_spikes": [900, 900],
            # Originals computed over masked time would fail strict ...
            "snr": [4.0, 4.0],
            "isi_violations_ratio": [0.3, 0.3],
            # ... but the mask-aware companions pass it for unit 1.
            "snr_valid_noise": [6.0, 4.0],
            "isi_violations_ratio_valid_time": [0.05, 0.3],
        }
    )
    result = assign_quality_tiers(corrected, config).set_index("unit_id")
    assert result.loc["1", "quality_tier"] == "SUA_strict"
    assert result.loc["2", "quality_tier"] == "SUA_lenient"
    # Failure reasons name the column actually consulted.
    assert "fail:snr_valid_noise" in result.loc["2", "quality_tier_reason"]
    assert (result["tier_metric_basis"] == "valid_time").all()

    legacy = corrected.drop(columns=["snr_valid_noise", "isi_violations_ratio_valid_time"])
    legacy_result = assign_quality_tiers(legacy, config).set_index("unit_id")
    assert (legacy_result["tier_metric_basis"] == "full_duration").all()
    assert legacy_result.loc["1", "quality_tier"] == "SUA_lenient"

    # A NaN corrected value falls back to the original instead of failing as
    # missing.
    nan_corrected = corrected.copy()
    nan_corrected.loc[:, "snr_valid_noise"] = np.nan
    nan_result = assign_quality_tiers(nan_corrected, config).set_index("unit_id")
    assert "missing:" not in nan_result.loc["1", "quality_tier_reason"]
    assert nan_result.loc["1", "quality_tier"] == "SUA_lenient"


def test_presence_uses_complete_bins_and_only_clean_spikes():
    assert np.isnan(presence_ratio_valid_time(np.array([10]), 30, [(0, 30)]))
    assert presence_ratio_valid_time(np.array([1, 60]), 60.06, [(0, 60.06)]) == 1
    assert presence_ratio_valid_time(np.array([60.01]), 60.06, [(0, 60.06)]) == 0
    assert presence_ratio_valid_time(np.array([40, 59]), 60, [(0, 40)]) == 0
    assert presence_ratio_valid_time(np.array([59.9, 120]), 120, [(0, 120)]) == .5
