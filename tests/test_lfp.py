from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from maxone_mea.lfp import (
    LFP_GATE_HARD_CEILING_HZ,
    assess_lfp_eligibility,
    band_power_from_psd,
    compute_band_timecourse,
    compute_condition_psd,
    compute_lfp_coherence,
    compute_lfp_spectrogram,
    relative_band_power,
    require_lfp_eligibility,
    total_band_power,
    valid_analysis_windows,
    welch_psd,
)


BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "low_gamma": (30, 80),
}
GATE_CONFIG = {"max_hardware_hpf_hz": 5.0, "require_continuous_stream": True}


def test_gate_refuses_300hz_hpf() -> None:
    verdict = assess_lfp_eligibility(300.0, spike_only=False, has_continuous_stream=True, config=GATE_CONFIG)
    assert verdict["eligible"] is False
    assert verdict["status"] == "not_valid_for_standard_lfp"


def test_gate_accepts_1hz_hpf_with_continuous_stream() -> None:
    verdict = assess_lfp_eligibility(1.0, spike_only=False, has_continuous_stream=True, config=GATE_CONFIG)
    assert verdict["eligible"] is True
    assert verdict["status"] == "candidate_wideband_for_lfp"


def test_gate_hard_ceiling_cannot_be_configured_away() -> None:
    # Regression: max_hardware_hpf_hz had no ceiling, so a user config with
    # e.g. 400 Hz turned a 300 Hz-HPF (AP setting) recording into candidate
    # LFP. The gate must refuse a 300 Hz file under ANY configuration.
    config = {"max_hardware_hpf_hz": 400.0, "require_continuous_stream": True}
    verdict = assess_lfp_eligibility(
        300.0, spike_only=False, has_continuous_stream=True, config=config
    )
    assert verdict["eligible"] is False
    assert verdict["status"] == "not_valid_for_standard_lfp"
    assert verdict["configured_max_hardware_hpf_hz"] == 400.0
    assert verdict["effective_max_hardware_hpf_hz"] == LFP_GATE_HARD_CEILING_HZ
    assert verdict["max_hardware_hpf_hz"] == LFP_GATE_HARD_CEILING_HZ
    assert "hard" in verdict["max_hardware_hpf_warning"]
    # Even an HPF just above the ceiling stays ineligible under the same config.
    above_ceiling = assess_lfp_eligibility(
        LFP_GATE_HARD_CEILING_HZ + 1.0,
        spike_only=False,
        has_continuous_stream=True,
        config=config,
    )
    assert above_ceiling["eligible"] is False


def test_gate_records_configured_and_effective_hpf_without_clamp() -> None:
    verdict = assess_lfp_eligibility(
        1.0, spike_only=False, has_continuous_stream=True, config=GATE_CONFIG
    )
    assert verdict["configured_max_hardware_hpf_hz"] == 5.0
    assert verdict["effective_max_hardware_hpf_hz"] == 5.0
    assert verdict["max_hardware_hpf_warning"] is None


def test_gate_reports_not_available_for_spike_only() -> None:
    verdict = assess_lfp_eligibility(1.0, spike_only=True, has_continuous_stream=False, config=GATE_CONFIG)
    assert verdict["eligible"] is False
    assert verdict["status"] == "not_available"


def test_require_eligibility_raises_when_enforced() -> None:
    verdict = assess_lfp_eligibility(300.0, spike_only=False, has_continuous_stream=True, config=GATE_CONFIG)
    try:
        require_lfp_eligibility(verdict, enforce=True)
    except ValueError as error:
        assert "not standard LFP" in str(error)
    else:  # pragma: no cover - the gate must stop ineligible LFP work
        raise AssertionError("require_lfp_eligibility must raise on an ineligible recording")
    # With enforcement off, the same verdict must not raise.
    require_lfp_eligibility(verdict, enforce=False)


def test_band_power_localizes_a_known_oscillation() -> None:
    fs = 1000.0
    t = np.arange(0, 20, 1 / fs)
    rng = np.random.default_rng(1)
    signal = np.sin(2 * np.pi * 10.0 * t) + 0.02 * rng.standard_normal(t.size)
    freqs, psd = welch_psd(np.column_stack([signal, signal]), fs, segment_s=4.0, overlap=0.5)
    assert psd.shape[1] == 2
    powers = band_power_from_psd(freqs, psd, BANDS)
    dominant = max(BANDS, key=lambda band: float(np.nanmean(powers[band])))
    assert dominant == "alpha"


def test_relative_band_power_is_a_fraction() -> None:
    fs = 1000.0
    t = np.arange(0, 20, 1 / fs)
    signal = np.sin(2 * np.pi * 6.0 * t)  # theta
    freqs, psd = welch_psd(signal, fs, segment_s=4.0, overlap=0.5)
    powers = band_power_from_psd(freqs, psd, BANDS)
    total = total_band_power(freqs, psd, 0.5, 300.0)
    relative = relative_band_power(powers, total)
    fractions = np.array([float(np.nanmean(relative[band])) for band in BANDS])
    assert np.nanmax(fractions) <= 1.0 + 1e-6
    assert float(np.nanmean(relative["theta"])) > float(np.nanmean(relative["alpha"]))


def test_band_power_nan_when_band_outside_resolution() -> None:
    freqs = np.array([0.0, 100.0, 200.0])
    psd = np.array([1.0, 1.0, 1.0])
    powers = band_power_from_psd(freqs, psd, {"delta": (1, 4)})
    assert np.isnan(powers["delta"])


def test_declared_bands_tile_total_power_exactly() -> None:
    # Rectangular (df * sum) integration over half-open [low, high) masks puts
    # each frequency bin in exactly one band, so bands that tile the analysis
    # range sum exactly to the total (trapezoid dropped a strip per boundary).
    fs = 1000.0
    t = np.arange(0, 20, 1 / fs)
    rng = np.random.default_rng(7)
    traces = rng.standard_normal((t.size, 2))
    freqs, psd = welch_psd(traces, fs, segment_s=4.0, overlap=0.5)
    powers = band_power_from_psd(freqs, psd, BANDS)
    total = total_band_power(freqs, psd, 1.0, 80.0)
    tiled = np.sum([powers[band] for band in BANDS], axis=0)
    np.testing.assert_allclose(tiled, total, rtol=1e-10)


def test_valid_windows_never_bridge_a_masked_gap() -> None:
    bad = pd.DataFrame({"start_s": [10.0], "stop_s": [12.0]})
    windows = valid_analysis_windows(0.0, 30.0, bad, chunk_s=60.0, min_window_s=4.0)
    assert windows == [(0.0, 10.0), (12.0, 30.0)]


def test_valid_windows_drop_short_segments_and_respect_chunking() -> None:
    bad = pd.DataFrame({"start_s": [9.0], "stop_s": [11.0]})
    # 0..9 is kept (>= min), the 11..13 tail is only 2 s and must be dropped.
    windows = valid_analysis_windows(0.0, 13.0, bad, chunk_s=5.0, min_window_s=4.0)
    assert (0.0, 5.0) in windows and (5.0, 9.0) in windows
    assert all(stop - start >= 4.0 for start, stop in windows)
    assert all(not (11.0 <= start < 13.0) for start, stop in windows)


class _StubRecording:
    """Minimal recording adapter: only what the spectral estimators call."""

    def __init__(self, traces: np.ndarray, sampling_frequency: float) -> None:
        self._traces = np.asarray(traces, dtype=float)
        self.sampling_frequency = float(sampling_frequency)
        self.channel_ids = [f"ch{index}" for index in range(self._traces.shape[1])]

    def get_num_frames(self) -> int:
        return int(self._traces.shape[0])

    def get_traces(self, start_frame: int, end_frame: int, **_: object) -> np.ndarray:
        return self._traces[start_frame:end_frame]


def _independent_noise_recording(duration_s: float, fs: float = 1000.0) -> _StubRecording:
    rng = np.random.default_rng(0)
    return _StubRecording(rng.normal(size=(int(duration_s * fs), 2)), fs)


def _coherence_config(**overrides: object) -> dict:
    config = {
        "bands": {"delta": (1, 4), "theta": (4, 8)},
        "psd_chunk_s": 60.0,
        "min_window_s": 4.0,
        "coherence": {
            "enabled": True,
            "channel_count": 2,
            "max_pairs": 10,
            "segment_s": 4.0,
            "overlap": 0.5,
            "min_segments": 5,
        },
    }
    config["coherence"].update(overrides)
    return config


def _one_event(stop_s: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "recording_id": ["r1"],
            "event_id": ["e1"],
            "condition": ["VEH"],
            "start_s": [0.0],
            "stop_s": [stop_s],
        }
    )


def test_pooled_coherence_of_independent_noise_is_low() -> None:
    recording = _independent_noise_recording(120.0)

    coherence = compute_lfp_coherence(
        recording, _one_event(120.0), _coherence_config(), recording_id="r1",
        output_class="standard_lfp",
    )

    assert coherence["estimable"].all()
    assert coherence["n_welch_segments"].min() > 20
    # Independent signals: pooling across segments drives coherence toward zero.
    assert coherence["mean_coherence"].max() < 0.3


def test_single_segment_windows_cannot_fake_perfect_coherence() -> None:
    # An event chopped into segment-length valid windows yields one Welch
    # segment per window, where per-window coherence is identically 1.0.
    recording = _independent_noise_recording(60.0)
    bad_intervals = pd.DataFrame(
        {
            "recording_id": ["r1"] * 5,
            "start_s": [4.0, 9.0, 14.0, 19.0, 24.0],
            "stop_s": [5.0, 10.0, 15.0, 20.0, 25.0],
        }
    )

    coherence = compute_lfp_coherence(
        recording,
        _one_event(29.0),
        _coherence_config(),
        bad_intervals=bad_intervals,
        recording_id="r1",
        output_class="standard_lfp",
    )

    assert not coherence.empty
    # Six 4 s windows, one Welch segment each. Averaging per-window coherence
    # would report exactly 1.0; pooling the six segments does not.
    assert coherence["n_welch_segments"].max() == 6
    assert coherence["mean_coherence"].max() < 0.9

    strict = compute_lfp_coherence(
        recording,
        _one_event(29.0),
        _coherence_config(min_segments=20),
        bad_intervals=bad_intervals,
        recording_id="r1",
        output_class="standard_lfp",
    )
    assert not strict["estimable"].any()
    assert strict["mean_coherence"].isna().all()


def _spectral_config() -> dict:
    return {
        "freq_min_hz": 0.5,
        "freq_max_hz": 200.0,
        "bands": {"delta": (1, 4), "theta": (4, 8)},
        "welch_segment_s": 4.0,
        "welch_overlap": 0.5,
        "psd_chunk_s": 60.0,
        "min_window_s": 4.0,
        "timecourse_bin_s": 10.0,
        "spectrogram": {"segment_s": 2.0, "overlap": 0.5},
    }


def test_spectral_tables_carry_explicit_output_class() -> None:
    # Regression: residual (300 Hz-HPF, enforcement off) outputs used to be
    # indistinguishable from standard LFP inside the tables; the marker only
    # lived in a sidecar JSON. Every per-row table must now carry output_class.
    recording = _independent_noise_recording(30.0)
    events = _one_event(30.0)
    config = _spectral_config()

    band_power, condition_psd, summary = compute_condition_psd(
        recording, events, config, recording_id="r1", output_class="standard_lfp"
    )
    timecourse = compute_band_timecourse(
        recording, events, config, recording_id="r1", output_class="standard_lfp"
    )
    for table in (band_power, condition_psd, timecourse):
        assert not table.empty
        assert "output_class" in table.columns
        assert set(table["output_class"]) == {"standard_lfp"}
    assert summary["output_class"] == "standard_lfp"

    spectrogram = compute_lfp_spectrogram(
        recording, config, recording_id="r1", output_class="standard_lfp"
    )
    assert spectrogram["output_class"][0] == "standard_lfp"


def test_output_class_is_a_required_argument() -> None:
    # Regression: output_class defaulted to "standard_lfp", so a direct
    # library caller on an ineligible recording silently minted standard_lfp
    # tables. Callers must now declare the class (see assess_lfp_eligibility).
    recording = _independent_noise_recording(30.0)
    events = _one_event(30.0)
    config = _spectral_config()

    with pytest.raises(TypeError):
        compute_condition_psd(recording, events, config, recording_id="r1")
    with pytest.raises(TypeError):
        compute_band_timecourse(recording, events, config, recording_id="r1")
    with pytest.raises(TypeError):
        compute_lfp_spectrogram(recording, config, recording_id="r1")
    with pytest.raises(TypeError):
        compute_lfp_coherence(
            recording, events, _coherence_config(), recording_id="r1"
        )


def test_timecourse_reports_analyzed_duration_alongside_valid_duration() -> None:
    # valid_duration_s counts all clean time in a bin, but Welch runs only on
    # the longest clean sub-interval; analyzed_duration_s must report that.
    recording = _independent_noise_recording(25.0)
    events = _one_event(25.0)
    config = _spectral_config()
    bad_intervals = pd.DataFrame(
        {"recording_id": ["r1"], "start_s": [2.0], "stop_s": [4.0]}
    )

    timecourse = compute_band_timecourse(
        recording,
        events,
        config,
        bad_intervals=bad_intervals,
        recording_id="r1",
        output_class="standard_lfp",
    )

    first = timecourse.loc[timecourse["bin_start_s"] == 0.0].iloc[0]
    # Bin [0, 10): clean [0, 2) and [4, 10) -> 8 s valid, 6 s analyzed.
    assert first["valid_duration_s"] == 8.0
    assert first["analyzed_duration_s"] == 6.0
    assert np.isfinite(first["total_band_power"])
    second = timecourse.loc[timecourse["bin_start_s"] == 10.0].iloc[0]
    assert second["valid_duration_s"] == 10.0
    assert second["analyzed_duration_s"] == 10.0


def test_spectral_tables_stamp_residual_output_class_when_requested() -> None:
    recording = _independent_noise_recording(30.0)
    events = _one_event(30.0)
    config = _spectral_config()
    residual = "300hz_hpf_residual"

    band_power, condition_psd, summary = compute_condition_psd(
        recording, events, config, recording_id="r1", output_class=residual
    )
    timecourse = compute_band_timecourse(
        recording, events, config, recording_id="r1", output_class=residual
    )
    for table in (band_power, condition_psd, timecourse):
        assert set(table["output_class"]) == {residual}
    assert summary["output_class"] == residual

    spectrogram = compute_lfp_spectrogram(
        recording, config, recording_id="r1", output_class=residual
    )
    assert spectrogram["output_class"][0] == residual


def test_coherence_table_carries_output_class_even_when_disabled() -> None:
    recording = _independent_noise_recording(60.0)
    events = _one_event(60.0)

    coherence = compute_lfp_coherence(
        recording, events, _coherence_config(), recording_id="r1",
        output_class="standard_lfp",
    )
    assert "output_class" in coherence.columns
    assert set(coherence["output_class"]) == {"standard_lfp"}

    residual = compute_lfp_coherence(
        recording,
        events,
        _coherence_config(),
        recording_id="r1",
        output_class="300hz_hpf_residual",
    )
    assert set(residual["output_class"]) == {"300hz_hpf_residual"}

    disabled = compute_lfp_coherence(
        recording,
        events,
        {"bands": {"delta": (1, 4)}, "coherence": {"enabled": False}},
        recording_id="r1",
        output_class="standard_lfp",
    )
    assert disabled.empty
    assert "output_class" in disabled.columns


def test_spectrogram_masks_columns_overlapping_bad_intervals() -> None:
    recording = _independent_noise_recording(60.0)
    config = {
        "freq_min_hz": 0.5,
        "freq_max_hz": 200.0,
        "psd_chunk_s": 60.0,
        "spectrogram": {"segment_s": 2.0, "overlap": 0.5},
    }
    bad_intervals = pd.DataFrame(
        {"recording_id": ["r1"], "start_s": [30.0], "stop_s": [35.0]}
    )

    result = compute_lfp_spectrogram(
        recording,
        config,
        bad_intervals=bad_intervals,
        recording_id="r1",
        output_class="standard_lfp",
    )

    times = result["times_s"]
    masked = result["time_is_masked"]
    assert masked[(times >= 31.0) & (times <= 34.0)].all()
    assert not masked[times < 28.0].any()
    assert np.isnan(result["power"][:, masked]).all()
    assert np.isfinite(result["power"][:, ~masked]).all()
    assert result["bad_interval_start_s"].tolist() == [30.0]
    # No channel QC was supplied, so the reduction must not claim otherwise.
    assert result["channel_reduction"][0] == "median_power_of_all_channel_subset"
    assert result["channel_ids"].tolist() == ["ch0", "ch1"]


def test_spectrogram_survives_common_median_reference() -> None:
    # Regression: the spectrogram used to take the cross-channel median of the
    # TRACES and then transform that single signal. build_lfp_recording applies
    # a global-median common reference by default, so the per-frame median of
    # median-referenced traces is ~zero and the spectrogram showed reference
    # residue instead of LFP. Reducing per-channel spectrograms in the POWER
    # domain (as the PSD/band-power paths already did) must keep a genuine
    # per-channel oscillation visible.
    fs = 200.0
    duration_s = 30.0
    t = np.arange(0, duration_s, 1 / fs)
    rng = np.random.default_rng(11)
    n_channels = 6
    phases = 2 * np.pi * np.arange(n_channels) / n_channels
    traces = np.column_stack(
        [
            np.sin(2 * np.pi * 10.0 * t + phase)
            + 0.05 * rng.standard_normal(t.size)
            for phase in phases
        ]
    )
    # Global-median common reference: evenly spread phases make the per-frame
    # cross-channel median ~zero, so each channel keeps its own oscillation.
    referenced = traces - np.median(traces, axis=1, keepdims=True)
    recording = _StubRecording(referenced, fs)
    config = {
        "freq_min_hz": 0.5,
        "freq_max_hz": 90.0,
        "psd_chunk_s": 60.0,
        "spectrogram": {"segment_s": 2.0, "overlap": 0.5, "max_channels": 16},
    }

    result = compute_lfp_spectrogram(
        recording, config, recording_id="r1", output_class="standard_lfp"
    )

    frequencies = result["frequencies_hz"]
    mean_power = np.nanmean(result["power"], axis=1)
    oscillation_band = (frequencies >= 8.0) & (frequencies < 13.0)
    control_band = (frequencies >= 20.0) & (frequencies < 30.0)
    # The 10 Hz oscillation must dominate; the old trace-median reduction left
    # only noise here (the medianed signal was ~zero).
    assert mean_power[oscillation_band].max() > 20 * mean_power[control_band].max()
    peak_frequency = float(frequencies[np.argmax(mean_power)])
    assert 9.0 <= peak_frequency <= 11.0
    assert result["channel_ids"].tolist() == [f"ch{index}" for index in range(n_channels)]


def test_spectrogram_bounds_channel_subset_and_records_ids() -> None:
    rng = np.random.default_rng(3)
    recording = _StubRecording(rng.normal(size=(4000, 8)), 200.0)
    config = {
        "freq_min_hz": 0.5,
        "freq_max_hz": 90.0,
        "psd_chunk_s": 60.0,
        "spectrogram": {"segment_s": 2.0, "overlap": 0.5, "max_channels": 3},
    }

    result = compute_lfp_spectrogram(
        recording, config, recording_id="r1", output_class="standard_lfp"
    )

    # Evenly spaced through the channel list, bounded by max_channels.
    assert result["channel_ids"].tolist() == ["ch0", "ch3", "ch7"]
    assert np.isfinite(result["power"]).all()


def test_local_mask_preserves_unaffected_lfp_channel_exposure():
    import spikeinterface as si
    rng = np.random.default_rng(12)
    rec = si.NumpyRecording(rng.normal(size=(10000, 2)).astype("float32"), sampling_frequency=500)
    mask = pd.DataFrame({"start_s": [8.0], "stop_s": [12.0], "channel_id": ["0"]})
    cfg = dict(freq_min_hz=1, freq_max_hz=100, bands={"theta": (4, 8)}, welch_segment_s=2)
    channels, spectrum, _ = compute_condition_psd(rec, _one_event(20), cfg, mask, "r1", output_class="standard_lfp")
    assert channels.set_index("channel_id").valid_duration_s.to_dict() == {"0": 16, "1": 20}
    assert set(spectrum.valid_duration_s) == {16}
