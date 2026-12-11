from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from maxone_mea.array_waveform_map import (
    draw_waveform_glyph,
    extract_mua_channel_waveforms,
    extract_sua_template_waveforms,
    glyph_crowding,
    plot_array_waveform_map,
)


def _spike_shape(n_samples: int, amplitude: float) -> np.ndarray:
    time = np.linspace(-1.0, 2.0, n_samples)
    trough = -np.exp(-((time - 0.0) ** 2) / 0.02)
    peak = 0.35 * np.exp(-((time - 0.6) ** 2) / 0.10)
    shape = trough + peak
    return amplitude * shape / np.ptp(shape)


class _FakeRecording:
    """Minimal extractor stand-in: spikes planted at known times/channels."""

    def __init__(self, channel_ids, sampling_frequency, n_frames, traces):
        self.channel_ids = np.asarray(channel_ids)
        self.sampling_frequency = float(sampling_frequency)
        self._n_frames = int(n_frames)
        self._traces = traces

    def get_num_frames(self) -> int:
        return self._n_frames

    def get_traces(self, start_frame=None, end_frame=None, channel_ids=None):
        start = 0 if start_frame is None else int(start_frame)
        stop = self._n_frames if end_frame is None else int(end_frame)
        if channel_ids is None:
            columns = list(range(len(self.channel_ids)))
        else:
            lookup = {str(item): index for index, item in enumerate(self.channel_ids)}
            columns = [lookup[str(item)] for item in channel_ids]
        return self._traces[start:stop][:, columns]


def _mua_fixture(monkeypatch):
    sampling_rate = 20_000.0
    n_frames = 60_000
    channels = ["0", "1", "2"]
    traces = np.zeros((n_frames, len(channels)), dtype=float)
    amplitudes = {"0": 120.0, "1": 40.0}
    spike_frames = np.arange(4_000, 40_000, 2_000)
    template = _spike_shape(60, 1.0)
    for channel_index, channel in enumerate(channels):
        if channel not in amplitudes:
            continue
        for frame in spike_frames:
            start = frame - 20
            traces[start : start + len(template), channel_index] += (
                template * amplitudes[channel]
            )

    recording = _FakeRecording(channels, sampling_rate, n_frames, traces)
    # The AP chain is exercised elsewhere; here it must not alter planted shapes.
    monkeypatch.setattr(
        "maxone_mea.preprocessing.apply_ap_signal_processing",
        lambda rec, config: rec,
    )

    spikes = pd.DataFrame(
        {
            "recording_id": "rec1",
            "channel_id": np.repeat(["0", "1", "2"], len(spike_frames)),
            "time_s": np.tile(spike_frames / sampling_rate, 3),
            "time_is_good": True,
            "channel_is_good": True,
        }
    )
    channel_qc = pd.DataFrame(
        {
            "channel_id": channels,
            "x_um": [0.0, 200.0, 400.0],
            "y_um": [0.0, 0.0, 100.0],
            "is_good": [True, True, True],
        }
    )
    return recording, spikes, channel_qc, sampling_rate


def test_mua_map_averages_only_active_masked_channels(monkeypatch) -> None:
    recording, spikes, channel_qc, _ = _mua_fixture(monkeypatch)

    result = extract_mua_channel_waveforms(
        recording,
        spikes,
        channel_qc,
        recording_id="rec1",
        preprocessing_config={"freq_min_hz": 300.0, "freq_max_hz": 6000.0, "common_reference": "median"},
        min_spikes_per_channel=5,
        max_spikes_per_channel=10,
    )

    # Channel 2 has detections but a flat trace: it must be dropped explicitly
    # rather than left in the source data as a row the figure cannot draw.
    assert set(result.summary["channel_id"]) == {"0", "1"}
    assert result.metadata["n_electrodes_above_spike_threshold"] == 3
    assert result.metadata["electrodes_dropped_flat_average"] == ["2"]
    assert result.view == "mua"
    # No verified LSB was supplied, so the map must not claim microvolts.
    assert result.amplitude_unit == "adc_counts"
    amplitudes = dict(zip(result.summary["channel_id"], result.summary["peak_to_peak"]))
    assert amplitudes["0"] > amplitudes["1"]
    assert result.waveforms.shape[0] == 2
    # Each glyph is trough-aligned, so the minimum sits at t=0 by construction.
    for waveform in result.waveforms:
        assert abs(result.time_ms[int(np.argmin(waveform))]) < 0.1


def test_mua_map_respects_masked_time_and_declared_window(monkeypatch) -> None:
    recording, spikes, channel_qc, sampling_rate = _mua_fixture(monkeypatch)
    events = pd.DataFrame(
        {
            "recording_id": ["rec1"],
            "phase": ["baseline_VEHICLE"],
            "start_s": [0.0],
            "stop_s": [1.0],
        }
    )
    bad = pd.DataFrame(
        {"recording_id": ["rec1"], "start_s": [0.0], "stop_s": [0.6]}
    )

    result = extract_mua_channel_waveforms(
        recording,
        spikes,
        channel_qc,
        recording_id="rec1",
        preprocessing_config={"freq_min_hz": 300.0, "freq_max_hz": 6000.0},
        events=events,
        bad_intervals=bad,
        window_label="baseline_VEHICLE",
        min_spikes_per_channel=1,
    )

    clean = result.metadata["clean_windows_s"]
    assert clean == [[0.6, 1.0]]
    # Only spikes inside the surviving 0.6-1.0 s slice may contribute.
    assert result.summary["n_spikes_in_window"].max() <= 4
    with pytest.raises(ValueError, match="no event labelled"):
        extract_mua_channel_waveforms(
            recording,
            spikes,
            channel_qc,
            recording_id="rec1",
            preprocessing_config={"freq_min_hz": 300.0, "freq_max_hz": 6000.0},
            events=events,
            window_label="drug_X",
        )


def test_mua_amplitudes_convert_to_microvolts_only_with_a_verified_lsb(monkeypatch) -> None:
    recording, spikes, channel_qc, _ = _mua_fixture(monkeypatch)
    shared = dict(
        recording_id="rec1",
        preprocessing_config={"freq_min_hz": 300.0, "freq_max_hz": 6000.0},
        min_spikes_per_channel=5,
    )

    counts = extract_mua_channel_waveforms(recording, spikes, channel_qc, **shared)
    microvolts = extract_mua_channel_waveforms(
        recording, spikes, channel_qc, lsb_uv=2.0, **shared
    )

    assert counts.amplitude_unit == "adc_counts"
    assert microvolts.amplitude_unit == "uV"
    assert np.allclose(
        microvolts.summary["peak_to_peak"].to_numpy(float),
        2.0 * counts.summary["peak_to_peak"].to_numpy(float),
    )


def _sua_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    features = pd.DataFrame(
        {
            "unit_id": ["7", "9"],
            "main_channel_id": ["0", "1"],
            "main_channel_x_um": [0.0, 200.0],
            "main_channel_y_um": [0.0, 0.0],
            "unit_x_um": [5.0, 195.0],
            "unit_y_um": [2.0, 1.0],
            "peak_to_peak_amplitude": [150.0, 60.0],
            "spatial_spread_um": [30.0, 25.0],
            "waveform_metric_valid": [True, True],
        }
    )
    time_ms = np.linspace(-1.0, 2.0, 60)
    rows = []
    for unit_id in ("7", "9"):
        shape = _spike_shape(len(time_ms), 1.0)
        rows.append(
            pd.DataFrame(
                {
                    "unit_id": unit_id,
                    "time_ms": time_ms,
                    "normalized_value": shape / np.ptp(shape),
                }
            )
        )
    return features, pd.concat(rows, ignore_index=True)


def test_sua_map_restores_measured_amplitude_from_normalized_templates() -> None:
    features, templates = _sua_fixture()

    result = extract_sua_template_waveforms(features, templates)

    assert result.view == "sua"
    assert list(result.summary["unit_id"]) == ["7", "9"]
    # The normalized template is unit peak-to-peak, so the drawn waveform must
    # recover the amplitude recorded in the feature table.
    measured = dict(zip(result.summary["unit_id"], result.summary["peak_to_peak"]))
    assert measured["7"] == pytest.approx(150.0, rel=1e-6)
    assert measured["9"] == pytest.approx(60.0, rel=1e-6)
    assert list(result.summary["x_um"]) == [0.0, 200.0]


def test_sua_map_honours_the_quality_tier_gate() -> None:
    features, templates = _sua_fixture()
    quality = pd.DataFrame(
        {"unit_id": ["7", "9"], "quality_tier": ["SUA_strict", "multi_unit_or_noise"]}
    )

    result = extract_sua_template_waveforms(
        features, templates, quality_metrics=quality, quality_tiers=["SUA_strict"]
    )

    assert list(result.summary["unit_id"]) == ["7"]


def test_sua_map_requires_a_template_source() -> None:
    features, _ = _sua_fixture()

    with pytest.raises(ValueError, match="no SUA templates available"):
        extract_sua_template_waveforms(features, None)


def test_glyphs_are_shape_normalized_and_flat_traces_are_skipped() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots()
    strong = _spike_shape(60, 200.0)
    weak = _spike_shape(60, 5.0)

    assert draw_waveform_glyph(axis, 0.0, 0.0, strong, width_um=100, height_um=80, color="k")
    assert draw_waveform_glyph(axis, 300.0, 0.0, weak, width_um=100, height_um=80, color="k")
    # A dead flat trace carries no shape and must not be drawn at all.
    assert not draw_waveform_glyph(
        axis, 600.0, 0.0, np.zeros(60), width_um=100, height_um=80, color="k"
    )

    strong_line, weak_line = axis.lines[0], axis.lines[1]
    strong_height = np.ptp(strong_line.get_ydata())
    weak_height = np.ptp(weak_line.get_ydata())
    # Equal drawn height keeps a weak electrode visible; amplitude lives in colour.
    assert strong_height == pytest.approx(weak_height, rel=1e-9)
    assert strong_height == pytest.approx(80.0, rel=1e-9)
    plt.close(figure)


def test_crowding_report_flags_overlapping_glyph_widths() -> None:
    summary = pd.DataFrame({"x_um": [0.0, 50.0, 400.0], "y_um": [0.0, 0.0, 0.0]})

    tight = glyph_crowding(summary, width_um=125.0)
    loose = glyph_crowding(summary, width_um=20.0)

    assert tight["min_nearest_um"] == pytest.approx(50.0)
    assert tight["overlap_fraction"] > loose["overlap_fraction"]
    assert loose["overlap_fraction"] == 0.0


def test_plot_renders_both_views_with_unit_aware_colourbars(monkeypatch) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    recording, spikes, channel_qc, _ = _mua_fixture(monkeypatch)
    mua = extract_mua_channel_waveforms(
        recording,
        spikes,
        channel_qc,
        recording_id="rec1",
        preprocessing_config={"freq_min_hz": 300.0, "freq_max_hz": 6000.0},
        min_spikes_per_channel=5,
        lsb_uv=2.0,
    )
    features, templates = _sua_fixture()
    sua = extract_sua_template_waveforms(features, templates, lsb_uv=2.0)

    figure = plot_array_waveform_map([mua, sua], channel_qc)

    assert len(figure.axes) >= 2
    labels = [text.get_text() for text in figure.findobj(match=plt.Text)]
    assert any("µV" in label for label in labels)
    assert not any("ADC counts" in label for label in labels)
    plt.close(figure)


def test_waveform_table_is_long_form_and_carries_units(monkeypatch) -> None:
    features, templates = _sua_fixture()
    result = extract_sua_template_waveforms(features, templates)

    table = result.waveform_table()

    assert set(table["view"]) == {"sua"}
    assert set(table["amplitude_unit"]) == {"adc_counts"}
    assert table["site_key"].nunique() == 2
    assert len(table) == 2 * result.waveforms.shape[1]
