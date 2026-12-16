"""Contracts exercised by the public MaxOne 20160704 and MaxTwo 10 kHz fixtures."""

import h5py
import numpy as np
import pandas as pd
import pytest
import typer

from maxone_mea.cli_human.commands import _check_project_ap_bands
from maxone_mea.cli_human.excel_sheet import _measure_h5_quick
from maxone_mea.io import inspect_maxwell_h5, load_recording, read_mapping
from maxone_mea.preprocessing import validate_ap_band
from maxone_mea.vendor_spikes import _assign_conditions, export_vendor_spikes


def make_legacy(path):
    frame = (1 << 24) + 65534
    clock = frame + np.arange(12)
    raw = np.tile(np.arange(1028, dtype=np.uint16)[:, None], (1, len(clock)))
    raw[-2], raw[-1] = clock & 65535, clock >> 16
    with h5py.File(path, "w") as h:
        h["version"] = [b"20160704"]
        h["sig"] = raw
        h["settings/gain"] = [512.0]
        h["settings/lsb"] = [6.25e-6]
        h["settings/hpf"] = [300.0]
        h["mapping"] = np.array(
            [(359, 5000, 10.0, 20.0), (364, 4000, 30.0, 40.0), (1023, 6000, 50.0, 60.0)],
            dtype=[("channel", "i4"), ("electrode", "i4"), ("x", "f8"), ("y", "f8")],
        )
        h["proc0/spikeTimes"] = np.array(
            [(frame + tick, 364, -6.0) for tick in [-3, 0, 1, 2, 2, 11, 12]],
            dtype=[("frameno", "i8"), ("channel", "i4"), ("amplitude", "f4")],
        )
    return frame


def test_legacy_maxone_mapping_clock_and_vendor(tmp_path):
    p = tmp_path / "record.raw.h5"
    start = make_legacy(p)
    info = inspect_maxwell_h5(p)
    assert info.n_channels == 3 and info.n_frames == 12
    assert (info.raw_frame_start, info.raw_frame_stop_exclusive) == (start, start + 12)
    assert info.vendor_spike_count == 7
    assert read_mapping(p).channel_id.tolist() == [359, 364, 1023]
    hdr = _measure_h5_quick(p)
    assert hdr["n_channels"] == 3 and hdr["hpf_hz"] == 300 and hdr["sampling_rate_hz"] == 20000
    rec = load_recording(p, reader_kwargs={"stream_id": "well000"})
    assert rec.get_traces().shape == (12, 3)
    np.testing.assert_array_equal(rec.get_traces()[2], [359, 364, 1023])
    np.testing.assert_array_equal(rec.get_traces(channel_ids=["1023", "359"])[0], [1023, 359])
    np.testing.assert_array_equal(rec.get_property("electrode"), [5000, 4000, 6000])
    np.testing.assert_allclose(rec.get_channel_gains(), 6.25)
    import spikeinterface as si

    restored = si.load(rec.to_dict())
    np.testing.assert_array_equal(restored.get_traces(), rec.get_traces())
    events = pd.DataFrame([dict(event_id="A", condition="test", start_s=0.0, stop_s=info.duration_s)])
    sp, rates, _, summary = export_vendor_spikes(p, events, block_size=4)
    assert summary["n_spikes_outside_raw_removed"] == 2
    assert summary["n_duplicate_vendor_rows_dropped"] == 1
    np.testing.assert_array_equal(sp.frame_no_relative, [0, 1, 2, 11])
    assert rates.n_spikes.sum() == 4
    with pytest.raises(ValueError, match="well000"):
        load_recording(p, reader_kwargs={"stream_id": "well001"})


def test_legacy_rejects_bad_clock_or_auxiliary_channels(tmp_path):
    p = tmp_path / "record.h5"
    make_legacy(p)
    with h5py.File(p, "r+") as h:
        h["sig"][-2, 5] = 0
    with pytest.raises(ValueError, match="backwards"):
        inspect_maxwell_h5(p)
    with h5py.File(p, "r+") as h:
        h["mapping"][1] = (1026, 4000, 30.0, 40.0)
    with pytest.raises(ValueError, match="mapping"):
        load_recording(p)


def test_legacy_gap_masks_vendor_spike(tmp_path):
    p = tmp_path / "record.h5"
    make_legacy(p)
    with h5py.File(p, "r+") as h:
        h["sig"][-2, 2:] += 1
    ev = pd.DataFrame([dict(event_id="A", condition="test", start_s=0.0, stop_s=0.0006)])
    spikes, rates, _, summary = export_vendor_spikes(p, ev)
    assert summary["frame_nos_remapped"] and summary["n_spikes_on_dropped_frames"] == 2
    # The missing tick is excluded. The clock now extends through tick 12.
    np.testing.assert_array_equal(
        spikes.loc[spikes.included_in_condition_rates, "frame_no_relative"], [0, 1, 10, 11]
    )
    assert rates.n_spikes.sum() == 4


def test_project_checks_waveform_band_in_advance(capsys):
    cfg = {"preprocessing": {"freq_min_hz": 300, "freq_max_hz": 6000}}
    df = pd.DataFrame({"recording_id": ["one", "two"], "sampling_rate_hz": [20000, 10000]})
    _check_project_ap_bands(df, cfg, sorting=False)
    assert "two: Invalid AP band" in capsys.readouterr().err
    with pytest.raises(typer.BadParameter, match="5000 Hz"):
        _check_project_ap_bands(df, cfg, sorting=True)
    for bad in [299, np.nan, 5000, np.inf]:
        with pytest.raises(ValueError, match="Nyquist"):
            validate_ap_band(10000, dict(freq_min_hz=300, freq_max_hz=bad))
    cfg["preprocessing"]["freq_max_hz"] = 4500
    _check_project_ap_bands(df, cfg, sorting=True)


def test_condition_labels_across_blocks_gaps_and_empty_input():
    events = pd.DataFrame(dict(start_s=[2.0, 0.0], stop_s=[3.0, 1.0], event_id=[7, 9], condition=["a", "b"]))
    t = np.resize(np.array([-1.0, 0.0, 0.9, 1.0, 2.0, 3.0, np.nan, np.inf]), 500013)
    conditions, ids = _assign_conditions(t, events)
    for begin, end, label, number in [(0.0, 1.0, "b", 9), (2.0, 3.0, "a", 7)]:
        mask = (t >= begin) & (t < end)
        assert (conditions[mask] == label).all() and (ids[mask] == number).all()
    assert (ids[~np.isin(t, [0.0, 0.9, 2.0])] == "UNASSIGNED").all()
    assert (_assign_conditions(t[:2], pd.DataFrame())[0] == "UNASSIGNED").all()


def test_filter_blocks_match_whole_array_with_exempt_frames():
    from scipy.signal import butter, sosfiltfilt

    from maxone_mea.artifacts import _highpass_rms_by_channel

    rng = np.random.default_rng(293)
    sos = butter(3, 0.03, btype="highpass", output="sos")
    raw = rng.integers(0, 1024, (7001, 139)).astype(np.float32)
    keep = np.arange(len(raw)) % 54 != 0
    centered = raw - np.median(raw[keep], axis=0)
    hp = sosfiltfilt(sos, centered, axis=0, padlen=15).astype(np.float32)
    clean = hp[keep]
    delta = clean - np.median(clean, axis=0, keepdims=True)
    expected = np.sqrt(np.mean(np.square(delta), axis=0, dtype=np.float64)).astype(np.float32)
    np.testing.assert_array_equal(_highpass_rms_by_channel(raw, keep, sos, sosfiltfilt), expected)


def test_well_selection_must_be_unambiguous(tmp_path):
    from maxone_mea.io import AmbiguousMaxwellSelection, _discover_maxwell_datastore

    p = tmp_path / "maxtwo.raw.h5"
    with h5py.File(p, "w") as handle:
        for i, (well, rec) in enumerate([(0, 0), (1, 0), (1, 1)]):
            base = handle.create_group(f"data_store/data{i:04d}")
            base["well_id"] = [well]
            base["recording_id"] = [rec]
        with pytest.raises(AmbiguousMaxwellSelection, match="stream_id"):
            _discover_maxwell_datastore(handle)
        with pytest.raises(AmbiguousMaxwellSelection, match="rec_name"):
            _discover_maxwell_datastore(handle, well="1")
        assert _discover_maxwell_datastore(handle, well="well000") == "/data_store/data0000"
        assert _discover_maxwell_datastore(handle, well="1", rec="1") == "/data_store/data0002"
    with pytest.raises(AmbiguousMaxwellSelection):
        _measure_h5_quick(p)
