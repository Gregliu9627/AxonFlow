"""Phase 1 (P0) upstream scientific hardening positive and negative control tests."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from scipy.signal import butter, sosfiltfilt

from maxone_mea.artifacts import (
    reconcile_channel_qc_with_artifacts,
    scan_artifacts,
)
from maxone_mea.drift_audit import audit_recording_drift
from maxone_mea.features import assign_quality_tiers
from maxone_mea.lfp import (
    apply_lfp_reference_matrix,
    audit_global_cmr_synchrony_cancellation,
    identify_off_tissue_reference_channels,
)
from maxone_mea.postprocessing import append_valid_time_quality_metrics
from maxone_mea.preprocessing import (
    apply_cosine_tapered_blanking,
    resolve_channel_blanking_periods,
)
from maxone_mea.stim_blanking import (
    apply_stimulus_pulse_blanking,
    audit_optogenetic_becquerel_artifact,
    pulse_blanking_frame_periods,
    resolve_stimulus_pulses,
)


class _MemRecording:
    """In-memory SpikeInterface-compatible recording stub for deterministic signal tests."""

    def __init__(
        self,
        traces: np.ndarray,
        fs: float,
        channel_ids: list[str] | None = None,
        locations_um: np.ndarray | None = None,
    ) -> None:
        self._traces = np.asarray(traces)
        self.sampling_frequency = float(fs)
        n_ch = self._traces.shape[1]
        self.channel_ids = np.asarray(
            [str(i) for i in range(n_ch)] if channel_ids is None else channel_ids,
            dtype=object,
        )
        if locations_um is None:
            self._locs = np.column_stack([np.arange(n_ch, dtype=float) * 17.5, np.zeros(n_ch, dtype=float)])
        else:
            self._locs = np.asarray(locations_um, dtype=float)
        self.dtype = self._traces.dtype

    def get_total_duration(self) -> float:
        return self._traces.shape[0] / self.sampling_frequency

    def get_num_frames(self) -> int:
        return int(self._traces.shape[0])

    def get_num_channels(self) -> int:
        return int(self._traces.shape[1])

    def get_channel_locations(self) -> np.ndarray:
        return self._locs.copy()

    def select_channels(self, ids) -> "_MemRecording":
        idx_map = {str(ch): pos for pos, ch in enumerate(self.channel_ids)}
        cols = [idx_map[str(ch)] for ch in ids]
        return _MemRecording(
            self._traces[:, cols],
            self.sampling_frequency,
            channel_ids=[str(ch) for ch in ids],
            locations_um=self._locs[cols],
        )

    def get_traces(self, start_frame: int | None = None, end_frame: int | None = None, **_: object) -> np.ndarray:
        s = 0 if start_frame is None else int(start_frame)
        e = self.get_num_frames() if end_frame is None else int(end_frame)
        return self._traces[s:e]


# --------------------------------------------------------------------------- #
# 1. Closed-Loop Two-Stage QC, Flat-Top Clipping & Cosine-Tapered Blanking
# --------------------------------------------------------------------------- #
def test_closed_loop_qc_demotes_single_saturating_electrode_without_blanking_slice(monkeypatch) -> None:
    fs = 1000.0
    n_frames = 10_000  # 10.0 s
    n_channels = 25
    rng = np.random.default_rng(2026)
    traces = np.clip(512 + rng.normal(0.0, 3.0, size=(n_frames, n_channels)).round(), 10, 1010).astype(np.int16)
    # Channel '7' intermittently pins at ADC ceiling 1023 across 20% of the recording (2.0 s total)
    for start in range(500, 8500, 400):
        traces[start : start + 100, 7] = 1023

    rec = _MemRecording(traces, fs=fs)
    monkeypatch.setattr("maxone_mea.artifacts.load_recording", lambda *a, **k: rec)

    qc = pd.DataFrame(
        {
            "channel_id": [str(i) for i in range(n_channels)],
            "is_good": [True] * n_channels,
            "qc_label": ["good"] * n_channels,
            "exclusion_reason": [""] * n_channels,
            "x_um": np.arange(n_channels, dtype=float) * 17.5,
            "y_um": np.zeros(n_channels, dtype=float),
            "mad_sigma_count": np.full(n_channels, 3.0),
            "rms_count": np.full(n_channels, 3.0),
        }
    )
    cfg = {
        "reader": "auto",
        "channel_count": 8,
        "scan_chunk_duration_s": 1.0,
        "metric_bin_s": 0.05,
        "voltage_threshold_sigma": 10.0,
        "channel_occupancy_threshold": 0.5,
        "common_median_threshold_sigma": 12.0,
        "saturation_occupancy_threshold": 0.2,
        "local_saturation_min_s": 0.005,
        "pad_before_s": 0.0,
        "pad_after_s": 0.0,
        "merge_gap_s": 0.0,
        "include_condition_transitions": False,
        "hard_mask_candidate_reasons": ["saturation"],
        "adc_min_count": 0,
        "adc_max_count": 1023,
        "max_channel_local_bad_fraction": 0.005,
    }

    raw_intervals, candidates, raw_summary = scan_artifacts(Path("slice.h5"), qc, cfg, recording_id="slice")
    # Without closed-loop demotion, common clean time loses 20% because of channel 7 alone!
    assert raw_summary["bad_fraction"] == pytest.approx(0.20)
    assert len(raw_intervals) == 20

    eff_qc, eff_intervals, demotion = reconcile_channel_qc_with_artifacts(
        qc, candidates, raw_summary, cfg
    )
    assert demotion["demoted_channel_ids"] == ["7"]
    assert demotion["n_good_channels_after"] == 24
    assert demotion["bad_fraction_after_demotion"] == 0.0
    assert demotion["saved_common_recording_fraction"] == pytest.approx(0.20)
    assert eff_intervals.empty
    ch7_row = eff_qc.loc[eff_qc["channel_id"] == "7"].iloc[0]
    assert bool(ch7_row["is_good"]) is False
    assert bool(ch7_row["demoted_by_artifact_scan"]) is True
    assert "chronic_local_saturation" in str(ch7_row["exclusion_reason"])


def test_flat_top_clipping_and_burst_vs_artifact_triage(monkeypatch) -> None:
    fs = 2000.0
    n_frames = 2000  # 1.0 s
    rng = np.random.default_rng(7)
    traces = (512.0 + rng.normal(0.0, 2.0, size=(n_frames, 8))).round().astype(np.int16)
    # 1) Analog flat-top clipping at +600 (well below digital rail 1023) for 5 ms (10 samples) on ch 2
    traces[200:212, 2] = 600
    # 2) Non-biological smooth common-mode plateau (+40 counts across all channels, no HF spikes) at 0.40-0.45s
    traces[800:900, :] += 40
    # 3) Biological-like synchronous multi-channel burst (common slow envelope + staggered fast spikes) at 0.70-0.75s
    traces[1400:1500, :] -= 20
    for f in range(1405, 1485, 10):
        for ch in range(6):
            sf = f + (ch % 5)
            traces[sf, ch] -= 35
            traces[sf + 1, ch] += 25

    rec = _MemRecording(traces, fs=fs)
    monkeypatch.setattr("maxone_mea.artifacts.load_recording", lambda *a, **k: rec)
    qc = pd.DataFrame(
        {
            "channel_id": [str(i) for i in range(8)],
            "is_good": [True] * 8,
            "x_um": np.arange(8, dtype=float) * 17.5,
            "y_um": np.zeros(8, dtype=float),
            "mad_sigma_count": np.full(8, 2.0),
            "median_count": np.full(8, 512.0),
        }
    )
    cfg = {
        "reader": "auto",
        "channel_count": 8,
        "scan_chunk_duration_s": 0.5,
        "metric_bin_s": 0.05,
        "voltage_threshold_sigma": 8.0,
        "channel_occupancy_threshold": 0.5,
        "common_median_threshold_sigma": 8.0,
        "saturation_occupancy_threshold": 0.5,
        "local_saturation_min_s": 0.005,
        "flat_top_min_s": 0.003,
        "flat_top_amplitude_sigma": 8.0,
        "flat_top_max_step_count": 0.0,
        "burst_hf_occupancy_min": 0.25,
        "pad_before_s": 0.0,
        "pad_after_s": 0.0,
        "merge_gap_s": 0.0,
        "include_condition_transitions": False,
        "hard_mask_candidate_reasons": ["saturation", "flat_top_clipping"],
        "adc_min_count": 0,
        "adc_max_count": 1023,
    }
    intervals, candidates, summary = scan_artifacts(Path("triage.h5"), qc, cfg, recording_id="triage")
    assert summary["flat_top_detection_enabled"] is True
    flat_cands = candidates.loc[candidates["source"] == "channel_flat_top_scan"]
    assert len(flat_cands) == 1
    assert flat_cands.iloc[0]["channel_id"] == "2"
    assert not intervals.empty

    # Check non-biological plateau vs HF burst triage
    plateau_bins = candidates.loc[
        (candidates["source"] == "voltage_scan")
        & (candidates["start_s"] >= 0.39)
        & (candidates["stop_s"] <= 0.46)
    ]
    burst_bins = candidates.loc[
        (candidates["source"] == "voltage_scan")
        & (candidates["start_s"] >= 0.69)
        & (candidates["stop_s"] <= 0.76)
    ]
    assert not plateau_bins.empty
    assert (plateau_bins["triage_class"] == "likely_non_biological_artifact").all()
    assert not burst_bins.empty
    assert (burst_bins["triage_class"] == "likely_biological_burst").any()


def test_cosine_tapered_blanking_and_per_channel_isolation_suppresses_filter_ringing() -> None:
    fs = 20_000.0
    n_frames = 4000
    # DC offset / low-frequency drift where hard zeroing creates a sharp step
    t = np.arange(n_frames, dtype=np.float32) / fs
    base = (80.0 * np.sin(2.0 * np.pi * 25.0 * t))[:, None] * np.ones((1, 4), dtype=np.float32)

    bad = pd.DataFrame(
        [
            {"recording_id": "r1", "channel_id": None, "start_s": 0.050, "stop_s": 0.060},
            {"recording_id": "r1", "channel_id": "2", "start_s": 0.120, "stop_s": 0.125},
        ]
    )
    shared, local_map = resolve_channel_blanking_periods(
        bad, "r1", ["0", "1", "2", "3"], fs, n_frames, local_mask_scope="per_channel"
    )
    assert list(local_map.keys()) == [2]

    hard_zeroed = apply_cosine_tapered_blanking(
        base, 0, shared_periods=shared, local_periods_by_col=local_map, taper_frames=0
    )
    tapered = apply_cosine_tapered_blanking(
        base, 0, shared_periods=shared, local_periods_by_col=local_map, taper_frames=60  # 3 ms
    )
    # 1. Exact zero inside shared [1000, 1200) across ALL channels
    assert np.all(tapered[1000:1200, :] == 0.0)
    # 2. Per-channel local mask [2400, 2500) zeros ONLY column 2; columns 0, 1, 3 are untouched!
    assert np.all(tapered[2400:2500, 2] == 0.0)
    np.testing.assert_allclose(tapered[2300:2600, [0, 1, 3]], base[2300:2600, [0, 1, 3]])

    # 3. High-pass filter ringing outside [1000-60, 1200+60) is markedly smaller with cosine taper
    sos = butter(3, [300.0 / (fs / 2.0), 6000.0 / (fs / 2.0)], btype="bandpass", output="sos")
    filt_hard = sosfiltfilt(sos, hard_zeroed, axis=0)
    filt_taper = sosfiltfilt(sos, tapered, axis=0)
    assert np.max(np.abs(filt_taper[:, 0])) < 0.35 * np.max(np.abs(filt_hard[:, 0]))


# --------------------------------------------------------------------------- #
# 2. Longitudinal Drift & Z-Axis Coupling Decay Audit
# --------------------------------------------------------------------------- #
def _make_spike_waveform(fs: float, half_width_ms: float = 0.25) -> np.ndarray:
    t_ms = np.linspace(-1.0, 2.0, int(round(3.0 * fs / 1000.0)), dtype=np.float32)
    sigma = half_width_ms / 2.355
    neg = -np.exp(-0.5 * (t_ms / sigma) ** 2)
    pos = 0.30 * np.exp(-0.5 * ((t_ms - 0.45) / (1.6 * sigma)) ** 2)
    return neg + pos


def test_drift_audit_distinguishes_z_coupling_decay_from_true_activity_rundown() -> None:
    fs = 10_000.0
    duration_s = 60.0  # 6 windows of 10 s
    n_frames = int(duration_s * fs)
    n_channels = 8
    wf = _make_spike_waveform(fs)
    wf_len = len(wf)
    pre = wf_len // 3

    # Case A: Z-axis coupling relaxation — constant true spike rate (25 Hz/ch),
    # constant background noise (sigma=1.0), but spike amplitude shrinks from 6.0x to 4.3x!
    rng_a = np.random.default_rng(101)
    traces_z = rng_a.normal(0.0, 1.0, size=(n_frames, n_channels)).astype(np.float32)
    for w in range(6):
        amp_scale = 6.0 - w * (1.7 / 5.0)  # 6.0 sigma -> 4.3 sigma (-28% amplitude, slips under 5 sigma!)
        w_f0, w_f1 = int(w * 10 * fs) + pre + 5, int((w + 1) * 10 * fs) - wf_len - 5
        for ch in range(n_channels):
            spike_frames = np.linspace(w_f0 + ch * 13, w_f1, 250, dtype=int)
            for sf in spike_frames:
                traces_z[sf - pre : sf - pre + wf_len, ch] += amp_scale * wf

    rec_z = _MemRecording(traces_z, fs=fs)
    df_z, sum_z = audit_recording_drift(
        rec_z,
        config={"window_s": 10.0, "min_valid_window_s": 5.0, "apply_ap_bandpass": False, "apply_cmr": False},
        recording_id="z_decay",
    )
    assert sum_z["primary_status"] == "Z_AXIS_COUPLING_DECAY"
    assert "Z_AXIS_COUPLING_DECAY" in sum_z["flags"]
    assert sum_z["late_to_early_fixed_5sigma_ratio"] < 0.55
    assert sum_z["late_to_early_fixed_4sigma_ratio"] > sum_z["late_to_early_fixed_5sigma_ratio"] + 0.20

    # Case B: True biological firing-rate rundown — amplitude stays pinned at 7.0x, rate drops 25 Hz -> 6 Hz
    rng_b = np.random.default_rng(202)
    traces_run = rng_b.normal(0.0, 1.0, size=(n_frames, n_channels)).astype(np.float32)
    rates = [250, 220, 170, 120, 80, 60]
    for w, count in enumerate(rates):
        w_f0, w_f1 = int(w * 10 * fs) + pre + 5, int((w + 1) * 10 * fs) - wf_len - 5
        for ch in range(n_channels):
            spike_frames = np.linspace(w_f0 + ch * 13, w_f1, count, dtype=int)
            for sf in spike_frames:
                traces_run[sf - pre : sf - pre + wf_len, ch] += 7.0 * wf

    rec_run = _MemRecording(traces_run, fs=fs)
    _, sum_run = audit_recording_drift(
        rec_run,
        config={"window_s": 10.0, "min_valid_window_s": 5.0, "apply_ap_bandpass": False, "apply_cmr": False},
        recording_id="true_rundown",
    )
    assert sum_run["primary_status"] == "TRUE_ACTIVITY_RUNDOWN_OR_MODULATION"
    assert "Z_AXIS_COUPLING_DECAY" not in sum_run["flags"]
    assert sum_run["late_to_early_spike_amp_p90_ratio"] == pytest.approx(1.0, rel=0.12)


def test_drift_audit_flags_xy_mechanical_shift() -> None:
    fs = 10_000.0
    n_frames = int(40.0 * fs)
    wf = _make_spike_waveform(fs)
    wf_len, pre = len(wf), len(wf) // 3
    rng = np.random.default_rng(303)
    traces = rng.normal(0.0, 1.0, size=(n_frames, 8)).astype(np.float32)
    # First 20 s active on ch 0-1 (x = 0..17.5 um); next 20 s jumps to ch 6-7 (x = 105..122.5 um)
    for sf in np.linspace(200, int(20 * fs) - 200, 300, dtype=int):
        traces[sf - pre : sf - pre + wf_len, 0] += 7.0 * wf
        traces[sf - pre : sf - pre + wf_len, 1] += 7.0 * wf
    for sf in np.linspace(int(20 * fs) + 200, n_frames - 200, 300, dtype=int):
        traces[sf - pre : sf - pre + wf_len, 6] += 7.0 * wf
        traces[sf - pre : sf - pre + wf_len, 7] += 7.0 * wf

    rec = _MemRecording(traces, fs=fs)
    _, summary = audit_recording_drift(
        rec,
        config={"window_s": 10.0, "min_valid_window_s": 5.0, "apply_ap_bandpass": False, "apply_cmr": False},
    )
    assert "XY_MECHANICAL_SHIFT" in summary["flags"]
    assert summary["max_xy_shift_um"] > 80.0


# --------------------------------------------------------------------------- #
# 3. Stimulus Pulse Resolution (3 Sources), 20 Hz Evoked Blanking & High-K+ Guard
# --------------------------------------------------------------------------- #
def _write_minimal_maxwell_h5_with_events(path: Path, event_frames: list[int], fs: float = 20_000.0) -> None:
    with h5py.File(path, "w") as h5:
        h5.create_dataset("/version", data=np.array([b"20160704"]))
        h5.create_dataset("/mxw_version", data=np.array([b"2.0"]))
        h5.create_dataset("/assay/inputs/spike_only", data=np.array([0]))
        base = h5.create_group("/data_store/data0000")
        base.create_dataset("groups/routed/raw", data=np.full((4, 2000), 512, dtype=np.uint16))
        base.create_dataset("groups/routed/frame_nos", data=np.arange(1000, 3000, dtype=np.int64))
        base.create_dataset("groups/routed/channels", data=np.arange(4, dtype=np.int32))
        map_dt = np.dtype([("channel", "<i4"), ("electrode", "<i4"), ("x", "<f4"), ("y", "<f4")])
        mapping = np.array([(i, 100 + i, i * 17.5, 0.0) for i in range(4)], dtype=map_dt)
        base.create_dataset("settings/mapping", data=mapping)
        base.create_dataset("settings/sampling", data=np.array([fs], dtype=np.float64))
        base.create_dataset("settings/hpf", data=np.array([300.0], dtype=np.float64))
        base.create_dataset("settings/gain", data=np.array([512.0], dtype=np.float64))
        base.create_dataset("settings/lsb", data=np.array([3.3 / 1024], dtype=np.float64))
        ev_dt = np.dtype([("frameno", "<i8")])
        base.create_dataset("events", data=np.array([(f,) for f in event_frames], dtype=ev_dt))


def test_resolve_stimulus_pulses_merges_h5_train_specs_and_external_csv(tmp_path: Path) -> None:
    h5_path = tmp_path / "rec01.h5"
    # raw_frame_start = 1000, fs = 20000 -> frame 1200 = 0.010 s, frame 1600 = 0.030 s
    _write_minimal_maxwell_h5_with_events(h5_path, [1200, 1600], fs=20_000.0)

    train_specs = pd.DataFrame(
        [{"recording_id": "rec01", "train_id": "t1", "stim_type": "electrical", "start_s": 0.050, "frequency_hz": 100.0, "n_pulses": 3}]
    )
    ext_csv = tmp_path / "ttl.csv"
    # 0.01002 s collides within 0.1 ms of H5's 0.010 s and should deduplicate cleanly
    pd.DataFrame(
        {"recording_id": ["rec01", "rec01"], "pulse_time_s": [0.01002, 0.090], "stim_type": ["electrical", "optogenetic"]}
    ).to_csv(ext_csv, index=False)

    resolved = resolve_stimulus_pulses(
        recording_id="rec01",
        duration_s=0.100,
        h5_path=h5_path,
        pulses_table=ext_csv,
        train_specs=train_specs,
    )
    assert resolved["pulse_time_s"].tolist() == pytest.approx([0.01002, 0.030, 0.050, 0.060, 0.070, 0.090], abs=1e-4)
    assert {"maxwell_h5_events", "train_spec", "external_table"} <= set(resolved["source"])


def test_20hz_electrical_stimulation_preserves_4ms_evoked_spikes_unlike_naive_mask(monkeypatch) -> None:
    fs = 20_000.0
    duration_s = 1.0
    n_frames = int(duration_s * fs)
    rng = np.random.default_rng(42)
    traces = (512.0 + rng.normal(0.0, 1.5, size=(n_frames, 4))).astype(np.float32)

    wf = _make_spike_waveform(fs, half_width_ms=0.25)
    wf_len, pre = len(wf), len(wf) // 3

    # 10 pulses at 20 Hz (every 50 ms from 0.10 s to 0.55 s)
    pulse_times = 0.10 + np.arange(10) * 0.050
    evoked_lat_s = 0.004  # +4.0 ms monosynaptic evoked spike!
    for pt in pulse_times:
        pf = int(round(pt * fs))
        # Huge saturating electrical stimulus artifact [0, +0.8 ms] pinned to 1023
        traces[pf : pf + 16, :] = 1023.0
        # Genuine -22 count (~15 sigma) evoked spike at +4.0 ms on channel 0
        ef = int(round((pt + evoked_lat_s) * fs))
        traces[ef - pre : ef - pre + wf_len, 0] += 22.0 * wf

    rec = _MemRecording(traces.round().astype(np.int16), fs=fs)
    monkeypatch.setattr("maxone_mea.artifacts.load_recording", lambda *a, **k: rec)
    qc = pd.DataFrame(
        {
            "channel_id": ["0", "1", "2", "3"],
            "is_good": [True] * 4,
            "x_um": [0.0, 17.5, 35.0, 52.5],
            "y_um": [0.0] * 4,
            "mad_sigma_count": [1.5] * 4,
        }
    )
    # Standard default.yaml pad/merge values
    scan_cfg = {
        "reader": "auto",
        "channel_count": 4,
        "scan_chunk_duration_s": 0.5,
        "metric_bin_s": 0.01,
        "voltage_threshold_sigma": 10.0,
        "channel_occupancy_threshold": 0.25,
        "common_median_threshold_sigma": 12.0,
        "saturation_occupancy_threshold": 0.10,
        "local_saturation_min_s": 0.0005,
        "pad_before_s": 0.010,
        "pad_after_s": 0.020,
        "merge_gap_s": 0.050,
        "include_condition_transitions": False,
        "hard_mask_candidate_reasons": ["saturation"],
        "adc_min_count": 0,
        "adc_max_count": 1023,
    }

    # 1) WITHOUT pulses: [-10 ms, +20 ms] + 50 ms merge_gap merges the entire 20 Hz train into one giant blank!
    naive_bad, _, _ = scan_artifacts(Path("evoked.h5"), qc, scan_cfg, recording_id="evoked")
    assert not naive_bad.empty
    assert float((naive_bad["stop_s"] - naive_bad["start_s"]).sum()) > 0.45

    # 2) WITH pulses: known stimuli are exempted from bad_intervals, and pre-filter blanking preserves all 10 +4ms spikes!
    pulses_df = pd.DataFrame(
        {
            "recording_id": "evoked",
            "pulse_id": [f"p{i}" for i in range(len(pulse_times))],
            "train_id": "t1",
            "stim_type": "electrical",
            "pulse_time_s": pulse_times,
            "blank_before_ms": 0.2,
            "blank_after_ms": 1.5,
            "source": "train_spec",
        }
    )
    aware_bad, _, aware_sum = scan_artifacts(
        Path("evoked.h5"), qc, scan_cfg, recording_id="evoked", pulses=pulses_df
    )
    assert aware_bad.empty
    assert aware_sum["n_stimulus_exempt_candidates"] > 0

    periods = pulse_blanking_frame_periods(pulses_df, "evoked", fs, n_frames)
    centered = traces - np.median(traces, axis=0, keepdims=True)
    blanked = apply_stimulus_pulse_blanking(centered, 0, periods)
    sos = butter(3, [300.0 / (fs / 2.0), 6000.0 / (fs / 2.0)], btype="bandpass", output="sos")
    filtered = sosfiltfilt(sos, blanked, axis=0)

    detected_evoked = 0
    for pt in pulse_times:
        win_f0 = int(round((pt + 0.0025) * fs))
        win_f1 = int(round((pt + 0.0060) * fs))
        if float(np.min(filtered[win_f0:win_f1, 0])) < -12.0:
            detected_evoked += 1
    assert detected_evoked == 10


def test_optogenetic_becquerel_artifact_screen() -> None:
    fs = 10_000.0
    rng = np.random.default_rng(99)
    traces = rng.normal(0.0, 1.5, size=(10_000, 4)).astype(np.float32)
    pulses = pd.DataFrame(
        {"recording_id": ["r1"] * 5, "stim_type": ["optogenetic"] * 5, "pulse_time_s": [0.1, 0.3, 0.5, 0.7, 0.9]}
    )
    # Channel 1 & 2 sit inside the blue LED spot and experience a +25 count Becquerel step at t=0
    for pt in pulses["pulse_time_s"]:
        f0 = int(round(pt * fs))
        traces[f0 : f0 + 100, [1, 2]] += 25.0
    rec = _MemRecording(traces, fs=fs)
    report = audit_optogenetic_becquerel_artifact(rec, pulses, "r1").set_index("channel_id")
    assert report.loc["1", "becquerel_suspect"] == True  # noqa: E712
    assert report.loc["2", "becquerel_suspect"] == True  # noqa: E712
    assert report.loc["0", "becquerel_suspect"] == False  # noqa: E712
    assert report.loc["3", "becquerel_suspect"] == False  # noqa: E712


def test_depolarizing_high_k_challenge_protects_unit_curation_tiers() -> None:
    fs = 1000.0
    total_s = 1200.0  # 0-600s baseline, 600-1200s High-K+ depolarizing challenge
    rng = np.random.default_rng(11)
    rec = _MemRecording(rng.normal(0.0, 1.0, size=(int(total_s * fs), 2)), fs=fs)

    # Neuron fires steadily in baseline (0-600s) with stable amplitude (-10 +- 0.5),
    # then enters physiological depolarization block in High-K+ (briefly shrinks to -2, then silent 620-1200s)
    base_spikes = np.arange(1.0, 600.0, 0.5)
    chal_spikes = np.arange(600.5, 620.0, 0.2)
    all_spikes = np.concatenate([base_spikes, chal_spikes])
    amps = np.concatenate(
        [
            rng.normal(-10.0, 0.4, size=len(base_spikes)),
            np.linspace(-9.0, -1.5, len(chal_spikes)),
        ]
    )

    events = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e1", "phase": "baseline_ACSF", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 600.0},
            {"recording_id": "r1", "event_id": "e2", "phase": "challenge_high_KCl", "condition": "KCl_25mM", "role": "challenge_depolarizing", "start_s": 600.0, "stop_s": 1200.0},
        ]
    )
    base_metrics = pd.DataFrame(
        {
            "unit_id": ["u1"],
            "num_spikes": [len(all_spikes)],
            "snr": [10.0],
            "isi_violations_ratio": [0.01],
            "amplitude_cutoff": [0.02],
            # Whole-recording amplitude_cv_range is inflated (>0.50) by High-K+ depolarization block!
            "amplitude_cv_range": [0.85],
            "drift_ptp": [5.0],
            "isolation_distance": [45.0],
            "l_ratio": [0.02],
            "nn_hit_rate": [0.96],
            "nn_miss_rate": [0.02],
        }
    )
    curation_cfg = {
        "lenient": {"num_spikes_min": 100, "snr_min": 3.0, "isi_violations_ratio_max": 0.5},
        "strict": {"num_spikes_min": 500, "snr_min": 5.0, "isi_violations_ratio_max": 0.1, "amplitude_cutoff_max": 0.15},
        "enhanced_strict": {
            "num_spikes_min": 500,
            "snr_min": 5.0,
            "isi_violations_ratio_max": 0.1,
            "amplitude_cutoff_max": 0.15,
            "amplitude_cv_range_max": 0.50,
            "presence_ratio_min": 0.80,
            "drift_ptp_max": 50.0,
            "isolation_distance_min": 20.0,
            "l_ratio_max": 0.20,
            "nn_hit_rate_min": 0.90,
            "nn_miss_rate_max": 0.10,
        },
    }

    # Without challenge-aware events: whole-recording presence (~0.52) and amplitude_cv_range (0.85) fail enhanced_strict!
    unaware = append_valid_time_quality_metrics(
        base_metrics,
        recording=rec,
        spike_times_s_by_unit={"u1": all_spikes},
        extremum_amplitude_by_unit={"u1": 10.0},
        extremum_channel_index_by_unit={"u1": 0},
        bad_intervals=None,
        recording_id="r1",
    )
    unaware_tiered = assign_quality_tiers(unaware, curation_cfg).iloc[0]
    assert unaware_tiered["quality_tier_enhanced"] == "not_high_confidence"

    # With challenge-aware events: baseline presence is 1.0 and baseline amplitude CV is ~0.04 -> passes!
    protected = append_valid_time_quality_metrics(
        base_metrics,
        recording=rec,
        spike_times_s_by_unit={"u1": all_spikes},
        extremum_amplitude_by_unit={"u1": 10.0},
        extremum_channel_index_by_unit={"u1": 0},
        bad_intervals=None,
        recording_id="r1",
        events=events,
        spike_amplitudes_by_unit={"u1": amps},
    )
    prot_tiered = assign_quality_tiers(protected, curation_cfg).iloc[0]
    assert prot_tiered["presence_ratio_reference_span"] == pytest.approx(1.0)
    assert prot_tiered["amplitude_cv_range_reference_span"] < 0.15
    assert prot_tiered["quality_tier_enhanced"] == "SUA_high_confidence_sensitivity"
    assert prot_tiered["tier_metric_basis"] == "challenge_protected_valid_time"


# --------------------------------------------------------------------------- #
# 4. Off-Tissue & Local-Annulus LFP Referencing
# --------------------------------------------------------------------------- #
def test_off_tissue_and_local_annulus_lfp_references_preserve_synchronous_oscillation() -> None:
    fs = 1000.0
    t = np.arange(4000, dtype=np.float32) / fs
    # 20 on-slice channels (70% of array!) carry a genuine synchronous 6 Hz theta oscillation;
    # 10 off-tissue bath channels carry 0 biological signal; ALL 30 share a 2 Hz perfusion artifact.
    n_tissue, n_bath = 20, 10
    n_total = n_tissue + n_bath
    theta_bio = 15.0 * np.sin(2.0 * np.pi * 6.0 * t)
    perfusion_cm = 25.0 * np.sin(2.0 * np.pi * 2.0 * t)

    traces = np.zeros((len(t), n_total), dtype=np.float32)
    traces[:, :n_tissue] += theta_bio[:, None]
    traces[:, :] += perfusion_cm[:, None]

    # 1) Global CMR cancels 100% of the synchronous 6 Hz theta AND injects -theta onto bath channels!
    cmr_audit = audit_global_cmr_synchrony_cancellation(traces)
    assert cmr_audit["synchrony_cancellation_warning"] is True
    global_cmr = apply_lfp_reference_matrix(traces, reference_scope="global", operator="median")
    assert np.std(global_cmr[:, 0]) < 1e-4  # Biological theta completely destroyed!
    assert np.std(global_cmr[:, 25]) > 10.0  # Ghost -theta injected into silent bath!

    # 2) Off-tissue bath reference removes 100% of 2 Hz perfusion noise and preserves 100% of 6 Hz theta!
    qc = pd.DataFrame(
        {
            "channel_id": [str(i) for i in range(n_total)],
            "is_good": [True] * n_total,
            "mad_sigma_count": [5.0] * n_tissue + [1.2] * n_bath,
        }
    )
    mua = pd.DataFrame(
        {
            "channel_id": [str(i) for i in range(n_total)],
            "firing_rate_hz": [8.0] * n_tissue + [0.0] * n_bath,
        }
    )
    verdict = identify_off_tissue_reference_channels(qc, mua, min_channels=8)
    assert verdict["eligible"] is True
    assert set(verdict["reference_channel_ids"]) == {str(i) for i in range(n_tissue, n_total)}

    ref_cols = [int(ch) for ch in verdict["reference_channel_ids"]]
    off_ref = apply_lfp_reference_matrix(
        traces, reference_scope="off_tissue", operator="median", ref_column_indices=ref_cols
    )
    np.testing.assert_allclose(off_ref[:, 0], theta_bio, atol=1e-4)
    np.testing.assert_allclose(off_ref[:, 25], np.zeros_like(theta_bio), atol=1e-4)

    # 3) Local annulus reference preserves focal sink while removing broad background
    gx, gy = np.meshgrid(np.arange(6) * 50.0, np.arange(5) * 50.0)
    locs = np.column_stack([gx.ravel(), gy.ravel()])  # 30 channels on 50 um grid
    focal = np.tile(perfusion_cm[:, None], (1, 30)).astype(np.float32)
    focal[:, 14] += theta_bio  # Focal local LFP sink at center channel 14
    annulus_ref = apply_lfp_reference_matrix(
        focal, reference_scope="local_annulus", operator="median", locations_um=locs, annulus_radius_um=(45.0, 120.0)
    )
    np.testing.assert_allclose(annulus_ref[:, 14], theta_bio, atol=1e-4)
