"""Deep re-audit regression tests for v2.0.4 fixes (Steps 1–4)."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import spikeinterface.core as si

from maxone_mea import artifacts as artifacts_mod
from maxone_mea import io as io_mod
from maxone_mea import lfp as lfp_mod
from maxone_mea.activity_clusters import _gap_safe_train_features
from maxone_mea.array_waveform_map import extract_sua_template_waveforms
from maxone_mea.celltypes import _waveform_shape_features
from maxone_mea.cli_human.reports import build_methods_draft, generate_summary_report_html
from maxone_mea.cluster_downstream import pairwise_inference_contrasts
from maxone_mea.config import load_config
from maxone_mea.contracts import validate_analysis_contracts
from maxone_mea.core.bundle import freeze_canonical_bundle
from maxone_mea.downstream import (
    ChallengeKineticsExtractor,
    EvokedResponseExtractor,
    ExposureClock,
    SubjectInferenceEngine,
    assert_inference_unit_table,
    verify_terminal_viability,
)
from maxone_mea.drift_audit import audit_recording_drift, classify_drift_verdict
from maxone_mea.network import compute_sttc_edges
from maxone_mea.paths import AUTOMATIC_METRICS_NAME, CURATED_METRICS_NAME, ProjectLayout, run_manifest_path
from maxone_mea.postprocessing import (
    append_valid_time_quality_metrics,
    identify_duplicate_unit_candidates,
)
from maxone_mea.provenance import (
    fast_file_hash,
    read_run_manifest,
    stale_manifest_inputs,
    write_run_manifest,
)
from maxone_mea.recipes import run_standard_recipe
from maxone_mea.sorting import load_prepared_binary, write_prepared_binary_metadata
from maxone_mea.stim_blanking import extract_maxwell_h5_pulses, wrap_stimulus_blanking_recording
from maxone_mea.vendor_spikes import export_vendor_spikes
from maxone_mea.waveform_review import (
    SOURCE_METRICS_HASH_COLUMN,
    build_review_units,
    metrics_file_sha256,
)


def _write_maxtwo_h5(
    path: Path,
    *,
    datastore_name: str = "data0001",
    well_id: str = "well001",
    rec_id: str = "rec0001",
    n_channels: int = 4,
    n_frames: int = 2000,
    fs: float = 2000.0,
    frame_start: int = 1000,
    vendor_spike_frames: list[tuple[int, int, float]] | None = None,
    event_frames: list[int] | None = None,
    seed: int = 0,
) -> None:
    rng = np.random.default_rng(seed)
    raw = np.clip(512 + rng.normal(0.0, 2.0, size=(n_channels, n_frames)).round(), 10, 1000).astype(np.uint16)
    with h5py.File(path, "w") as h5:
        h5.create_dataset("/version", data=np.array([b"20190530"]))
        h5.create_dataset("/mxw_version", data=np.array([b"25.1.4.2"]))
        h5.create_dataset("/assay/inputs/spike_only", data=np.array([b"false"]))
        base = h5.create_group(f"/data_store/{datastore_name}")
        base.create_dataset("recording_id", data=np.array([rec_id.encode("ascii")]))
        base.create_dataset("well_id", data=np.array([well_id.encode("ascii")]))
        base.create_dataset("groups/routed/raw", data=raw)
        base.create_dataset("groups/routed/frame_nos", data=np.arange(frame_start, frame_start + n_frames, dtype=np.int64))
        base.create_dataset("groups/routed/channels", data=np.arange(n_channels, dtype=np.uint16))
        map_dt = np.dtype([("channel", "<i4"), ("electrode", "<i4"), ("x", "<f4"), ("y", "<f4")])
        mapping = np.array([(i, 200 + i, i * 17.5, 10.0) for i in range(n_channels)], dtype=map_dt)
        base.create_dataset("settings/mapping", data=mapping)
        base.create_dataset("settings/sampling", data=np.array([fs], dtype=np.float64))
        base.create_dataset("settings/hpf", data=np.array([1.0], dtype=np.float64))
        base.create_dataset("settings/gain", data=np.array([512.0], dtype=np.float64))
        base.create_dataset("settings/lsb", data=np.array([3.3 / 1024], dtype=np.float64))
        if vendor_spike_frames:
            sp_dt = np.dtype([("frameno", "<i8"), ("channel", "<i4"), ("amplitude", "<f4")])
            base.create_dataset("spikes", data=np.array(vendor_spike_frames, dtype=sp_dt))
        if event_frames:
            ev_dt = np.dtype([("frameno", "<i8")])
            base.create_dataset("events", data=np.array([(f,) for f in event_frames], dtype=ev_dt))
        wells = h5.create_group(f"/wells/{well_id}")
        wells[rec_id] = base


# --------------------------------------------------------------------------- #
# 1. Upstream QC, Drift Diagnosis & Stimulus Blanking
# --------------------------------------------------------------------------- #
def test_artifacts_low_rms_not_demoted_and_closed_loop_effective_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    qc = pd.DataFrame(
        [
            {"channel_id": str(i), "x_um": float(i * 17.5), "y_um": 0.0, "is_good": True, "exclusion_reason": ""}
            for i in range(4)
        ]
    )
    cands = pd.DataFrame(
        [
            {"recording_id": "r1", "channel_id": "0", "start_s": float(t), "stop_s": float(t + 5), "reason": "low_rms", "source": "channel_noise_review"}
            for t in range(0, 20, 5)
        ]
        + [
            {"recording_id": "r1", "channel_id": "1", "start_s": float(t), "stop_s": float(t + 5), "reason": "high_rms", "source": "channel_noise_review"}
            for t in range(0, 20, 5)
        ]
    )
    summary = {"recording_id": "r1", "scan_duration_s": 20.0, "rms_scan_window_s": 5.0}
    cfg = {
        "pad_before_s": 0.05,
        "pad_after_s": 0.05,
        "merge_gap_s": 0.1,
        "max_channel_local_bad_fraction": 0.05,
        "max_channel_noise_window_fraction": 0.25,
    }
    eff_qc, _, report = artifacts_mod.reconcile_channel_qc_with_artifacts(qc, cands, summary, cfg)
    eff_idx = eff_qc.set_index("channel_id")
    assert bool(eff_idx.loc["0", "is_good"]) is True
    assert bool(eff_idx.loc["1", "is_good"]) is False
    assert "chronic_noise_drift" in str(eff_idx.loc["1", "exclusion_reason"])
    assert "0" in report["effective_good_channel_ids"]
    assert "1" not in report["effective_good_channel_ids"]

    # End-to-end scan_artifacts populates closed_loop_demotion & n_effective_good_channels
    fs = 1000.0
    rng = np.random.default_rng(101)
    traces = rng.normal(512.0, 2.0, size=(int(6.0 * fs), 8)).astype(np.float32)
    traces[1000:3500, 0] = 1023.0  # chronically saturated single electrode
    rec = si.NumpyRecording(traces_list=[traces], sampling_frequency=fs)
    qc8 = pd.DataFrame(
        [
            {"channel_id": str(i), "x_um": float(i * 20.0), "y_um": 0.0, "mad_sigma_count": 2.0, "rms_count": 2.0, "is_good": True}
            for i in range(8)
        ]
    )
    art_cfg = dict(load_config("default.yaml")["artifact_scan"])
    art_cfg.update(
        {
            "adc_min_count": 0.0,
            "adc_max_count": 1023.0,
            "scan_chunk_duration_s": 2.0,
            "metric_bin_s": 0.01,
            "closed_loop_channel_demotion": True,
            "max_channel_local_bad_fraction": 0.05,
            "max_channel_noise_window_fraction": 0.25,
            "channel_count": 8,
        }
    )
    monkeypatch.setattr(artifacts_mod, "load_recording", lambda *args, **kwargs: rec)
    _, _, scan_sum = artifacts_mod.scan_artifacts(tmp_path / "r1.h5", qc8, art_cfg, recording_id="r1")
    assert scan_sum["n_effective_good_channels"] == 7
    assert "0" not in scan_sum["closed_loop_demotion"]["effective_good_channel_ids"]


def test_drift_audit_silencing_guard_transient_xy_and_spatial_sorting() -> None:
    # A) Pharmacological silencing: strong early spikes -> silent late thermal noise must NOT trigger Z_AXIS_COUPLING_DECAY
    silenced_df = pd.DataFrame(
        [
            {
                "window_index": i,
                "estimable": True,
                "offline_mua_fixed_5sigma_hz": 8.0 if i < 3 else 0.02,
                "offline_mua_fixed_4sigma_hz": 9.0 if i < 3 else 0.40,
                "offline_mua_fixed_6sigma_hz": 7.0 if i < 3 else 0.0,
                "offline_mua_adaptive_5sigma_hz": 8.0 if i < 3 else 0.02,
                "background_mad_median": 2.0,
                "spike_amp_p90": 32.0 if i < 3 else 9.0,
                "spike_amp_p50": 24.0 if i < 3 else 8.2,
                "spike_amp_5sigma_p90": 34.0 if i < 3 else np.nan,
                "spike_amp_5sigma_p50": 25.0 if i < 3 else np.nan,
                "spike_half_width_ms_p50": 0.35,
                "xy_shift_from_ref_um": 1.0,
            }
            for i in range(6)
        ]
    )
    v_sil = classify_drift_verdict(silenced_df)
    assert v_sil["primary_status"] != "Z_AXIS_COUPLING_DECAY"

    # B) Single transient XY jump out of 6 windows must NOT classify as XY_MECHANICAL_SHIFT; sustained >=2 windows DOES
    base_df = pd.DataFrame(
        [
            {
                "window_index": i,
                "estimable": True,
                "offline_mua_fixed_5sigma_hz": 5.0,
                "offline_mua_fixed_4sigma_hz": 6.0,
                "offline_mua_fixed_6sigma_hz": 4.0,
                "offline_mua_adaptive_5sigma_hz": 5.0,
                "background_mad_median": 2.0,
                "spike_amp_p90": 25.0,
                "spike_amp_p50": 18.0,
                "spike_amp_5sigma_p90": 26.0,
                "spike_amp_5sigma_p50": 19.0,
                "spike_half_width_ms_p50": 0.35,
                "xy_shift_from_ref_um": 25.0 if i == 2 else 1.5,
            }
            for i in range(6)
        ]
    )
    assert classify_drift_verdict(base_df)["primary_status"] != "XY_MECHANICAL_SHIFT"
    sustained_df = base_df.copy()
    sustained_df.loc[[4, 5], "xy_shift_from_ref_um"] = 24.0
    assert classify_drift_verdict(sustained_df)["primary_status"] == "XY_MECHANICAL_SHIFT"

    # C) Spatial subsampling sorts good_qc by (x_um, y_um, channel_id) -> permutation-invariant audit
    fs = 2000.0
    rng = np.random.default_rng(42)
    traces = rng.normal(0.0, 2.0, size=(int(10.0 * fs), 10)).astype(np.float32)
    rec = si.NumpyRecording(traces_list=[traces], sampling_frequency=fs)
    locs = np.column_stack([np.arange(10, dtype=float) * 35.0, np.zeros(10)])
    rec.set_channel_locations(locs)
    qc_ordered = pd.DataFrame(
        [{"channel_id": str(i), "x_um": float(i * 35.0), "y_um": 0.0, "is_good": True} for i in range(10)]
    )
    qc_shuffled = qc_ordered.sample(frac=1.0, random_state=7).reset_index(drop=True)
    ts1, _ = audit_recording_drift(rec, qc_ordered, config={"window_s": 5.0, "max_audit_channels": 4}, recording_id="r1")
    ts2, _ = audit_recording_drift(rec, qc_shuffled, config={"window_s": 5.0, "max_audit_channels": 4}, recording_id="r1")
    np.testing.assert_allclose(ts1["background_mad_median"].to_numpy(float), ts2["background_mad_median"].to_numpy(float))


def test_stim_blanking_rail_recovery_bridge_and_segment_kwargs() -> None:
    fs = 20_000.0
    n_samples = int(1.0 * fs)
    traces = np.full((n_samples, 2), 512.0, dtype=np.float32)
    # Pulse at t = 0.500 s (frame 10000); ch 0 stays pinned at ADC rail 1023 through +2.5 ms (frame 10050)
    traces[10_000:10_051, 0] = 1023.0
    traces[10_000:10_020, 1] = 900.0
    rec = si.NumpyRecording(traces_list=[traces], sampling_frequency=fs)
    pulses = pd.DataFrame(
        [{"recording_id": "r1", "pulse_time_s": 0.5, "blank_before_ms": 0.2, "blank_after_ms": 1.5}]
    )
    wrapped = wrap_stimulus_blanking_recording(
        rec,
        pulses,
        recording_id="r1",
        config={
            "adc_min_count": 0.0,
            "adc_max_count": 1023.0,
            "anchor_samples": 5,
            "max_right_scan_samples": 100,
        },
    )
    seg_traces = wrapped.get_traces(start_frame=9_980, end_frame=10_100)
    # Entire rail-pinned recovery tail on ch 0 must be bridged cleanly back to 512 with zero rail step left
    assert float(np.max(np.abs(seg_traces[:, 0] - 512.0))) < 5.0
    assert float(np.max(np.abs(seg_traces[:, 1] - 512.0))) < 5.0
    # _kwargs forwarding remains JSON-serializable for SpikeInterface provenance
    assert wrapped._kwargs["adc_max"] == 1023.0
    assert wrapped._kwargs["anchor_samples"] == 5
    assert wrapped._kwargs["max_right_scan_samples"] == 100
    json.dumps({k: v for k, v in wrapped._kwargs.items() if k != "recording"})


# --------------------------------------------------------------------------- #
# 2. Multi-H5, MaxTwo Non-data0000, uV Scaling, LFP & Postprocessing
# --------------------------------------------------------------------------- #
def test_multi_h5_concatenation_and_maxtwo_non_data0000_datastore(tmp_path: Path) -> None:
    p1 = tmp_path / "part1.raw.h5"
    p2 = tmp_path / "part2.raw.h5"
    _write_maxtwo_h5(
        p1,
        datastore_name="data0001",
        well_id="well001",
        rec_id="rec0001",
        n_frames=2000,
        fs=2000.0,
        frame_start=1000,
        vendor_spike_frames=[(1200, 0, -40.0), (1500, 1, -35.0)],
        event_frames=[1400],
        seed=1,
    )
    _write_maxtwo_h5(
        p2,
        datastore_name="data0001",
        well_id="well001",
        rec_id="rec0001",
        n_frames=3000,
        fs=2000.0,
        frame_start=5000,
        vendor_spike_frames=[(5200, 0, -45.0), (5200, 0, -45.0)],  # intentional duplicate
        event_frames=[5600],
        seed=2,
    )
    joined = f"{p1};{p2}"
    assert io_mod.split_recording_paths(joined) == [p1.resolve(), p2.resolve()]

    info = io_mod.inspect_maxwell_h5(joined, well="well001", rec="rec0001")
    assert info.well_id == "well001"
    assert info.n_frames == 5000
    assert info.duration_s == pytest.approx(2.5)

    mapping = io_mod.read_mapping(p1, well="well001", rec="rec0001")
    assert len(mapping) == 4

    concat_rec = io_mod.load_recording(joined, reader_kwargs={"stream_id": "well001", "rec_name": "rec0001"})
    assert int(concat_rec.get_num_frames()) == 5000

    ev_cat = pd.DataFrame(
        [{"recording_id": "r_cat", "event_id": "e1", "phase": "base", "condition": "ACSF", "start_s": 0.0, "stop_s": 2.5}]
    )
    sp_df, _, _, _ = export_vendor_spikes(joined, ev_cat, recording_id="r_cat")
    # 2 spikes in part1 + 1 deduped spike in part2 = 3; part2 spike shifted by +1.0 s -> 1.10 s
    assert len(sp_df) == 3
    assert float(sp_df["time_s"].max()) == pytest.approx(1.10, abs=1e-4)

    pulses_df = extract_maxwell_h5_pulses(joined, recording_id="r_cat")
    assert len(pulses_df) == 2
    assert pulses_df["pulse_time_s"].tolist() == pytest.approx([0.20, 1.30], abs=1e-4)

    recs_df = pd.DataFrame(
        [{"recording_id": "r_cat", "recording_path": joined, "experimental_unit_id": "s1", "subject_id": "m1", "group": "WT"}]
    )
    ev_df = pd.DataFrame(
        [{"recording_id": "r_cat", "event_id": "e1", "phase": "base", "condition": "ACSF", "start_s": 0.0, "stop_s": 2.0}]
    )
    _, _, _, val = validate_analysis_contracts(recs_df, ev_df, require_source_files=True)
    assert val["valid"] is True


def test_prepared_binary_uv_scale_preservation_and_no_double_scaling(tmp_path: Path) -> None:
    fs = 20_000.0
    data = np.zeros((2000, 4), dtype=np.int16)
    rec = si.NumpyRecording(traces_list=[data], sampling_frequency=fs)
    rec.set_channel_locations(np.column_stack([np.arange(4, dtype=float) * 17.5, np.zeros(4)]))
    rec.set_channel_gains(np.full(4, 6.294, dtype=float))
    rec.set_channel_offsets(np.full(4, -3222.5, dtype=float))

    bin_path = tmp_path / "recording.dat"
    meta_path = tmp_path / "recording_metadata.json"
    bin_path.write_bytes(data.tobytes())
    write_prepared_binary_metadata(bin_path, meta_path, rec, tmp_path / "dummy.h5", {})

    loaded, _ = load_prepared_binary(bin_path, meta_path)
    assert loaded.has_scaleable_traces() is True
    np.testing.assert_allclose(loaded.get_channel_gains(), 6.294)
    np.testing.assert_allclose(loaded.get_channel_offsets(), -3222.5)

    # Already-uV waveform features must NOT be multiplied a second time by lsb_uv
    t_ms = np.linspace(-1.0, 2.0, 61)
    norm_wf = -np.exp(-((t_ms - 0.0) / 0.15) ** 2) + 0.4 * np.exp(-((t_ms - 0.6) / 0.25) ** 2)
    norm_wf = norm_wf / float(np.ptp(norm_wf))
    wf_feats = pd.DataFrame(
        [
            {
                "unit_id": "u1",
                "main_channel_x_um": 10.0,
                "main_channel_y_um": 20.0,
                "peak_to_peak_amplitude": 100.0,
                "amplitude_unit": "uV",
                "waveform_metric_valid": True,
            }
        ]
    )
    tpl_df = pd.DataFrame({"unit_id": "u1", "time_ms": t_ms, "normalized_value": norm_wf})
    res = extract_sua_template_waveforms(wf_feats, tpl_df, lsb_uv=6.294)
    assert res.amplitude_unit == "uV"
    assert float(res.summary.loc[0, "peak_to_peak"]) == pytest.approx(100.0, rel=1e-2)


def test_lfp_prefilter_bad_interval_blanking_and_single_pass_local_psd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fs = 2000.0
    n_samples = int(12.0 * fs)
    t = np.arange(n_samples, dtype=float) / fs
    traces = np.tile((10.0 * np.sin(2.0 * np.pi * 10.0 * t))[:, None], (1, 4)).astype(np.float32)
    # Huge rail-step saturation artifact in [4.0, 5.0) s
    traces[int(4.0 * fs) : int(5.0 * fs), :] = 50_000.0
    rec = si.NumpyRecording(traces_list=[traces], sampling_frequency=fs)
    rec.set_channel_locations(np.column_stack([np.arange(4, dtype=float) * 80.0, np.zeros(4)]))
    bad_df = pd.DataFrame([{"recording_id": "r1", "channel_id": None, "start_s": 4.0, "stop_s": 5.0}])

    lfp_cfg = {
        "freq_min_hz": 1.0,
        "freq_max_hz": 100.0,
        "target_fs_hz": 500.0,
        "reference": "none",
        "bad_interval_taper_ms": 20.0,
    }
    monkeypatch.setattr(io_mod, "load_recording", lambda *args, **kwargs: rec)
    lfp_blanked = lfp_mod.build_lfp_recording(tmp_path / "r1.h5", lfp_cfg, bad_intervals=bad_df, recording_id="r1")
    lfp_unblanked = lfp_mod.build_lfp_recording(tmp_path / "r1.h5", lfp_cfg, bad_intervals=None, recording_id="r1")

    # Immediately adjacent clean span [5.15, 5.65) s: blanked avoids the massive IIR ringing transient
    clean_blanked = lfp_blanked.get_traces(start_frame=int(5.15 * 500), end_frame=int(5.65 * 500))
    clean_unblanked = lfp_unblanked.get_traces(start_frame=int(5.15 * 500), end_frame=int(5.65 * 500))
    assert float(np.max(np.abs(clean_blanked))) < 40.0
    assert float(np.max(np.abs(clean_unblanked))) > 200.0

    # Single-pass monotonic sliding-buffer scan with local channel bad intervals
    clean_rec = si.NumpyRecording(traces_list=[np.tile((10.0 * np.sin(2.0 * np.pi * 10.0 * t))[:, None], (1, 4)).astype(np.float32)], sampling_frequency=500.0)
    read_spans: list[tuple[int, int]] = []
    orig_get_traces = clean_rec.get_traces

    def _spy_get_traces(*args, **kwargs):
        read_spans.append((int(kwargs["start_frame"]), int(kwargs["end_frame"])))
        return orig_get_traces(*args, **kwargs)

    monkeypatch.setattr(clean_rec, "get_traces", _spy_get_traces)
    ev = pd.DataFrame([{"recording_id": "r1", "event_id": "e1", "condition": "base", "start_s": 0.0, "stop_s": 12.0}])
    local_bad = pd.DataFrame([{"recording_id": "r1", "channel_id": "0", "start_s": 4.0, "stop_s": 8.0}])
    psd_cfg = {
        "freq_min_hz": 1.0,
        "freq_max_hz": 100.0,
        "welch_segment_s": 2.0,
        "welch_overlap": 0.5,
        "psd_chunk_s": 12.0,
        "min_window_s": 2.0,
        "bands": {"alpha": [8.0, 14.0]},
    }
    ch_df, _, _ = lfp_mod.compute_condition_psd(
        clean_rec, ev, psd_cfg, bad_intervals=local_bad, recording_id="r1", output_class="standard_lfp"
    )
    ch_idx = ch_df.set_index("channel_id")
    assert float(ch_idx.loc["0", "valid_duration_s"]) == pytest.approx(8.0, abs=0.1)
    assert float(ch_idx.loc["1", "valid_duration_s"]) == pytest.approx(12.0, abs=0.1)
    # Monotonic non-overlapping reads: start frames never move backward
    assert all(read_spans[i][0] >= read_spans[i - 1][1] for i in range(1, len(read_spans)))


def test_postprocessing_reference_span_overlap_duplicates_and_review_partners() -> None:
    # A) presence_ratio_reference_span shifts grid to ref_start (no t=0 split on [310, 370))
    fs_pr = 1000.0
    rec_pr = si.NumpyRecording(
        traces_list=[np.zeros((int(490.0 * fs_pr), 2), dtype=np.float32)],
        sampling_frequency=fs_pr,
    )
    ev_pr = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 310.0, "stop_s": 370.0},
            {"recording_id": "r1", "event_id": "e2", "phase": "high_k", "condition": "KCl", "role": "challenge_depolarizing", "start_s": 370.0, "stop_s": 490.0},
        ]
    )
    base_m = pd.DataFrame([{"recording_id": "r1", "unit_id": "u1", "num_spikes": 20}])
    out_m = append_valid_time_quality_metrics(
        base_m,
        recording=rec_pr,
        spike_times_s_by_unit={"u1": np.linspace(315.0, 365.0, 20)},
        extremum_amplitude_by_unit={"u1": -50.0},
        extremum_channel_index_by_unit={"u1": 0},
        bad_intervals=None,
        recording_id="r1",
        postprocessing_config={"presence_ratio_bin_duration_s": 60.0},
        events=ev_pr,
    )
    assert float(out_m.loc[0, "presence_ratio_reference_span"]) == pytest.approx(1.0)

    # B) Partial-overlap drifting duplicate caught via coincidence_fraction_in_overlap while preserving is_similar gate
    class _Ext:
        def __init__(self, data: np.ndarray) -> None:
            self._data = data

        def get_data(self) -> np.ndarray:
            return self._data

    class _Sort:
        def __init__(self, trains: dict[str, np.ndarray]) -> None:
            self._t = trains

        def get_unit_spike_train(self, uid: str) -> np.ndarray:
            return self._t[uid]

    class _An:
        sampling_frequency = 20_000.0

        def __init__(self, sim: np.ndarray, trains: dict[str, np.ndarray]) -> None:
            self.unit_ids = np.array(list(trains), dtype=object)
            self._sim = sim
            self.sorting = _Sort(trains)

        def get_extension(self, name: str):
            return _Ext(self._sim) if name == "template_similarity" else None

    spacing = 4_000  # 0.2 s at 20 kHz
    # a: 1200 spikes over [0, 239.8 s]; b: 1200 spikes over [160.0, 399.8 s]; overlap [160, 239.8] = 400 spikes (100% coincident!)
    train_a = np.arange(0, 1200, dtype=np.int64) * spacing
    train_b = np.arange(800, 2000, dtype=np.int64) * spacing
    qm = pd.DataFrame(
        [
            {"recording_id": "r1", "unit_id": "a", "quality_tier": "SUA_strict", "snr": 12.0, "num_spikes": 1200},
            {"recording_id": "r1", "unit_id": "b", "quality_tier": "SUA_strict", "snr": 8.0, "num_spikes": 1200},
        ]
    )
    cfg = {
        "enabled": True,
        "template_similarity_min": 0.95,
        "coincidence_fraction_min": 0.50,
        "coincidence_tolerance_ms": 0.2,
        "duplicate_min_overlap_s": 60.0,
        "duplicate_min_pair_spikes": 50,
        "duplicate_neighbor_radius_um": 50.0,
    }
    pairs_sim, flags_sim = identify_duplicate_unit_candidates(
        _An(np.array([[1.0, 0.97], [0.97, 1.0]]), {"a": train_a, "b": train_b}), qm, cfg
    )
    assert len(pairs_sim) == 1
    assert float(pairs_sim.loc[0, "coincidence_fraction_smaller_train"]) < 0.40
    assert float(pairs_sim.loc[0, "coincidence_fraction_in_overlap"]) == pytest.approx(1.0)
    assert bool(pairs_sim.loc[0, "duplicate_candidate"]) is True
    assert bool(flags_sim.set_index("unit_id").loc["b", "duplicate_candidate_exclude"]) is True

    # Low similarity remains NOT a duplicate even when spatially adjacent and 100% coincident in overlap
    pairs_low, _ = identify_duplicate_unit_candidates(
        _An(np.array([[1.0, 0.60], [0.60, 1.0]]), {"a": train_a, "b": train_b}),
        qm,
        cfg,
        unit_positions_um={"a": (0.0, 0.0), "b": (17.5, 0.0)},
    )
    assert bool(pairs_low.loc[0, "duplicate_candidate"]) is False

    # C) build_review_units exposes duplicate_partner_unit_ids
    wf = pd.DataFrame(
        [
            {"recording_id": "r1", "unit_id": "a", "main_channel_id": "0", "waveform_valid": True},
            {"recording_id": "r1", "unit_id": "b", "main_channel_id": "1", "waveform_valid": True},
        ]
    )
    rev = build_review_units(qm, wf, duplicate_pairs=pairs_sim).set_index("unit_id")
    assert rev.loc["a", "duplicate_partner_unit_ids"] == "b"
    assert rev.loc["b", "duplicate_partner_unit_ids"] == "a"


# --------------------------------------------------------------------------- #
# 3. Downstream Split-Animal Inference, Zero-Bias Rescue, Taxonomy, Evoked & Recipes
# --------------------------------------------------------------------------- #
def test_split_animal_inference_zero_bias_rescue_and_silenced_retention() -> None:
    rng = np.random.default_rng(2026)
    rec_rows = []
    obs_rows = []
    # 5 Sham animals (Vehicle only)
    for i in range(1, 6):
        rid = f"sh_{i}"
        rec_rows.append({"recording_id": rid, "experimental_unit_id": rid, "subject_id": f"sham_{i}", "group": "Sham", "treatment_arm": "Vehicle"})
        r0 = float(2.0 + rng.normal(0, 0.15))
        s0 = float(0.15 + rng.normal(0, 0.02))
        obs_rows.append({"recording_id": rid, "phase": "baseline", "firing_rate_hz": r0, "mean_sttc": s0})
        obs_rows.append({"recording_id": rid, "phase": "post", "firing_rate_hz": r0, "mean_sttc": s0})

    # 6 SNI split-animal blocks: EACH animal contributes BOTH a Vehicle slice AND a Ketamine slice!
    for i in range(1, 7):
        sid = f"sni_block_{i}"
        r_base = float(9.0 + rng.normal(0, 0.25))
        s_base = float(0.50 + rng.normal(0, 0.02))
        for arm, dr, ds in (("Vehicle", 0.0, 0.0), ("Ketamine", -6.5, -0.32)):
            rid = f"{sid}_{arm}"
            rec_rows.append({"recording_id": rid, "experimental_unit_id": rid, "subject_id": sid, "group": "SNI", "treatment_arm": arm})
            obs_rows.append({"recording_id": rid, "phase": "baseline", "firing_rate_hz": r_base, "mean_sttc": s_base})
            obs_rows.append({"recording_id": rid, "phase": "post", "firing_rate_hz": r_base + dr, "mean_sttc": s_base + ds})

    # Plus 4 SNI ToxicSilencer subjects whose post firing_rate_hz = 0.0 and mean_sttc = NaN
    for i in range(1, 5):
        rid = f"sni_tox_{i}"
        rec_rows.append({"recording_id": rid, "experimental_unit_id": rid, "subject_id": rid, "group": "SNI", "treatment_arm": "Toxic"})
        obs_rows.append({"recording_id": rid, "phase": "baseline", "firing_rate_hz": 9.2 + 0.1 * i, "mean_sttc": 0.51})
        obs_rows.append({"recording_id": rid, "phase": "post", "firing_rate_hz": 0.0, "mean_sttc": np.nan})

    engine = SubjectInferenceEngine(pd.DataFrame(rec_rows), inference_unit="auto", minimum_n_for_test=4, random_seed=42)
    subj = engine.aggregate_to_inference_units(pd.DataFrame(obs_rows), label_column="phase")
    assert_inference_unit_table(subj)

    # Auto-stratification of paired_contrasts on split-animal block design (treatment_arm repeats within subject_id)
    pc = engine.paired_contrasts(subj, contrasts=[("baseline", "post")], endpoints=["firing_rate_hz"])
    assert "treatment_arm" in pc.columns
    assert set(pc["treatment_arm"]) == {"Vehicle", "Ketamine", "Toxic"}

    # Paired within-subject Wilcoxon DiD on split-animal SNI block
    sni_only = subj.loc[subj["group"] == "SNI"]
    did = engine.difference_in_differences(
        sni_only,
        pre_label="baseline",
        post_label="post",
        vehicle_arm="Vehicle",
        treatment_arm="Ketamine",
        endpoints=["firing_rate_hz"],
    )
    assert did.loc[0, "test_status"] == "tested_wilcoxon_paired_did"
    assert int(did.loc[0, "n_paired_subjects"]) == 6
    assert float(did.loc[0, "p_value"]) < 0.05
    assert float(did.loc[0, "hodges_lehmann_did"]) == pytest.approx(-6.5, abs=0.2)

    # Zero-bias R_disease == 0.0 when X_post == X_pre + silenced post retention with NaN conditional feature
    scores, _ = engine.score_drug_rescue_trajectories(
        subj,
        feature_columns=["firing_rate_hz", "mean_sttc"],
        healthy_group="Sham",
        disease_group="SNI",
        baseline_label="baseline",
        post_label="post",
        vehicle_arm="Vehicle",
        reference_rescue_arm="Ketamine",
        activity_floor_column="firing_rate_hz",
        synchrony_column="mean_sttc",
    )
    veh_scores = scores.loc[scores["treatment_arm"] == "Vehicle"]
    np.testing.assert_allclose(veh_scores["R_disease"].to_numpy(float), 0.0, atol=1e-12)

    tox_scores = scores.loc[scores["treatment_arm"] == "Toxic"]
    assert len(tox_scores) == 4
    assert (tox_scores["n_post_features_missing"] == 1).all()
    assert (tox_scores["P_abnormal"] > 0.5).all()
    assert tox_scores["abnormal_flags"].str.contains("severe_activity_silencing").all()

    # Directional off_manifold_excursion guard: an improved subject (dist_post < dist_pre) must NOT be penalized
    ket_scores = scores.loc[scores["treatment_arm"] == "Ketamine"]
    assert not ket_scores["abnormal_flags"].str.contains("off_manifold_excursion").any()

    # healthy_act_med == 0 fallback does not crash
    subj_zero_med = subj.copy()
    sham_idx = subj_zero_med.index[(subj_zero_med["group"] == "Sham") & (subj_zero_med["analysis_label"] == "baseline")][:3]
    subj_zero_med.loc[sham_idx, "firing_rate_hz"] = 0.0
    scores_zm, _ = engine.score_drug_rescue_trajectories(
        subj_zero_med,
        feature_columns=["firing_rate_hz", "mean_sttc"],
        healthy_group="Sham",
        disease_group="SNI",
        baseline_label="baseline",
        post_label="post",
        vehicle_arm="Vehicle",
        reference_rescue_arm="Ketamine",
        activity_floor_column="firing_rate_hz",
        synchrony_column="mean_sttc",
    )
    assert len(scores_zm) == len(scores)


def test_downstream_taxonomy_celltypes_acg_network_evoked_viability_and_recipes(tmp_path: Path) -> None:
    # 1) cluster_downstream cross-phenotype BH scope
    rows = []
    for pheno, shift in (("p1", 5.0), ("p2", 0.2), ("p3", 0.1)):
        for g_idx, grp in enumerate(("Sham", "SNI")):
            for i in range(6):
                rows.append(
                    {
                        "view": "waveform",
                        "phenotype": pheno,
                        "group": grp,
                        "inference_unit_id": f"{grp}_{i}",
                        "val": (0.0 if g_idx == 0 else shift) + 0.05 * i,
                    }
                )
    c_df = pairwise_inference_contrasts(
        pd.DataFrame(rows),
        value_column="val",
        family_columns=["view", "phenotype"],
        bh_family_columns=["view"],
        minimum_n_for_test=6,
    )
    assert (c_df["bh_family_scope"] == "view").all()
    p1_row = c_df.loc[c_df["phenotype"] == "p1"].iloc[0]
    assert float(p1_row["q_primary_bh"]) > float(p1_row["p_primary"])

    # 2) celltypes spline-derivative repolarization slope: scale-invariant & non-collinear with secant
    fs = 20_000.0
    t_ms = np.linspace(-1.0, 2.0, 61)
    wf = -1.0 * np.exp(-((t_ms - 0.0) / 0.12) ** 2) + 0.35 * np.exp(-((t_ms - 0.7) / 0.25) ** 2)
    f1 = _waveform_shape_features(wf, fs)
    f2 = _waveform_shape_features(2.5 * wf, fs)
    assert f1["repolarization_slope_normalized_per_ms"] == pytest.approx(f2["repolarization_slope_normalized_per_ms"], rel=1e-6)
    secant = (1.0 + f1["peak_to_trough_ratio_upsampled"]) / f1["trough_to_peak_ms_upsampled"]
    assert abs(f1["repolarization_slope_normalized_per_ms"] - secant) > 0.25

    # 3) activity_clusters zero-count ACG ratio is exactly neutral (log2 == 0.0)
    # Two spikes 30 ms apart fall inside [2, 100] ms (acg_pairs == 1) with 0 short (<20 ms) and 0 long (>=40 ms) pairs
    acg_sparse = _gap_safe_train_features(np.array([1.0, 1.03, 5.0]), [(0.0, 10.0)], burst_isi_s=0.05, min_burst_spikes=3)
    assert acg_sparse["acg_log_short_to_long_ratio"] == pytest.approx(0.0, abs=1e-12)

    # 4) network STTC gates estimability on POST-MASK clean spike counts
    ev_n = pd.DataFrame([{"recording_id": "r1", "event_id": "e1", "phase": "base", "condition": "base", "start_s": 0.0, "stop_s": 10.0}])
    bad_n = pd.DataFrame([{"recording_id": "r1", "channel_id": None, "start_s": 0.0, "stop_s": 8.0}])
    sp_n = pd.DataFrame(
        [
            *[{"recording_id": "r1", "unit_id": "u1", "time_s": float(t)} for t in np.linspace(0.5, 7.5, 50)],
            {"recording_id": "r1", "unit_id": "u1", "time_s": 8.5},
            {"recording_id": "r1", "unit_id": "u1", "time_s": 9.0},
            *[{"recording_id": "r1", "unit_id": "u2", "time_s": float(t)} for t in np.linspace(8.1, 9.9, 20)],
        ]
    )
    edges = compute_sttc_edges(sp_n, ev_n, {"sttc_dt_s": 0.02, "sttc_min_spikes": 5, "max_pairs": 100}, bad_intervals=bad_n)
    assert len(edges) == 1
    assert bool(edges.loc[0, "estimable"]) is False
    assert int(edges.loc[0, "source_n_spikes"]) == 2

    # 5) EvokedResponseExtractor: exact P2/P1 PPR when P1 is masked + 50 Hz IPI clipping
    ev_p = pd.DataFrame([{"recording_id": "r1", "event_id": "e1", "phase": "stim", "condition": "stim", "start_s": 0.0, "stop_s": 10.0}])
    bad_p = pd.DataFrame([{"recording_id": "r1", "channel_id": None, "start_s": 0.95, "stop_s": 1.02}])
    # 50 Hz 3-pulse train: P1=1.00 (masked!), P2=1.02, P3=1.04
    pulses_p = pd.DataFrame(
        [
            {"recording_id": "r1", "train_id": "tr1", "stim_type": "electrical", "pulse_time_s": 1.00, "blank_before_ms": 0.2, "blank_after_ms": 1.5},
            {"recording_id": "r1", "train_id": "tr1", "stim_type": "electrical", "pulse_time_s": 1.02, "blank_before_ms": 0.2, "blank_after_ms": 1.5},
            {"recording_id": "r1", "train_id": "tr1", "stim_type": "electrical", "pulse_time_s": 1.04, "blank_before_ms": 0.2, "blank_after_ms": 1.5},
        ]
    )
    ev_ext = EvokedResponseExtractor("r1", 10.0, bad_intervals=bad_p)
    _, u_met, _ = ev_ext.extract({"u1": np.array([1.025, 1.045])}, pulses_p, ev_p)
    assert pd.isna(u_met.loc[0, "paired_pulse_ratio"])  # P1 masked -> cannot falsely compute P3/P2!

    # ChallengeKineticsExtractor: 100% masked pre-challenge emits NaN pre_rate_hz (never 0.0)
    ev_c = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "pre", "phase": "base", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 30.0},
            {"recording_id": "r1", "event_id": "kcl", "phase": "high_k", "condition": "KCl", "role": "challenge_depolarizing", "start_s": 30.0, "stop_s": 90.0},
        ]
    )
    clk_c = ExposureClock("r1", 90.0, bad_intervals=pd.DataFrame([{"recording_id": "r1", "channel_id": None, "start_s": 0.0, "stop_s": 30.0}]))
    _, ent_c, _ = ChallengeKineticsExtractor(clk_c, bin_s=10.0).extract({"u1": np.linspace(35.0, 55.0, 100)}, ev_c)
    assert pd.isna(ent_c.loc[0, "pre_challenge_rate_hz"])

    # 6) verify_terminal_viability matched sliding-window timescale cancels extreme-value inflation on stationary 0.25 Hz Poisson noise
    rng_v = np.random.default_rng(1234)
    ev_v = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 120.0},
            {"recording_id": "r1", "event_id": "e2", "phase": "high_k", "condition": "KCl", "role": "viability_positive_control", "start_s": 120.0, "stop_s": 240.0},
        ]
    )
    clk_v = ExposureClock("r1", 240.0)
    stationary_trains = {
        f"u{i}": np.cumsum(rng_v.exponential(4.0, size=100))
        for i in range(6)
    }
    stationary_trains = {k: v[v < 240.0] for k, v in stationary_trains.items()}
    feat_v = clk_v.measure_spike_trains(stationary_trains, ev_v)
    viab_stat = verify_terminal_viability(feat_v, ev_v, recording_id="r1", clock=clk_v, entity_spikes=stationary_trains, bin_s=10.0)
    assert float(viab_stat["fold_over_pre"]) < 1.5
    assert viab_stat["viability_status"] != "VIABLE_COUPLED"

    # 7) standard_recipes: washin-washout detrended anchor BH exclusion + inhibitory 4PL Hill IC50 recovery
    deriv = tmp_path / "deriv_recipes"
    (deriv / "metadata").mkdir(parents=True)
    rec_r, ev_r = [], []
    doses_uM = [0.001, 0.01, 0.1, 1.0, 10.0]  # 1, 10, 100, 1000, 10000 nM; true IC50 = 100 nM
    for i in range(1, 5):
        rid = f"r{i}"
        rec_r.append({"recording_id": rid, "recording_path": f"/arch/{rid}.h5", "experimental_unit_id": rid, "subject_id": rid, "group": "WT", "treatment_arm": "Inhibitor"})
        ev_r.append({"recording_id": rid, "event_id": "e0", "phase": "baseline", "condition": "ACSF", "role": "baseline", "concentration_nM": 0.0, "start_s": 0.0, "stop_s": 30.0})
        t_cur = 30.0
        sp_parts = [np.linspace(0.5, 29.5, 300)]  # 10 Hz baseline
        for d_idx, conc_uM in enumerate(doses_uM, start=1):
            conc_nM = conc_uM * 1000.0
            # Exact pharmacological linear inhibitory Hill curve: 0 -> -90% with IC50 = 100 nM
            rel_change = -0.90 / (1.0 + (100.0 / conc_nM) ** 1.2)
            rate = max(0.2, 10.0 * (1.0 + rel_change))
            n_sp = max(2, int(round(rate * 30.0)))
            ev_r.append({"recording_id": rid, "event_id": f"e{d_idx}", "phase": f"dose_{d_idx}", "condition": f"D{d_idx}", "role": "drug", "concentration_nM": conc_nM, "start_s": t_cur, "stop_s": t_cur + 30.0})
            sp_parts.append(np.linspace(t_cur + 0.5, t_cur + 29.5, n_sp))
            t_cur += 30.0
        ev_r.append({"recording_id": rid, "event_id": "e_wash", "phase": "washout", "condition": "ACSF", "role": "washout", "concentration_nM": 0.0, "start_s": t_cur, "stop_s": t_cur + 30.0})
        sp_parts.append(np.linspace(t_cur + 0.5, t_cur + 29.5, 300))
        all_sp = np.concatenate(sp_parts)
        lay = ProjectLayout(deriv, rid, "kilosort4")
        for d in (lay.qc, lay.artifacts, lay.sua, lay.features):
            d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"channel_id": "0", "is_good": True}]).to_parquet(lay.artifacts / "channel_qc_effective.parquet", index=False)
        pd.DataFrame(columns=["recording_id", "channel_id", "start_s", "stop_s", "reason", "source"]).to_parquet(lay.artifacts / "bad_intervals.parquet", index=False)
        (lay.artifacts / "artifact_scan_summary.json").write_text('{"n_bad_intervals": 0, "full_recording_scanned": true}\n', encoding="utf-8")
        am = pd.DataFrame([{"recording_id": rid, "unit_id": "u1", "quality_tier": "SUA_strict", "total_duration_s": t_cur + 30.0, "num_spikes": len(all_sp)}])
        am_p = lay.sua / AUTOMATIC_METRICS_NAME
        am.to_parquet(am_p, index=False)
        cm = am.copy()
        cm[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(am_p)
        cm.to_parquet(lay.sua / CURATED_METRICS_NAME, index=False)
        pd.DataFrame({"recording_id": rid, "unit_id": "u1", "time_s": all_sp}).to_parquet(lay.features / "sorted_unit_spikes.parquet", index=False)

    pd.DataFrame(rec_r).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_r).to_csv(deriv / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4")

    dr_res = run_standard_recipe(deriv, "dose-response", minimum_n_for_test=4)
    assert dr_res["hill_ec50_nM"] is not None
    assert float(dr_res["hill_ec50_nM"]) == pytest.approx(100.0, rel=0.25)

    ww_res = run_standard_recipe(deriv, "washin-washout", detrend=True, minimum_n_for_test=4)
    ww_stats = pd.read_parquet(Path(ww_res["output_dir"]) / "paired_contrast_statistics.parquet")
    # Algebraically zeroed (baseline, washout) detrended anchor contrasts must be excluded from BH-FDR
    det_anchor = ww_stats.loc[
        ww_stats["endpoint"].astype(str).str.endswith(("_detrended_log2fc", "_detrended_delta"))
        & (ww_stats["reference"] == "baseline")
        & (ww_stats["comparison"] == "washout")
    ]
    assert not det_anchor.empty
    assert (det_anchor["test_status"] == "excluded_algebraic_detrend_anchor").all()
    assert det_anchor["p_value"].isna().all()
    assert det_anchor["fdr_q_value"].isna().all()


# --------------------------------------------------------------------------- #
# 4. Provenance & Reports Hardening
# --------------------------------------------------------------------------- #
def test_provenance_and_reports_hardening(tmp_path: Path) -> None:
    # A) 16-block fast_file_hash detects a single middle-byte mutation in a 3 MiB file
    big = tmp_path / "payload.bin"
    raw = bytearray(b"A" * (3 * 1024 * 1024))
    big.write_bytes(raw)
    h1 = fast_file_hash(big)
    raw[len(raw) // 2] = ord("Z")
    big.write_bytes(raw)
    h2 = fast_file_hash(big)
    assert h1 != h2

    # B) read_run_manifest gracefully returns None on corrupt JSON
    bad_man = tmp_path / "corrupt_manifest.json"
    bad_man.write_text("{not valid json", encoding="utf-8")
    assert read_run_manifest(bad_man) is None

    # C) stale_manifest_inputs flags missing .parquet while exempting missing .dat cache
    pq_in = tmp_path / "table.parquet"
    dat_in = tmp_path / "recording.dat"
    pd.DataFrame({"x": [1]}).to_parquet(pq_in, index=False)
    dat_in.write_bytes(b"\x00" * 64)
    man = tmp_path / "stage" / "run_manifest.json"
    write_run_manifest(man, "demo", [pq_in, dat_in], {"a": 1})
    pq_in.unlink()
    dat_in.unlink()
    probs = stale_manifest_inputs(man)
    assert len(probs) == 1
    assert probs[0]["status"] == "changed"
    assert probs[0]["path"] == str(pq_in.resolve())

    # D) reports.py discovers sibling `project/custom_analysis` and dynamic manifest config in methods_draft.md
    proj = tmp_path / "study"
    deriv = proj / "derivatives"
    (deriv / "metadata").mkdir(parents=True)
    pd.DataFrame(
        [{"recording_id": "r1", "recording_path": "/arch/r1.h5", "experimental_unit_id": "r1", "subject_id": "m1", "group": "WT"}]
    ).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    lay = ProjectLayout(deriv, "r1", "kilosort4")
    for d in (lay.qc, lay.artifacts, lay.prepared_ap, lay.lfp):
        d.mkdir(parents=True, exist_ok=True)
    (lay.qc / "qc_summary.json").write_text('{"n_channels": 8, "n_good_channels": 8, "sampling_rate_hz": 20000}\n', encoding="utf-8")
    (lay.artifacts / "artifact_scan_summary.json").write_text('{"n_bad_intervals": 0}\n', encoding="utf-8")
    write_run_manifest(
        run_manifest_path(lay.artifacts),
        "scan-artifacts",
        [],
        {
            "preprocessing": {
                "silence_taper_ms": 12.5,
                "filter_direction": "forward-backward",
                "common_reference_scope": "local",
            },
            "lfp": {"max_hardware_hpf_hz": 3.0},
            "input": {"reader": "nwb"},
        },
    )
    sib_custom = proj / "custom_analysis" / "demo_playbook" / "figures"
    sib_custom.mkdir(parents=True)
    write_run_manifest(run_manifest_path(proj / "custom_analysis" / "demo_playbook"), "playbook:demo", [], {})
    (sib_custom / "custom_plot.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"><rect width="10" height="10"/></svg>', encoding="utf-8")

    html_path, _ = generate_summary_report_html(deriv)
    assert "demo_playbook" in html_path.read_text(encoding="utf-8")
    methods = build_methods_draft(deriv)
    assert "12.5 ms" in methods
    assert "reader: nwb" in methods
    assert "3 Hz" in methods or "3.0 Hz" in methods
