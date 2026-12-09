"""Comprehensive v2.0.4 audit remediation regression suite covering all P0/P1/P2 fixes."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import spikeinterface.core as si

from maxone_mea import artifacts as artifacts_mod
from maxone_mea import io as io_mod
from maxone_mea import qc as qc_mod
from maxone_mea.celltypes import _canonical_waveform
from maxone_mea.cli import _resolve_effective_channel_qc_path
from maxone_mea.cli_human.cache_cleaner import candidates as cache_candidates
from maxone_mea.cli_human.excel_sheet import _clean_str
from maxone_mea.cli_human.reports import _sanitize_and_scope_svg
from maxone_mea.config import BUNDLED_CONFIGS_DIR, load_config, resolve_config_path
from maxone_mea.core.bundle import freeze_canonical_bundle, load_canonical_bundle
from maxone_mea.downstream import (
    BaselineAnchor,
    ExposureClock,
    SubjectInferenceEngine,
    detrend_rundown,
    verify_terminal_viability,
)
from maxone_mea.drift_audit import audit_recording_drift
from maxone_mea.group import summarize_experiment
from maxone_mea.hierarchical_clusters import cluster_hierarchical_taxonomy
from maxone_mea.intervals import bad_for_recording, subtract_bad_intervals
from maxone_mea.lfp import (
    CustomLfpReferenceRecording,
    build_lfp_recording,
    compute_band_timecourse,
    identify_off_tissue_reference_channels,
)
from maxone_mea.network import compute_sttc_edges, detect_network_bursts, sttc, summarize_network
from maxone_mea.paths import AUTOMATIC_METRICS_NAME, CURATED_METRICS_NAME, ProjectLayout
from maxone_mea.postprocessing import (
    amplitude_cutoff_in_intervals,
    presence_ratio_valid_time,
    resolve_curation_reference_intervals,
)
from maxone_mea.provenance import config_fingerprint
from maxone_mea.qc import robust_z
from maxone_mea.recipes import run_standard_recipe
from maxone_mea.response_patterns import _posterior_log2_rate_ratio, classify_activity_patterns
from maxone_mea.signatures import build_phenotype_matrix
from maxone_mea.waveform_review import SOURCE_METRICS_HASH_COLUMN, metrics_file_sha256


# --------------------------------------------------------------------------- #
# 1. Upstream LFP, Artifacts & Closed-Loop Channel QC
# --------------------------------------------------------------------------- #
def test_lfp_filter_before_reference_annulus_timecourse_and_off_tissue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fs = 2000.0
    n_samples = int(6.0 * fs)
    t = np.arange(n_samples, dtype=float) / fs
    n_ch = 10

    # Large static CMOS DC offsets (+5000..+50000) plus a clean shared 10 Hz oscillation on ch 0..4
    dc_offsets = np.linspace(5000.0, 50000.0, n_ch)
    traces = np.zeros((n_samples, n_ch), dtype=np.float32)
    for c in range(n_ch):
        sig = 20.0 * np.sin(2.0 * np.pi * 10.0 * t) if c < 5 else 0.0
        traces[:, c] = (dc_offsets[c] + sig).astype(np.float32)

    rec = si.NumpyRecording(traces_list=[traces], sampling_frequency=fs)
    locs = np.column_stack([np.arange(n_ch, dtype=float) * 80.0, np.zeros(n_ch, dtype=float)])
    rec.set_channel_locations(locs)

    # Filter-before-reference removes static DC offsets before global/annulus reference subtraction
    lfp_cfg = {
        "freq_min_hz": 1.0,
        "freq_max_hz": 100.0,
        "target_fs_hz": 500.0,
        "reference": "median",
        "reference_scope": "local_annulus",
        "local_annulus_inner_um": 50.0,
        "local_annulus_outer_um": 200.0,
    }
    monkeypatch.setattr(io_mod, "load_recording", lambda *args, **kwargs: rec)
    lfp_rec = build_lfp_recording(tmp_path / "r1.h5", lfp_cfg)
    # Verify ring indices are precomputed on the CustomLfpReferenceSegment instance
    custom_ref = CustomLfpReferenceRecording(
        rec, reference_scope="local_annulus", operator="median", annulus_radius_um=(50.0, 200.0)
    )
    assert custom_ref._recording_segments[0]._ring_indices is not None
    assert len(custom_ref._recording_segments[0]._ring_indices) == n_ch

    # Output traces must stay near zero DC (never corrupted by the +50,000 CMOS offsets!)
    out_traces = lfp_rec.get_traces(start_frame=500, end_frame=2000)
    assert np.all(np.isfinite(out_traces))
    assert float(np.max(np.abs(np.mean(out_traces, axis=0)))) < 5.0

    # Out-of-bounds event span in compute_band_timecourse must clip cleanly without crashing
    events = pd.DataFrame(
        [
            {
                "recording_id": "r1",
                "event_id": "e1",
                "phase": "base",
                "condition": "base",
                "start_s": 0.0,
                "stop_s": 12.0,  # exceeds 6.0 s recording!
            }
        ]
    )
    tc_cfg = {
        "freq_min_hz": 1.0,
        "freq_max_hz": 100.0,
        "welch_segment_s": 1.0,
        "welch_overlap": 0.5,
        "timecourse_bin_s": 2.0,
        "bands": {"alpha": [8.0, 14.0]},
    }
    tc = compute_band_timecourse(
        lfp_rec, events, tc_cfg, bad_intervals=None, recording_id="r1", output_class="standard_lfp"
    )
    assert not tc.empty
    assert float(tc["bin_stop_s"].max()) <= 6.0 + 1e-6

    # identify_off_tissue_reference_channels must report mua_verified=False when mua_rates is None
    qc_df = pd.DataFrame(
        [
            {"channel_id": str(i), "is_good": True, "mad": 1.0 + 0.1 * i}
            for i in range(12)
        ]
    )
    res_no_mua = identify_off_tissue_reference_channels(qc_df, mua_rates=None, min_channels=4)
    assert res_no_mua["mua_verified"] is False
    res_req = identify_off_tissue_reference_channels(qc_df, mua_rates=None, min_channels=4, require_mua=True)
    assert res_req["eligible"] is False and res_req["mua_verified"] is False


def test_artifacts_pulse_exemption_and_flat_top_hard_mask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config("default.yaml")
    assert "flat_top_clipping" in cfg["artifact_scan"]["hard_mask_candidate_reasons"]

    # Recording with a brief stimulus pulse at t=2.0 s AND a LONG genuine rail saturation [1.9, 2.5) s
    # overlapping that pulse, plus a separate brief within-pulse transient at t=4.0 s.
    fs = 1000.0
    n_samples = int(6.0 * fs)
    rng = np.random.default_rng(7)
    traces = rng.normal(500.0, 2.0, size=(n_samples, 8)).astype(np.float32)
    # Long saturation on all channels from 1.90 s to 2.50 s (overlaps pulse at 2.0 s)
    traces[1900:2500, :] = 1023.0
    # Brief transient strictly inside [3.999, 4.005] s around pulse at 4.0 s
    traces[4000:4003, :] = 1023.0

    rec = si.NumpyRecording(traces_list=[traces], sampling_frequency=fs)
    qc_df = pd.DataFrame(
        [
            {
                "channel_id": str(i),
                "x_um": float(i * 20.0),
                "y_um": 0.0,
                "mad_sigma_count": 2.0,
                "rms_count": 2.0,
                "is_good": True,
            }
            for i in range(8)
        ]
    )
    pulses = pd.DataFrame(
        [
            {"recording_id": "r1", "pulse_time_s": 2.0, "blank_before_ms": 1.0, "blank_after_ms": 5.0},
            {"recording_id": "r1", "pulse_time_s": 4.0, "blank_before_ms": 1.0, "blank_after_ms": 5.0},
        ]
    )
    art_cfg = dict(cfg["artifact_scan"])
    art_cfg["adc_min_count"] = 0.0
    art_cfg["adc_max_count"] = 1023.0
    art_cfg["scan_chunk_duration_s"] = 2.0
    art_cfg["metric_bin_s"] = 0.01
    art_cfg["closed_loop_channel_demotion"] = False

    monkeypatch.setattr(artifacts_mod, "load_recording", lambda *args, **kwargs: rec)
    bad, _, _ = artifacts_mod.scan_artifacts(
        tmp_path / "r1.h5", qc_df, art_cfg, recording_id="r1", pulses=pulses
    )
    # The long saturation [1.9, 2.5) MUST be retained as a hard mask despite overlapping pulse at 2.0 s!
    assert any(r.start_s <= 1.95 and r.stop_s >= 2.45 for r in bad.itertuples(index=False))
    # The brief 3 ms transient strictly inside the t=4.0 s pulse window must NOT create a hard mask at t=4.0 s
    assert not any(r.start_s <= 4.0 <= r.stop_s for r in bad.itertuples(index=False))

    # _resolve_effective_channel_qc_path must auto-upgrade qc/channel_qc.parquet to artifacts/channel_qc_effective.parquet
    rec_dir = tmp_path / "recordings" / "r1"
    (rec_dir / "qc").mkdir(parents=True)
    (rec_dir / "artifacts").mkdir(parents=True)
    raw_qc = rec_dir / "qc" / "channel_qc.parquet"
    eff_qc = rec_dir / "artifacts" / "channel_qc_effective.parquet"
    bad_p = rec_dir / "artifacts" / "bad_intervals.parquet"
    qc_df.to_parquet(raw_qc, index=False)
    qc_df.to_parquet(eff_qc, index=False)
    bad.to_parquet(bad_p, index=False)
    resolved_qc = _resolve_effective_channel_qc_path(raw_qc, bad_intervals_path=bad_p)
    assert resolved_qc is not None and resolved_qc.resolve() == eff_qc.resolve()


# --------------------------------------------------------------------------- #
# 2. Drift Audit, QC, Postprocessing & Intervals
# --------------------------------------------------------------------------- #
def test_drift_audit_streaming_vendor_channel_filter_and_challenge_exclusion() -> None:
    fs = 2000.0
    dur_s = 60.0
    n_samples = int(dur_s * fs)
    rng = np.random.default_rng(11)
    traces = rng.normal(0.0, 2.0, size=(n_samples, 6)).astype(np.float32)
    # Inject consistent negative spikes across [0, 45) s, then silence during [45, 60) s (challenge/viability)
    for t_sp in np.arange(0.5, 44.5, 0.25):
        idx = int(t_sp * fs)
        traces[idx, :4] = -30.0
    rec = si.NumpyRecording(traces_list=[traces], sampling_frequency=fs)
    rec.set_channel_locations(np.column_stack([np.arange(6, dtype=float) * 20.0, np.zeros(6)]))

    qc_df = pd.DataFrame([{"channel_id": str(i), "is_good": True} for i in range(6)])
    # Vendor spikes contain 1000 extra spikes on an UNAUDITED channel "999" that must NOT inflate vendor_mua_hz!
    vendor_spikes = pd.DataFrame(
        [
            *[{"channel_id": "0", "time_s": float(t)} for t in np.arange(1.0, 44.0, 1.0)],
            *[{"channel_id": "999", "time_s": float(t)} for t in np.linspace(0.1, 44.9, 1000)],
        ]
    )
    events = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 45.0},
            {"recording_id": "r1", "event_id": "e2", "phase": "high_k_viability", "condition": "KCl", "role": "viability_positive_control", "start_s": 45.0, "stop_s": 60.0},
        ]
    )
    ts_df, summary = audit_recording_drift(
        rec,
        qc_df,
        config={"window_s": 15.0, "max_audit_channels": 6},
        bad_intervals=None,
        events=events,
        vendor_spikes=vendor_spikes,
        recording_id="r1",
    )
    assert "is_depolarizing_challenge" in ts_df.columns
    assert bool(ts_df.iloc[-1]["is_depolarizing_challenge"]) is True
    # vendor_mua_hz must reflect ONLY audited channels (1 Hz / 6 ch ~ 0.167 Hz, NOT ~3.8 Hz from channel 999!)
    assert float(ts_df.loc[~ts_df["is_depolarizing_challenge"], "vendor_mua_hz"].max()) < 0.5
    # Depolarization-block silence in the viability window must NOT trigger a false rundown/drift verdict
    assert summary["primary_status"] == "STABLE"
    assert "spike_amp_channel_median" in ts_df.columns


def test_qc_postprocessing_and_intervals_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # robust_z preserves NaN
    z = robust_z(np.array([1.0, 2.0, np.nan, 4.0, 5.0]))
    assert np.isnan(z[2])
    assert np.all(np.isfinite(z[[0, 1, 3, 4]]))

    # Dead-channel & flat-channel QC flags with HPF-protected MAD estimation
    fs = 2000.0
    rng = np.random.default_rng(13)
    traces = rng.normal(0.0, 5.0, size=(4000, 8)).astype(np.float32)
    traces[:, 0] = 512.0  # completely flat
    traces[:, 1] = rng.normal(0.0, 0.2, size=4000).astype(np.float32)  # quiet dead (non-flat)
    rec = si.NumpyRecording(traces_list=[traces], sampling_frequency=fs)
    rec.set_channel_locations(np.column_stack([np.arange(8, dtype=float) * 20.0, np.zeros(8)]))
    monkeypatch.setattr(qc_mod, "load_recording", lambda *args, **kwargs: rec)
    qc_tbl, _, _ = qc_mod.compute_sampled_qc(
        tmp_path / "r1.h5",
        {
            "chunk_duration_s": 0.5,
            "n_uniform_chunks": 2,
            "noisy_log_rms_robust_z": 6.0,
            "dead_log_rms_robust_z": -6.0,
            "flat_fraction_max": 0.98,
            "saturation_fraction_max": 0.01,
        },
        recording_id="r1",
    )
    ch0_reason = str(qc_tbl.loc[qc_tbl["channel_id"] == "0", "exclusion_reason"].iloc[0])
    ch1_reason = str(qc_tbl.loc[qc_tbl["channel_id"] == "1", "exclusion_reason"].iloc[0])
    assert "flat" in ch0_reason
    assert "dead" in ch1_reason and "flat" not in ch1_reason
    assert bool(qc_tbl.loc[qc_tbl["channel_id"] == "2", "is_good"].iloc[0]) is True

    # Complete-bin presence ratio returns NaN when <1 complete bin exists, and 1.0/0.0 when >=1 complete bin exists
    assert np.isnan(presence_ratio_valid_time(np.array([2.0, 5.0]), 10.0, [(0.0, 10.0)], bin_duration_s=60.0))
    assert presence_ratio_valid_time(np.array([2.0, 5.0]), 10.0, [(0.0, 10.0)], bin_duration_s=10.0) == 1.0
    assert presence_ratio_valid_time(np.array([]), 10.0, [(0.0, 10.0)], bin_duration_s=10.0) == 0.0

    # resolve_curation_reference_intervals excludes 4-AP challenge but preserves baseline even if named similarly
    ev = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e1", "phase": "baseline_pre_4ap", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
            {"recording_id": "r1", "event_id": "e2", "phase": "drug_4-AP", "condition": "4-AP", "role": "drug", "start_s": 60.0, "stop_s": 120.0},
        ]
    )
    ref_spans = resolve_curation_reference_intervals(
        ev, total_duration_s=120.0, bad_intervals=None, recording_id="r1"
    )
    assert ref_spans == [(0.0, 60.0)]

    # amplitude_cutoff_in_intervals protects neurons whose amplitudes collapse only during challenge
    rng_amp = np.random.default_rng(19)
    t_ref = np.linspace(1.0, 59.0, 400)
    a_ref = rng_amp.normal(-50.0, 5.0, size=400)
    t_chal = np.linspace(61.0, 119.0, 200)
    a_chal = rng_amp.uniform(-12.0, -5.0, size=200)
    cutoff_ref = amplitude_cutoff_in_intervals(
        np.concatenate([t_ref, t_chal]), np.concatenate([a_ref, a_chal]), [(0.0, 60.0)]
    )
    assert np.isfinite(cutoff_ref) and cutoff_ref < 0.15

    # intervals: degenerate 1-row bad_for_recording and unsorted subtract_bad_intervals
    bad_1 = pd.DataFrame([{"recording_id": "r1", "start_s": 5.0, "stop_s": 5.0}])
    assert bad_for_recording(bad_1, "r1").empty
    unsorted_bad = pd.DataFrame(
        [
            {"recording_id": "r1", "start_s": 20.0, "stop_s": 25.0},
            {"recording_id": "r1", "start_s": 5.0, "stop_s": 10.0},
        ]
    )
    assert subtract_bad_intervals(0.0, 30.0, unsorted_bad) == [(0.0, 5.0), (10.0, 20.0), (25.0, 30.0)]


# --------------------------------------------------------------------------- #
# 3. Downstream Exposure, Baseline, Inference, Recipes, Network, Celltypes & Taxonomy
# --------------------------------------------------------------------------- #
def test_exposure_clock_20hz_pulses_and_baseline_viability_remediations() -> None:
    # 20 Hz pulse train (50 ms spacing, 1.5 ms blank) on a regular 5 Hz spike train (200 ms ISI)
    pulses = pd.DataFrame(
        [
            {"recording_id": "r1", "pulse_time_s": float(t), "blank_before_ms": 0.2, "blank_after_ms": 1.5}
            for t in np.arange(0.025, 10.0, 0.05)
        ]
    )
    clock = ExposureClock("r1", 10.0, pulses=pulses)
    # Regular 5 Hz spikes at 0.10, 0.30, 0.50, ... (200 ms ISI -> NOT bursts!)
    spikes = {"u1": np.arange(0.10, 9.95, 0.20)}
    wins = pd.DataFrame([{"recording_id": "r1", "event_id": "e1", "phase": "stim", "condition": "stim", "start_s": 0.0, "stop_s": 10.0}])
    meas = clock.measure_spike_trains(spikes, wins)
    # Valid duration subtracts pulse blanks (< 10.0 s), while macro ISI spans preserve 200 ms ISIs!
    assert float(meas.loc[0, "valid_duration_s"]) < 9.8
    assert float(meas.loc[0, "burst_isi_fraction"]) == 0.0
    assert float(meas.loc[0, "burst_rate_per_min"]) == 0.0

    # BaselineAnchor.normalize_features: within_entity_scaled has ZERO post-drug leakage
    ev = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "b1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 30.0},
            {"recording_id": "r1", "event_id": "b2", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 30.0, "stop_s": 60.0},
            {"recording_id": "r1", "event_id": "d1", "phase": "drug", "condition": "Drug", "role": "drug", "start_s": 60.0, "stop_s": 120.0},
        ]
    )
    anchor = BaselineAnchor.from_events(ev)
    df_a = pd.DataFrame(
        [
            {"recording_id": "r1", "unit_id": "u1", "event_id": "b1", "firing_rate_hz": 4.0},
            {"recording_id": "r1", "unit_id": "u1", "event_id": "b2", "firing_rate_hz": 6.0},
            {"recording_id": "r1", "unit_id": "u1", "event_id": "d1", "firing_rate_hz": 5.0},
        ]
    )
    df_b = df_a.copy()
    df_b.loc[df_b["event_id"] == "d1", "firing_rate_hz"] = 500.0
    na = anchor.normalize_features(df_a, value_columns=("firing_rate_hz",))
    nb = anchor.normalize_features(df_b, value_columns=("firing_rate_hz",))
    np.testing.assert_allclose(
        na.loc[na["event_id"].isin(["b1", "b2"]), "firing_rate_hz_within_entity_scaled"].to_numpy(float),
        nb.loc[nb["event_id"].isin(["b1", "b2"]), "firing_rate_hz_within_entity_scaled"].to_numpy(float),
    )

    # detrend_rundown(..., recordings_metadata=...) weights Vehicle animals equally across unequal slice counts
    rec_meta = pd.DataFrame(
        [
            {"recording_id": "v1a", "subject_id": "subj_v1", "experimental_unit_id": "s1a", "group": "WT"},
            {"recording_id": "v1b", "subject_id": "subj_v1", "experimental_unit_id": "s1b", "group": "WT"},
            {"recording_id": "v1c", "subject_id": "subj_v1", "experimental_unit_id": "s1c", "group": "WT"},
            {"recording_id": "v2", "subject_id": "subj_v2", "experimental_unit_id": "s2", "group": "WT"},
        ]
    )
    ev_v = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "VEH", "role": "baseline", "start_s": 0.0, "stop_s": 30.0}
            for rid in rec_meta["recording_id"]
        ]
        + [
            {"recording_id": rid, "event_id": "e2", "phase": "drug", "condition": "VEH", "role": "drug", "start_s": 30.0, "stop_s": 60.0}
            for rid in rec_meta["recording_id"]
        ]
    )
    anc_v = BaselineAnchor.from_events(ev_v)
    rows_v = []
    # subj_v1 (3 slices) has log2fc = -2.0 (10 -> 2.5 Hz); subj_v2 (1 slice) has log2fc = 0.0 (10 -> 10 Hz)
    for rid, post_hz in [("v1a", 2.5), ("v1b", 2.5), ("v1c", 2.5), ("v2", 10.0)]:
        rows_v.append({"recording_id": rid, "unit_id": "u1", "event_id": "e1", "phase": "baseline", "start_s": 0.0, "stop_s": 30.0, "firing_rate_hz": 10.0, "valid_duration_s": 30.0})
        rows_v.append({"recording_id": rid, "unit_id": "u1", "event_id": "e2", "phase": "drug", "start_s": 30.0, "stop_s": 60.0, "firing_rate_hz": post_hz, "valid_duration_s": 30.0})
    veh_df = anc_v.normalize_features(pd.DataFrame(rows_v), value_columns=("firing_rate_hz",))
    det = detrend_rundown(
        veh_df,
        anc_v,
        value_column="firing_rate_hz",
        method="vehicle_cohort_curve",
        vehicle_reference_table=veh_df,
        stage_column="phase",
        time_key_column="event_id",
        recordings_metadata=rec_meta,
    )
    # Equal animal weighting: mean of subj_v1 (-2.0) and subj_v2 (0.0) -> -1.0 (NOT -1.5 slice-weighted!),
    # so v2's vehicle-adjusted log2FC is 0.0 - (-1.0) = +1.0 (rather than +1.5 under slice weighting).
    v2_adj = float(
        det.loc[(det["recording_id"] == "v2") & (det["event_id"] == "e2"), "firing_rate_hz_vehicle_adjusted_log2fc"].iloc[0]
    )
    assert v2_adj == pytest.approx(1.0, abs=0.05)

    # verify_terminal_viability detects transient 10 s High-K+ peak followed by 110 s depolarization block
    ev_viab = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
            {"recording_id": "r1", "event_id": "e2", "phase": "high_k", "condition": "KCl", "role": "viability_positive_control", "start_s": 60.0, "stop_s": 180.0},
        ]
    )
    clk_v = ExposureClock("r1", 180.0)
    # 1 Hz baseline; 15 Hz during first 10 s of KCl [60, 70), then 0 Hz depolarization block [70, 180)
    trains_v = {
        "u1": np.concatenate([np.arange(0.5, 60.0, 1.0), np.linspace(60.1, 69.9, 150)]),
    }
    feat_v = clk_v.measure_spike_trains(trains_v, ev_viab)
    viab = verify_terminal_viability(feat_v, ev_viab, recording_id="r1", clock=clk_v, entity_spikes=trains_v, bin_s=10.0)
    assert viab["viability_status"] == "VIABLE_COUPLED"
    assert viab["viability_measurement_mode"] == "sliding_10s_peak"
    assert viab["viability_mean_peak_rate_hz"] >= 10.0


def test_inference_engine_group_signatures_and_rescue_remediations() -> None:
    # 3-stage rollup: subj_1 has slice_1a (2 recordings: 2 Hz & 2 Hz) and slice_1b (1 recording: 10 Hz)
    # Equal slice weighting gives (2 + 10) / 2 = 6.0 Hz (NOT (2 + 2 + 10) / 3 = 4.67 Hz!)
    recs = pd.DataFrame(
        [
            {"recording_id": "r1", "recording_path": "/arch/r1.h5", "experimental_unit_id": "slice_1a", "subject_id": "subj_1", "group": "A"},
            {"recording_id": "r2", "recording_path": "/arch/r2.h5", "experimental_unit_id": "slice_1a", "subject_id": "subj_1", "group": "A"},
            {"recording_id": "r3", "recording_path": "/arch/r3.h5", "experimental_unit_id": "slice_1b", "subject_id": "subj_1", "group": "A"},
        ]
    )
    engine = SubjectInferenceEngine(recs, inference_unit="auto", minimum_n_for_test=6)
    tbl = pd.DataFrame(
        [
            {"recording_id": "r1", "unit_id": "u1", "phase": "base", "start_s": 0.0, "valid_duration_s": 60.0, "n_spikes": 120, "firing_rate_hz": 2.0},
            {"recording_id": "r2", "unit_id": "u1", "phase": "base", "start_s": 0.0, "valid_duration_s": 60.0, "n_spikes": 120, "firing_rate_hz": 2.0},
            {"recording_id": "r3", "unit_id": "u1", "phase": "base", "start_s": 0.0, "valid_duration_s": 60.0, "n_spikes": 600, "firing_rate_hz": 10.0},
        ]
    )
    agg = engine.aggregate_to_inference_units(tbl, label_column="phase")
    assert float(agg.loc[0, "firing_rate_hz"]) == pytest.approx(6.0, abs=1e-6)
    # Non-endpoint metadata/clock columns excluded by default in paired_contrasts(endpoints=None)
    agg_pair = pd.concat([agg, agg.assign(analysis_label="drug", firing_rate_hz=8.0)], ignore_index=True)
    pc_default = engine.paired_contrasts(agg_pair, contrasts=[("base", "drug")], endpoints=None)
    tested_eps = set(pc_default["endpoint"].astype(str))
    assert "firing_rate_hz" in tested_eps
    for forbidden in ("start_s", "valid_duration_s", "n_spikes"):
        assert forbidden not in tested_eps

    # group.py & signatures.py must refuse slice-level pseudoreplication when subject_id repeats
    ev_g = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": "e1", "phase": "base", "condition": "base", "start_s": 0.0, "stop_s": 60.0}
            for rid in ("r1", "r2", "r3")
        ]
    )
    feat_g = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": "e1", "condition": "base", "unit_id": "u1", "n_spikes": 120, "firing_rate_hz": 2.0, "valid_duration_s": 60.0}
            for rid in ("r1", "r2", "r3")
        ]
    )
    with pytest.raises(ValueError, match="subject_id"):
        summarize_experiment(recs, ev_g, feat_g, inference_unit_column="experimental_unit_id")
    with pytest.raises(ValueError, match="subject_id"):
        build_phenotype_matrix(recs, ev_g, feat_g, inference_unit_column="experimental_unit_id")

    # paired_contrasts: stratify_by, exact Walsh-average hodges_lehmann_delta, all-zero ties, and min_n gating
    recs_6 = pd.DataFrame(
        [
            {"recording_id": f"r_{g}_{i}", "experimental_unit_id": f"s_{g}_{i}", "subject_id": f"subj_{g}_{i}", "group": g, "treatment_arm": arm}
            for g, arm in (("Sham", "Vehicle"), ("SNI", "Drug"))
            for i in range(6)
        ]
    )
    eng_6 = SubjectInferenceEngine(recs_6, inference_unit="auto", minimum_n_for_test=6)
    subj_rows = []
    # Sham:Vehicle has exact 0.0 differences -> p_value == 1.0; SNI:Drug has diffs [1, 2, 3, 4, 5, 100] -> Walsh median != sample median!
    diffs_drug = [1.0, 2.0, 3.0, 4.0, 5.0, 100.0]
    for i in range(6):
        subj_rows.append({"inference_unit_id": f"subj_Sham_{i}", "inference_unit_type": "subject_id", "group": "Sham", "treatment_arm": "Vehicle", "analysis_label": "base", "firing_rate_hz": 5.0})
        subj_rows.append({"inference_unit_id": f"subj_Sham_{i}", "inference_unit_type": "subject_id", "group": "Sham", "treatment_arm": "Vehicle", "analysis_label": "drug", "firing_rate_hz": 5.0})
        subj_rows.append({"inference_unit_id": f"subj_SNI_{i}", "inference_unit_type": "subject_id", "group": "SNI", "treatment_arm": "Drug", "analysis_label": "base", "firing_rate_hz": 10.0})
        subj_rows.append({"inference_unit_id": f"subj_SNI_{i}", "inference_unit_type": "subject_id", "group": "SNI", "treatment_arm": "Drug", "analysis_label": "drug", "firing_rate_hz": 10.0 + diffs_drug[i]})
    pc = eng_6.paired_contrasts(
        pd.DataFrame(subj_rows),
        contrasts=[("base", "drug")],
        endpoints=["firing_rate_hz"],
        stratify_by=("group", "treatment_arm"),
    )
    assert len(pc) == 2
    sham_row = pc.loc[pc["group"] == "Sham"].iloc[0]
    drug_row = pc.loc[pc["group"] == "SNI"].iloc[0]
    assert float(sham_row["p_value"]) == 1.0
    walsh = [0.5 * (diffs_drug[a] + diffs_drug[b]) for a in range(6) for b in range(a, 6)]
    assert float(drug_row["hodges_lehmann_delta"]) == pytest.approx(float(np.median(walsh)), abs=1e-6)

    # difference_in_differences enforces N >= 4 floor even when minimum_n_for_test == 3
    recs_did = pd.DataFrame(
        [
            {"recording_id": f"v{i}", "experimental_unit_id": f"v{i}", "subject_id": f"v{i}", "group": "SNI", "treatment_arm": "Vehicle"}
            for i in range(3)
        ]
        + [
            {"recording_id": f"d{i}", "experimental_unit_id": f"d{i}", "subject_id": f"d{i}", "group": "SNI", "treatment_arm": "Drug"}
            for i in range(3)
        ]
    )
    eng_did = SubjectInferenceEngine(recs_did, inference_unit="auto", minimum_n_for_test=3)
    did_in = pd.DataFrame(
        [
            {"inference_unit_id": f"v{i}", "inference_unit_type": "subject_id", "group": "SNI", "treatment_arm": "Vehicle", "analysis_label": lab, "firing_rate_hz": 5.0}
            for i in range(3)
            for lab in ("base", "drug")
        ]
        + [
            {"inference_unit_id": f"d{i}", "inference_unit_type": "subject_id", "group": "SNI", "treatment_arm": "Drug", "analysis_label": lab, "firing_rate_hz": 5.0 if lab == "base" else 2.0}
            for i in range(3)
            for lab in ("base", "drug")
        ]
    )
    did_out = eng_did.difference_in_differences(
        did_in, pre_label="base", post_label="drug", vehicle_arm="Vehicle", treatment_arm="Drug", endpoints=["firing_rate_hz"]
    )
    assert pd.isna(did_out.loc[0, "p_value"])

    # score_drug_rescue_trajectories: OOF prob_pre, LOO v_ket, and non-damped disease worsening (raw_cos < 0)
    rng = np.random.default_rng(29)
    recs_r = []
    rows_r = []
    for i in range(5):
        sid = f"sh_{i}"
        recs_r.append({"recording_id": sid, "experimental_unit_id": sid, "subject_id": sid, "group": "Sham", "treatment_arm": "Vehicle"})
        b1, b2 = float(2.0 + rng.normal(0, 0.2)), float(0.1 + rng.normal(0, 0.02))
        rows_r.append({"inference_unit_id": sid, "inference_unit_type": "subject_id", "group": "Sham", "treatment_arm": "Vehicle", "analysis_label": "base", "firing_rate_hz": b1, "burst_rate_per_min": b2})
        rows_r.append({"inference_unit_id": sid, "inference_unit_type": "subject_id", "group": "Sham", "treatment_arm": "Vehicle", "analysis_label": "post", "firing_rate_hz": b1, "burst_rate_per_min": b2})
    for arm, post_delta in (("Vehicle", (0.0, 0.0)), ("Ketamine", (-6.0, -0.8)), ("Worsener", (+20.0, +3.0))):
        for i in range(4):
            sid = f"sni_{arm}_{i}"
            recs_r.append({"recording_id": sid, "experimental_unit_id": sid, "subject_id": sid, "group": "SNI", "treatment_arm": arm})
            b1, b2 = float(8.0 + rng.normal(0, 0.2)), float(0.9 + rng.normal(0, 0.03))
            rows_r.append({"inference_unit_id": sid, "inference_unit_type": "subject_id", "group": "SNI", "treatment_arm": arm, "analysis_label": "base", "firing_rate_hz": b1, "burst_rate_per_min": b2})
            rows_r.append({"inference_unit_id": sid, "inference_unit_type": "subject_id", "group": "SNI", "treatment_arm": arm, "analysis_label": "post", "firing_rate_hz": b1 + post_delta[0], "burst_rate_per_min": b2 + post_delta[1]})
    eng_r = SubjectInferenceEngine(pd.DataFrame(recs_r), inference_unit="auto", minimum_n_for_test=4)
    scores, info = eng_r.score_drug_rescue_trajectories(
        pd.DataFrame(rows_r),
        feature_columns=["firing_rate_hz", "burst_rate_per_min"],
        healthy_group="Sham",
        disease_group="SNI",
        baseline_label="base",
        post_label="post",
        vehicle_arm="Vehicle",
        reference_rescue_arm="Ketamine",
    )
    assert info["reference_rescue_vector_loo_applied"] is True
    assert (scores["prob_pre_source"] == "oof_cv").all()
    worsener_cos = scores.loc[scores["treatment_arm"] == "Worsener", "R_ket_cosine"].to_numpy(float)
    assert np.all(worsener_cos < -0.8)


def test_network_celltypes_taxonomy_and_response_patterns_remediations() -> None:
    # STTC boundary: pa=1, tb=1 -> +1.0 (not 0.0)
    dense_a = np.linspace(0.05, 0.95, 50)
    dense_b = np.linspace(0.05, 0.95, 50)
    val = sttc(dense_a, dense_b, dt=0.10, start=0.0, stop=1.0)
    assert val == pytest.approx(1.0, abs=1e-9)

    # 0 estimable pairs yields NaN density/degree (never 0.0)
    ev = pd.DataFrame([{"recording_id": "r1", "event_id": "e1", "phase": "base", "condition": "base", "start_s": 0.0, "stop_s": 10.0}])
    spikes = pd.DataFrame([{"recording_id": "r1", "unit_id": "u1", "time_s": 1.0}])
    edges = compute_sttc_edges(spikes, ev, {"sttc_dt_s": 0.01, "sttc_min_spikes": 5, "max_pairs": 100})
    bursts = detect_network_bursts(
        spikes,
        ev,
        {"bin_s": 0.05, "burst_threshold_mad": 3.0, "burst_min_duration_s": 0.1, "burst_merge_gap_s": 0.1, "burst_min_participants": 2},
    )
    summary, _ = summarize_network(edges, bursts, descriptive_threshold=0.2, events=ev)
    assert pd.isna(summary.loc[0, "density_at_descriptive_threshold"])
    assert pd.isna(summary.loc[0, "transitivity_at_descriptive_threshold"])

    # celltypes._canonical_waveform: trough-first biphasic with huge overshoot NOT inverted; positive-first IS inverted
    t_wf = np.linspace(0.0, 3.0, 60)
    trough_first_overshoot = -1.0 * np.exp(-((t_wf - 1.0) / 0.12) ** 2) + 1.5 * np.exp(-((t_wf - 1.7) / 0.20) ** 2)
    _, _, _, inv1 = _canonical_waveform(trough_first_overshoot)
    assert inv1 is False
    positive_first = 1.5 * np.exp(-((t_wf - 1.0) / 0.12) ** 2) - 0.5 * np.exp(-((t_wf - 1.7) / 0.20) ** 2)
    _, _, _, inv2 = _canonical_waveform(positive_first)
    assert inv2 is True

    # hierarchical_clusters: post-QC eligible subject gate prevents subdividing when < min_stratum_subjects are eligible
    n_u = 30
    act_rows = []
    wf_rows = []
    rec_rows = []
    for s_idx in range(3):
        rid = f"r{s_idx}"
        rec_rows.append({"recording_id": rid, "experimental_unit_id": rid, "subject_id": f"subj_{s_idx}", "group": "WT"})
        for u_i in range(10):
            uid = f"u_{s_idx}_{u_i}"
            # Only subj_0 has fit-eligible activity features; subj_1 and subj_2 fail baseline spike QC!
            eligible = s_idx == 0
            act_rows.append(
                {
                    "recording_id": rid,
                    "unit_id": uid,
                    "unit_key": f"{rid}::{uid}",
                    "baseline_n_spikes": 200 if eligible else 0,
                    "n_isi_pairs_cv2": 150 if eligible else 0,
                    "acg_pair_count_2_100ms": 100 if eligible else 0,
                    "baseline_valid_duration_s": 120.0,
                    "log1p_firing_rate_hz": np.log1p(2.0 if u_i < 5 else 10.0) if eligible else np.nan,
                    "isi_cv": 0.8 if eligible else np.nan,
                    "isi_cv2": 0.7 if eligible else np.nan,
                    "isi_lv": 0.7 if eligible else np.nan,
                    "pause_fraction_gt_3x_median_isi": 0.1 if eligible else np.nan,
                    "log1p_burst_rate_per_min": np.log1p(1.0 if u_i < 5 else 15.0) if eligible else np.nan,
                    "fraction_spikes_in_bursts": (0.1 if u_i < 5 else 0.7) if eligible else np.nan,
                    "log1p_mean_burst_duration_ms": np.log1p(80.0) if eligible else np.nan,
                    "log1p_mean_spikes_per_burst": np.log1p(4.0) if eligible else np.nan,
                    "acg_log_short_to_long_ratio": 0.2 if eligible else np.nan,
                    "acg_short_pair_fraction": 0.3 if eligible else np.nan,
                }
            )
            wf_rows.append(
                {
                    "recording_id": rid,
                    "unit_id": uid,
                    "waveform_cluster": "waveform_class_0",
                    "waveform_cluster_probability": 0.95,
                }
            )
    assert len(act_rows) == n_u
    hier = cluster_hierarchical_taxonomy(
        pd.DataFrame(act_rows),
        pd.DataFrame(wf_rows),
        pd.DataFrame(rec_rows),
        config={"min_stratum_units": 8, "min_stratum_subjects": 3},
    )
    s_sum = hier.stratum_summary.iloc[0]
    sel_sum = hier.selection_summary.iloc[0]
    assert bool(s_sum["stratum_subdivided"]) is False
    assert int(s_sum["n_subjects_fit_eligible"]) == 1
    assert sel_sum["level2_selection_reason"] == "stratum_not_subdivided_insufficient_subjects"

    # response_patterns: exact F-distribution CIs finite on 0 spikes + multi-recording identical event_id safety
    m, lo, hi = _posterior_log2_rate_ratio(np.array([0.0]), np.array([60.0]), np.array([10.0]), np.array([60.0]), 0.95)
    assert np.isfinite(m[0]) and np.isfinite(lo[0]) and np.isfinite(hi[0]) and lo[0] < m[0] < hi[0]

    ev_multi = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e1", "phase": "base", "condition": "base", "start_s": 0.0, "stop_s": 60.0},
            {"recording_id": "r1", "event_id": "e2", "phase": "drug", "condition": "drug", "start_s": 60.0, "stop_s": 120.0},
            {"recording_id": "r1", "event_id": "e3", "phase": "wash", "condition": "wash", "start_s": 120.0, "stop_s": 180.0},
            # r2 reuses identical event_id "e1" for DRUG instead of BASE!
            {"recording_id": "r2", "event_id": "e1", "phase": "drug", "condition": "drug", "start_s": 0.0, "stop_s": 60.0},
            {"recording_id": "r2", "event_id": "e2", "phase": "base", "condition": "base", "start_s": 60.0, "stop_s": 120.0},
            {"recording_id": "r2", "event_id": "e3", "phase": "wash", "condition": "wash", "start_s": 120.0, "stop_s": 180.0},
        ]
    )
    feat_multi = pd.DataFrame(
        [
            {"recording_id": "r1", "unit_id": "u1", "event_id": "e1", "n_spikes": 600, "valid_duration_s": 60.0, "firing_rate_hz": 10.0},
            {"recording_id": "r1", "unit_id": "u1", "event_id": "e2", "n_spikes": 60, "valid_duration_s": 60.0, "firing_rate_hz": 1.0},
            {"recording_id": "r1", "unit_id": "u1", "event_id": "e3", "n_spikes": 600, "valid_duration_s": 60.0, "firing_rate_hz": 10.0},
            {"recording_id": "r2", "unit_id": "u1", "event_id": "e1", "n_spikes": 60, "valid_duration_s": 60.0, "firing_rate_hz": 1.0},
            {"recording_id": "r2", "unit_id": "u1", "event_id": "e2", "n_spikes": 600, "valid_duration_s": 60.0, "firing_rate_hz": 10.0},
            {"recording_id": "r2", "unit_id": "u1", "event_id": "e3", "n_spikes": 600, "valid_duration_s": 60.0, "firing_rate_hz": 10.0},
        ]
    )
    assign_multi = pd.DataFrame(
        [
            {"recording_id": "r1", "unit_id": "u1", "waveform_cluster": "w0", "cluster_label": "w0", "quality_tier": "SUA_strict"},
            {"recording_id": "r2", "unit_id": "u1", "waveform_cluster": "w0", "cluster_label": "w0", "quality_tier": "SUA_strict"},
        ]
    )
    pat = classify_activity_patterns(
        feat_multi,
        assign_multi,
        ev_multi,
        baseline_phase="base",
        treatment_phase="drug",
        recovery_phase="wash",
        config={},
    )
    assert len(pat) == 2
    assert set(pat["activity_pattern"]) == {"treatment_suppressed_recovered"}


# --------------------------------------------------------------------------- #
# 4. Recipes, Bundle Security, CLI, Reports, Config, Provenance & YAML Parity
# --------------------------------------------------------------------------- #
def test_recipes_bundle_security_cli_reports_config_and_yaml_parity(tmp_path: Path) -> None:
    # Build minimal locked bundle for washin-washout default detrend=False & dose-response without concentration_nM
    deriv = tmp_path / "derivatives"
    (deriv / "metadata").mkdir(parents=True)
    rec_rows, ev_rows = [], []
    for i in range(1, 5):
        rid = f"r{i}"
        rec_rows.append({"recording_id": rid, "recording_path": f"/arch/{rid}.h5", "experimental_unit_id": rid, "subject_id": rid, "group": "WT"})
        ev_rows.extend(
            [
                {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                {"recording_id": rid, "event_id": "e2", "phase": "dose_1", "condition": "D1", "role": "drug", "start_s": 60.0, "stop_s": 120.0},
                {"recording_id": rid, "event_id": "e3", "phase": "dose_2", "condition": "D2", "role": "drug", "start_s": 120.0, "stop_s": 180.0},
                {"recording_id": rid, "event_id": "e4", "phase": "washout", "condition": "ACSF", "role": "washout", "start_s": 180.0, "stop_s": 240.0},
            ]
        )
        layout = ProjectLayout(deriv, rid, "kilosort4")
        for d in (layout.qc, layout.artifacts, layout.sua, layout.features, layout.lfp):
            d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"channel_id": "0", "x_um": 0.0, "y_um": 0.0, "is_good": True}]).to_parquet(
            layout.artifacts / "channel_qc_effective.parquet", index=False
        )
        pd.DataFrame(columns=["recording_id", "channel_id", "start_s", "stop_s", "reason", "source"]).to_parquet(
            layout.artifacts / "bad_intervals.parquet", index=False
        )
        (layout.artifacts / "artifact_scan_summary.json").write_text(
            json.dumps({"n_bad_intervals": 0, "full_recording_scanned": True}) + "\n", encoding="utf-8"
        )
        # Persistent suppression: 10 -> 5 -> 2 -> 2 Hz (no washout recovery)
        sp = np.concatenate(
            [
                np.linspace(0.1, 59.9, 600),
                np.linspace(60.1, 119.9, 300),
                np.linspace(120.1, 179.9, 120),
                np.linspace(180.1, 239.9, 120),
            ]
        )
        auto = pd.DataFrame(
            [{"recording_id": rid, "unit_id": "u1", "quality_tier": "SUA_strict", "total_duration_s": 240.0, "num_spikes": len(sp)}]
        )
        auto.to_parquet(layout.sua / AUTOMATIC_METRICS_NAME, index=False)
        cur = auto.copy()
        cur[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(layout.sua / AUTOMATIC_METRICS_NAME)
        cur.to_parquet(layout.sua / CURATED_METRICS_NAME, index=False)
        pd.DataFrame({"recording_id": rid, "unit_id": "u1", "time_s": sp}).to_parquet(
            layout.features / "sorted_unit_spikes.parquet", index=False
        )
    pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4")

    # washin-washout defaults to detrend=False (does not erase persistent suppression!)
    ww = run_standard_recipe(deriv, "washin-washout", minimum_n_for_test=4)
    assert ww["rundown_detrend_applied"] is False

    # dose-response succeeds cleanly even when events.csv has no `concentration_nM` column, and excludes washout
    dr = run_standard_recipe(deriv, "dose-response", minimum_n_for_test=4)
    dr_df = pd.read_parquet(Path(dr["output_dir"]) / "subject_monotonic_trend.parquet")
    assert float(dr_df["spearman_dose_rho"].median()) < -0.5

    # Bundle path traversal protection
    lock_p = deriv / "bundle_lock.json"
    lock_data = json.loads(lock_p.read_text(encoding="utf-8"))
    lock_data["metadata"]["recordings"]["relpath"] = "../../etc/passwd"
    lock_p.write_text(json.dumps(lock_data), encoding="utf-8")
    with pytest.raises(RuntimeError, match="escapes bundle root"):
        load_canonical_bundle(deriv, verify_hashes=True)

    # Excel _clean_str, cache_cleaner symlink refusal, config typo non-fallback, provenance, SVG sanitizer
    assert _clean_str(np.nan) == ""
    assert _clean_str(None) == ""
    assert _clean_str("  abc  ") == "abc"

    proj = tmp_path / "proj"
    outside = tmp_path / "outside_secret"
    outside.mkdir()
    secret_file = outside / "recording.dat"
    secret_file.write_bytes(b"precious" * 100)
    rec_prep = proj / "derivatives" / "recordings" / "r1" / "prepared_ap"
    rec_prep.mkdir(parents=True)
    os.symlink(secret_file, rec_prep / "recording.dat")
    assert cache_candidates(proj, 0) == []
    assert secret_file.exists()

    typo = resolve_config_path("nonexistent_study_dir/default.yaml")
    assert typo.parent.name == "nonexistent_study_dir" and not typo.exists()

    fp1 = config_fingerprint("playbook:test", {"b": 2, "a": 1})
    fp2 = config_fingerprint("playbook:test", {"a": 1, "b": 2})
    assert isinstance(fp1, dict) and fp1 == fp2

    dirty_svg = '<svg><defs><clipPath id="cp1"></clipPath></defs><script>alert(1)</script><g onclick="evil()" clip-path="url(#cp1)"/></svg>'
    safe_svg = _sanitize_and_scope_svg(dirty_svg, "fig_0")
    assert "<script" not in safe_svg and "onclick" not in safe_svg
    assert 'id="fig_0_cp1"' in safe_svg and "url(#fig_0_cp1)" in safe_svg

    # Byte-for-byte parity between configs/*.yaml and src/maxone_mea/bundled_configs/*.yaml
    repo_configs = Path(__file__).resolve().parents[1] / "configs"
    for yaml_path in sorted(repo_configs.glob("*.yaml")):
        bundled = BUNDLED_CONFIGS_DIR / yaml_path.name
        assert bundled.is_file(), f"Missing bundled config: {yaml_path.name}"
        assert bundled.read_bytes() == yaml_path.read_bytes(), f"Config drift detected in {yaml_path.name}"
