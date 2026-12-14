"""Comprehensive v2.0.6 full 4-dimensional audit remediation regression tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import warnings
import zipfile

import h5py
import numpy as np
import pandas as pd
import pytest

import axonflow
import maxone_mea


def test_v206_version_alias_and_lazy_downstream_import() -> None:
    assert maxone_mea.__version__ == "2.0.8"
    assert axonflow.__version__ == "2.0.8"
    assert axonflow.maxone_mea is maxone_mea

    # Subprocess verification: importing ExposureClock & validate_custom_analysis_dir must NOT eagerly load sklearn
    src_dir = str(Path(maxone_mea.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": src_dir}
    code = (
        "import sys; "
        "from maxone_mea.downstream import ExposureClock, validate_custom_analysis_dir; "
        "assert 'sklearn' not in sys.modules, 'sklearn was eagerly imported'; "
        "print('LAZY_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert "LAZY_OK" in proc.stdout


def test_v206_upstream_per_unit_masking_activity_pulses_and_preprocessing() -> None:
    import spikeinterface.core as si

    from maxone_mea.activity_clusters import compute_baseline_activity_features
    from maxone_mea.downstream.exposure import ExposureClock
    from maxone_mea.features import unit_condition_features
    from maxone_mea.preprocessing import apply_cosine_tapered_blanking

    # 1) Per-unit local bad-interval isolation in features.py & ExposureClock
    events = pd.DataFrame(
        [{"recording_id": "r1", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 100.0}]
    )
    bad = pd.DataFrame(
        [
            {"recording_id": "r1", "channel_id": None, "start_s": 0.0, "stop_s": 10.0, "reason": "saturation"},
            {"recording_id": "r1", "channel_id": "ch_noisy", "start_s": 20.0, "stop_s": 50.0, "reason": "saturation"},
        ]
    )
    # Two contiguous 20 ms pulses -> merged 40 ms (> 25 ms macro-gap threshold!)
    pulses = pd.DataFrame(
        [
            {"recording_id": "r1", "pulse_id": "p1", "pulse_time_s": 60.010, "blank_before_ms": 10.0, "blank_after_ms": 10.0},
            {"recording_id": "r1", "pulse_id": "p2", "pulse_time_s": 60.030, "blank_before_ms": 10.0, "blank_after_ms": 10.0},
        ]
    )
    fs_sort = 10_000.0
    sorting = si.NumpySorting.from_unit_dict(
        {
            "u_clean": np.rint(np.array([15.0, 25.0, 59.995, 60.045, 70.0]) * fs_sort).astype(np.int64),
            "u_noisy": np.rint(np.array([15.0, 25.0, 70.0]) * fs_sort).astype(np.int64),
        },
        sampling_frequency=fs_sort,
    )
    u_feat, _ = unit_condition_features(
        sorting,
        events,
        config={"burst_isi_s": 0.010, "min_spikes_for_isi": 2},
        recording_id="r1",
        sorting_duration_s=100.0,
        bad_intervals=bad,
        pulses=pulses,
        unit_channels={"u_clean": "ch_clean", "u_noisy": "ch_noisy"},
    )
    by_u = u_feat.set_index("unit_id")
    # u_clean loses only 10 s shared + 0.040 s pulses = 89.96 s; spike at 25.0 s is retained!
    assert float(by_u.loc["u_clean", "valid_duration_s"]) == pytest.approx(89.96, abs=1e-4)
    assert int(by_u.loc["u_clean", "n_spikes"]) == 5
    # u_noisy loses 10 s shared + 30 s local + 0.040 s pulses = 59.96 s; spike at 25.0 s is masked!
    assert float(by_u.loc["u_noisy", "valid_duration_s"]) == pytest.approx(59.96, abs=1e-4)
    assert int(by_u.loc["u_noisy", "n_spikes"]) == 2

    # Same per-unit local masking & pre-merged pulse macro-gap inside ExposureClock
    clk = ExposureClock("r1", 100.0, bad_intervals=bad, pulses=pulses, retained_channel_ids=("ch_clean", "ch_noisy"))
    ex_df = clk.measure_spike_trains(
        {
            "u_clean": np.array([15.0, 25.0, 59.995, 60.045, 70.0]),
            "u_noisy": np.array([15.0, 25.0, 70.0]),
        },
        events,
        entity_channels={"u_clean": "ch_clean", "u_noisy": "ch_noisy"},
    ).set_index("unit_id")
    assert float(ex_df.loc["u_clean", "valid_duration_s"]) == pytest.approx(89.96, abs=1e-4)
    assert float(ex_df.loc["u_noisy", "valid_duration_s"]) == pytest.approx(59.96, abs=1e-4)
    # 59.995 -> 60.045 spans the merged 40 ms macro-gap -> MUST NOT produce a fake 50 ms ISI!
    assert pd.isna(ex_df.loc["u_clean", "isi_median_s"]) or float(ex_df.loc["u_clean", "isi_median_s"]) > 1.0

    # 2) activity_clusters.compute_baseline_activity_features subtracts pulses cleanly
    sp_act = pd.DataFrame(
        [
            {"recording_id": "r1", "unit_id": "u1", "time_s": float(t)}
            for t in np.linspace(1.0, 99.0, 100)
        ]
    )
    pulses_big = pd.DataFrame(
        [
            {"recording_id": "r1", "pulse_id": f"p{k}", "pulse_time_s": 10.0 + k * 0.5, "blank_before_ms": 0.0, "blank_after_ms": 100.0}
            for k in range(100)
        ]
    )  # 10 s total pulse dead-time out of 100 s
    act_df = compute_baseline_activity_features(
        sp_act,
        events,
        baseline_label="baseline",
        pulses=pulses_big,
    )
    assert float(act_df["baseline_valid_duration_s"].iloc[0]) == pytest.approx(90.0, abs=1e-3)

    # 3) apply_cosine_tapered_blanking local_bridge linearly bridges masked span (no step jump to 0!)
    n_s = 2000
    t_arr = np.arange(n_s, dtype=np.float32)
    ramp = (100.0 + 0.1 * t_arr)[:, None].astype(np.float32)
    traces = ramp.copy()
    traces[900:1100, 0] = 9999.0
    bridged = apply_cosine_tapered_blanking(
        traces,
        chunk_start_frame=0,
        shared_periods=np.array([[900, 1100]], dtype=np.int64),
        taper_frames=20,
        bridge_mode="local_bridge",
    )
    assert abs(float(bridged[1000, 0]) - 200.0) < 5.0
    assert float(np.max(np.abs(np.diff(bridged[:, 0])))) < 2.0


def test_v206_postprocessing_multilag_isi_vendor_remap_stim_duration_and_lfp(tmp_path: Path) -> None:
    import spikeinterface.core as si

    from maxone_mea.intervals import pulse_blank_intervals
    from maxone_mea.lfp import compute_condition_psd, identify_off_tissue_reference_channels
    from maxone_mea.lfp_coupling import compute_pac, compute_spike_field
    from maxone_mea.postprocessing import append_valid_time_quality_metrics
    from maxone_mea.stim_blanking import extract_maxwell_h5_pulses
    from maxone_mea.vendor_spikes import export_vendor_spikes

    # 1) Multi-lag valid-time ISI violations: 3 spikes within 1.5 ms (0.0500, 0.0504, 0.0508 s) have 3 violating pairs!
    fs = 20_000.0
    rng_pp = np.random.default_rng(7)
    rec_pp = si.NumpyRecording(
        [rng_pp.normal(0.0, 2.0, size=(int(2.0 * fs), 2)).astype(np.float32)],
        sampling_frequency=fs,
        channel_ids=["0", "1"],
    )
    qm_in = pd.DataFrame([{"unit_id": "1", "num_spikes": 5, "snr": 6.0, "isi_violations_ratio": 0.0}])
    # Include 1 masked spike inside [1.0, 1.2) so valid-time multi-lag recount executes on valid_duration_s=1.8 s:
    # 3 violating pairs (0.0500-0.0504, 0.0504-0.0508, 0.0500-0.0508) across 5 clean spikes (t_ref=1.5 ms):
    # Hill ratio = 3 * 1.8 / (2 * 5^2 * 0.0015) = 72.0 (adjacent-only np.diff would yield 48.0!)
    bad_pp = pd.DataFrame([{"recording_id": "r1", "channel_id": None, "start_s": 1.0, "stop_s": 1.2}])
    recomp = append_valid_time_quality_metrics(
        qm_in,
        recording=rec_pp,
        spike_times_s_by_unit={"1": np.array([0.0500, 0.0504, 0.0508, 0.5, 1.1, 1.5])},
        extremum_amplitude_by_unit={"1": 15.0},
        extremum_channel_index_by_unit={"1": 0},
        bad_intervals=bad_pp,
        recording_id="r1",
        postprocessing_config={"isi_violations_threshold_ms": 1.5, "presence_ratio_bin_duration_s": 0.5},
    )
    assert float(recomp["isi_violations_ratio_valid_time"].iloc[0]) == pytest.approx(72.0, rel=1e-6)

    # 2) pulse_duration_ms emits surgical onset + offset edge blanking (preserving light-ON evoked spikes!)
    p_df = pd.DataFrame(
        [{"recording_id": "r1", "pulse_id": "opto1", "pulse_time_s": 5.0, "pulse_duration_ms": 10.0, "blank_before_ms": 0.5, "blank_after_ms": 2.0}]
    )
    p_ivs = pulse_blank_intervals(p_df, "r1")
    assert len(p_ivs) == 2
    assert float(p_ivs["start_s"].iloc[0]) == pytest.approx(5.0 - 0.0005, abs=1e-6)
    assert float(p_ivs["stop_s"].iloc[0]) == pytest.approx(5.0 + 0.002, abs=1e-6)
    assert float(p_ivs["start_s"].iloc[1]) == pytest.approx(5.010 - 0.0005, abs=1e-6)
    assert float(p_ivs["stop_s"].iloc[1]) == pytest.approx(5.010 + 0.002, abs=1e-6)

    # 3) vendor_spikes monotonic frame_nos remapping WITH bad_intervals + dropped-frame spike flag
    h5_p = tmp_path / "drop_bad.raw.h5"
    with h5py.File(h5_p, "w") as handle:
        base = "/data_store/data0000"
        handle.create_dataset("/version", data=np.array([b"20190530"]))
        handle.create_dataset("/mxw_version", data=np.array([b"2023.1"]))
        n_fr = 2000
        handle.create_dataset(f"{base}/groups/routed/raw", data=np.full((2, n_fr), 512, dtype=np.uint16))
        handle.create_dataset(f"{base}/groups/routed/channels", data=np.array([0, 1], dtype=np.int32))
        # Drop 1 frame (frame 1100, within 0.01% drop contract for 2000 frames)
        fno = np.concatenate([np.arange(100, 1100, dtype=np.int64), np.arange(1101, 2101, dtype=np.int64)])
        handle.create_dataset(f"{base}/groups/routed/frame_nos", data=fno)
        mapping_dt = np.dtype([("channel", "<i4"), ("electrode", "<i4"), ("x", "<f4"), ("y", "<f4")])
        handle.create_dataset(
            f"{base}/settings/mapping",
            data=np.array([(0, 0, 0.0, 0.0), (1, 1, 20.0, 0.0)], dtype=mapping_dt),
        )
        handle.create_dataset(f"{base}/settings/sampling", data=np.array([20_000.0]))
        handle.create_dataset(f"{base}/settings/gain", data=np.array([512.0]))
        handle.create_dataset(f"{base}/settings/lsb", data=np.array([6.2e-6]))
        handle.create_dataset(f"{base}/settings/hpf", data=np.array([1.0]))
        handle.create_dataset("/assay/inputs/spike_only", data=np.array([b"false"]))
        sp_dt = np.dtype([("frameno", "<i8"), ("channel", "<i4"), ("amplitude", "<f4")])
        handle.create_dataset(
            f"{base}/spikes",
            data=np.array([(500, 0, -50.0), (1100, 0, -55.0), (1501, 0, -60.0)], dtype=sp_dt),
        )
        ev_dt = np.dtype([("frameno", "<i8"), ("eventtype", "S32"), ("message", "S64")])
        handle.create_dataset(
            f"{base}/events",
            data=np.array([(1501, b"ttl", b"opto_stim_start")], dtype=ev_dt),
        )
    ext_p = extract_maxwell_h5_pulses(h5_p)
    assert len(ext_p) == 1
    assert float(ext_p["pulse_time_s"].iloc[0]) == pytest.approx(1400.0 / 20_000.0, abs=1e-6)

    ev_v = pd.DataFrame([{"recording_id": "drop_bad", "event_id": "e1", "condition": "ACSF", "phase": "baseline", "start_s": 0.0, "stop_s": 0.1}])
    qc_v = pd.DataFrame([{"channel_id": "0", "is_good": True}, {"channel_id": "1", "is_good": True}])
    bad_v = pd.DataFrame([{"recording_id": "drop_bad", "channel_id": None, "start_s": 0.0, "stop_s": 0.005, "reason": "sat"}])
    _, rates_out, pop_out, v_sum = export_vendor_spikes(
        h5_p, ev_v, qc_v, bad_intervals=bad_v, recording_id="drop_bad", allow_unmasked_frame_drops=True
    )
    assert v_sum["frame_nos_remapped"] is True
    assert v_sum["n_spikes_on_dropped_frames"] == 1
    assert "mean_channel_rate_hz" in pop_out.columns
    assert int(rates_out["n_spikes"].iloc[0]) == 2

    # 4) LFP reference channel LFP-RMS guard + hardware_hpf_hz band warning + Aru PAC sideband guard
    qc_ref = pd.DataFrame(
        [{"channel_id": str(i), "is_good": True, "x_um": float(i * 20), "y_um": 0.0} for i in range(6)]
    )
    mua_ref = pd.DataFrame([{"channel_id": str(i), "firing_rate_hz": 0.0} for i in range(6)])
    ref_info = identify_off_tissue_reference_channels(
        qc_ref,
        mua_rates=mua_ref,
        lfp_rms_by_channel={"0": 500.0, "1": 450.0, "2": 5.0, "3": 6.0, "4": 8.0, "5": 400.0},
        min_channels=2,
        max_lfp_rms_quantile=0.50,
    )
    assert set(ref_info["reference_channel_ids"]) <= {"2", "3", "4"}
    assert ref_info["lfp_rms_verified"] is True

    rng = np.random.default_rng(11)
    lfp_rec = si.NumpyRecording([rng.normal(0.0, 5.0, size=(10_000, 2)).astype(np.float32)], sampling_frequency=1000.0, channel_ids=["0", "1"])
    ev_lfp = pd.DataFrame([{"recording_id": "r1", "event_id": "e1", "condition": "ACSF", "phase": "baseline", "start_s": 0.0, "stop_s": 10.0}])
    with pytest.raises(ValueError, match="Aru et al"):
        compute_pac(
            lfp_rec,
            ev_lfp,
            {},
            {"phase_bands": {"alpha": [8.0, 12.0]}, "amplitude_bands": {"narrow_gamma": [40.0, 50.0]}, "n_surrogates": 10},
            recording_id="r1",
            output_class="standard_lfp",
        )
    pac_df, _, _, _ = compute_pac(
        lfp_rec,
        ev_lfp,
        {},
        {"phase_bands": {"alpha": [8.0, 12.0]}, "amplitude_bands": {"gamma": [30.0, 80.0]}, "n_surrogates": 20, "min_total_s": 2.0, "min_window_s": 2.0, "edge_trim_s": 0.5},
        recording_id="r1",
        output_class="standard_lfp",
    )
    assert not pac_df.empty
    _, _, psd_summary = compute_condition_psd(
        lfp_rec,
        ev_lfp,
        {
            "freq_min_hz": 1.0,
            "freq_max_hz": 100.0,
            "bands": {"delta": [1.0, 4.0], "alpha": [8.0, 12.0]},
            "welch_segment_s": 2.0,
            "min_window_s": 2.0,
            "hardware_hpf_hz": 5.0,
        },
        recording_id="r1",
        output_class="standard_lfp",
    )
    assert float(psd_summary["hardware_hpf_hz"]) == pytest.approx(5.0)
    assert "delta" in psd_summary["bands_below_hardware_hpf"]

    sp_sf = pd.DataFrame(
        [{"recording_id": "r1", "unit_id": "u1", "time_s": float(t)} for t in np.linspace(0.5, 9.5, 40)]
        + [{"recording_id": "r1", "unit_id": "u2", "time_s": float(t)} for t in np.linspace(0.6, 9.6, 40)]
    )
    uch_sf = pd.DataFrame(
        [
            {"unit_id": "u1", "lfp_channel_id": "0", "lfp_channel_distance_um": 120.0},
            {"unit_id": "u2", "lfp_channel_id": "1", "lfp_channel_distance_um": 120.0},
        ]
    )
    sf_df, _, _, _ = compute_spike_field(
        lfp_rec,
        sp_sf,
        ev_lfp,
        uch_sf,
        {},
        {"bands": {"theta": [4.0, 8.0]}, "n_surrogates": 20, "min_spikes": 10, "min_window_s": 2.0, "edge_trim_s": 0.5},
        recording_id="r1",
        output_class="standard_lfp",
    )
    assert len(sf_df) == 2


def test_v206_celltypes_waveform_review_and_network_hardening() -> None:
    from maxone_mea.celltypes import _subsample_trough_position, cluster_waveform_features_detailed
    from maxone_mea.network import _count_close_numba, _merged_window_length_numba, compute_sttc_edges, summarize_network

    # 1) Parabolic sub-sample trough position recovers exact fractional trough between integer samples
    xs = np.arange(21, dtype=float)
    true_idx = 10.35
    y = -np.exp(-0.5 * ((xs - true_idx) / 1.8) ** 2)
    est_idx = _subsample_trough_position(y, xs)
    assert est_idx == pytest.approx(true_idx, abs=0.05)

    # 2) cluster_waveform_features_detailed excludes duplicate_candidate_exclude units from fitting while assigning them
    rng = np.random.default_rng(42)
    wf_rows, qm_rows = [], []
    for k in range(20):
        is_broad = k >= 10
        rid = f"r{(k % 4) + 1}"
        uid = f"u{k}"
        wf_rows.append(
            {
                "recording_id": rid,
                "unit_id": uid,
                "trough_to_peak_ms": (0.85 if is_broad else 0.25) + float(rng.normal(0, 0.03)),
                "half_width_ms": (0.35 if is_broad else 0.14) + float(rng.normal(0, 0.015)),
                "repolarization_slope": (0.2 if is_broad else 0.9) + float(rng.normal(0, 0.04)),
                "asymmetry": (0.3 if is_broad else -0.2) + float(rng.normal(0, 0.03)),
                "waveform_valid": True,
            }
        )
        qm_rows.append(
            {
                "recording_id": rid,
                "unit_id": uid,
                "quality_tier": "SUA_strict",
                "duplicate_candidate_exclude": k in {0, 19},
            }
        )
    res_ct = cluster_waveform_features_detailed(
        pd.DataFrame(wf_rows),
        pd.DataFrame(qm_rows),
        {
            "k_range": [2],
            "min_units": 6,
            "features": ["trough_to_peak_ms", "half_width_ms", "repolarization_slope", "asymmetry"],
            "exclude_duplicate_candidates": True,
            "random_seed": 42,
        },
    )
    assert int(res_ct.selection_summary["n_fit_units"].iloc[0]) == 18  # 2 duplicates excluded from fitting
    assert res_ct.assignments["waveform_cluster"].notna().all()  # all 20 still receive predicted assignments

    # 3) Network Numba helpers & rate-variance STTC warning
    arr_a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    arr_b = np.array([1.01, 2.5, 3.02, 5.0], dtype=np.float64)
    assert _count_close_numba(arr_a, arr_b, 0.05) == 2
    assert _merged_window_length_numba(arr_a, 0.05, 0.0, 10.0) == pytest.approx(0.4, abs=1e-9)

    ev_net = pd.DataFrame([{"recording_id": "r1", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "start_s": 0.0, "stop_s": 20.0}])
    sp_net = pd.DataFrame(
        [{"recording_id": "r1", "unit_id": "u_fast", "time_s": float(t)} for t in np.linspace(0.1, 19.9, 1000)]
        + [{"recording_id": "r1", "unit_id": "u_slow", "time_s": float(t)} for t in np.linspace(1.0, 19.0, 10)]
    )
    edges = compute_sttc_edges(sp_net, ev_net, {"sttc_dt_s": 0.02, "sttc_min_spikes_per_event": 5, "sttc_min_spikes_total": 5}, node_column="unit_id")
    net_sum, _ = summarize_network(edges, pd.DataFrame(), descriptive_threshold=0.2, events=ev_net)
    assert bool(net_sum["sttc_rate_variance_warning"].iloc[0]) is True


def test_v206_downstream_oof_signatures_permanova_evoked_inference_and_recipes() -> None:
    from maxone_mea.cluster_downstream import aitchison_permanova, pairwise_inference_contrasts
    from maxone_mea.downstream.evoked import ChallengeKineticsExtractor, EvokedResponseExtractor
    from maxone_mea.downstream.exposure import ExposureClock
    from maxone_mea.downstream.inference import SubjectInferenceEngine
    from maxone_mea.recipes.standard_recipes import _bh_adjust_by_tier
    from maxone_mea.signatures import fit_disease_signature

    # 1) fit_disease_signature uses held-out OOF models on training-cohort subjects & preserves treatment_arm
    rng = np.random.default_rng(2026)
    rows = []
    for i in range(6):
        for grp, offset in (("Sham", 0.0), ("SNI", 1.5)):
            sid = f"{grp}_{i}"
            arm = "Vehicle" if i % 2 == 0 else "Ketamine"
            rows.append(
                {
                    "inference_unit_id": sid,
                    "subject_id": sid,
                    "group": grp,
                    "treatment_arm": arm,
                    "analysis_label": "baseline",
                    "f1": offset + float(rng.normal(0, 1.0)),
                    "f2": offset + float(rng.normal(0, 1.0)),
                }
            )
            rows.append(
                {
                    "inference_unit_id": sid,
                    "subject_id": sid,
                    "group": grp,
                    "treatment_arm": arm,
                    "analysis_label": "post",
                    "f1": (0.2 if arm == "Ketamine" else offset) + float(rng.normal(0, 1.0)),
                    "f2": (0.2 if arm == "Ketamine" else offset) + float(rng.normal(0, 1.0)),
                }
            )
    pheno = pd.DataFrame(rows)
    cat = pd.DataFrame(
        [
            {"feature": "f1", "source": "sua", "role": "biological_endpoint", "phase_scope": "all_phases", "recommended_for_model": True},
            {"feature": "f2", "source": "sua", "role": "biological_endpoint", "phase_scope": "all_phases", "recommended_for_model": True},
        ]
    )
    plan = {"healthy_group": "Sham", "disease_group": "SNI", "baseline_label": "baseline", "interventions": [{"name": "Post", "label": "post"}]}
    fit_res = fit_disease_signature(
        pheno,
        cat,
        plan,
        {"minimum_training_units_per_group": 4, "outer_cv_folds": 3, "inner_cv_folds": 2, "permutation_repeats": 5},
    )
    assert "disease_probability_insample" in fit_res.sample_scores.columns
    assert "treatment_arm" in fit_res.sample_scores.columns
    base_scores = fit_res.sample_scores.loc[fit_res.sample_scores["analysis_label"] == "baseline"]
    assert not np.allclose(
        base_scores["disease_probability"].to_numpy(float),
        base_scores["disease_probability_insample"].to_numpy(float),
    )

    # 2) aitchison_permanova drops 0-candidate NaN subjects instead of imputing 0 -> uniform composition
    comp_df = pd.DataFrame(
        [
            {"inference_unit_id": f"a{i}", "group": "A", "phenotype": p, "fraction_all_candidates": v, "n_all_candidates": 10}
            for i in range(4)
            for p, v in (("W1", 0.8), ("W2", 0.2))
        ]
        + [
            {"inference_unit_id": f"b{i}", "group": "B", "phenotype": p, "fraction_all_candidates": v, "n_all_candidates": 10}
            for i in range(4)
            for p, v in (("W1", 0.2), ("W2", 0.8))
        ]
        + [
            {"inference_unit_id": "a_empty", "group": "A", "phenotype": p, "fraction_all_candidates": np.nan, "n_all_candidates": 0}
            for p in ("W1", "W2")
        ]
    )
    perm_res = aitchison_permanova(comp_df, n_permutations=100)
    assert int(perm_res["n_inference_units"]) == 8

    # pairwise_inference_contrasts emits companion p_logit_ttest for [0, 1] proportion endpoints
    prop_rows = [
        {"view": "w", "phenotype": "W1", "group": "A", "inference_unit_id": f"a{i}", "fraction": 0.1 + 0.02 * i}
        for i in range(6)
    ] + [
        {"view": "w", "phenotype": "W1", "group": "B", "inference_unit_id": f"b{i}", "fraction": 0.8 + 0.02 * i}
        for i in range(6)
    ]
    pw_res = pairwise_inference_contrasts(pd.DataFrame(prop_rows), value_column="fraction", family_columns=["view", "phenotype"], paired=False)
    assert "p_logit_ttest" in pw_res.columns and np.isfinite(float(pw_res["p_logit_ttest"].iloc[0]))

    # 3) EvokedResponseExtractor masks neighbor pulses in PSTH & ChallengeKineticsExtractor requires sustained collapse
    ev_ev = pd.DataFrame([{"recording_id": "r1", "event_id": "e1", "phase": "stim", "condition": "STIM", "start_s": 0.0, "stop_s": 10.0}])
    pulses_n = pd.DataFrame(
        [
            {"recording_id": "r1", "pulse_id": "p1", "train_id": "t1", "stim_type": "electrical", "pulse_time_s": 1.000, "blank_before_ms": 0.5, "blank_after_ms": 2.5},
            {"recording_id": "r1", "pulse_id": "p2", "train_id": "t1", "stim_type": "electrical", "pulse_time_s": 1.020, "blank_before_ms": 0.5, "blank_after_ms": 2.5},
        ]
    )
    psth_df, _, _ = EvokedResponseExtractor("r1", 10.0, response_window_ms=(2.5, 40.0)).extract(
        {"u1": np.array([1.021])}, pulses_n, ev_ev
    )
    bin_21 = psth_df.loc[(psth_df["bin_center_ms"] >= 20.0) & (psth_df["bin_center_ms"] <= 22.0)]
    assert float(bin_21["rate_hz"].max()) == pytest.approx(0.0)

    ev_chal = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 30.0},
            {"recording_id": "r1", "event_id": "e2", "phase": "high_k", "condition": "KCl", "role": "challenge_depolarizing", "start_s": 30.0, "stop_s": 80.0},
        ]
    )
    sp_rebound = np.concatenate(
        [
            np.linspace(0.5, 29.5, 60),
            np.linspace(30.5, 39.5, 100),
            np.linspace(50.5, 79.5, 300),
        ]
    )
    _, ent_chal, _ = ChallengeKineticsExtractor(ExposureClock("r1", 80.0), bin_s=10.0).extract(
        {"u1": sp_rebound}, ev_chal
    )
    assert bool(ent_chal["depolarization_block_detected"].iloc[0]) is False

    # 4) SubjectInferenceEngine: firing_rate_hz_mean, Wilcoxon n_nonzero gate, strict activity_floor_column
    rec_meta = pd.DataFrame(
        [{"recording_id": f"r{i}", "subject_id": f"s{i}", "experimental_unit_id": f"s{i}", "group": "WT", "treatment_arm": "Drug"} for i in range(6)]
    )
    ent_rows = []
    for i in range(6):
        ent_rows.append({"recording_id": f"r{i}", "unit_id": "u1", "phase": "baseline", "firing_rate_hz": 2.0})
        ent_rows.append({"recording_id": f"r{i}", "unit_id": "u1", "phase": "post", "firing_rate_hz": 5.0 if i == 0 else 2.0})
    eng = SubjectInferenceEngine(rec_meta, minimum_n_for_test=4)
    subj = eng.aggregate_to_inference_units(pd.DataFrame(ent_rows), label_column="phase")
    assert "firing_rate_hz_mean" in subj.columns
    pc = eng.paired_contrasts(subj, contrasts=[("baseline", "post")], endpoints=["firing_rate_hz"])
    assert "nonzero_n<4" in str(pc["test_status"].iloc[0])
    assert pd.isna(pc["p_value"].iloc[0])

    with pytest.raises(ValueError, match="activity_floor_column"):
        eng.score_drug_rescue_trajectories(
            subj.assign(group=["Sham" if i < 6 else "SNI" for i in range(len(subj))]),
            feature_columns=["firing_rate_hz", "firing_rate_hz_mean"],
            healthy_group="Sham",
            disease_group="SNI",
            baseline_label="baseline",
            post_label="post",
            activity_floor_column="nonexistent_rate_col",
        )

    # 5) _bh_adjust_by_tier separates primary vs secondary_transform FDR families
    t_df = pd.DataFrame(
        [
            {"endpoint": "firing_rate_hz", "p_value": 0.02},
            {"endpoint": "burst_rate_per_min", "p_value": 0.40},
            {"endpoint": "firing_rate_hz_log2fc_vs_baseline", "p_value": 0.80},
            {"endpoint": "firing_rate_hz_within_entity_scaled", "p_value": 0.90},
        ]
    )
    out_t = _bh_adjust_by_tier(t_df)
    assert out_t["endpoint_tier"].tolist() == ["primary", "primary", "secondary_transform", "secondary_transform"]
    assert float(out_t.loc[0, "fdr_q_value"]) == pytest.approx(0.04, abs=1e-6)


def test_v206_validator_reports_excel_security_and_config_hardening(tmp_path: Path) -> None:
    from maxone_mea.cli_human.excel_sheet import (
        _read_zip_entry_bounded,
        compile_experiment_sheet,
        init_experiment_project,
        read_excel_workbook,
        write_excel_workbook,
    )
    from maxone_mea.cli_human.reports import _sanitize_and_scope_svg, generate_summary_report_html
    from maxone_mea.config import load_config
    from maxone_mea.contracts import read_table
    from maxone_mea.core.bundle import bundle_lock_path, freeze_canonical_bundle
    from maxone_mea.downstream.validator import validate_custom_analysis_dir
    from maxone_mea.provenance import write_run_manifest

    # 1) Recursive @media CSS scoping & unknown @-rule blocking in SVG sanitizer
    svg_media = (
        '<svg xmlns="http://www.w3.org/2000/svg">'
        "<style>@media all { body, .alert-danger { display: none; } }</style>"
        "<style>@keyframes evil { from { opacity: 1; } to { opacity: 0; } }</style>"
        '<rect width="10" height="10"/></svg>'
    )
    safe_svg = _sanitize_and_scope_svg(svg_media, "sec206")
    assert "#sec206_svg_root body" in safe_svg
    assert "#sec206_svg_root .alert-danger" in safe_svg
    assert "@keyframes" not in safe_svg.lower()

    # 2) Excel UTF-32 DOCTYPE/ENTITY rejection, uncached formula rejection, and streaming zip-bomb rejection
    utf32_xlsx = tmp_path / "utf32_xxe.xlsx"
    with zipfile.ZipFile(utf32_xlsx, "w") as zf:
        zf.writestr("xl/workbook.xml", '<?xml version="1.0" encoding="UTF-32"?><!DOCTYPE x [<!ENTITY a "b">]><workbook/>'.encode("utf-32"))
    with pytest.raises(ValueError, match="DOCTYPE/ENTITY"):
        read_excel_workbook(utf32_xlsx)

    formula_xlsx = tmp_path / "uncached_formula.xlsx"
    with zipfile.ZipFile(formula_xlsx, "w") as zf:
        zf.writestr("xl/workbook.xml", '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Phases" sheetId="1" r:id="rId1"/></sheets></workbook>')
        zf.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>')
        zf.writestr("xl/worksheets/sheet1.xml", '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>stop_time</t></is></c></row><row r="2"><c r="A2"><f>60*20</f></c></row></sheetData></worksheet>')
    with pytest.raises(ValueError, match="uncached Excel formula"):
        read_excel_workbook(formula_xlsx)

    # Streaming total-byte guard aborts oversized archive mid-stream across entries even when each entry < member cap,
    # and tampered/forged headers raise ValueError cleanly via BadZipFile translation!
    multi_bomb = tmp_path / "multi_bomb.xlsx"
    with zipfile.ZipFile(multi_bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/sheet1.xml", b"A" * 80_000)
        zf.writestr("xl/sheet2.xml", b"B" * 80_000)
    with zipfile.ZipFile(multi_bomb, "r") as zf:
        tot_box = [0]
        _read_zip_entry_bounded(zf, zf.getinfo("xl/sheet1.xml"), max_member_bytes=100_000, total_bytes_box=tot_box, max_total_bytes=120_000)
        with pytest.raises(ValueError, match="actual decompressed size"):
            _read_zip_entry_bounded(zf, zf.getinfo("xl/sheet2.xml"), max_member_bytes=100_000, total_bytes_box=tot_box, max_total_bytes=120_000)

    # 3) Donor prefix auto-inference (`M01_slice1`, `M01_slice2` -> `subject_id == "M01"`) & strict_subject_ids gate
    h5_dir = tmp_path / "h5_donors"
    h5_dir.mkdir()
    for fname in ("M01_slice1.raw.h5", "M01_slice2.raw.h5"):
        with h5py.File(h5_dir / fname, "w") as h:
            base = "/data_store/data0000"
            h.create_dataset("/version", data=np.array([b"20190530"]))
            h.create_dataset("/mxw_version", data=np.array([b"2023.1"]))
            h.create_dataset(f"{base}/groups/routed/raw", data=np.full((2, 2000), 512, dtype=np.uint16))
            h.create_dataset(f"{base}/groups/routed/channels", data=np.array([0, 1], dtype=np.int32))
            h.create_dataset(f"{base}/groups/routed/frame_nos", data=np.arange(2000, dtype=np.int64))
            mdt = np.dtype([("channel", "<i4"), ("electrode", "<i4"), ("x", "<f4"), ("y", "<f4")])
            h.create_dataset(f"{base}/settings/mapping", data=np.array([(0, 0, 0.0, 0.0), (1, 1, 20.0, 0.0)], dtype=mdt))
            h.create_dataset(f"{base}/settings/sampling", data=np.array([2000.0]))
            h.create_dataset(f"{base}/settings/gain", data=np.array([512.0]))
            h.create_dataset(f"{base}/settings/lsb", data=np.array([6.2e-6]))
            h.create_dataset(f"{base}/settings/hpf", data=np.array([1.0]))
            h.create_dataset("/assay/inputs/spike_only", data=np.array([b"false"]))
    proj_donor = tmp_path / "proj_donor"
    init_experiment_project(h5_dir, proj_donor)
    wb_d = read_excel_workbook(proj_donor / "experiment_sheet.xlsx")
    assert wb_d["Recordings"]["subject_id"].tolist() == ["M01", "M01"]
    assert "pulse_duration_ms" in wb_d["Pulses"].columns

    wb_d["Recordings"]["subject_id"] = ["ANIMAL_001", "ANIMAL_002"]
    write_excel_workbook(proj_donor / "experiment_sheet.xlsx", wb_d)
    with warnings.catch_warnings(record=True) as w_list:
        warnings.simplefilter("always")
        man_ph = compile_experiment_sheet(proj_donor / "experiment_sheet.xlsx", proj_donor / "meta_warn", auto_read_h5_pulses=False)
    assert man_ph["placeholder_subject_ids_detected"] is True
    assert any("ANIMAL_001..N" in str(w.message) for w in w_list)
    with pytest.raises(ValueError, match="strict_subject_ids"):
        compile_experiment_sheet(proj_donor / "experiment_sheet.xlsx", proj_donor / "meta_strict", strict_subject_ids=True, auto_read_h5_pulses=False)

    # 4) contracts.read_table preserves string groups/conditions; config.load_config resolves override extends:
    csv_g = tmp_path / "groups.csv"
    csv_g.write_text("recording_id,group,treatment_arm,condition,phase\n001,001,010,005,002\n", encoding="utf-8")
    tbl_g = read_table(csv_g)
    assert tbl_g["group"].iloc[0] == "001"
    assert tbl_g["treatment_arm"].iloc[0] == "010"
    assert tbl_g["condition"].iloc[0] == "005"
    assert tbl_g["phase"].iloc[0] == "002"

    base_cfg = tmp_path / "base.yaml"
    ov_parent = tmp_path / "ov_parent.yaml"
    ov_child = tmp_path / "ov_child.yaml"
    base_cfg.write_text("project:\n  a: 1\n  b: 2\n", encoding="utf-8")
    ov_parent.write_text("project:\n  b: 20\n  c: 30\n", encoding="utf-8")
    ov_child.write_text("extends: ov_parent.yaml\nproject:\n  c: 300\n", encoding="utf-8")
    merged_cfg = load_config(base_cfg, override_path=ov_child)
    assert merged_cfg["project"] == {"a": 1, "b": 20, "c": 300}

    # 5) Validator catches t_stat / is_significant pseudoreplication + reports.py quarantines invalid custom_analysis
    deriv = tmp_path / "deriv_val"
    (deriv / "metadata").mkdir(parents=True)
    rec_r = deriv / "recordings" / "rec1"
    for sub in ("qc", "artifacts", "spikes/kilosort4/sua", "spikes/kilosort4/features"):
        (rec_r / sub).mkdir(parents=True)
    pd.DataFrame([{"recording_id": "rec1", "recording_path": "/arch/rec1.h5", "experimental_unit_id": "s1", "subject_id": "s1", "group": "WT", "duration_s": 60.0}]).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame([{"recording_id": "rec1", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0}]).to_csv(deriv / "metadata" / "events.csv", index=False)
    pd.DataFrame([{"channel_id": "0", "is_good": True, "x_um": 0.0, "y_um": 0.0}]).to_parquet(rec_r / "qc" / "channel_qc.parquet", index=False)
    pd.DataFrame([{"recording_id": "rec1", "channel_id": None, "start_s": 0.0, "stop_s": 0.1, "reason": "sat", "source": "scan"}]).to_parquet(rec_r / "artifacts" / "bad_intervals.parquet", index=False)
    (rec_r / "artifacts" / "artifact_scan_summary.json").write_text(json.dumps({"full_recording_scanned": True, "scan_duration_s": 60.0, "recording_duration_s": 60.0}), encoding="utf-8")
    pd.DataFrame([{"unit_id": "u1", "quality_tier": "SUA_strict", "quality_tier_enhanced": "SUA_strict", "num_spikes": 2}]).to_parquet(rec_r / "spikes/kilosort4/sua/unit_quality_metrics.parquet", index=False)
    pd.DataFrame([{"unit_id": "u1", "time_s": 10.0}, {"unit_id": "u1", "time_s": 20.0}]).to_parquet(rec_r / "spikes/kilosort4/features/sorted_unit_spikes.parquet", index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4", ignore_manual_curation=True)

    bad_custom = deriv / "custom_analysis" / "rogue_tstat"
    (bad_custom / "figures").mkdir(parents=True)
    pd.DataFrame([{"unit_id": "u1", "t_stat": 4.2, "is_significant": True}]).to_csv(bad_custom / "rogue_stats.csv", index=False)
    (bad_custom / "figures" / "rogue.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"><text>ROGUE_PLOT_SECRET</text></svg>', encoding="utf-8")
    write_run_manifest(bad_custom / "run_manifest.json", command="custom:rogue", inputs=[bundle_lock_path(deriv)], config={"minimum_n_for_test": 4})

    ok_v, issues_v = validate_custom_analysis_dir(bad_custom, deriv)
    assert not ok_v
    assert "PSEUDOREPLICATION_VIOLATION" in {i["code"] for i in issues_v}

    tight_custom = tmp_path / "tight_vd"
    tight_custom.mkdir()
    pd.DataFrame([{"recording_id": "rec1", "unit_id": "u1", "event_id": "e1", "valid_duration_s": 60.0, "n_spikes": 2, "firing_rate_hz": 2.0 / 60.0}]).to_csv(tight_custom / "unit_rates.csv", index=False)
    write_run_manifest(tight_custom / "run_manifest.json", command="custom:tight", inputs=[bundle_lock_path(deriv)], config={"minimum_n_for_test": 4})
    ok_t, issues_t = validate_custom_analysis_dir(tight_custom, deriv)
    assert not ok_t
    assert "UNMASKED_VALID_DURATION_DENOMINATOR" in {i["code"] for i in issues_t}

    html_p, _ = generate_summary_report_html(deriv)
    html_txt = html_p.read_text(encoding="utf-8")
    assert "CONTRACT FAILED" in html_txt
    assert "ROGUE_PLOT_SECRET" not in html_txt


def test_v206_second_reaudit_residual_fixes(tmp_path: Path) -> None:
    import spikeinterface.core as si
    import axonflow.downstream as af_ds
    import maxone_mea.downstream as mm_ds

    from maxone_mea.cli_human.excel_sheet import (
        _assert_no_uncached_formulas_xml,
        _detect_sequential_placeholder_subjects,
    )
    from maxone_mea.config import bundled_config_path, load_config
    from maxone_mea.core.bundle import bundle_lock_path, freeze_canonical_bundle, load_canonical_bundle
    from maxone_mea.downstream.exposure import ExposureClock
    from maxone_mea.downstream.validator import validate_custom_analysis_dir
    from maxone_mea.drift_audit import classify_drift_verdict
    from maxone_mea.group import summarize_experiment
    from maxone_mea.lfp_coupling import compute_pac, compute_spike_field
    from maxone_mea.network import _merged_window_length, _proportion_close
    from maxone_mea.preprocessing import TaperedBlankingRecording
    from maxone_mea.provenance import write_run_manifest
    from maxone_mea.stim_blanking import audit_optogenetic_becquerel_artifact
    from maxone_mea.vendor_spikes import export_vendor_spikes

    # 1) P3 #2: `import axonflow.downstream` works with identical module identity
    assert af_ds is mm_ds

    # 2) P1 #1: `load_config(base, override_path=child_extending_base)` does NOT trigger false cycle error
    cfg_ov = load_config(
        bundled_config_path("default.yaml"),
        override_path=bundled_config_path("maxwell_pharmacology.yaml"),
    )
    assert isinstance(cfg_ov, dict) and "sorting" in cfg_ov

    # 3) P1 #2: Split-animal `treatment_arm` does NOT double-count N or pool Vehicle+Ketamine in group.py
    recs_g, evs_g, feats_g = [], [], []
    for subj_i in range(4):
        sid = f"mouse_{subj_i}"
        for arm, post_rate in (("Vehicle", 5.0), ("Ketamine", 1.0)):
            rid = f"{sid}_{arm}"
            recs_g.append(
                {
                    "recording_id": rid,
                    "recording_path": f"/arch/{rid}.h5",
                    "experimental_unit_id": rid,
                    "subject_id": sid,
                    "group": "SNI",
                    "treatment_arm": arm,
                }
            )
            evs_g.append({"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "start_s": 0.0, "stop_s": 60.0})
            evs_g.append({"recording_id": rid, "event_id": "e2", "phase": "post", "condition": arm, "start_s": 60.0, "stop_s": 120.0})
            feats_g.append({"recording_id": rid, "event_id": "e1", "unit_id": "u1", "n_spikes": 300, "firing_rate_hz": 5.0, "valid_duration_s": 60.0})
            feats_g.append({"recording_id": rid, "event_id": "e2", "unit_id": "u1", "n_spikes": int(post_rate * 60.0), "firing_rate_hz": post_rate, "valid_duration_s": 60.0})
    g_out = summarize_experiment(
        pd.DataFrame(recs_g),
        pd.DataFrame(evs_g),
        pd.DataFrame(feats_g),
        contrasts=[{"name": "post_vs_base", "reference": "baseline", "comparison": "post"}],
        label_column="phase",
        minimum_n_for_test=4,
    )
    desc = g_out["group_descriptive"]
    assert "treatment_arm" in desc.columns
    post_veh = desc.loc[(desc["treatment_arm"] == "Vehicle") & (desc["analysis_label"] == "post") & (desc["metric"] == "mean_unit_rate_hz")]
    post_ket = desc.loc[(desc["treatment_arm"] == "Ketamine") & (desc["analysis_label"] == "post") & (desc["metric"] == "mean_unit_rate_hz")]
    assert int(post_veh["n_inference_units"].iloc[0]) == 4
    assert float(post_veh["mean"].iloc[0]) == pytest.approx(5.0)
    assert int(post_ket["n_inference_units"].iloc[0]) == 4
    assert float(post_ket["mean"].iloc[0]) == pytest.approx(1.0)
    pc = g_out["paired_contrasts"]
    assert "treatment_arm" in pc.columns
    ket_pc = pc.loc[(pc["treatment_arm"] == "Ketamine") & (pc["metric"] == "mean_unit_rate_hz")]
    veh_pc = pc.loc[(pc["treatment_arm"] == "Vehicle") & (pc["metric"] == "mean_unit_rate_hz")]
    assert float(ket_pc["mean_paired_difference"].iloc[0]) == pytest.approx(-4.0)
    assert float(veh_pc["mean_paired_difference"].iloc[0]) == pytest.approx(0.0)

    # 4) P1 #3: `TaperedBlankingRecording(..., bridge_mode='local_bridge')` is 100% chunk-invariant on 2s artifacts
    tr = np.full((60_000, 2), 150.0, dtype=np.float32)
    tr[10_000:50_000, :] = 9999.0
    rec_dc = si.NumpyRecording([tr], sampling_frequency=20_000.0)
    rec_bl = TaperedBlankingRecording(rec_dc, shared_periods=[[10_000, 50_000]], taper_ms=10.0, bridge_mode="local_bridge")
    full_tr = rec_bl.get_traces(start_frame=0, end_frame=60_000)
    chunked_tr = np.vstack([rec_bl.get_traces(start_frame=s, end_frame=s + 20_000) for s in (0, 20_000, 40_000)])
    assert np.max(np.abs(full_tr - chunked_tr)) < 1e-4
    assert float(np.min(chunked_tr)) == pytest.approx(150.0, abs=1e-3)
    assert float(np.max(chunked_tr)) == pytest.approx(150.0, abs=1e-3)

    # 5) P1 #4 & #5: `bundle.unit_spike_trains(clean_only=True)` per-unit fallback + validator `"treatment"` completeness
    deriv = tmp_path / "deriv_r2"
    (deriv / "metadata").mkdir(parents=True)
    rec_dir = deriv / "recordings" / "recA"
    for sub in ("qc", "artifacts", "spikes/kilosort4/sua", "spikes/kilosort4/features"):
        (rec_dir / sub).mkdir(parents=True)
    pd.DataFrame([{"recording_id": "recA", "recording_path": "/arch/recA.h5", "experimental_unit_id": "sub1", "subject_id": "sub1", "group": "WT", "duration_s": 60.0}]).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame([
        {"recording_id": "recA", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 30.0},
        {"recording_id": "recA", "event_id": "e2", "phase": "drug_1uM", "condition": "DRG", "role": "treatment", "start_s": 30.0, "stop_s": 60.0},
    ]).to_csv(deriv / "metadata" / "events.csv", index=False)
    pd.DataFrame([{"channel_id": "0", "is_good": True}, {"channel_id": "1", "is_good": True}]).to_parquet(rec_dir / "qc" / "channel_qc.parquet", index=False)
    pd.DataFrame([{"recording_id": "recA", "channel_id": "0", "start_s": 10.0, "stop_s": 20.0, "reason": "local_noise", "source": "scan"}]).to_parquet(rec_dir / "artifacts" / "bad_intervals.parquet", index=False)
    (rec_dir / "artifacts" / "artifact_scan_summary.json").write_text(json.dumps({"full_recording_scanned": True, "scan_duration_s": 60.0, "recording_duration_s": 60.0}), encoding="utf-8")
    pd.DataFrame([
        {"unit_id": "u0", "quality_tier": "SUA_strict", "quality_tier_enhanced": "SUA_strict", "num_spikes": 2, "main_channel_id": 0.0},
        {"unit_id": "u1", "quality_tier": "SUA_strict", "quality_tier_enhanced": "SUA_strict", "num_spikes": 2, "main_channel_id": 1.0},
    ]).to_parquet(rec_dir / "spikes/kilosort4/sua/unit_quality_metrics.parquet", index=False)
    # sorted_unit_spikes WITHOUT time_is_good exercises fallback path
    pd.DataFrame([
        {"unit_id": "u0", "time_s": 15.0},
        {"unit_id": "u0", "time_s": 25.0},
        {"unit_id": "u1", "time_s": 15.0},
        {"unit_id": "u1", "time_s": 25.0},
    ]).to_parquet(rec_dir / "spikes/kilosort4/features/sorted_unit_spikes.parquet", index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4", ignore_manual_curation=True)
    b_r2 = load_canonical_bundle(deriv)
    assert b_r2.unit_channel_map("recA") == {"u0": "0", "u1": "1"}
    clean_tr = b_r2.unit_spike_trains("recA", clean_only=True)
    assert len(clean_tr["u0"]) == 1  # spike at 15s masked on ch0
    assert len(clean_tr["u1"]) == 2  # spike at 15s preserved on healthy ch1!

    # Validator catches missing `"treatment"` stage in `expected_subject_stage_pairs`
    cust_miss = tmp_path / "cust_miss_trt"
    cust_miss.mkdir()
    pd.DataFrame([{"inference_unit_id": "sub1", "subject_id": "sub1", "group": "WT", "analysis_label": "baseline", "firing_rate_hz": 1.0}]).to_csv(cust_miss / "subject_summary.csv", index=False)
    write_run_manifest(
        cust_miss / "run_manifest.json",
        command="custom:miss_trt",
        inputs=[bundle_lock_path(deriv)],
        config={"minimum_n_for_test": 4},
        extra={
            "expected_analysis_labels": ["baseline", "drug_1uM"],
            "expected_subject_stage_pairs": {"sub1": ["baseline"]},
        },
    )
    ok_m, iss_m = validate_custom_analysis_dir(cust_miss, deriv)
    assert not ok_m
    assert "MISSING_SUBJECT_STAGE_PAIRS" in {i["code"] for i in iss_m}

    # 6) P2 #2, #3, #4, #5, #8, #10 & P3 #4, #5
    # Integer keys in ExposureClock.measure_spike_trains(entity_channels=...)
    clk = ExposureClock("recA", 60.0, bad_intervals=pd.DataFrame([{"recording_id": "recA", "channel_id": "0", "start_s": 10.0, "stop_s": 20.0}]), retained_channel_ids=["0", "1"])
    ev_m = pd.DataFrame([{"event_id": "e1", "phase": "baseline", "condition": "ACSF", "start_s": 0.0, "stop_s": 30.0}])
    m_int = clk.measure_spike_trains({0: np.array([15.0, 25.0]), 1: np.array([15.0, 25.0])}, ev_m, entity_channels={0: 0.0, 1: 1.0})
    vd_by_u = dict(zip(m_int["unit_id"].astype(str), m_int["valid_duration_s"]))
    assert vd_by_u["0"] == pytest.approx(20.0)
    assert vd_by_u["1"] == pytest.approx(30.0)

    # edge_trim_s=0.0 in compute_pac & compute_spike_field
    rng = np.random.default_rng(19)
    lfp_r = si.NumpyRecording([rng.normal(0.0, 5.0, size=(4000, 2)).astype(np.float32)], sampling_frequency=1000.0, channel_ids=["0", "1"])
    ev_l = pd.DataFrame([{"recording_id": "r0", "event_id": "e1", "condition": "ACSF", "phase": "baseline", "start_s": 0.0, "stop_s": 4.0}])
    pac0, _, _, _ = compute_pac(lfp_r, ev_l, {}, {"phase_bands": {"alpha": [8.0, 12.0]}, "amplitude_bands": {"gamma": [30.0, 80.0]}, "n_surrogates": 10, "min_total_s": 2.0, "min_window_s": 2.0, "edge_trim_s": 0.0}, recording_id="r0", output_class="standard_lfp")
    assert not pac0.empty
    sp0 = pd.DataFrame([{"recording_id": "r0", "unit_id": "u1", "time_s": float(t)} for t in np.linspace(0.2, 3.8, 30)])
    sf0, _, _, _ = compute_spike_field(lfp_r, sp0, ev_l, pd.DataFrame([{"unit_id": "u1", "lfp_channel_id": "0", "lfp_channel_distance_um": 120.0}]), {}, {"bands": {"theta": [4.0, 8.0]}, "n_surrogates": 10, "min_spikes": 10, "min_window_s": 2.0, "edge_trim_s": 0.0}, recording_id="r0", output_class="standard_lfp")
    assert len(sf0) == 1

    # drift_audit `"drug_washin"` without washout -> pharmacology_confound_no_washout=True
    win_d = pd.DataFrame([
        {
            "window_index": i,
            "start_s": i * 10.0,
            "stop_s": (i + 1) * 10.0,
            "valid_duration_s": 10.0,
            "estimable": True,
            "offline_mua_fixed_4sigma_hz": 5.0,
            "offline_mua_fixed_5sigma_hz": 5.0,
            "offline_mua_fixed_6sigma_hz": 5.0,
            "offline_mua_adaptive_5sigma_hz": 5.0,
            "background_mad_median": 1.0,
            "spike_amp_p90": 50.0,
            "spike_amp_p50": 35.0,
            "spike_half_width_ms_p50": 0.4,
            "xy_shift_from_ref_um": 0.0,
        }
        for i in range(4)
    ])
    ev_washin = pd.DataFrame([
        {"recording_id": "r0", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "start_s": 0.0, "stop_s": 20.0},
        {"recording_id": "r0", "event_id": "e2", "phase": "drug_washin", "condition": "Ketamine", "start_s": 20.0, "stop_s": 40.0},
    ])
    assert classify_drift_verdict(win_d, events=ev_washin)["pharmacology_confound_no_washout"] is True

    # network out-of-window spike -> 0.0 (never negative) & unsorted `_proportion_close`
    assert _merged_window_length(np.array([100.0]), 0.05, 0.0, 10.0) == pytest.approx(0.0)
    assert _proportion_close(np.array([5.0, 1.0]), np.array([5.005, 1.005]), 0.01) == pytest.approx(1.0)

    # Short 1 ms optical pulse Becquerel audit catches +100-sigma step & empty schema includes median_offset_step
    fs_b = 20_000.0
    tr_b = rng.normal(0.0, 1.0, size=(20_000, 2)).astype(np.float32)
    for t_p in (0.2, 0.4, 0.6):
        f0, f1 = int(t_p * fs_b), int((t_p + 0.001) * fs_b)
        tr_b[f0:f1, 0] += 100.0
    rec_b = si.NumpyRecording([tr_b], sampling_frequency=fs_b, channel_ids=["0", "1"])
    p_empty = audit_optogenetic_becquerel_artifact(rec_b, pd.DataFrame(columns=["recording_id", "stim_type", "pulse_time_s"]), recording_id="r0")
    assert "median_offset_step" in p_empty.columns
    p_short = pd.DataFrame([{"recording_id": "r0", "stim_type": "optogenetic", "pulse_time_s": t_p, "pulse_duration_ms": 1.0} for t_p in (0.2, 0.4, 0.6)])
    b_res = audit_optogenetic_becquerel_artifact(rec_b, p_short, recording_id="r0")
    assert bool(b_res.loc[b_res["channel_id"] == "0", "becquerel_suspect"].iloc[0]) is True

    # vendor_spikes 0-bad-interval dropped-frame remapping succeeds via monotonic frame_nos without allow_unmasked_frame_drops
    h5_zero_bad = tmp_path / "drop_zero_bad.raw.h5"
    with h5py.File(h5_zero_bad, "w") as handle:
        base = "/data_store/data0000"
        handle.create_dataset("/version", data=np.array([b"20190530"]))
        handle.create_dataset("/mxw_version", data=np.array([b"2023.1"]))
        handle.create_dataset(f"{base}/groups/routed/raw", data=np.full((2, 2000), 512, dtype=np.uint16))
        handle.create_dataset(f"{base}/groups/routed/channels", data=np.array([0, 1], dtype=np.int32))
        fno = np.concatenate([np.arange(100, 1100, dtype=np.int64), np.arange(1101, 2101, dtype=np.int64)])
        handle.create_dataset(f"{base}/groups/routed/frame_nos", data=fno)
        mapping_dt = np.dtype([("channel", "<i4"), ("electrode", "<i4"), ("x", "<f4"), ("y", "<f4")])
        handle.create_dataset(f"{base}/settings/mapping", data=np.array([(0, 0, 0.0, 0.0), (1, 1, 20.0, 0.0)], dtype=mapping_dt))
        handle.create_dataset(f"{base}/settings/sampling", data=np.array([20_000.0]))
        handle.create_dataset(f"{base}/settings/gain", data=np.array([512.0]))
        handle.create_dataset(f"{base}/settings/lsb", data=np.array([6.2e-6]))
        handle.create_dataset(f"{base}/settings/hpf", data=np.array([1.0]))
        handle.create_dataset("/assay/inputs/spike_only", data=np.array([b"false"]))
        sp_dt = np.dtype([("frameno", "<i8"), ("channel", "<i4"), ("amplitude", "<f4")])
        handle.create_dataset(f"{base}/spikes", data=np.array([(500, 0, -50.0), (1500, 0, -60.0)], dtype=sp_dt))
    ev_zb = pd.DataFrame([{"recording_id": "zb", "event_id": "e1", "condition": "ACSF", "phase": "baseline", "start_s": 0.0, "stop_s": 0.1}])
    qc_zb = pd.DataFrame([{"channel_id": "0", "is_good": True}, {"channel_id": "1", "is_good": True}])
    empty_bad = pd.DataFrame(columns=["recording_id", "channel_id", "start_s", "stop_s"])
    _, _, _, zb_sum = export_vendor_spikes(h5_zero_bad, ev_zb, qc_zb, bad_intervals=empty_bad, recording_id="zb", max_frame_drop_offset_s=1e-6, allow_unmasked_frame_drops=False)
    assert zb_sum["frame_nos_remapped"] is True

    # Excel empty-string cached formula passes + partial ANIMAL_002 placeholder caught
    xml_empty_str = (
        b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        b'<sheetData><row r="1"><c r="A1" t="str"><f>IF(1=2,"x","")</f><v></v></c></row></sheetData></worksheet>'
    )
    _assert_no_uncached_formulas_xml("xl/worksheets/sheet1.xml", xml_empty_str)
    assert _detect_sequential_placeholder_subjects(pd.DataFrame({"subject_id": ["MouseA", "ANIMAL_002"]})) is True
