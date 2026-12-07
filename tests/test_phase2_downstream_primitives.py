"""Phase 2 (P1) Canonical MEA Bundle & Guardrailed Downstream Primitives tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from maxone_mea.downstream import (
    BaselineAnchor,
    ChallengeKineticsExtractor,
    EvokedResponseExtractor,
    ExposureClock,
    SubjectInferenceEngine,
    assert_inference_unit_table,
    detrend_rundown,
    freeze_canonical_bundle,
    load_canonical_bundle,
    verify_terminal_viability,
)
from maxone_mea.paths import AUTOMATIC_METRICS_NAME, CURATED_METRICS_NAME, ProjectLayout
from maxone_mea.waveform_review import SOURCE_METRICS_HASH_COLUMN, metrics_file_sha256


# --------------------------------------------------------------------------- #
# 1. Canonical MEA Bundle Lock, Human Review Gate & SHA-256 Tamper Detection
# --------------------------------------------------------------------------- #
def test_canonical_bundle_enforces_manual_review_and_detects_tampering(tmp_path: Path) -> None:
    deriv = tmp_path / "derivatives"
    meta = deriv / "metadata"
    meta.mkdir(parents=True)

    pd.DataFrame(
        [
            {
                "recording_id": "001",
                "recording_path": "/nonexistent_archived/001.raw.h5",
                "experimental_unit_id": "slice_001",
                "subject_id": "mouse_01",
                "group": "SNI",
            }
        ]
    ).to_csv(meta / "recordings.csv", index=False)
    pd.DataFrame(
        [
            {"recording_id": "001", "event_id": "e1", "phase": "baseline_VEH", "condition": "VEH", "start_s": 0.0, "stop_s": 600.0},
            {"recording_id": "001", "event_id": "e2", "phase": "drug_KET", "condition": "KET", "start_s": 600.0, "stop_s": 1200.0},
        ]
    ).to_csv(meta / "events.csv", index=False)

    layout = ProjectLayout(deriv, "001", "kilosort4")
    for folder in (layout.qc, layout.artifacts, layout.sua, layout.features, layout.lfp):
        folder.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({"channel_id": ["0", "1"], "is_good": [True, False]}).to_parquet(
        layout.artifacts / "channel_qc_effective.parquet", index=False
    )
    pd.DataFrame({"recording_id": ["001"], "channel_id": [None], "start_s": [590.0], "stop_s": [650.0], "reason": ["condition_transition"], "source": ["events"]}).to_parquet(
        layout.artifacts / "bad_intervals.parquet", index=False
    )
    (layout.artifacts / "artifact_scan_summary.json").write_text(
        json.dumps({"n_bad_intervals": 1, "bad_duration_s": 60.0, "full_recording_scanned": True}) + "\n", encoding="utf-8"
    )
    auto_metrics = pd.DataFrame(
        {
            "recording_id": ["001", "001", "001"],
            "unit_id": ["10", "11", "12"],
            "quality_tier": ["SUA_strict", "SUA_lenient", "SUA_strict"],
            "total_duration_s": [1200.0, 1200.0, 1200.0],
            "num_spikes": [2, 0, 5],
        }
    )
    auto_path = layout.sua / AUTOMATIC_METRICS_NAME
    auto_metrics.to_parquet(auto_path, index=False)

    # Unit 11 has 0 spikes in sorted_unit_spikes — must still be retained in roster!
    pd.DataFrame(
        {"recording_id": ["001", "001"], "unit_id": ["10", "10"], "time_s": [10.5, 25.0]}
    ).to_parquet(layout.features / "sorted_unit_spikes.parquet", index=False)

    # 1) Freezing WITHOUT manual curation MUST fail loudly
    with pytest.raises(ValueError, match="manual SUA review is required"):
        freeze_canonical_bundle(deriv, sorter="kilosort4")

    # 2) Write hash-bound manual curation excluding unit 12
    curated = auto_metrics.copy()
    curated.loc[curated["unit_id"] == "12", "quality_tier"] = "manual_excluded_waveform"
    curated[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(auto_path)
    curated_path = layout.sua / CURATED_METRICS_NAME
    curated.to_parquet(curated_path, index=False)

    bundle = freeze_canonical_bundle(deriv, sorter="kilosort4")
    assert bundle.recording_ids == ["001"]
    assert bundle.entry("001")["manual_review_applied"] is True
    assert bundle.entry("001")["n_good_channels"] == 1
    assert bundle.entry("001")["n_curated_sua_units"] == 2

    # Zero-spike curated unit '11' is preserved in spike trains!
    trains = bundle.unit_spike_trains("001")
    assert set(trains.keys()) == {"10", "11"}
    assert len(trains["11"]) == 0

    # Reload with full SHA-256 verification succeeds even though raw H5 is archived/absent
    reloaded = load_canonical_bundle(deriv, verify_hashes=True)
    assert reloaded.recording_duration_s("001") == pytest.approx(1200.0)

    # 3) Tampering with curated metrics after lock MUST raise RuntimeError
    tampered = curated.copy()
    tampered.loc[tampered["unit_id"] == "12", "quality_tier"] = "SUA_strict"
    tampered.to_parquet(curated_path, index=False)
    with pytest.raises(RuntimeError, match="hash mismatch"):
        load_canonical_bundle(deriv, verify_hashes=True)


# --------------------------------------------------------------------------- #
# 2. ExposureClock Valid-Time Denominators, Pulse Blanks & Explicit Zero Rows
# --------------------------------------------------------------------------- #
def test_exposure_clock_subtracts_masks_and_pulses_and_keeps_zero_rows() -> None:
    bad = pd.DataFrame(
        [{"recording_id": "r1", "channel_id": None, "start_s": 10.0, "stop_s": 20.0}]
    )
    # 100 pulses in [30, 40), each blanked [-2 ms, +8 ms] = 10 ms -> 1.0 s total blanking!
    pulses = pd.DataFrame(
        {
            "recording_id": ["r1"] * 100,
            "pulse_time_s": 30.05 + np.arange(100) * 0.09,
            "blank_before_ms": 2.0,
            "blank_after_ms": 8.0,
        }
    )
    clock = ExposureClock("r1", total_duration_s=50.0, bad_intervals=bad, pulses=pulses)
    # [0, 50) = 50 s - 10 s bad_interval - 1.0 s stimulus blanks = 39.0 s valid exposure!
    assert clock.valid_duration(0.0, 50.0) == pytest.approx(39.0, abs=1e-4)

    windows = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "obs", "phase": "baseline", "start_s": 0.0, "stop_s": 50.0},
            # Fully masked window -> must emit NaN rate, NEVER fake 0.0 Hz!
            {"recording_id": "r1", "event_id": "masked", "phase": "transition", "start_s": 11.0, "stop_s": 19.0},
            # Window extending past 50.0 s recording end -> clipped cleanly!
            {"recording_id": "r1", "event_id": "beyond", "phase": "late", "start_s": 60.0, "stop_s": 80.0},
        ]
    )
    spikes = {
        "u_active": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 25.0, 26.0]),  # crosses [10, 20) gap!
        "u_silent": np.array([], dtype=float),
    }
    res = clock.measure_spike_trains(spikes, windows)
    assert len(res) == 2 * 3  # Complete 2 entities x 3 windows grid!

    obs_active = res.loc[(res["unit_id"] == "u_active") & (res["event_id"] == "obs")].iloc[0]
    obs_silent = res.loc[(res["unit_id"] == "u_silent") & (res["event_id"] == "obs")].iloc[0]
    masked_row = res.loc[(res["unit_id"] == "u_active") & (res["event_id"] == "masked")].iloc[0]
    beyond_row = res.loc[(res["unit_id"] == "u_active") & (res["event_id"] == "beyond")].iloc[0]

    assert obs_active["firing_rate_hz"] == pytest.approx(7.0 / 39.0, rel=1e-4)
    assert obs_silent["n_spikes"] == 0
    assert obs_silent["firing_rate_hz"] == 0.0
    assert np.isnan(masked_row["firing_rate_hz"])
    assert np.isnan(beyond_row["firing_rate_hz"])
    # Regular 1.0 s ISIs inside [0, 10) and [20, 30) -> gap [5.0 -> 25.0] was NOT bridged, so CV2 == 0!
    assert obs_active["cv2"] == pytest.approx(0.0, abs=1e-6)


# --------------------------------------------------------------------------- #
# 3. BaselineAnchor Leakage Refusal, Rundown Detrending & High-K+ Viability
# --------------------------------------------------------------------------- #
def test_baseline_anchor_blocks_treatment_leakage_and_detrends_slice_rundown() -> None:
    events = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e1", "phase": "baseline_ACSF", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 600.0},
            {"recording_id": "r1", "event_id": "e2", "phase": "drug_INHIB", "condition": "INHIB", "role": "drug", "start_s": 600.0, "stop_s": 1200.0},
            {"recording_id": "r1", "event_id": "e3", "phase": "washout_ACSF", "condition": "ACSF", "role": "washout", "start_s": 1200.0, "stop_s": 1800.0},
            {"recording_id": "r1", "event_id": "e4", "phase": "viability_KCl", "condition": "KCl_30mM", "role": "viability_positive_control", "start_s": 1800.0, "stop_s": 2100.0},
        ]
    )

    # 1) Attempting to anchor baseline on a drug, washout, or challenge phase MUST raise ValueError!
    with pytest.raises(ValueError, match="Baseline leakage violation"):
        BaselineAnchor.from_events(events, explicit_event_ids=["e2"])
    with pytest.raises(ValueError, match="Baseline leakage violation"):
        BaselineAnchor.from_events(events, explicit_event_ids=["e3"])
    with pytest.raises(ValueError, match="Baseline leakage violation"):
        BaselineAnchor.from_events(events, explicit_event_ids=["e4"])

    anchor = BaselineAnchor.from_events(events)
    assert anchor.event_ids_for("r1") == {"e1"}

    # 2) Stationarity audit catches pre-drug baseline crash
    clock = ExposureClock("r1", total_duration_s=2100.0)
    crashing_spikes = {
        "u1": np.concatenate([np.arange(1.0, 299.0, 0.1), np.arange(301.0, 599.0, 0.5)])  # 10 Hz -> 2 Hz!
    }
    stat = anchor.audit_stationarity(clock, crashing_spikes)
    assert stat["stationarity_status"] == "UNSTABLE_BASELINE_RUNDOWN"

    # 3) Rundown detrending: underlying baseline decays linearly 10 Hz (t=300) -> 8 Hz (t=900) -> 6 Hz (t=1500).
    # Reversible drug causes a true -4 Hz (-50%) suppression during drug (observed = 4 Hz at t=900),
    # and fully recovers onto the rundown line at washout (observed = 6 Hz at t=1500)!
    feat = pd.DataFrame(
        [
            {"recording_id": "r1", "unit_id": "u1", "event_id": "e1", "role": "baseline", "start_s": 0.0, "stop_s": 600.0, "valid_duration_s": 600.0, "firing_rate_hz": 10.0},
            {"recording_id": "r1", "unit_id": "u1", "event_id": "e2", "role": "drug", "start_s": 600.0, "stop_s": 1200.0, "valid_duration_s": 600.0, "firing_rate_hz": 4.0},
            {"recording_id": "r1", "unit_id": "u1", "event_id": "e3", "role": "washout", "start_s": 1200.0, "stop_s": 1800.0, "valid_duration_s": 600.0, "firing_rate_hz": 6.0},
            {"recording_id": "r1", "unit_id": "u1", "event_id": "e4", "role": "viability_positive_control", "start_s": 1800.0, "stop_s": 2100.0, "valid_duration_s": 300.0, "firing_rate_hz": 18.0},
        ]
    )
    detrended = detrend_rundown(feat, anchor, method="baseline_washout_linear").set_index("event_id")
    assert detrended.loc["e2", "firing_rate_hz_expected_rundown"] == pytest.approx(8.0)
    assert detrended.loc["e2", "firing_rate_hz_detrended_delta"] == pytest.approx(-4.0)
    assert detrended.loc["e3", "firing_rate_hz_detrended_delta"] == pytest.approx(0.0, abs=1e-6)

    # 4) Terminal High-K+ positive control confirms slice is viable & coupled!
    viab = verify_terminal_viability(feat, events, recording_id="r1")
    assert viab["viability_status"] == "VIABLE_COUPLED"
    assert viab["recruited_entity_fraction"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# 4. EvokedResponseExtractor (Pulse + Blocker) & ChallengeKineticsExtractor (High-K+)
# --------------------------------------------------------------------------- #
def test_pulse_evoked_and_high_k_challenge_extractors_quantify_blocker_effects() -> None:
    # Part A: Electrical stimulation before vs after glutamatergic blocker (CNQX+APV)
    events_evoked = pd.DataFrame(
        [
            {"recording_id": "s1", "event_id": "base", "phase": "baseline_stim", "condition": "ACSF", "start_s": 0.0, "stop_s": 100.0},
            {"recording_id": "s1", "event_id": "blk", "phase": "blocker_CNQX_APV", "condition": "CNQX_APV", "start_s": 100.0, "stop_s": 200.0},
        ]
    )
    base_pulses = 10.0 + np.arange(20) * 2.0  # 20 pulses in baseline
    blk_pulses = 110.0 + np.arange(20) * 2.0  # 20 pulses under blocker
    # Put a bad interval over the first baseline pulse (t=10.0) — must be excluded!
    bad = pd.DataFrame([{"recording_id": "s1", "channel_id": None, "start_s": 9.9, "stop_s": 10.2}])

    pulses = pd.DataFrame(
        {
            "recording_id": ["s1"] * 40,
            "train_id": [f"tr_{i // 2}" for i in range(40)],
            "stim_type": ["electrical"] * 40,
            "pulse_time_s": np.concatenate([base_pulses, blk_pulses]),
            "blank_before_ms": 0.2,
            "blank_after_ms": 1.5,
        }
    )
    # Unit 'u_direct' fires at +3.5 ms (direct axonal) in BOTH phases;
    # Unit 'u_synaptic' fires at +14.0 ms ONLY in baseline and is silenced by CNQX+APV!
    spikes_evoked = {
        "u_direct": np.concatenate([base_pulses + 0.0035, blk_pulses + 0.0035]),
        "u_synaptic": base_pulses + 0.014,
    }
    ev_ext = EvokedResponseExtractor("s1", total_duration_s=200.0, bad_intervals=bad)
    psth, u_metrics, ph_sum = ev_ext.extract(spikes_evoked, pulses, events_evoked)

    m_idx = u_metrics.set_index(["event_id", "unit_id"])
    assert m_idx.loc[("base", "u_direct"), "n_clean_pulses"] == 19  # 1st pulse excluded by bad_interval!
    assert m_idx.loc[("base", "u_synaptic"), "response_probability"] == pytest.approx(1.0)
    assert m_idx.loc[("blk", "u_synaptic"), "response_probability"] == pytest.approx(0.0)
    assert m_idx.loc[("blk", "u_direct"), "direct_net_rate_hz"] > 100.0
    assert m_idx.loc[("blk", "u_direct"), "first_spike_latency_median_ms"] == pytest.approx(3.5)

    # Part B: High-K+ depolarizing challenge kinetics (burst peak -> depolarization block)
    events_k = pd.DataFrame(
        [
            {"recording_id": "k1", "event_id": "pre", "phase": "pretreatment_VEH", "condition": "VEH", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
            {"recording_id": "k1", "event_id": "kcl", "phase": "challenge_high_KCl", "condition": "KCl_25mM", "role": "challenge_depolarizing", "start_s": 60.0, "stop_s": 180.0},
        ]
    )
    # Pre rate = 1 Hz; High-K+ surges to 20 Hz in 70-90s, then collapses into depolarization block (0 Hz in 100-180s)
    k_spikes = {
        "u1": np.concatenate([np.arange(0.5, 60.0, 1.0), np.arange(70.0, 90.0, 0.05)]),
        "u_unrecruited": np.arange(0.5, 180.0, 2.0),
    }
    k_clock = ExposureClock("k1", total_duration_s=180.0)
    k_ext = ChallengeKineticsExtractor(k_clock, bin_s=10.0)
    _, ent_kin, rec_kin = k_ext.extract(k_spikes, events_k)
    ek = ent_kin.set_index("unit_id")
    assert bool(ek.loc["u1", "recruited"]) is True
    assert bool(ek.loc["u1", "depolarization_block_detected"]) is True
    assert ek.loc["u1", "peak_rate_hz"] == pytest.approx(20.0, rel=0.05)
    assert ek.loc["u1", "net_auc_spikes"] > 350.0
    assert bool(ek.loc["u_unrecruited", "recruited"]) is False
    assert rec_kin.iloc[0]["recruited_entity_fraction"] == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# 5. SubjectInferenceEngine: Pseudoreplication Barrier, DiD & Drug Rescue + Toxicity
# --------------------------------------------------------------------------- #
def test_subject_inference_blocks_pseudoreplication_and_rolls_slices_to_animals() -> None:
    # 2 slices ('s1a', 's1b') belong to the SAME animal 'mouse_1'!
    recordings = pd.DataFrame(
        [
            {"recording_id": "r1a", "experimental_unit_id": "s1a", "subject_id": "mouse_1", "group": "SNI", "treatment_arm": "Ketamine"},
            {"recording_id": "r1b", "experimental_unit_id": "s1b", "subject_id": "mouse_1", "group": "SNI", "treatment_arm": "Ketamine"},
            {"recording_id": "r2", "experimental_unit_id": "s2", "subject_id": "mouse_2", "group": "SNI", "treatment_arm": "Ketamine"},
        ]
    )
    unit_table = pd.DataFrame(
        [
            {"recording_id": "r1a", "unit_id": "u1", "phase": "baseline", "firing_rate_hz": 4.0},
            {"recording_id": "r1a", "unit_id": "u2", "phase": "baseline", "firing_rate_hz": 6.0},
            {"recording_id": "r1b", "unit_id": "u1", "phase": "baseline", "firing_rate_hz": 10.0},
            {"recording_id": "r2", "unit_id": "u1", "phase": "baseline", "firing_rate_hz": 8.0},
        ]
    )

    # 1) Passing unit-level rows directly to assertion or inference MUST fail loudly!
    with pytest.raises(ValueError, match="Pseudoreplication violation"):
        assert_inference_unit_table(unit_table.assign(inference_unit_id="m1", analysis_label="baseline"))

    # 2) Trying to force slice-level N when one mouse has 2 slices MUST fail loudly!
    with pytest.raises(ValueError, match="Pseudoreplication violation"):
        SubjectInferenceEngine(recordings, inference_unit="slice")

    # 3) 'auto' upgrades to animal ('subject') level: 3 recordings -> 2 independent mice!
    engine = SubjectInferenceEngine(recordings, inference_unit="auto", minimum_n_for_test=6)
    assert engine.inference_unit_type == "subject"
    subj = engine.aggregate_to_inference_units(unit_table, label_column="phase")
    assert len(subj) == 2
    s_idx = subj.set_index("inference_unit_id")
    # r1a median = 5.0, r1b median = 10.0 -> mouse_1 mean across slices = 7.5!
    assert s_idx.loc["mouse_1", "firing_rate_hz"] == pytest.approx(7.5)
    assert s_idx.loc["mouse_1", "n_recordings_in_unit"] == 2


def test_vehicle_did_and_sni_ketamine_rescue_penalizes_toxic_silencing() -> None:
    rng = np.random.default_rng(202612)
    rec_rows = []
    data_rows = []

    # Build a 30-mouse cohort:
    # - 8 Sham + Vehicle (healthy state: rate ~ 5.0 Hz, sync ~ 0.15, burst ~ 4.0/min)
    # - 6 SNI + Vehicle (disease hyperexcitable/hypersync state: rate ~ 10.0, sync ~ 0.45, burst ~ 12.0; plus -1.0 Hz rundown)
    # - 6 SNI + Ketamine (positive rescue back near Sham: rate ~ 5.3, sync ~ 0.18, burst ~ 4.5)
    # - 5 SNI + Candidate_Good (rescues like Ketamine: rate ~ 5.6, sync ~ 0.20, burst ~ 5.0)
    # - 5 SNI + Toxic_Silencer (non-specific channel blocker / neurotoxin: wipes activity to 0.03 Hz!)
    cohorts = [
        ("Sham", "Vehicle", 8, (5.0, 0.15, 4.0), (4.3, 0.15, 3.8)),
        ("SNI", "Vehicle", 6, (10.0, 0.45, 12.0), (9.0, 0.43, 11.2)),
        ("SNI", "Ketamine", 6, (10.2, 0.46, 12.2), (5.2, 0.17, 4.4)),
        ("SNI", "Candidate_Good", 5, (9.9, 0.44, 11.8), (5.5, 0.19, 4.8)),
        ("SNI", "Toxic_Silencer", 5, (10.1, 0.45, 12.1), (0.03, 0.01, 0.0)),
    ]
    mouse_idx = 0
    for grp, arm, n_mice, pre_mu, post_mu in cohorts:
        for _ in range(n_mice):
            mouse_idx += 1
            mid = f"M{mouse_idx:03d}"
            rid = f"rec_{mid}"
            rec_rows.append(
                {
                    "recording_id": rid,
                    "experimental_unit_id": rid,
                    "subject_id": mid,
                    "group": grp,
                    "treatment_arm": arm,
                }
            )
            pre_vals = np.maximum(0.01, np.array(pre_mu) + rng.normal(0.0, [0.4, 0.02, 0.5]))
            post_vals = np.maximum(0.01, np.array(post_mu) + rng.normal(0.0, [0.005 if arm == "Toxic_Silencer" else 0.4, 0.01, 0.4]))
            if arm == "Toxic_Silencer":
                post_vals[0] = 0.03
                post_vals[2] = 0.0
            for phase_label, vec in (("baseline", pre_vals), ("drug", post_vals)):
                data_rows.append(
                    {
                        "recording_id": rid,
                        "phase": phase_label,
                        "firing_rate_hz": float(vec[0]),
                        "sttc_median": float(vec[1]),
                        "network_bursts_per_min": float(vec[2]),
                    }
                )

    rec_df = pd.DataFrame(rec_rows)
    engine = SubjectInferenceEngine(rec_df, minimum_n_for_test=5, random_seed=2026)
    subj_table = engine.aggregate_to_inference_units(pd.DataFrame(data_rows), label_column="phase")

    # 1) Time-matched Vehicle DiD within SNI mice: Ketamine vs Vehicle separates net drug effect from -1 Hz rundown!
    sni_only = subj_table.loc[subj_table["group"] == "SNI"]
    did = engine.difference_in_differences(
        sni_only,
        pre_label="baseline",
        post_label="drug",
        vehicle_arm="Vehicle",
        treatment_arm="Ketamine",
        endpoints=("firing_rate_hz", "sttc_median"),
    ).set_index("endpoint")
    assert did.loc["firing_rate_hz", "did_median_shift"] == pytest.approx(-4.0, abs=0.8)
    assert did.loc["firing_rate_hz", "p_value"] < 0.01

    # 2) Multi-dimensional SNI-Ketamine Rescue & Abnormal-State Penalty
    scores, info = engine.score_drug_rescue_trajectories(
        subj_table,
        feature_columns=("firing_rate_hz", "sttc_median", "network_bursts_per_min"),
        healthy_group="Sham",
        disease_group="SNI",
        baseline_label="baseline",
        post_label="drug",
        vehicle_arm="Vehicle",
        reference_rescue_arm="Ketamine",
        activity_floor_column="firing_rate_hz",
        synchrony_column="sttc_median",
    )
    assert info["intervention_rows_in_disease_axis_fit"] == 0
    assert info["baseline_oof_roc_auc"] > 0.95

    sni_scores = scores.loc[scores["group"] == "SNI"]
    med_by_arm = sni_scores.groupby("treatment_arm")["rescue_score_assay_normalized"].median()
    abn_by_arm = sni_scores.groupby("treatment_arm")["P_abnormal"].median()

    assert med_by_arm["Vehicle"] == pytest.approx(0.0, abs=1e-6)
    assert med_by_arm["Ketamine"] == pytest.approx(1.0, abs=1e-6)
    assert med_by_arm["Candidate_Good"] > 0.70
    # Toxic silencer MUST trigger P_abnormal > 0 and score far below genuine rescue drugs!
    assert abn_by_arm["Toxic_Silencer"] > 0.80
    assert med_by_arm["Toxic_Silencer"] < med_by_arm["Candidate_Good"] - 0.50
    toxic_flags = sni_scores.loc[sni_scores["treatment_arm"] == "Toxic_Silencer", "abnormal_flags"]
    assert toxic_flags.str.contains("severe_activity_silencing").all()
