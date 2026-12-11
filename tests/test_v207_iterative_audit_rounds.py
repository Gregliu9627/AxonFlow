"""Iterative 4-dimension audit regression suite for AxonFlow v2.0.7."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from maxone_mea.cli_human.excel_sheet import (
    compile_experiment_sheet,
    read_excel_workbook,
    write_excel_workbook,
)
from maxone_mea.cluster_downstream import (
    UNASSIGNED,
    accepted_class_label,
    aitchison_permanova,
    pairwise_inference_contrasts,
)
from maxone_mea.downstream import (
    BaselineAnchor,
    EvokedResponseExtractor,
    ExposureClock,
    SubjectInferenceEngine,
)
from maxone_mea.recipes.standard_recipes import _sanitize_json_value


def test_round1_zero_sua_typed_empty_frame_preserves_numeric_endpoints() -> None:
    """0-SUA recordings return typed empty frames so concat never demotes firing_rate_hz to object."""
    rec_meta = pd.DataFrame(
        [
            {"recording_id": "r1", "subject_id": "s1", "experimental_unit_id": "s1", "group": "WT", "treatment_arm": "Veh"},
            {"recording_id": "r2", "subject_id": "s2", "experimental_unit_id": "s2", "group": "WT", "treatment_arm": "Veh"},
        ]
    )
    ev1 = pd.DataFrame([{"recording_id": "r1", "event_id": "e1", "phase": "baseline", "role": "baseline", "start_s": 0.0, "stop_s": 60.0}])
    ev2 = pd.DataFrame([{"recording_id": "r2", "event_id": "e1", "phase": "baseline", "role": "baseline", "start_s": 0.0, "stop_s": 60.0}])

    clock1 = ExposureClock("r1", 60.0)
    clock2 = ExposureClock("r2", 60.0)
    m1 = clock1.measure_spike_trains({"u1": np.linspace(1.0, 59.0, 120)}, ev1)
    m2 = clock2.measure_spike_trains({}, ev2)  # 0-SUA slice
    assert m2.empty
    assert pd.api.types.is_float_dtype(m2["firing_rate_hz"])
    assert pd.api.types.is_integer_dtype(m2["n_spikes"])

    combined = pd.concat([m1, m2], ignore_index=True)
    assert pd.api.types.is_float_dtype(combined["firing_rate_hz"])
    engine = SubjectInferenceEngine(rec_meta, inference_unit="subject", minimum_n_for_test=4)
    subj = engine.aggregate_to_inference_units(combined, label_column="phase")
    assert "firing_rate_hz" in subj.columns
    assert subj["firing_rate_hz"].iloc[0] == pytest.approx(2.0, abs=1e-6)


def test_round1_evoked_per_channel_clean_pulses_blank_exposure_and_recruitment() -> None:
    """EvokedResponseExtractor isolates per-channel bad pulses, subtracts blank durations, and gates recruitment on net_evoked_rate_hz > 0."""
    # Channel 0 is masked during pulses 0..4 (t in [5, 16]); channel 1 is completely clean!
    bad = pd.DataFrame(
        [
            {"recording_id": "r1", "channel_id": "0", "start_s": 4.0, "stop_s": 16.0, "reason": "sat", "source": "scan"},
        ]
    )
    pulses = pd.DataFrame(
        [
            {
                "recording_id": "r1",
                "pulse_id": f"p{i}",
                "train_id": "t1",
                "stim_type": "electrical",
                "pulse_time_s": 5.0 + i * 2.0,
                "blank_before_ms": 0.5,
                "blank_after_ms": 2.0,
            }
            for i in range(10)
        ]
    )
    events = pd.DataFrame(
        [{"recording_id": "r1", "event_id": "e1", "phase": "stim", "condition": "stim", "role": "evoked_train", "start_s": 0.0, "stop_s": 30.0}]
    )
    # u_ch0 responds cleanly after every unmasked pulse (p6..p9); u_ch1 responds after all 10 pulses
    ptimes = pulses["pulse_time_s"].to_numpy(float)
    trains = {
        "u_ch0": np.sort(ptimes + 0.010),
        "u_ch1": np.sort(ptimes + 0.012),
        # u_inhib has high tonic baseline (50 Hz) and a sparse late spike, so net_evoked_rate_hz < 0
        "u_inhib": np.sort(np.concatenate([ptimes - 0.030, ptimes - 0.025, ptimes - 0.020, ptimes - 0.015])),
    }
    ext = EvokedResponseExtractor("r1", 30.0, bad_intervals=bad, response_window_ms=(2.0, 50.0))
    _, metrics, summary = ext.extract(
        trains,
        pulses,
        events,
        entity_channels={"u_ch0": "0", "u_ch1": "1", "u_inhib": "1"},
    )
    m = metrics.set_index("unit_id")
    # p0..p5 at 5, 7, 9, 11, 13, 15 are inside channel 0's [4, 16) bad window -> only 4 clean pulses on ch 0 vs 10 on ch 1!
    assert int(m.loc["u_ch0", "n_clean_pulses"]) == 4
    assert int(m.loc["u_ch1", "n_clean_pulses"]) == 10
    # Unblanked exposure in [2, 50] ms with default pulse_duration_ms=0.1 + blank_after_ms=2.0 -> [2.1, 50.0] ms = 0.0479 s
    assert m.loc["u_ch1", "evoked_rate_hz"] == pytest.approx(1.0 / 0.0479, rel=1e-3)
    # Phase summary recruited fraction: 2 of 3 units (u_ch0 & u_ch1; u_inhib has net_evoked_rate_hz < 0)
    assert summary["recruited_entity_fraction"].iloc[0] == pytest.approx(2.0 / 3.0, abs=1e-6)
    # Median latency computed over recruited units only (~10-12 ms)
    assert summary["median_first_spike_latency_ms"].iloc[0] == pytest.approx(11.0, abs=0.5)


def test_round1_baseline_anchor_evoked_role_rejection_and_clean_half_stationarity() -> None:
    """BaselineAnchor rejects evoked_train role and splits stationarity by equal clean time with entity_channels."""
    ev_bad_role = pd.DataFrame(
        [{"recording_id": "r1", "event_id": "e1", "phase": "stim", "condition": "stim", "role": "evoked_train", "start_s": 0.0, "stop_s": 60.0}]
    )
    with pytest.raises(ValueError, match="evoked_train"):
        BaselineAnchor(ev_bad_role)

    ev_ok = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 100.0},
            {"recording_id": "r1", "event_id": "e2", "phase": "drug", "condition": "DRG", "role": "drug", "start_s": 100.0, "stop_s": 200.0},
        ]
    )
    anchor = BaselineAnchor.from_events(ev_ok)
    assert list(anchor.baseline_events["event_id"]) == ["e1"]
    # Mask [0, 40) on channel 0 -> clean baseline on channel 0 is [40, 100) (60 s), split into [40, 70) and [70, 100)
    bad = pd.DataFrame([{"recording_id": "r1", "channel_id": "0", "start_s": 0.0, "stop_s": 40.0, "reason": "sat", "source": "scan"}])
    clock = ExposureClock("r1", 200.0, bad_intervals=bad)
    # Constant 2 Hz across [40, 100) -> stationary (fold change == 1.0)
    trains = {"u1": np.linspace(40.25, 99.75, 120)}
    audit = anchor.audit_stationarity(clock, trains, entity_channels={"u1": "0"})
    assert audit["stationarity_status"] == "STABLE"
    assert abs(float(audit["median_unit_log2fc_half2_vs_half1"])) <= 0.05


def test_round1_inference_label_blind_imputation_and_missingness_penalty() -> None:
    """Rescue scoring uses label-blind class-balanced fold midpoint imputation, flags post missingness, and validates activity_floor_column."""
    rows = []
    rec_rows = []
    rng = np.random.default_rng(101)
    for i in range(4):
        for grp, arm, b_fr, p_fr, b_sttc, p_sttc in (
            ("Sham", "Vehicle", 2.0, 2.0, 0.05, 0.05),
            ("SNI", "Vehicle", 8.0, 7.8, 0.60, 0.58),
            ("SNI", "Ketamine", 8.0, 2.2, 0.60, 0.08),
        ):
            sid = f"{grp}_{arm}_{i}"
            rec_rows.append({"recording_id": sid, "subject_id": sid, "experimental_unit_id": sid, "group": grp, "treatment_arm": arm})
            rows.append(
                {
                    "inference_unit_id": sid,
                    "inference_unit_type": "subject",
                    "group": grp,
                    "treatment_arm": arm,
                    "analysis_label": "baseline",
                    "firing_rate_hz": b_fr + rng.normal(0, 0.1),
                    "mean_sttc": np.nan if (grp == "Sham" and i == 0) else (b_sttc + rng.normal(0, 0.02)),
                }
            )
            rows.append(
                {
                    "inference_unit_id": sid,
                    "inference_unit_type": "subject",
                    "group": grp,
                    "treatment_arm": arm,
                    "analysis_label": "post",
                    "firing_rate_hz": p_fr + rng.normal(0, 0.1),
                    "mean_sttc": np.nan if (grp == "SNI" and arm == "Ketamine" and i == 0) else (p_sttc + rng.normal(0, 0.02)),
                }
            )
    engine = SubjectInferenceEngine(pd.DataFrame(rec_rows), inference_unit="subject", minimum_n_for_test=4)
    subj_df = pd.DataFrame(rows)

    scores, info = engine.score_drug_rescue_trajectories(
        subj_df,
        feature_columns=["firing_rate_hz", "mean_sttc"],
        healthy_group="Sham",
        disease_group="SNI",
        baseline_label="baseline",
        post_label="post",
        arm_column="treatment_arm",
        vehicle_arm="Vehicle",
        reference_rescue_arm="Ketamine",
    )
    assert info["baseline_imputation_scope"] == "fold_local_class_balanced_blind_midpoint"
    assert "rescue_score_vehicle_centered" in scores.columns
    miss_row = scores.loc[scores["inference_unit_id"] == "SNI_Ketamine_0"].iloc[0]
    assert "post_feature_missingness" in str(miss_row["abnormal_flags"])
    assert float(miss_row["P_abnormal"]) > 0.0

    with pytest.raises(ValueError, match="activity_floor_column"):
        engine.score_drug_rescue_trajectories(
            subj_df.drop(columns=["firing_rate_hz"]),
            feature_columns=["mean_sttc", "mean_sttc"],
            healthy_group="Sham",
            disease_group="SNI",
            baseline_label="baseline",
            post_label="post",
            activity_floor_column="firing_rate_hz",
        )


def test_round1_cluster_downstream_contracts() -> None:
    """Waveform class acceptance rejects sentinels, aitchison_permanova preserves unassigned flag, and proportion contrasts auto-detect logit."""
    assert accepted_class_label("waveform", "waveform_narrow") is True
    assert accepted_class_label("waveform", "waveform_broad") is True
    assert accepted_class_label("waveform", "waveform_class_1") is True
    assert accepted_class_label("waveform", "W1") is True
    assert accepted_class_label("waveform", "single_waveform_continuum") is False
    assert accepted_class_label("waveform", "waveform_ambiguous") is False
    assert accepted_class_label("waveform", "waveform_invalid") is False

    comp_rows = []
    for g_idx, grp in enumerate(("Sham", "SNI")):
        for s in range(4):
            uid = f"{grp}_{s}"
            comp_rows.extend(
                [
                    {"inference_unit_id": uid, "group": grp, "phenotype": "W1", "fraction_all_candidates": 0.8 if g_idx == 0 else 0.2},
                    {"inference_unit_id": uid, "group": grp, "phenotype": "W2", "fraction_all_candidates": 0.2 if g_idx == 0 else 0.8},
                    {"inference_unit_id": uid, "group": grp, "phenotype": UNASSIGNED, "fraction_all_candidates": 0.0},
                ]
            )
    perm = aitchison_permanova(pd.DataFrame(comp_rows), n_permutations=99, random_seed=0)
    assert perm["includes_unassigned_part"] is True

    ctr = pairwise_inference_contrasts(
        pd.DataFrame(comp_rows).loc[lambda d: d["phenotype"] == "W1"],
        value_column="fraction_all_candidates",
        group_column="group",
        family_columns=["phenotype"],
        paired=False,
        minimum_n_for_test=4,
    )
    assert np.isfinite(ctr["p_logit_ttest"].iloc[0])


def test_round1_excel_formula_escaping_role_validation_and_json_sanitization(tmp_path: Path) -> None:
    """Excel writer protects formula-like strings, compiler rejects unknown phase roles, and JSON sanitizer removes NaN/Inf."""
    wb_path = tmp_path / "formula_test.xlsx"
    df_in = pd.DataFrame([{"recording_id": "=SUM(1,2)", "note": "+cmd|' /C calc'!A0", "safe": "ok"}])
    write_excel_workbook(wb_path, {"Sheet1": df_in})
    sheets = read_excel_workbook(wb_path)
    assert sheets["Sheet1"]["recording_id"].iloc[0] == "=SUM(1,2)"
    assert sheets["Sheet1"]["note"].iloc[0] == "+cmd|' /C calc'!A0"

    # Strict RFC 8259 JSON sanitization
    sanitized = _sanitize_json_value({"a": float("nan"), "b": float("inf"), "c": [np.float64(-np.inf), np.int64(3)]})
    encoded = json.dumps(sanitized, allow_nan=False)
    assert json.loads(encoded) == {"a": None, "b": None, "c": [None, 3]}

    # Phase role validation rejects unknown typos
    bad_xlsx = tmp_path / "bad_role.xlsx"
    rec_df = pd.DataFrame(
        [
            {
                "recording_id": "rec1",
                "recording_path": "/arch/rec1.raw.h5",
                "subject_id": "sub1",
                "experimental_unit_id": "sub1",
                "group": "WT",
                "treatment_arm": "Veh",
                "duration_s": 120.0,
            }
        ]
    )
    phases_df = pd.DataFrame(
        [
            {
                "recording_id": "rec1",
                "event_id": "e1",
                "phase": "baseline",
                "condition": "ACSF",
                "role": "baselne_typo",
                "start_time": "0",
                "stop_time": "60",
            }
        ]
    )
    write_excel_workbook(bad_xlsx, {"Recordings": rec_df, "Phases": phases_df})
    with pytest.raises(ValueError, match="unrecognized role"):
        compile_experiment_sheet(bad_xlsx, tmp_path / "out_meta")


def test_round2_validator_pseudoreplication_did_ceiling_nonfinite_and_phase_drop(tmp_path: Path) -> None:
    """Round 2 validator hardening: n_inference_units, DiD paired ceiling, non-finite rates, curated membership on sparse tables, whole-phase drops, and leakage audit dict validation."""
    from maxone_mea.downstream import (
        bundle_lock_path,
        freeze_canonical_bundle,
        validate_custom_analysis_dir,
    )
    from maxone_mea.provenance import write_run_manifest

    deriv = tmp_path / "derivatives"
    (deriv / "metadata").mkdir(parents=True)
    recs, evs = [], []
    for i, (grp, arm) in enumerate(
        [("WT", "Veh"), ("WT", "Veh"), ("WT", "Drug"), ("WT", "Drug")], start=1
    ):
        rid = f"r{i}"
        recs.append(
            {
                "recording_id": rid,
                "recording_path": f"/arch/{rid}.h5",
                "experimental_unit_id": rid,
                "subject_id": rid,
                "group": grp,
                "treatment_arm": arm,
            }
        )
        evs.extend(
            [
                {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                {"recording_id": rid, "event_id": "e2", "phase": "drug", "condition": "DRG", "role": "drug", "start_s": 60.0, "stop_s": 120.0},
            ]
        )
        sua = deriv / "recordings" / rid / "spikes" / "kilosort4" / "sua"
        feat = deriv / "recordings" / rid / "spikes" / "kilosort4" / "features"
        qc_dir = deriv / "recordings" / rid / "qc"
        art_dir = deriv / "recordings" / rid / "artifacts"
        sort_dir = deriv / "recordings" / rid / "spikes" / "kilosort4" / "sorting"
        for d in (sua, feat, qc_dir, art_dir, sort_dir):
            d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"channel_id": "0", "x_um": 0.0, "y_um": 0.0, "is_good": True, "qc_label": "good"}]).to_parquet(
            qc_dir / "channel_qc.parquet", index=False
        )
        pd.DataFrame(columns=["recording_id", "start_s", "stop_s", "reason"]).to_parquet(
            art_dir / "bad_intervals.parquet", index=False
        )
        (art_dir / "artifact_scan_summary.json").write_text(
            json.dumps({"full_recording_scanned": True, "scan_duration_s": 120.0}),
            encoding="utf-8",
        )
        (sort_dir / "sorting_summary.json").write_text(json.dumps({"duration_s": 120.0, "sampling_rate_hz": 20000.0}), encoding="utf-8")
        pd.DataFrame(
            [{"recording_id": rid, "unit_id": "u1", "quality_tier": "SUA_strict", "best_channel": "0", "num_spikes": 1}]
        ).to_parquet(
            sua / "unit_quality_metrics.parquet", index=False
        )
        from maxone_mea.waveform_review import SOURCE_METRICS_HASH_COLUMN, metrics_file_sha256

        cur = pd.read_parquet(sua / "unit_quality_metrics.parquet")
        cur[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(sua / "unit_quality_metrics.parquet")
        cur.to_parquet(sua / "unit_quality_metrics_manual_curated.parquet", index=False)
        pd.DataFrame(
            [{"recording_id": rid, "unit_id": "u1", "time_s": 10.0, "sorting_duration_s": 120.0, "time_is_good": True}]
        ).to_parquet(feat / "sorted_unit_spikes.parquet", index=False)
    pd.DataFrame(recs).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(evs).to_csv(deriv / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4")
    lock = bundle_lock_path(deriv)

    out_bad = tmp_path / "custom_bad"
    out_bad.mkdir()
    write_run_manifest(out_bad / "run_manifest.json", "custom-test", [lock], {"quality_tiers": ["SUA_strict"]})
    # 1) Non-dict / leaked model audit
    (out_bad / "disease_rescue_model_audit.json").write_text(
        json.dumps({"intervention_rows_in_disease_axis_fit": True}), encoding="utf-8"
    )
    # 2a) Sparse unit table with non-curated unit
    pd.DataFrame(
        [{"recording_id": "r1", "unit_id": "u_unreviewed", "spike_time_s": 10.0}]
    ).to_parquet(out_bad / "sparse_unit_obs.parquet", index=False)
    # 2b) Dense unit rate table with inf firing rate
    pd.DataFrame(
        [
            {"recording_id": rid, "unit_id": "u1", "event_id": eid, "valid_duration_s": 60.0, "n_spikes": 5, "firing_rate_hz": np.inf}
            for rid in ("r1", "r2", "r3", "r4")
            for eid in ("e1", "e2")
        ]
    ).to_parquet(out_bad / "unit_event_features.parquet", index=False)
    # 3) Subject table dropping whole drug phase!
    pd.DataFrame(
        [{"inference_unit_id": f"r{i}", "analysis_label": "baseline", "group": "WT", "firing_rate_hz": 1.0} for i in range(1, 5)]
    ).to_parquet(out_bad / "subject_stage_features.parquet", index=False)
    # 4) Contrast table with n_inference_units pseudoreplication AND DiD paired ceiling violation
    pd.DataFrame(
        [
            {"endpoint": "firing_rate_hz", "group": "WT", "treatment_arm": "Drug", "n_inference_units": 50, "p_value": 0.01},
            {"endpoint": "firing_rate_hz", "group": "WT", "vehicle_arm": "Veh", "treatment_arm": "Drug", "n_paired_subjects": 5, "p_value": 0.02},
        ]
    ).to_parquet(out_bad / "contrasts_summary.parquet", index=False)

    ok, issues = validate_custom_analysis_dir(out_bad, deriv)
    assert not ok
    codes = {iss["code"] for iss in issues}
    assert "POST_TREATMENT_LEAKAGE_IN_DISEASE_AXIS" in codes
    assert "UNCURATED_OR_EXCLUDED_UNITS_PRESENT" in codes
    assert "FIRING_RATE_ARITHMETIC_MISMATCH" in codes
    assert "PSEUDOREPLICATION_VIOLATION" in codes
    assert "MISSING_PROTOCOL_STAGES" in codes


def test_round2_downstream_primitives_index_kinetics_empty_windows_and_recipes(tmp_path: Path) -> None:
    """Round 2 downstream primitives: non-RangeIndex normalize_features, per-channel ChallengeKinetics estimable, empty build_sliding_windows dtype, overlapping metadata cols, and cohort baseline collapse."""
    from maxone_mea.downstream import ChallengeKineticsExtractor
    from maxone_mea.recipes.standard_recipes import _run_cohort_compare

    # 1) Non-RangeIndex normalize_features safety
    ev = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
            {"recording_id": "r1", "event_id": "e2", "phase": "drug", "condition": "DRG", "role": "drug", "start_s": 60.0, "stop_s": 120.0},
        ]
    )
    anchor = BaselineAnchor.from_events(ev)
    feat = pd.DataFrame(
        [
            {"recording_id": "r1", "unit_id": "u1", "event_id": "e1", "firing_rate_hz": 2.0, "valid_duration_s": 60.0},
            {"recording_id": "r1", "unit_id": "u1", "event_id": "e2", "firing_rate_hz": 4.0, "valid_duration_s": 60.0},
        ],
        index=[10, 25],
    )
    normed = anchor.normalize_features(feat, value_columns=("firing_rate_hz",))
    assert len(normed) == 2
    assert normed.loc[normed["event_id"] == "e2", "firing_rate_hz_delta_vs_baseline"].iloc[0] == pytest.approx(2.0)

    # 2) build_sliding_windows typed empty on reversed/zero bounds
    clock = ExposureClock("r1", 120.0)
    empty_wins = clock.build_sliding_windows(50.0, 40.0, window_s=10.0)
    assert empty_wins.empty
    assert pd.api.types.is_float_dtype(empty_wins["valid_duration_s"])
    assert pd.api.types.is_bool_dtype(empty_wins["estimable"])

    # 3) ChallengeKineticsExtractor per-channel estimable when channel 0 is masked during bin 0
    bad = pd.DataFrame([{"recording_id": "r1", "channel_id": "0", "start_s": 60.0, "stop_s": 70.0, "reason": "sat", "source": "scan"}])
    ck_clock = ExposureClock("r1", 120.0, bad_intervals=bad)
    ck = ChallengeKineticsExtractor(ck_clock, bin_s=10.0)
    ev_ch = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
            {"recording_id": "r1", "event_id": "e2", "phase": "high_k", "condition": "KCl", "role": "challenge_depolarizing", "start_s": 60.0, "stop_s": 90.0},
        ]
    )
    bins_df, _, _ = ck.extract(
        {"u_ch0": np.array([10.0, 20.0, 75.0]), "u_ch1": np.array([10.0, 20.0, 65.0, 75.0])},
        ev_ch,
        entity_channels={"u_ch0": "0", "u_ch1": "1"},
    )
    b0_ch0 = bins_df.loc[(bins_df["unit_id"] == "u_ch0") & (bins_df["start_s"] == 60.0)].iloc[0]
    b0_ch1 = bins_df.loc[(bins_df["unit_id"] == "u_ch1") & (bins_df["start_s"] == 60.0)].iloc[0]
    assert bool(b0_ch0["estimable"]) is False
    assert bool(b0_ch1["estimable"]) is True

    # 4) SubjectInferenceEngine overlapping metadata columns + _run_cohort_compare multi-arm subject collapse
    rec_meta = pd.DataFrame(
        [
            {"recording_id": f"r{i}_{arm}", "subject_id": f"s{i}", "experimental_unit_id": f"r{i}_{arm}", "group": grp, "treatment_arm": arm}
            for grp, start_i in (("WT", 1), ("KO", 5))
            for i in range(start_i, start_i + 4)
            for arm in ("Veh", "Drug")
        ]
    )
    engine = SubjectInferenceEngine(rec_meta, inference_unit="subject", minimum_n_for_test=4)
    # Include an overlapping 'group' column on the input table to ensure clean drop before merge
    unit_tbl = pd.DataFrame(
        [
            {"recording_id": row.recording_id, "unit_id": "u1", "phase": "baseline", "group": "STALE", "firing_rate_hz": 2.0 if row.group == "WT" else 6.0, "valid_duration_s": 60.0}
            for row in rec_meta.itertuples(index=False)
        ]
    )
    subj_df = engine.aggregate_to_inference_units(unit_tbl, label_column="phase", passthrough_recording_cols=("treatment_arm",))
    assert set(subj_df["group"]) == {"WT", "KO"}

    # Build a frozen multi-arm split-subject CanonicalMEABundle (4 WT + 4 KO subjects, each with Veh & Drug recordings)
    from maxone_mea.downstream import freeze_canonical_bundle, load_canonical_bundle
    from maxone_mea.waveform_review import SOURCE_METRICS_HASH_COLUMN, metrics_file_sha256

    cc_deriv = tmp_path / "cc_deriv"
    (cc_deriv / "metadata").mkdir(parents=True)
    cc_recs, cc_evs = [], []
    for row in rec_meta.itertuples(index=False):
        rid = str(row.recording_id)
        cc_recs.append(
            {
                "recording_id": rid,
                "recording_path": f"/arch/{rid}.h5",
                "experimental_unit_id": rid,
                "subject_id": str(row.subject_id),
                "group": str(row.group),
                "treatment_arm": str(row.treatment_arm),
            }
        )
        cc_evs.extend(
            [
                {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                {"recording_id": rid, "event_id": "e2", "phase": "drug", "condition": "DRG", "role": "drug", "start_s": 60.0, "stop_s": 120.0},
            ]
        )
        sua = cc_deriv / "recordings" / rid / "spikes" / "kilosort4" / "sua"
        feat = cc_deriv / "recordings" / rid / "spikes" / "kilosort4" / "features"
        qc_dir = cc_deriv / "recordings" / rid / "qc"
        art_dir = cc_deriv / "recordings" / rid / "artifacts"
        sort_dir = cc_deriv / "recordings" / rid / "spikes" / "kilosort4" / "sorting"
        for d in (sua, feat, qc_dir, art_dir, sort_dir):
            d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"channel_id": "0", "x_um": 0.0, "y_um": 0.0, "is_good": True, "qc_label": "good"}]).to_parquet(
            qc_dir / "channel_qc.parquet", index=False
        )
        pd.DataFrame(columns=["recording_id", "start_s", "stop_s", "reason"]).to_parquet(
            art_dir / "bad_intervals.parquet", index=False
        )
        (art_dir / "artifact_scan_summary.json").write_text(
            json.dumps({"full_recording_scanned": True, "scan_duration_s": 120.0}),
            encoding="utf-8",
        )
        (sort_dir / "sorting_summary.json").write_text(
            json.dumps({"duration_s": 120.0, "sampling_rate_hz": 20000.0}),
            encoding="utf-8",
        )
        sp_times = [10.0, 20.0] if row.group == "WT" else [10.0, 20.0, 30.0, 40.0, 50.0, 55.0]
        pd.DataFrame(
            [{"recording_id": rid, "unit_id": "u1", "quality_tier": "SUA_strict", "best_channel": "0", "num_spikes": len(sp_times)}]
        ).to_parquet(sua / "unit_quality_metrics.parquet", index=False)
        cur = pd.read_parquet(sua / "unit_quality_metrics.parquet")
        cur[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(sua / "unit_quality_metrics.parquet")
        cur.to_parquet(sua / "unit_quality_metrics_manual_curated.parquet", index=False)
        pd.DataFrame(
            [{"recording_id": rid, "unit_id": "u1", "time_s": t, "sorting_duration_s": 120.0, "time_is_good": True} for t in sp_times]
        ).to_parquet(feat / "sorted_unit_spikes.parquet", index=False)
    pd.DataFrame(cc_recs).to_csv(cc_deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(cc_evs).to_csv(cc_deriv / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(cc_deriv, sorter="kilosort4")
    cc_bundle = load_canonical_bundle(cc_deriv)
    cc_out = tmp_path / "cc_out"
    cc_out.mkdir()
    _run_cohort_compare(cc_bundle, cc_out, vehicle_arm="Veh", minimum_n_for_test=4)
    between_df = pd.read_parquet(cc_out / "between_group_baseline_statistics.parquet")
    assert int(between_df["n_reference_subjects"].iloc[0]) == 4
    assert int(between_df["n_comparison_subjects"].iloc[0]) == 4


def test_round2_workflow_roles_transition_epochs_zero_sua_and_curation_gate(tmp_path: Path, monkeypatch) -> None:
    """Round 2 workflow fixes: distinct role enforcement, non-10s-aligned transition epochs, 0-SUA schemas, NaN-safe waveforms, and ignored-curation staleness detection."""
    import maxone_mea.bundled_workflows.analyze_sua_detailed as ana
    import maxone_mea.bundled_workflows.events_windows as ew
    import maxone_mea.bundled_workflows.run_mea_pipeline as driver
    from maxone_mea.paths import AUTOMATIC_METRICS_NAME, CURATED_METRICS_NAME, run_manifest_path
    from maxone_mea.provenance import write_run_manifest

    # 1) events_windows rejects colliding roles (drug_ first with no baseline_ prefix) & NaN windows
    colliding_ev = pd.DataFrame(
        [
            {"event_id": "e1", "phase": "drug_A", "start_s": 0.0, "stop_s": 60.0},
            {"event_id": "e2", "phase": "washout_after_A", "start_s": 60.0, "stop_s": 120.0},
        ]
    )
    with pytest.raises(SystemExit, match="three distinct phases"):
        ew.resolve_phase_roles(colliding_ev)

    nan_ev = pd.DataFrame(
        [
            {"event_id": "e1", "phase": "baseline_a", "start_s": 0.0, "stop_s": np.nan},
            {"event_id": "e2", "phase": "drug_a", "start_s": 60.0, "stop_s": 120.0},
            {"event_id": "e3", "phase": "washout_after_a", "start_s": 120.0, "stop_s": 180.0},
        ]
    )
    with pytest.raises(SystemExit, match="invalid or non-positive"):
        ew.resolve_role_windows(nan_ev)

    # 2) analyze_sua_detailed: non-10s-aligned transition mask (-7..+53 s) computes exact segment exposure/spikes
    monkeypatch.setattr(ana, "REC_NAME", "r1")
    monkeypatch.setattr(ana, "CLUSTERS", ["waveform_class_0"])
    monkeypatch.setattr(ana, "CLUSTER_LABELS", {"waveform_class_0": "Waveform class 0"})
    monkeypatch.setattr(ana, "BASELINE_PHASE", "baseline_a")
    monkeypatch.setattr(ana, "TREATMENT_PHASE", "drug_a")
    monkeypatch.setattr(ana, "RECOVERY_PHASE", "washout_after_a")
    ev3 = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e1", "phase": "baseline_a", "condition": "ACSF", "start_s": 0.0, "stop_s": 400.0},
            {"recording_id": "r1", "event_id": "e2", "phase": "drug_a", "condition": "DRG", "start_s": 400.0, "stop_s": 800.0},
            {"recording_id": "r1", "event_id": "e3", "phase": "washout_after_a", "condition": "ACSF", "start_s": 800.0, "stop_s": 1200.0},
        ]
    )
    order = pd.DataFrame(
        [{"unit_id": "u1", "waveform_cluster": "waveform_class_0", "cluster_label": "Waveform class 0", "cluster_raster_row": 0, "full_raster_row": 0}]
    )
    # Spike at 392.0 (rel -8s, inside pre [-300, -7)) and at 455.0 (rel +55s, inside early_post [+53, +300))
    spikes = pd.DataFrame({"unit_id": ["u1", "u1"], "time_s": [392.0, 455.0], "time_is_good": [True, True]})
    bad = pd.DataFrame({"recording_id": ["r1"], "start_s": [393.0], "stop_s": [453.0], "reason": ["condition_transition"]})
    _, _, epochs, _ = ana.waveform_transition_data(spikes, order, bad, ana.build_transitions(ev3), ev3, True)
    t1_ep = epochs.loc[epochs["transition"] == "treatment_onset"].set_index("epoch")
    assert t1_ep.loc["pre", "total_valid_duration_s"] == pytest.approx(293.0)
    assert int(t1_ep.loc["pre", "total_spikes"]) == 1
    assert t1_ep.loc["early_post", "total_valid_duration_s"] == pytest.approx(247.0)
    assert int(t1_ep.loc["early_post", "total_spikes"]) == 1

    # 3) NaN-safe canonical_aligned_waveform and 0-SUA empty raster order
    aligned, amp, ch_idx = ana.canonical_aligned_waveform(np.full((60, 4), np.nan))
    assert np.isnan(amp) and np.all(np.isnan(aligned)) and ch_idx == 0
    monkeypatch.setattr(ana, "CLUSTERS", [])
    empty_assign = pd.DataFrame(columns=["unit_id", "waveform_cluster", "cluster_label", "quality_tier"])
    empty_order = ana.waveform_raster_order(empty_assign, pd.DataFrame(columns=["unit_id", "event_id", "firing_rate_hz"]), ev3)
    assert {"cluster_raster_row", "full_raster_row"} <= set(empty_order.columns)

    # 4) run_mea_pipeline._curation_resolution_problem detects active curation after ignored run
    feat_dir = tmp_path / "features"
    sua_dir = tmp_path / "sua"
    feat_dir.mkdir()
    sua_dir.mkdir()
    pd.DataFrame([{"unit_id": "0"}]).to_parquet(sua_dir / AUTOMATIC_METRICS_NAME, index=False)
    pd.DataFrame([{"unit_id": "0"}]).to_parquet(sua_dir / CURATED_METRICS_NAME, index=False)
    write_run_manifest(
        run_manifest_path(feat_dir),
        "unit-features",
        [],
        {},
        extra={"manual_curation": {"manual_curation_applied": False, "manual_curation_ignored": True}},
    )
    assert driver._curation_resolution_problem(feat_dir, sua_dir, ignore_manual_curation=True) is None
    prob = driver._curation_resolution_problem(feat_dir, sua_dir, ignore_manual_curation=False)
    assert prob is not None and "manual waveform curation is now active" in prob


def test_round3_upstream_bom_triage_wilcoxon_evoked_and_baseline_guards(tmp_path: Path) -> None:
    """Round 3 regressions: UTF-8 BOM browser CSV, lenient-first triage, scale-relative Wilcoxon, partial-blank PSTH exposure, bare baseline token rejection, duplicate-index detrend/BH, unit_id priority, and recipe output path safety."""
    from maxone_mea.downstream import EvokedResponseExtractor, bh_adjust, detrend_rundown
    from maxone_mea.downstream.inference import _wilcoxon_two_sided_exact_ties
    from maxone_mea.recipes.standard_recipes import _validate_safe_recipe_output_dir
    from maxone_mea.waveform_review import build_review_index, parse_browser_csv, parse_numbers_file, triage_sort

    # 1) UTF-8 BOM in browser CSV and numbers file + lenient-before-strict triage_sort
    units = pd.DataFrame(
        [
            {"recording_id": "r1", "unit_id": "u_strict", "unit_key": "r1|u_strict", "quality_tier": "SUA_strict", "snr": 5.0, "waveform_valid": True, "duplicate_candidate_exclude": False},
            {"recording_id": "r1", "unit_id": "u_lenient", "unit_key": "r1|u_lenient", "quality_tier": "SUA_lenient", "snr": 9.0, "waveform_valid": True, "duplicate_candidate_exclude": False},
        ]
    )
    triaged = triage_sort(units)
    assert triaged["unit_id"].tolist() == ["u_lenient", "u_strict"]
    idx_df = build_review_index(triaged)
    bom_csv = "\ufeffunit_key,manual_decision\nr1|u_lenient,delete\nr1|u_strict,pass\n"
    dec_csv = parse_browser_csv(bom_csv, idx_df)
    assert dec_csv.loc[dec_csv["unit_key"] == "r1|u_lenient", "manual_decision"].iloc[0] == "delete"
    dec_num = parse_numbers_file("\ufeff1\n", idx_df)
    assert dec_num.loc[dec_num["unit_key"] == "r1|u_lenient", "manual_decision"].iloc[0] == "delete"

    # 2) Scale-relative zero_tol in _wilcoxon_two_sided_exact_ties (e.g., 1e-13 V^2/Hz LFP diffs)
    tiny_diffs = np.array([1.0e-13, 2.0e-13, 3.0e-13, 4.0e-13, 5.0e-13, 6.0e-13])
    assert _wilcoxon_two_sided_exact_ties(tiny_diffs) == pytest.approx(2.0 / 64.0)

    # 3) EvokedResponseExtractor exact partial-blank PSTH denominator (no +80% inflation on paired pulses)
    # 20 Hz paired pulses (P1 at t, P2 at t + 50 ms) with uniform 100 Hz spikes -> PSTH bin [49, 50) ms must stay ~100 Hz
    p_times = np.concatenate([[1.0 + i * 0.5, 1.0 + i * 0.5 + 0.05] for i in range(10)])
    pulses_df = pd.DataFrame(
        {"recording_id": "r1", "pulse_time_s": p_times, "blank_before_ms": 0.2, "blank_after_ms": 1.5}
    )
    ev_p = pd.DataFrame(
        [{"recording_id": "r1", "event_id": "e1", "phase": "base", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 10.0}]
    )
    uniform_spikes = np.arange(0.00005, 10.0, 0.0001)  # 10 kHz dense comb -> 8 spikes in 0.8ms + 10 in 1.0ms
    ext = EvokedResponseExtractor("r1", 10.0, psth_bin_ms=1.0, psth_range_ms=(-10.0, 60.0), response_window_ms=(2.0, 50.0))
    psth_df, _, _ = ext.extract({"u1": uniform_spikes}, pulses_df, ev_p)
    b49 = psth_df.loc[np.isclose(psth_df["bin_center_ms"], 49.5)].iloc[0]
    assert np.isfinite(b49["rate_hz"])
    assert float(b49["rate_hz"]) == pytest.approx(10000.0, rel=0.01)

    # 4) BaselineAnchor blocks bare 'drug' / 'washout' phase tokens when role is absent
    ev_no_role = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e_base", "phase": "baseline", "condition": "ACSF", "start_s": 0.0, "stop_s": 60.0},
            {"recording_id": "r1", "event_id": "e_drug", "phase": "drug", "condition": "drug", "start_s": 60.0, "stop_s": 120.0},
            {"recording_id": "r1", "event_id": "e_post_base", "phase": "baseline_post", "condition": "ACSF", "start_s": 120.0, "stop_s": 180.0},
        ]
    )
    with pytest.raises(ValueError, match="Baseline leakage"):
        BaselineAnchor.from_events(ev_no_role, explicit_event_ids=["e_drug"])
    anc_auto = BaselineAnchor.from_events(ev_no_role)
    assert set(anc_auto.baseline_events["event_id"]) == {"e_base"}

    # 5) Duplicate-index detrend_rundown and bh_adjust safety
    p_dup = pd.Series([0.01, 0.04, np.nan, np.inf], index=[0, 0, 1, 1])
    q_dup = bh_adjust(p_dup)
    assert len(q_dup) == 4 and q_dup.iloc[0] == pytest.approx(0.02) and np.isnan(q_dup.iloc[3])

    ev_bw = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
            {"recording_id": "r1", "event_id": "e2", "phase": "drug", "condition": "DRG", "role": "drug", "start_s": 60.0, "stop_s": 120.0},
            {"recording_id": "r1", "event_id": "e3", "phase": "washout", "condition": "ACSF", "role": "washout", "start_s": 120.0, "stop_s": 180.0},
        ]
    )
    anc_bw = BaselineAnchor.from_events(ev_bw)
    dup_tbl = pd.DataFrame(
        [
            {"recording_id": "r1", "unit_id": "u1", "event_id": "e1", "phase": "baseline", "role": "baseline", "start_s": 0.0, "stop_s": 60.0, "center_s": 30.0, "valid_duration_s": 60.0, "firing_rate_hz": 4.0},
            {"recording_id": "r1", "unit_id": "u1", "event_id": "e2", "phase": "drug", "role": "drug", "start_s": 60.0, "stop_s": 120.0, "center_s": 90.0, "valid_duration_s": 60.0, "firing_rate_hz": 1.0},
            {"recording_id": "r1", "unit_id": "u1", "event_id": "e3", "phase": "washout", "role": "washout", "start_s": 120.0, "stop_s": 180.0, "center_s": 150.0, "valid_duration_s": 60.0, "firing_rate_hz": 2.0},
        ],
        index=[0, 0, 0],
    )
    det_dup = detrend_rundown(dup_tbl, anc_bw, method="baseline_washout_linear")
    assert det_dup["firing_rate_hz_expected_rundown"].iloc[1] == pytest.approx(3.0)

    # 6) SubjectInferenceEngine prioritizes unit_id over channel_id when both exist
    rec_df = pd.DataFrame([{"recording_id": "r1", "subject_id": "s1", "experimental_unit_id": "r1", "group": "WT"}])
    eng = SubjectInferenceEngine(rec_df, inference_unit="subject")
    u_ch_tbl = pd.DataFrame(
        [
            {"recording_id": "r1", "unit_id": "u1", "channel_id": "0", "phase": "baseline", "firing_rate_hz": 1.0},
            {"recording_id": "r1", "unit_id": "u2", "channel_id": "0", "phase": "baseline", "firing_rate_hz": 5.0},
            {"recording_id": "r1", "unit_id": "u3", "channel_id": np.nan, "phase": "baseline", "firing_rate_hz": 9.0},
        ]
    )
    agg = eng.aggregate_to_inference_units(u_ch_tbl, label_column="phase", entity_agg="mean")
    assert int(agg["n_entities_aggregated"].iloc[0]) == 3
    assert float(agg["firing_rate_hz"].iloc[0]) == pytest.approx(5.0)

    # 7) _validate_safe_recipe_output_dir blocks derivatives, ancestors, canonical subtrees, and files
    deriv = tmp_path / "proj" / "derivatives"
    (deriv / "recordings").mkdir(parents=True)
    for bad in (deriv, deriv.parent, deriv / "recordings", deriv / "metadata", deriv / "group"):
        with pytest.raises(ValueError, match="unsafe directory"):
            _validate_safe_recipe_output_dir(bad, deriv)
    reg_file = tmp_path / "file.txt"
    reg_file.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="non-directory"):
        _validate_safe_recipe_output_dir(reg_file, deriv)
    assert _validate_safe_recipe_output_dir(deriv / "recipes" / "washin-washout", deriv) == (deriv / "recipes" / "washin-washout").resolve()


def test_round4_upstream_pulse_clip_bridge_id_norm_and_io_contracts(tmp_path: Path) -> None:
    """Round 4 regressions: NA id norm, pulse-clipped merge/itertuples, local_bridge chunk invariance, MUA STTC, IO & events."""
    import datetime
    import h5py
    from maxone_mea.artifacts import build_bad_intervals_from_candidates, merge_intervals
    from maxone_mea.events import parse_filename_events
    from maxone_mea.features import unit_condition_features
    from maxone_mea.hierarchical_clusters import _record_withheld_or_missing_stratum
    from maxone_mea.intervals import normalize_id_str
    from maxone_mea.io import _discover_maxwell_datastore
    from maxone_mea.network import compute_sttc_edges, detect_network_bursts
    from maxone_mea.preprocessing import apply_cosine_tapered_blanking, resolve_channel_blanking_periods
    from maxone_mea.cli_human.excel_sheet import parse_flexible_time_spec

    # 1) normalize_id_str safely handles pd.NA, np.float64(nan), and float-upcast integer IDs
    assert normalize_id_str(pd.NA) == ""
    assert normalize_id_str(np.float64(np.nan)) == ""
    assert normalize_id_str(np.float32(np.nan)) == ""
    assert normalize_id_str(42.0) == "42"
    assert normalize_id_str(" 42.0 ") == "42"

    # 2) Pulse-clipped artifacts preserve exact pulse_clipped_left/right flags AND merge_intervals never bridges exempted pulse
    cand = pd.DataFrame(
        [
            {"start_s": 9.80, "stop_s": 9.998, "reason": "saturation", "source": "scan"},
            {"start_s": 10.04, "stop_s": 10.20, "reason": "saturation", "source": "scan"},
            {"start_s": 20.010, "stop_s": 20.20, "reason": "saturation", "source": "scan"},
        ]
    )
    pulses = pd.DataFrame(
        [
            {"recording_id": "r1", "pulse_time_s": 10.0, "blank_before_ms": 5.0, "blank_after_ms": 15.0},
            {"recording_id": "r1", "pulse_time_s": 20.0, "blank_before_ms": 5.0, "blank_after_ms": 15.0},
        ]
    )
    bad_df, _ = build_bad_intervals_from_candidates(
        cand,
        recording_id="r1",
        duration_s=30.0,
        config={
            "hard_mask_candidate_reasons": ["saturation"],
            "pad_before_s": 0.05,
            "pad_after_s": 0.05,
            "merge_gap_s": 0.5,
            "include_condition_transitions": False,
        },
        events=None,
        pulses=pulses,
    )
    # Non-engulfing pulse-clipped & pulse-flanking artifacts must stay unmerged and unpadded into exempted pulses:
    # - left artifact [9.80, 9.998] is pulse_clipped_right at 9.995 (< 10.0)
    # - post-evoked artifact [10.04, 10.20] is clamped >= 10.015 and unmerged across pulse 10.0
    # - right artifact [20.010, 20.20] is pulse_clipped_left at 20.015 (unpadded into pulse 20.0)
    assert len(bad_df) == 3
    assert float(bad_df.iloc[0]["stop_s"]) == pytest.approx(9.995)
    assert float(bad_df.iloc[1]["start_s"]) >= 10.015 - 1e-6
    assert float(bad_df.iloc[2]["start_s"]) == pytest.approx(20.015)
    m_sep = merge_intervals(
        pd.DataFrame(
            [
                {"start_s": 1.0, "stop_s": 2.0, "reason": "sat", "source": "s"},
                {"start_s": 2.2, "stop_s": 3.0, "reason": "sat", "source": "s"},
            ]
        ),
        duration_s=10.0,
        merge_gap_s=0.5,
        exempt_spans=[(2.05, 2.10)],
    )
    assert len(m_sep) == 2

    # 3) local_bridge chunk-invariance for inter-mask gap in [2*taper_frames, 2*taper_frames + anc)
    taper = 10
    # anc = 10 -> 2*taper = 20, 2*taper + anc = 30 -> gap of 25 frames lies strictly in [20, 30)
    raw = (np.arange(200, dtype=np.float32)[:, None] * 0.5 + 100.0)
    periods = np.asarray([[50, 60], [85, 95]], dtype=np.int64)
    whole = apply_cosine_tapered_blanking(
        raw, 0, periods, taper_frames=taper, bridge_mode="local_bridge", total_samples=200
    )
    chunks = []
    for c0 in range(0, 200, 17):
        c1 = min(200, c0 + 17)
        chunks.append(
            apply_cosine_tapered_blanking(
                raw[c0:c1],
                c0,
                periods,
                taper_frames=taper,
                bridge_mode="local_bridge",
                anchor_fetcher=lambda a, b: raw[a:b],
                total_samples=200,
            )
        )
    stitched = np.concatenate(chunks, axis=0)
    np.testing.assert_allclose(stitched, whole, rtol=1e-6, atol=1e-5)

    # 4) resolve_channel_blanking_periods matches float-upcast channel_id ("42.0") to retained "42"
    bad_float_ch = pd.DataFrame(
        [{"recording_id": "r1", "channel_id": 42.0, "start_s": 1.0, "stop_s": 2.0}]
    )
    _, local_cols = resolve_channel_blanking_periods(
        bad_float_ch, "r1", ["41", "42"], fs=100.0, n_frames=500, local_mask_scope="per_channel"
    )
    assert 1 in local_cols and len(local_cols[1]) == 1

    # 5) MUA STTC (node_column="channel_id") uses pairwise local masks, not array-wide union
    mua_ev = pd.DataFrame([{"recording_id": "r1", "event_id": "e1", "condition": "BASE", "start_s": 0.0, "stop_s": 10.0}])
    ts = np.arange(0.5, 9.5, 0.25)
    mua_sp = pd.DataFrame(
        {
            "recording_id": "r1",
            "channel_id": ["0"] * len(ts) + ["1"] * len(ts) + ["2"] * len(ts),
            "time_s": np.concatenate([ts, ts, ts]),
        }
    )
    # Channel 2 is locally masked for the entire 10s, channels 0 & 1 are clean!
    bad_ch2 = pd.DataFrame([{"recording_id": "r1", "channel_id": "2", "start_s": 0.0, "stop_s": 10.0}])
    edges = compute_sttc_edges(
        mua_sp,
        mua_ev,
        {"sttc_dt_s": 0.05, "sttc_min_spikes": 5, "sttc_min_spikes_per_event": 5, "sttc_min_spikes_total": 5},
        node_column="channel_id",
        bad_intervals=bad_ch2,
    )
    e01 = edges.loc[(edges["source"] == "0") & (edges["target"] == "1")]
    assert len(e01) == 1 and bool(e01["estimable"].iloc[0]) is True

    # 6) detect_network_bursts keeps boundary duration equal to min_duration despite FP subtraction rounding
    nb_ev = pd.DataFrame([{"recording_id": "r1", "event_id": "e1", "condition": "BASE", "start_s": 0.0, "stop_s": 5.0}])
    nb_sp = pd.DataFrame(
        [
            {"recording_id": "r1", "unit_id": f"u{u}", "time_s": 0.1 + 0.01 * k}
            for u in range(4)
            for k in range(3)
        ]
    )
    nb_df = detect_network_bursts(
        nb_sp,
        nb_ev,
        {
            "bin_s": 0.1,
            "burst_threshold_mad": 0.5,
            "burst_min_duration_s": 0.1,
            "burst_min_participants": 3,
            "burst_merge_gap_s": 0.0,
        },
    )
    assert len(nb_df) >= 1

    # 7) Empty compute_unit_features retains main_channel_id column when unit_channels is provided
    class _EmptySorting:
        sampling_frequency = 20000.0
        unit_ids = ["u1"]

        def get_unit_spike_train(self, unit_id, segment_index=0):
            return np.asarray([], dtype=np.int64)

        def get_num_samples(self, segment_index=0):
            return 200000

    _, empty_sp = unit_condition_features(
        _EmptySorting(),
        mua_ev,
        {"burst_isi_s": 0.1, "min_spikes_for_isi": 5},
        recording_id="r1",
        unit_channels={"u1": "12"},
    )
    assert "main_channel_id" in empty_sp.columns

    # 8) _discover_maxwell_datastore raises ValueError on missing requested well/rec
    h5_p = tmp_path / "maxtwo.h5"
    with h5py.File(h5_p, "w") as h:
        g0 = h.create_group("data_store/data0000")
        g0.create_dataset("well_id", data=b"well000")
        g0.create_dataset("recording_id", data=b"rec0000")
        assert _discover_maxwell_datastore(h, well="0", rec="0") == "/data_store/data0000"
        with pytest.raises(ValueError, match="was not found"):
            _discover_maxwell_datastore(h, well="well003", rec="rec0000")

    # 9) parse_filename_events handles multi-H5 paths + explicit recording_id
    p1 = tmp_path / "VEH_10_DRUG_20.raw.h5"
    p2 = tmp_path / "VEH_10_DRUG_20_part2.raw.h5"
    p1.write_bytes(b"")
    p2.write_bytes(b"")
    ev_m, _ = parse_filename_events(
        f"{p1};{p2}",
        1200.0,
        {
            "filename_semantics": "initial_condition_transition_minutes",
            "condition_aliases": {"VEH": "VEH", "DRUG": "DRUG"},
            "condition_concentrations_nM": {"DRUG": 100.0},
            "prefer_matching_png_name": False,
        },
        recording_id="multi_rec_01",
    )
    assert set(ev_m["recording_id"]) == {"multi_rec_01"} and len(ev_m) == 2

    # 10) hierarchical_clusters withheld stratum carries n_subjects_fit_eligible=0 & timedelta rejected in Excel
    from maxone_mea.hierarchical_clusters import STRATUM_STATUS_WITHHELD

    dummy_units = pd.DataFrame(
        [
            {
                "unit_key": "r1::u1",
                "recording_id": "r1",
                "unit_id": "u1",
                "hier_waveform_stratum_selection_reason": "withheld_test",
            }
        ]
    )
    _, _, sel_row, strat_row = _record_withheld_or_missing_stratum(
        dummy_units,
        "waveform_withheld",
        "ZERO",
        STRATUM_STATUS_WITHHELD,
        {"level1_stratum": "waveform_withheld", "n_units_total": 1},
    )
    assert sel_row["n_subjects_fit_eligible"] == 0 and strat_row["n_subjects_fit_eligible"] == 0
    with pytest.raises(ValueError, match="clock-time/duration"):
        parse_flexible_time_spec(datetime.timedelta(hours=20))


def test_round4_downstream_recipes_cli_reports_and_cache_cleaner(tmp_path: Path) -> None:
    """Round 4 regressions: ExposureClock NaN bounds, recording-level baseline norm, evoked range/blank, inference tol, reports & cache cleaner."""
    from maxone_mea.bundled_workflows.run_mea_pipeline import _recording_parts_match_manifest
    from maxone_mea.cli_human import cache_cleaner
    from maxone_mea.cli_human.reports import _inline_sparkline_svg, _sanitize_and_scope_svg
    from maxone_mea.downstream.baseline import BaselineAnchor, detrend_rundown
    from maxone_mea.downstream.evoked import EvokedResponseExtractor
    from maxone_mea.downstream.exposure import ExposureClock
    from maxone_mea.downstream.inference import SubjectInferenceEngine
    from maxone_mea.provenance import input_fingerprint
    from maxone_mea.recipes.standard_recipes import _validate_safe_recipe_output_dir

    # 1) ExposureClock guards NaN/Inf bounds without crashing
    clk = ExposureClock("r1", 60.0)
    assert clk.clean_spans(np.nan, 10.0) == []
    assert clk.clean_spans_for_channel(0.0, np.nan, "0") == []
    assert clk.isi_clean_spans(np.nan, np.inf) == []

    # 2) BaselineAnchor.normalize_features with entity_column="recording_id" + vehicle_cohort_curve index preservation
    ev = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 30.0},
            {"recording_id": "r1", "event_id": "e2", "phase": "drug", "condition": "DRG", "role": "drug", "start_s": 30.0, "stop_s": 60.0},
            {"recording_id": "r2", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 30.0},
            {"recording_id": "r2", "event_id": "e2", "phase": "drug", "condition": "VEH", "role": "drug", "start_s": 30.0, "stop_s": 60.0},
        ]
    )
    anc = BaselineAnchor.from_events(ev)
    rec_feat = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e1", "phase": "baseline", "start_s": 0.0, "stop_s": 30.0, "valid_duration_s": 30.0, "firing_rate_hz": 4.0},
            {"recording_id": "r1", "event_id": "e2", "phase": "drug", "start_s": 30.0, "stop_s": 60.0, "valid_duration_s": 30.0, "firing_rate_hz": 2.0},
        ],
        index=["row_a", "row_b"],
    )
    veh_feat = pd.DataFrame(
        [
            {"recording_id": "r2", "event_id": "e1", "phase": "baseline", "start_s": 0.0, "stop_s": 30.0, "valid_duration_s": 30.0, "firing_rate_hz": 4.0},
            {"recording_id": "r2", "event_id": "e2", "phase": "drug", "start_s": 30.0, "stop_s": 60.0, "valid_duration_s": 30.0, "firing_rate_hz": 4.0},
        ],
        index=[0, 0],
    )
    norm_rec = anc.normalize_features(rec_feat, value_columns=("firing_rate_hz",), entity_column="recording_id", rate_floor=0.001)
    norm_rec.index = ["row_a", "row_b"]
    norm_veh = anc.normalize_features(veh_feat, value_columns=("firing_rate_hz",), entity_column="recording_id", rate_floor=0.001)
    norm_veh.index = [0, 0]
    det_veh = detrend_rundown(norm_rec, anc, method="vehicle_cohort_curve", vehicle_reference_table=norm_veh, rate_floor=0.001)
    assert list(det_veh.index) == ["row_a", "row_b"]
    assert float(det_veh.loc["row_b", "firing_rate_hz_vehicle_adjusted_log2fc"]) == pytest.approx(
        np.log2((2.0 + 0.001) / (4.0 + 0.001)), abs=1e-6
    )

    # 3) EvokedResponseExtractor validates psth_range_ms and hardware blanking bounds
    with pytest.raises(ValueError, match="psth_range_ms"):
        EvokedResponseExtractor("r1", 60.0, psth_range_ms=(10.0, 5.0), psth_bin_ms=1.0)
    evk = EvokedResponseExtractor(
        "r1", 30.0, response_window_ms=(10.0, 40.0), psth_range_ms=(-10.0, 40.0), psth_bin_ms=1.0
    )
    p_df = pd.DataFrame(
        [{"recording_id": "r1", "pulse_time_s": 5.0 + 2.0 * k, "blank_before_ms": 0.5, "blank_after_ms": 1.5} for k in range(5)]
    )
    sp_evk = {"u1": np.asarray([5.0 + 2.0 * k + 0.005 for k in range(5)])}
    psth_df, _, _ = evk.extract(sp_evk, p_df, ev.loc[ev["recording_id"] == "r1"].iloc[:1])
    # Bin at +5.5 ms is well outside hardware blank (+1.5 ms) even though response_window starts at 10 ms!
    b5 = psth_df.loc[(psth_df["bin_center_ms"] > 5.0) & (psth_df["bin_center_ms"] < 6.0)].iloc[0]
    assert bool(b5["in_stimulus_blank"]) is False and np.isfinite(float(b5["rate_hz"]))

    # 4) SubjectInferenceEngine deduplicates passthrough_recording_cols + operand-scaled zero_tol
    recs_inf = pd.DataFrame(
        [
            {"recording_id": f"r{i}", "subject_id": f"s{i}", "experimental_unit_id": f"r{i}", "group": "WT"}
            for i in range(6)
        ]
    )
    eng_inf = SubjectInferenceEngine(recs_inf, inference_unit="subject", minimum_n_for_test=4)
    tiny_rows = []
    for i in range(6):
        tiny_rows.append({"recording_id": f"r{i}", "unit_id": "u1", "phase": "base", "metric": 1e-16})
        tiny_rows.append({"recording_id": f"r{i}", "unit_id": "u1", "phase": "drug", "metric": 2e-16})
    subj_tiny = eng_inf.aggregate_to_inference_units(
        pd.DataFrame(tiny_rows), label_column="phase", passthrough_recording_cols=("group",)
    )
    pc_tiny = eng_inf.paired_contrasts(subj_tiny, [("base", "drug")], endpoints=("metric",))
    assert int(pc_tiny["n_nonzero_pairs"].iloc[0]) == 6
    assert pc_tiny["test_status"].iloc[0] == "tested_wilcoxon_paired"

    # 5) _validate_safe_recipe_output_dir blocks recipes/custom_analysis root and group/validation subtrees
    deriv = tmp_path / "proj" / "derivatives"
    (deriv / "recipes").mkdir(parents=True)
    for bad in (deriv / "recipes", deriv / "custom_analysis", deriv / "group" / "sub", deriv / "validation" / "sub"):
        with pytest.raises(ValueError, match="unsafe directory"):
            _validate_safe_recipe_output_dir(bad, deriv)

    # 6) cache_cleaner rejects whitespace --confirm-root
    with pytest.raises(SystemExit, match="confirm-root"):
        cache_cleaner.main([str(deriv), "--apply", "--confirm-root", "   "])

    # 7) reports SVG sanitizer blocks image-set + comment-obfuscated expression, and sparkline coerces string numbers
    svg_bad = '<svg xmlns="http://www.w3.org/2000/svg"><rect style="background:image-set(url(https://evil.test/x.png));width:ex/**/pression(1)"/></svg>'
    cleaned_svg = _sanitize_and_scope_svg(svg_bad, "t4")
    assert "image-set" not in cleaned_svg and "pression" not in cleaned_svg
    spark = _inline_sparkline_svg(["1.0", "2.5", None, "3.0"])  # type: ignore[list-item]
    assert "<svg" in spark and "<polyline" in spark

    # 8) _recording_parts_match_manifest rejects dropped H5 segment & missing file
    h1 = tmp_path / "p1.h5"
    h2 = tmp_path / "p2.h5"
    h1.write_bytes(b"aaa")
    h2.write_bytes(b"bbb")
    man = {
        "inputs": [str(h1.resolve()), str(h2.resolve())],
        "input_fingerprints": {
            str(h1.resolve()): input_fingerprint(h1),
            str(h2.resolve()): input_fingerprint(h2),
        },
    }
    assert _recording_parts_match_manifest(f"{h1};{h2}", man) is True
    assert _recording_parts_match_manifest(str(h1), man) is False
    h2.unlink()
    assert _recording_parts_match_manifest(f"{h1};{h2}", man) is False


def test_round5_p0_condition_label_and_upstream_signal_contracts(tmp_path: Path) -> None:
    """Round 5 regressions: P0 condition label_column, blanking shared union, multi-rec STTC, PAC NaN, well=0, curation."""
    from maxone_mea.artifacts import build_bad_intervals_from_candidates
    from maxone_mea.events import _tokenize_with_aliases
    from maxone_mea.features import unit_condition_features
    from maxone_mea.group import summarize_experiment
    from maxone_mea.io import extract_well_rec
    from maxone_mea.lfp_coupling import phase_binned_amplitude
    from maxone_mea.network import compute_sttc_edges
    from maxone_mea.preprocessing import apply_cosine_tapered_blanking
    from maxone_mea.signatures import build_phenotype_matrix
    from maxone_mea.stim_blanking import expand_pulse_train_specs
    from maxone_mea.waveform_review import (
        DECISION_DELETE,
        DECISION_PASS,
        curate_quality_metrics,
        unit_key,
    )

    # 1) [P0-1] label_column="condition" works cleanly in group.summarize_experiment & signatures.build_phenotype_matrix
    recs = pd.DataFrame(
        [
            {"recording_id": f"r{i}", "recording_path": f"/arch/r{i}.h5", "subject_id": f"s{i}", "experimental_unit_id": f"r{i}", "group": "WT"}
            for i in range(1, 5)
        ]
    )
    evs = pd.DataFrame(
        [
            row
            for i in range(1, 5)
            for row in (
                {"recording_id": f"r{i}", "event_id": "e1", "condition": "VEH", "phase": "baseline_VEH", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                {"recording_id": f"r{i}", "event_id": "e2", "condition": "DRG", "phase": "drug_DRG", "role": "drug", "start_s": 60.0, "stop_s": 120.0},
            )
        ]
    )
    uf = pd.DataFrame(
        [
            row
            for i in range(1, 5)
            for row in (
                {"recording_id": f"r{i}", "event_id": "e1", "unit_id": "u1", "condition": "VEH", "n_spikes": 120, "firing_rate_hz": 2.0, "valid_duration_s": 60.0},
                {"recording_id": f"r{i}", "event_id": "e2", "unit_id": "u1", "condition": "DRG", "n_spikes": 240, "firing_rate_hz": 4.0, "valid_duration_s": 60.0},
            )
        ]
    )
    g_out = summarize_experiment(
        recs, evs, uf, label_column="condition", contrasts=[{"reference": "VEH", "comparison": "DRG"}]
    )
    assert not g_out["paired_contrasts"].empty
    assert set(g_out["recording_level"]["analysis_label"]) == {"VEH", "DRG"}
    pheno = build_phenotype_matrix(recs, evs, uf, label_column="condition")
    assert set(pheno.recording_level["analysis_label"]) == {"VEH", "DRG"}

    # 2) [P1-2] apply_cosine_tapered_blanking never drops shared_periods on local_periods_by_col keys
    tr = np.ones((100, 3), dtype=np.float32) * 5.0
    blanked = apply_cosine_tapered_blanking(
        tr,
        0,
        shared_periods=np.asarray([[10, 20]], dtype=np.int64),
        local_periods_by_col={
            0: np.asarray([[50, 60]], dtype=np.int64),
            1: np.empty((0, 2), dtype=np.int64),
        },
        taper_frames=0,
    )
    assert np.all(blanked[10:20, :] == 0.0)
    assert np.all(blanked[50:60, 0] == 0.0)
    assert np.all(blanked[50:60, 1:] == 5.0)

    # 3) [P1-3] Multi-recording compute_sttc_edges keys inferred unit channels by (recording_id, unit_id)
    ev2 = pd.DataFrame(
        [
            {"recording_id": "recA", "event_id": "e1", "condition": "BASE", "start_s": 0.0, "stop_s": 10.0},
            {"recording_id": "recB", "event_id": "e1", "condition": "BASE", "start_s": 0.0, "stop_s": 10.0},
        ]
    )
    ts = np.arange(0.5, 9.5, 0.25)
    sp2 = pd.DataFrame(
        {
            "recording_id": ["recA"] * (2 * len(ts)) + ["recB"] * (2 * len(ts)),
            "unit_id": (["0"] * len(ts) + ["1"] * len(ts)) * 2,
            "main_channel_id": ["10"] * len(ts) + ["11"] * len(ts) + ["500"] * len(ts) + ["501"] * len(ts),
            "time_s": np.concatenate([ts, ts, ts, ts]),
        }
    )
    bad2 = pd.DataFrame([{"recording_id": "recB", "channel_id": "500", "start_s": 0.0, "stop_s": 10.0}])
    edges2 = compute_sttc_edges(
        sp2,
        ev2,
        {"sttc_dt_s": 0.05, "sttc_min_spikes": 5, "sttc_min_spikes_per_event": 5, "sttc_min_spikes_total": 5},
        node_column="unit_id",
        bad_intervals=bad2,
    )
    rec_b_edge = edges2.loc[edges2["recording_id"] == "recB"].iloc[0]
    assert bool(rec_b_edge["estimable"]) is False  # recB unit 0 sits on masked channel 500!

    # 4) [P1-6] Unclipped artifact padding clamps against adjacent exempt_spans AND honors blank_before_ms
    p_train = pd.DataFrame(
        [
            {"recording_id": "r1", "pulse_time_s": 1.0, "blank_before_ms": 5.0, "blank_after_ms": 5.0},
            {"recording_id": "r1", "pulse_time_s": 1.1, "blank_before_ms": 5.0, "blank_after_ms": 5.0},
        ]
    )
    cand_mid = pd.DataFrame([{"start_s": 1.04, "stop_s": 1.05, "reason": "saturation", "source": "scan"}])
    bad_mid, _ = build_bad_intervals_from_candidates(
        cand_mid,
        recording_id="r1",
        duration_s=10.0,
        config={
            "hard_mask_candidate_reasons": ["saturation"],
            "pad_before_s": 0.1,
            "pad_after_s": 0.1,
            "merge_gap_s": 0.5,
            "include_condition_transitions": False,
        },
        pulses=p_train,
    )
    assert len(bad_mid) == 1
    assert float(bad_mid.iloc[0]["start_s"]) >= 1.005
    assert float(bad_mid.iloc[0]["stop_s"]) <= 1.095

    # 5) [P1-1, P1-9, P2-3, P2-4, P2-5, P2-7] PAC NaN, well=0, curate_quality_metrics, aliases, train_specs NaN, unsorted spikes
    prof = phase_binned_amplitude(np.array([0.0, np.nan]), np.array([2.0, np.nan]), n_bins=4)
    assert np.count_nonzero(np.isfinite(prof)) == 1
    assert extract_well_rec({"well": 0, "rec": 0}) == ("well000", "rec0000")
    assert "HIGH_K" in _tokenize_with_aliases("VEH_10_HIGH_K_20", {"VEH": "VEH", "HIGH_K": "HIGH_K"})
    assert "D-APV" in _tokenize_with_aliases("VEH_10_D-APV_20", {"VEH": "VEH", "D-APV": "D-APV"})
    expanded = expand_pulse_train_specs(
        pd.DataFrame([{"recording_id": "r1", "train_id": np.nan, "stim_type": np.nan, "start_s": 1.0, "n_pulses": 1}])
    )
    assert expanded.iloc[0]["train_id"] == "train_001" and expanded.iloc[0]["stim_type"] == "electrical"
    qm = pd.DataFrame(
        [
            {"recording_id": "r1", "unit_id": "u1", "quality_tier": "SUA_strict", "passes_sua_strict": True, "passes_sua_lenient": True},
            {"recording_id": "r1", "unit_id": "u2", "quality_tier": "SUA_strict", "passes_sua_strict": True, "passes_sua_lenient": True},
        ]
    )
    dec = pd.DataFrame(
        [
            {"unit_key": unit_key("r1", "u1"), "recording_id": "r1", "unit_id": "u1", "manual_decision": DECISION_DELETE, "decision_reason": "noise", "reviewer": "qa", "reviewed_at_utc": "2026-01-01T00:00:00Z"},
            {"unit_key": unit_key("r1", "u2"), "recording_id": "r1", "unit_id": "u2", "manual_decision": DECISION_PASS, "decision_reason": "ok", "reviewer": "qa", "reviewed_at_utc": "2026-01-01T00:00:00Z"},
        ]
    )
    cur = curate_quality_metrics(qm, dec).set_index("unit_id")
    assert bool(cur.loc["u1", "passes_sua_strict"]) is False and bool(cur.loc["u1", "passes_sua_lenient"]) is False
    assert bool(cur.loc["u2", "passes_sua_strict"]) is True

    class _UnsortedSorting:
        sampling_frequency = 1000.0
        unit_ids = ["u1"]

        def get_unit_spike_train(self, unit_id, segment_index=0):
            return np.asarray([500, 100, 900, 300, 700, 1100], dtype=np.int64)

        def get_num_samples(self, segment_index=0):
            return 2000

    feats_u, _ = unit_condition_features(
        _UnsortedSorting(),
        pd.DataFrame([{"recording_id": "r1", "event_id": "e1", "condition": "BASE", "start_s": 0.0, "stop_s": 2.0}]),
        {"burst_isi_s": 0.05, "min_spikes_for_isi": 3},
        recording_id="r1",
    )
    assert float(feats_u.iloc[0]["isi_median_s"]) == pytest.approx(0.2)
    assert float(feats_u.iloc[0]["burst_isi_fraction"]) == pytest.approx(0.0)


def test_round5_downstream_small_scale_recipes_and_cli_contracts(tmp_path: Path) -> None:
    """Round 5 regressions: operand-scaled DiD zero_tol, small-scale permutation/Hedges g, ChallengeKinetics beyond-recording, per-event Evoked blanking."""
    from maxone_mea.downstream.baseline import BaselineAnchor
    from maxone_mea.downstream.evoked import ChallengeKineticsExtractor, EvokedResponseExtractor
    from maxone_mea.downstream.exposure import ExposureClock
    from maxone_mea.downstream.inference import (
        SubjectInferenceEngine,
        _hedges_g,
        _stratified_partially_paired_permutation_p,
    )
    from maxone_mea.recipes.standard_recipes import _events_with_phase

    # 1) [P1-1] Paired DiD exact null with IEEE-754 (0.1+0.2+0.3)/3 rounding noise -> p=1.0 all_zero_ties (NOT false p=0.0078!)
    recs_did = pd.DataFrame(
        [
            {"recording_id": f"r{i}_{arm}", "subject_id": f"s{i}", "experimental_unit_id": f"r{i}_{arm}", "group": "WT", "treatment_arm": arm}
            for i in range(8)
            for arm in ("Vehicle", "Drug")
        ]
    )
    eng_did = SubjectInferenceEngine(recs_did, inference_unit="subject", minimum_n_for_test=4)
    did_rows = []
    for i in range(8):
        did_rows.extend(
            [
                {"inference_unit_id": f"s{i}", "inference_unit_type": "subject", "group": "WT", "treatment_arm": "Vehicle", "analysis_label": "pre", "metric": (0.1 + 0.2 + 0.3) / 3.0},
                {"inference_unit_id": f"s{i}", "inference_unit_type": "subject", "group": "WT", "treatment_arm": "Vehicle", "analysis_label": "post", "metric": 0.2},
                {"inference_unit_id": f"s{i}", "inference_unit_type": "subject", "group": "WT", "treatment_arm": "Drug", "analysis_label": "pre", "metric": 0.2},
                {"inference_unit_id": f"s{i}", "inference_unit_type": "subject", "group": "WT", "treatment_arm": "Drug", "analysis_label": "post", "metric": 0.2},
            ]
        )
    did_res = eng_did.difference_in_differences(
        pd.DataFrame(did_rows), pre_label="pre", post_label="post", endpoints=("metric",)
    )
    assert float(did_res.iloc[0]["p_value"]) == pytest.approx(1.0)
    assert did_res.iloc[0]["test_status"] == "tested_wilcoxon_paired_did_all_zero_ties"

    # 2) [P1-6] Small-scale LFP V^2/Hz values (1e-10 vs 1e-9) are NOT collapsed to p=1.0 / g=0.0 by atol=1e-8
    p_small = _stratified_partially_paired_permutation_p(
        np.full(4, 1e-10), np.full(4, 1e-9), np.full(2, 1e-10), np.full(2, 1e-9), n_perm=1999, seed=7
    )
    assert p_small < 0.05
    assert np.isnan(_hedges_g(np.array([1e-10, 1e-10]), np.array([2e-10, 2e-10])))

    # 3) [P2-4, P2-5] Duplicate passthrough_recording_cols + numeric analysis_label + BaselineAnchor missing condition
    agg_dup = eng_did.aggregate_to_inference_units(
        pd.DataFrame(
            [
                {"recording_id": f"r{i}_Vehicle", "unit_id": "u1", "dose": d, "rate": float(d + 1)}
                for i in range(6)
                for d in (0, 10)
            ]
        ),
        label_column="dose",
        passthrough_recording_cols=("treatment_arm", "treatment_arm"),
    )
    pc_num = eng_did.paired_contrasts(agg_dup, [(0, 10)], endpoints=("rate",))
    assert int(pc_num.iloc[0]["n_pairs"]) == 6
    anc_nocond = BaselineAnchor.from_events(
        pd.DataFrame([{"recording_id": "r1", "event_id": "e1", "phase": "base", "start_s": 0.0, "stop_s": 30.0}]),
        explicit_baseline_phases=["base"],
    )
    assert len(anc_nocond.baseline_events) == 1

    # 4) [P2-2 & P2-3] ChallengeKineticsExtractor on beyond-recording challenge & EvokedResponseExtractor per-event blanking
    clk = ExposureClock("r1", 60.0)
    ev_chal = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
            {"recording_id": "r1", "event_id": "e2", "phase": "high-k", "condition": "High-K", "role": "challenge_depolarizing", "start_s": 70.0, "stop_s": 100.0},
        ]
    )
    _, ek_df, rk_df = ChallengeKineticsExtractor(clk, bin_s=10.0).extract({"u1": np.arange(1.0, 59.0, 0.5)}, ev_chal)
    assert len(ek_df) == 1 and len(rk_df) == 1 and np.isnan(float(ek_df.iloc[0]["peak_rate_hz"]))

    ev_two = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e1", "phase": "base_test", "condition": "ACSF", "start_s": 0.0, "stop_s": 30.0},
            {"recording_id": "r1", "event_id": "e2", "phase": "wide_opt", "condition": "OPTO", "start_s": 30.0, "stop_s": 60.0},
        ]
    )
    p_two = pd.DataFrame(
        [
            *[{"recording_id": "r1", "pulse_time_s": 5.0 + 2.0 * k, "blank_before_ms": 0.2, "blank_after_ms": 1.5} for k in range(5)],
            *[{"recording_id": "r1", "pulse_time_s": 35.0 + 2.0 * k, "blank_before_ms": 0.2, "blank_after_ms": 10.0} for k in range(5)],
        ]
    )
    sp_two = {"u1": np.asarray([5.0 + 2.0 * k + 0.005 for k in range(5)])}
    _, met_two, _ = EvokedResponseExtractor("r1", 60.0).extract(sp_two, p_two, ev_two)
    m_e1 = met_two.loc[met_two["event_id"] == "e1"].iloc[0]
    assert np.isfinite(float(m_e1["direct_net_rate_hz"])) and float(m_e1["direct_net_rate_hz"]) > 0.0

    # 5) [P1-2] _events_with_phase fills missing phase column from condition
    ev_5col = pd.DataFrame([{"recording_id": "r1", "event_id": "e1", "start_s": 0.0, "stop_s": 60.0, "condition": "ACSF"}])
    assert list(_events_with_phase(ev_5col)["phase"]) == ["ACSF"]


def test_realdata_0812_pvn_dirty_filename_init_compile_baseline_settle_and_fast_h5_contracts(
    tmp_path: Path,
) -> None:
    """Real-data 0812 pvn battle-test regressions covering R1-R7, R9, R10, and R11."""
    import warnings

    import h5py
    import spikeinterface.core as si

    from maxone_mea.cli_human.excel_sheet import (
        compile_experiment_sheet,
        init_experiment_project,
        read_excel_workbook,
    )
    from maxone_mea.core.bundle import freeze_canonical_bundle, load_canonical_bundle
    from maxone_mea.downstream.baseline import BaselineAnchor
    from maxone_mea.downstream.exposure import ExposureClock
    from maxone_mea.downstream.validator import validate_custom_analysis_dir
    from maxone_mea.drift_audit import audit_recording_drift
    from maxone_mea.events import parse_filename_events
    from maxone_mea.paths import AUTOMATIC_METRICS_NAME, CURATED_METRICS_NAME, ProjectLayout
    from maxone_mea.recipes.standard_recipes import run_standard_recipe
    from maxone_mea.sorting import extract_spike_frames_by_unit
    from maxone_mea.stim_blanking import (
        _remap_wall_clock_times_to_stored,
        extract_maxwell_h5_pulses,
    )
    from maxone_mea.waveform_review import SOURCE_METRICS_HASH_COLUMN, metrics_file_sha256

    def _make_mini_maxwell_h5(path: Path, n_frames: int = 2000, fs: float = 20_000.0) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            base = "/data_store/data0000"
            handle.create_dataset("/version", data=np.array([b"20190530"]))
            handle.create_dataset("/mxw_version", data=np.array([b"2023.1"]))
            handle.create_dataset(f"{base}/groups/routed/raw", data=np.full((2, n_frames), 512, dtype=np.uint16))
            handle.create_dataset(f"{base}/groups/routed/channels", data=np.array([0, 1], dtype=np.int32))
            handle.create_dataset(f"{base}/groups/routed/frame_nos", data=np.arange(100, 100 + n_frames, dtype=np.int64))
            mapping_dt = np.dtype([("channel", "<i4"), ("electrode", "<i4"), ("x", "<f4"), ("y", "<f4")])
            handle.create_dataset(
                f"{base}/settings/mapping",
                data=np.array([(0, 0, 0.0, 0.0), (1, 1, 17.5, 0.0)], dtype=mapping_dt),
            )
            handle.create_dataset(f"{base}/settings/sampling", data=np.array([fs]))
            handle.create_dataset(f"{base}/settings/gain", data=np.array([512.0]))
            handle.create_dataset(f"{base}/settings/lsb", data=np.array([6.2e-6]))
            handle.create_dataset(f"{base}/settings/hpf", data=np.array([1.0]))
            handle.create_dataset("/assay/inputs/spike_only", data=np.array([b"false"]))
            ev_dt = np.dtype([("frameno", "<i8"), ("eventtype", "S16"), ("message", "S32")])
            handle.create_dataset(f"{base}/events", data=np.empty((0,), dtype=ev_dt))

    # [R1, R2, R9] Nested MaxLab assay folders + hidden .swlib internal H5s + O(1) pulse check
    raw_root = tmp_path / "0812 pvn"
    h5_35 = raw_root / "260812 000035 pvn 0_ACSF_15_100um ket_30_acsf_45_300um ket_60_acsf" / "data.raw.h5"
    h5_47 = raw_root / "260812 000047 pvn 0_ACSF_26_100nm semaglutide_56_acsf_87_500nm semaglut_117_acsfide" / "data.raw.h5"
    _make_mini_maxwell_h5(h5_35, n_frames=4960, fs=1.0)  # 4960s (~82.7m) matching real 000035
    _make_mini_maxwell_h5(h5_47, n_frames=8654, fs=1.0)  # 8654s (~144.2m) matching real 000047
    # Add realistic MaxLab Live internal .swlib H5 noise that must be ignored with 0 warnings
    swlib_h5 = h5_35.parent / "analysis" / "ActivityAnalysis_v1" / "0001" / ".swlib" / "internal_metrics.h5"
    swlib_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(swlib_h5, "w") as sw:
        sw.create_dataset("dummy", data=np.array([1, 2, 3]))

    proj_dir = tmp_path / "human_proj"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        init_res = init_experiment_project(raw_root, proj_dir, protocol_template="dose-response", overwrite=True)
    assert len(caught) == 0, f"Unexpected warnings from .swlib H5s: {[str(w.message) for w in caught]}"
    wb = read_excel_workbook(init_res["sheet_path"])
    assert wb["Recordings"]["recording_id"].tolist() == ["260812_000035_pvn", "260812_000047_pvn"]
    assert len(wb["Phases"]) == 10
    comp = compile_experiment_sheet(init_res["sheet_path"], proj_dir / "derivatives" / "metadata")
    assert comp["n_recordings"] == 2 and comp["n_events"] == 10
    # R9: O(1) pulse extraction & no-drop wall-clock remap
    assert extract_maxwell_h5_pulses(h5_35).empty
    t_in = np.array([10.0, 20.0])
    t_out, did_remap = _remap_wall_clock_times_to_stored(t_in, h5_35)
    assert did_remap is False and np.array_equal(t_out, t_in)

    # [R3] Dirty folder-name parsing with leading 0, inline nM/uM doses, and 'acsfide' typo recovery
    ev_cfg = {
        "filename_semantics": "initial_condition_transition_minutes",
        "condition_aliases": {"ACSF": "ACSF", "KET": "KET", "SEMAGLUTIDE": "SEMA", "SEMAGLUT": "SEMA"},
        "condition_concentrations_nM": {"KET": 100000.0, "SEMA": 100.0},
    }
    ev_47, w_47 = parse_filename_events(h5_47, 8654.3, ev_cfg)
    assert len(ev_47) == 5
    assert sorted(ev_47["concentration_nM"].dropna().tolist()) == [100.0, 500.0]
    assert any("acsfide" in w.lower() for w in w_47)

    # [R4] Adaptive long-recording budget in drift_audit for duration > 600s
    rng = np.random.default_rng(123)
    fs_dr = 1000.0
    rec_long = si.NumpyRecording(
        [rng.normal(0.0, 1.0, size=(int(900.0 * fs_dr), 2)).astype(np.float32)],
        sampling_frequency=fs_dr,
        channel_ids=["0", "1"],
    )
    rec_long.set_channel_locations(np.column_stack([np.arange(2, dtype=float) * 20.0, np.zeros(2)]))
    dr_df, dr_sum = audit_recording_drift(
        rec_long,
        events=pd.DataFrame(
            [{"recording_id": "r_long", "event_id": "e1", "condition": "ACSF", "phase": "baseline", "start_s": 0.0, "stop_s": 900.0}]
        ),
        config={
            "window_s": 60.0,
            "sample_s_per_window": 10.0,
            "max_audit_windows": 10,
            "max_total_sampled_seconds": 6.0,
            "freq_min_hz": 50.0,
            "freq_max_hz": 400.0,
        },
        recording_id="r_long",
    )
    assert len(dr_df) <= 10 and int(dr_sum["n_total_windows"]) <= 10

    # [R5] BaselineAnchor explicit condition ('ACSF') excludes settle & post-drug washout rows
    ev_multi = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "settle_01", "phase": "pre_baseline_settle", "condition": "ACSF", "role": "settle", "start_s": 0.0, "stop_s": 60.0},
            {"recording_id": "r1", "event_id": "baseline_01", "phase": "baseline_ACSF", "condition": "ACSF", "role": "baseline", "start_s": 60.0, "stop_s": 120.0},
            {"recording_id": "r1", "event_id": "drug_01", "phase": "drug_KET100uM", "condition": "KET", "role": "drug", "concentration_nM": 100000.0, "start_s": 120.0, "stop_s": 180.0},
            {"recording_id": "r1", "event_id": "washout_01", "phase": "washout_after_KET100uM", "condition": "ACSF", "role": "washout", "start_s": 180.0, "stop_s": 240.0},
            {"recording_id": "r1", "event_id": "drug_02", "phase": "drug_KET300uM", "condition": "KET", "role": "drug", "concentration_nM": 300000.0, "start_s": 240.0, "stop_s": 300.0},
            {"recording_id": "r1", "event_id": "washout_02", "phase": "washout_after_KET300uM", "condition": "ACSF", "role": "washout", "start_s": 300.0, "stop_s": 360.0},
        ]
    )
    anc_acsf = BaselineAnchor.from_events(ev_multi, explicit_baseline_phases=("ACSF",))
    assert sorted(set(anc_acsf.baseline_events["event_id"])) == ["baseline_01"]

    # [R6] ExposureClock shared bad-table caching & searchsorted parity with local channel bad intervals
    bad_mix = pd.DataFrame(
        [
            {"recording_id": "r1", "channel_id": None, "start_s": 70.0, "stop_s": 80.0, "reason": "global_art"},
            {"recording_id": "r1", "channel_id": "1", "start_s": 130.0, "stop_s": 140.0, "reason": "local_ch1"},
        ]
    )
    clk = ExposureClock("r1", 360.0, bad_intervals=bad_mix, retained_channel_ids=("0", "1"))
    sp_trains = {
        "u0": np.arange(0.5, 360.0, 1.0),
        "u1": np.arange(0.5, 360.0, 1.0),
    }
    meas = clk.measure_spike_trains(sp_trains, ev_multi, entity_channels={"u0": "0", "u1": "1"})
    row_u0_d1 = meas.loc[(meas["unit_id"] == "u0") & (meas["event_id"] == "drug_01")].iloc[0]
    row_u1_d1 = meas.loc[(meas["unit_id"] == "u1") & (meas["event_id"] == "drug_01")].iloc[0]
    assert float(row_u0_d1["valid_duration_s"]) == pytest.approx(60.0) and int(row_u0_d1["n_spikes"]) == 60
    assert float(row_u1_d1["valid_duration_s"]) == pytest.approx(50.0) and int(row_u1_d1["n_spikes"]) == 50

    # [R7, R10, R11] Settle exclusion in standard recipes + single-pass spike vector extraction + fast validator
    deriv = tmp_path / "deriv_r7_r11"
    (deriv / "metadata").mkdir(parents=True)
    pd.DataFrame(
        [{"recording_id": "r1", "recording_path": "/arch/r1.h5", "experimental_unit_id": "s1", "subject_id": "s1", "group": "WT"}]
    ).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    ev_multi.to_csv(deriv / "metadata" / "events.csv", index=False)
    lay = ProjectLayout(deriv, "r1", "kilosort4")
    for folder in (lay.qc, lay.artifacts, lay.sua, lay.sorting):
        folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [{"channel_id": "0", "x_um": 0.0, "y_um": 0.0, "is_good": True}, {"channel_id": "1", "x_um": 50.0, "y_um": 0.0, "is_good": True}]
    ).to_parquet(lay.artifacts / "channel_qc_effective.parquet", index=False)
    bad_mix.to_parquet(lay.artifacts / "bad_intervals.parquet", index=False)
    (lay.artifacts / "artifact_scan_summary.json").write_text(
        json.dumps({"n_bad_intervals": 2, "full_recording_scanned": True}) + "\n", encoding="utf-8"
    )
    fs_s = 1000.0
    # Decreasing firing rate: baseline 4 Hz -> KET100 2 Hz -> wash 3 Hz -> KET300 1 Hz -> wash 2 Hz
    frames_u0 = np.concatenate(
        [
            np.arange(0, 60_000, 250),
            np.arange(60_000, 120_000, 250),
            np.arange(120_000, 180_000, 500),
            np.arange(180_000, 240_000, 333),
            np.arange(240_000, 300_000, 1000),
            np.arange(300_000, 360_000, 500),
        ]
    ).astype(np.int64)
    frames_u1 = (frames_u0 + 10).astype(np.int64)
    sorting_obj = si.NumpySorting.from_unit_dict({"u0": frames_u0, "u1": frames_u1}, sampling_frequency=fs_s)
    # R11: single-pass extract_spike_frames_by_unit matches per-unit get_unit_spike_train exactly
    fast_frames = extract_spike_frames_by_unit(sorting_obj, wanted_unit_ids=["u0", "u1"])
    np.testing.assert_array_equal(fast_frames["u0"], np.sort(frames_u0))
    np.testing.assert_array_equal(fast_frames["u1"], np.sort(frames_u1))
    sorting_obj.save(folder=lay.sorting / "sorting", overwrite=True)
    (lay.sorting / "sorting_summary.json").write_text(
        json.dumps({"recording_id": "r1", "duration_s": 360.0, "sampling_rate_hz": fs_s, "n_units": 2}) + "\n",
        encoding="utf-8",
    )
    qm_auto = pd.DataFrame(
        [
            {"recording_id": "r1", "unit_id": "u0", "main_channel_id": "0", "quality_tier": "SUA_strict", "passes_sua_strict": True, "total_duration_s": 360.0, "num_spikes": len(frames_u0)},
            {"recording_id": "r1", "unit_id": "u1", "main_channel_id": "1", "quality_tier": "SUA_strict", "passes_sua_strict": True, "total_duration_s": 360.0, "num_spikes": len(frames_u1)},
        ]
    )
    auto_p = lay.sua / AUTOMATIC_METRICS_NAME
    qm_auto.to_parquet(auto_p, index=False)
    qm_cur = qm_auto.copy()
    qm_cur[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(auto_p)
    qm_cur.to_parquet(lay.sua / CURATED_METRICS_NAME, index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4")

    # R7: dose-response & washin-washout(detrend=True) both exclude pre_baseline_settle
    out_dr = deriv / "recipes" / "dose-response"
    run_standard_recipe(deriv, "dose-response", output_dir=out_dr)
    ok_dr, iss_dr = validate_custom_analysis_dir(out_dr, deriv)
    assert ok_dr, f"dose-response failed validator: {iss_dr}"
    trend = pd.read_parquet(out_dr / "subject_monotonic_trend.parquet")
    assert int(trend["n_dose_levels"].iloc[0]) == 3

    out_ww = deriv / "recipes" / "washin-washout"
    run_standard_recipe(deriv, "washin-washout", output_dir=out_ww, detrend=True)
    ok_ww, iss_ww = validate_custom_analysis_dir(out_ww, deriv)
    assert ok_ww, f"washin-washout(detrend=True) failed validator: {iss_ww}"
    ww_ctr = pd.read_parquet(out_ww / "paired_contrast_statistics.parquet")
    assert not (ww_ctr["reference"] == "pre_baseline_settle").any()

    # R10: cached sliding valid_duration check still catches a corrupted unit-level window duration
    b_loaded = load_canonical_bundle(deriv, verify_hashes=True)
    assert sorted(b_loaded.unit_spike_trains("r1").keys()) == ["u0", "u1"]
    sw_dir = deriv / "custom_analysis" / "bad_sw_dur"
    sw_dir.mkdir(parents=True)
    from maxone_mea.intervals import total_interval_duration

    sw_rows = []
    for ev_r in ev_multi.itertuples(index=False):
        for uid, ch in (("u0", "0"), ("u1", "1")):
            vd = total_interval_duration(clk.clean_spans_for_channel(float(ev_r.start_s), float(ev_r.stop_s), ch))
            sw_rows.append(
                {
                    "recording_id": "r1",
                    "unit_id": uid,
                    "window_id": f"w_{ev_r.event_id}",
                    "parent_event_id": str(ev_r.event_id),
                    "start_s": float(ev_r.start_s),
                    "stop_s": float(ev_r.stop_s),
                    "valid_duration_s": vd,
                    "n_spikes": int(round(vd)),
                    "firing_rate_hz": 1.0,
                }
            )
    sw_df = pd.DataFrame(sw_rows)
    # Corrupt ONLY u1's drug_01 duration to unmasked 60.0 (true local-masked duration is 50.0)
    sw_df.loc[(sw_df["unit_id"] == "u1") & (sw_df["parent_event_id"] == "drug_01"), "valid_duration_s"] = 999.0
    sw_df.loc[(sw_df["unit_id"] == "u1") & (sw_df["parent_event_id"] == "drug_01"), "firing_rate_hz"] = 50.0 / 999.0
    sw_df.to_parquet(sw_dir / "unit_sliding_windows.parquet", index=False)
    from maxone_mea.provenance import write_run_manifest

    write_run_manifest(
        sw_dir / "run_manifest.json",
        command="test:sw",
        inputs=[deriv / "bundle_lock.json"],
        config={},
        extra={"declared_windows_by_recording": {"r1": [f"w_{e}" for e in ev_multi["event_id"]]}},
    )
    ok_sw, iss_sw = validate_custom_analysis_dir(sw_dir, deriv)
    assert not ok_sw and any(i["code"] == "UNMASKED_VALID_DURATION_DENOMINATOR" for i in iss_sw)





