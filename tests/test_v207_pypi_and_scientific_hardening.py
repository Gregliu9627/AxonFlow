"""v2.0.7 PyPI packaging, security hardening, and scientific accuracy regressions."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import axonflow
import axonflow_mea
import maxone_mea
import numpy as np
import pandas as pd
import pytest
import yaml
from maxone_mea.bundled_workflows import (
    analyze_sua_detailed,
    analyze_sua_functional_coupling,
)
from maxone_mea.celltypes import (
    _canonical_waveform,
    _raw_compartment_and_propagation_features,
    waveform_eligible_mask,
)
from maxone_mea.cli import app as cli_app
from maxone_mea.cli_human.excel_sheet import (
    _assert_no_uncached_formulas_xml,
    parse_flexible_time_spec,
)
from maxone_mea.downstream import (
    ExposureClock,
    bundle_lock_path,
    classify_semantic_stage,
    freeze_canonical_bundle,
)
from maxone_mea.downstream.validator import validate_custom_analysis_dir
from maxone_mea.paths import AUTOMATIC_METRICS_NAME, CURATED_METRICS_NAME, ProjectLayout
from maxone_mea.provenance import write_run_manifest
from maxone_mea.signatures import build_phenotype_matrix, fit_disease_signature
from maxone_mea.waveform_review import SOURCE_METRICS_HASH_COLUMN, metrics_file_sha256
from typer.testing import CliRunner


def test_v207_alias_single_instance_identity_and_version() -> None:
    """axonflow, axonflow_mea, and maxone_mea share one exact module instance per submodule."""
    assert maxone_mea.__version__ == "2.0.7"
    assert axonflow.__version__ == "2.0.7"
    assert axonflow_mea.__version__ == "2.0.7"

    m_bundle = importlib.import_module("maxone_mea.core.bundle")
    a_bundle = importlib.import_module("axonflow.core.bundle")
    am_bundle = importlib.import_module("axonflow_mea.core.bundle")
    assert a_bundle is m_bundle
    assert am_bundle is m_bundle
    assert a_bundle.CanonicalMEABundle is m_bundle.CanonicalMEABundle
    assert am_bundle.CanonicalMEABundle is m_bundle.CanonicalMEABundle

    m_val = importlib.import_module("maxone_mea.downstream.validator")
    a_val = importlib.import_module("axonflow.downstream.validator")
    am_val = importlib.import_module("axonflow_mea.downstream.validator")
    assert a_val is m_val
    assert am_val is m_val


def test_v207_cli_lfp_cache_folder_traversal_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unsafe lfp.cache_processed_recording.folder_name is rejected before rmtree/save."""
    import maxone_mea.cli as cli_mod
    import spikeinterface as si

    rec_h5 = tmp_path / "rec1.raw.h5"
    rec_h5.write_bytes(b"stub")
    ev_csv = tmp_path / "events.csv"
    pd.DataFrame(
        [
            {
                "recording_id": "rec1",
                "event_id": "e1",
                "phase": "baseline",
                "condition": "ACSF",
                "role": "baseline",
                "start_s": 0.0,
                "stop_s": 10.0,
            }
        ]
    ).to_csv(ev_csv, index=False)

    victim_dir = tmp_path / "escape"
    victim_dir.mkdir()
    sentinel = victim_dir / "keep.txt"
    sentinel.write_text("do_not_delete", encoding="utf-8")

    stub_rec = si.generate_recording(
        num_channels=4, sampling_frequency=1000.0, durations=[10.0], seed=0
    )
    monkeypatch.setattr(
        cli_mod,
        "_inspect_lfp_eligibility_inputs",
        lambda *_a, **_k: (1.0, False, True),
    )
    monkeypatch.setattr(cli_mod, "build_lfp_recording", lambda *_a, **_k: stub_rec)

    runner = CliRunner()
    for bad_folder in ("../escape", "/tmp/escape"):
        cfg_path = tmp_path / f"cfg_{abs(hash(bad_folder))}.yaml"
        cfg_path.write_text(
            yaml.safe_dump(
                {
                    "lfp": {
                        "enforce_eligibility": True,
                        "cache_processed_recording": {
                            "enabled": True,
                            "folder_name": bad_folder,
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        out_dir = tmp_path / "lfp_out"
        res = runner.invoke(
            cli_app,
            [
                "lfp",
                "--recording",
                str(rec_h5),
                "--recording-id",
                "rec1",
                "--events",
                str(ev_csv),
                "--output-dir",
                str(out_dir),
                "--config",
                str(cfg_path),
            ],
        )
        assert res.exit_code != 0
        assert isinstance(res.exception, ValueError)
        assert sentinel.is_file()


def test_v207_exposure_clock_multirec_windows_and_per_channel_estimable() -> None:
    """Multi-recording windows filter cleanly and channel-local masks isolate estimability."""
    bad = pd.DataFrame(
        [
            {
                "recording_id": "rec_1",
                "channel_id": "0",
                "start_s": 0.0,
                "stop_s": 55.0,
                "reason": "saturation",
            }
        ]
    )
    clock = ExposureClock(
        "rec_1",
        120.0,
        bad_intervals=bad,
        retained_channel_ids=("0", "1"),
    )
    multi_events = pd.DataFrame(
        [
            {"recording_id": "rec_1", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "start_s": 0.0, "stop_s": 60.0, "min_valid_fraction": 0.5},
            {"recording_id": "rec_1", "event_id": "e2", "phase": "drug", "condition": "DRG", "start_s": 60.0, "stop_s": 120.0, "min_valid_fraction": 0.5},
            {"recording_id": "rec_2", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "start_s": 0.0, "stop_s": 60.0, "min_valid_fraction": 0.5},
            {"recording_id": "rec_2", "event_id": "e2", "phase": "drug", "condition": "DRG", "start_s": 60.0, "stop_s": 120.0, "min_valid_fraction": 0.5},
        ]
    )
    trains = {
        "u0": np.arange(1.0, 120.0, 0.5),
        "u1": np.arange(1.0, 120.0, 0.5),
    }
    out = clock.measure_spike_trains(
        trains,
        multi_events,
        entity_channels={"u0": "0", "u1": "1"},
    )
    assert len(out) == 4
    assert set(out["recording_id"].astype(str)) == {"rec_1"}

    u0_e1 = out.loc[(out["unit_id"] == "u0") & (out["event_id"] == "e1")].iloc[0]
    u1_e1 = out.loc[(out["unit_id"] == "u1") & (out["event_id"] == "e1")].iloc[0]
    assert u0_e1["valid_duration_s"] == pytest.approx(5.0)
    assert np.isnan(u0_e1["firing_rate_hz"])
    assert u1_e1["valid_duration_s"] == pytest.approx(60.0)
    assert np.isfinite(u1_e1["firing_rate_hz"]) and u1_e1["firing_rate_hz"] > 1.5


def test_v207_signatures_split_subject_treatment_arm_and_oof_geometry() -> None:
    """build_phenotype_matrix preserves treatment_arm and fit_disease_signature handles split subjects."""
    rng = np.random.default_rng(202607)
    rec_rows = []
    ev_rows = []
    uf_rows = []
    for grp, base_mu, drug_mu in (("Sham", 2.0, 2.1), ("SNI", 8.0, 2.4)):
        for s_idx in range(1, 7):
            subj = f"{grp}_{s_idx}"
            for arm in ("Vehicle", "Ketamine"):
                rid = f"{subj}_{arm}"
                rec_rows.append(
                    {
                        "recording_id": rid,
                        "recording_path": f"/arch/{rid}.h5",
                        "experimental_unit_id": rid,
                        "subject_id": subj,
                        "group": grp,
                        "treatment_arm": arm,
                    }
                )
                ev_rows.extend(
                    [
                        {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                        {"recording_id": rid, "event_id": "e2", "phase": "drug", "condition": arm, "role": "drug", "start_s": 60.0, "stop_s": 120.0},
                    ]
                )
                for u_i in range(3):
                    r_b = max(0.2, base_mu + float(rng.normal(0.0, 0.3)))
                    r_d = max(
                        0.2,
                        (drug_mu if arm == "Ketamine" else base_mu) + float(rng.normal(0.0, 0.3)),
                    )
                    for ev_id, rate in (("e1", r_b), ("e2", r_d)):
                        uf_rows.append(
                            {
                                "recording_id": rid,
                                "event_id": ev_id,
                                "unit_id": f"u{u_i}",
                                "valid_duration_s": 60.0,
                                "n_spikes": int(round(rate * 60.0)),
                                "firing_rate_hz": rate,
                                "burst_rate_per_min": rate * 0.8,
                                "isi_cv": 0.6 if grp == "Sham" else 1.4,
                            }
                        )

    rec_df = pd.DataFrame(rec_rows)
    ev_df = pd.DataFrame(ev_rows)
    uf_df = pd.DataFrame(uf_rows)

    pheno = build_phenotype_matrix(rec_df, ev_df, uf_df)
    assert "treatment_arm" in pheno.inference_unit_level.columns
    assert set(pheno.inference_unit_level["treatment_arm"].astype(str)) == {"Vehicle", "Ketamine"}

    plan = {
        "healthy_group": "Sham",
        "disease_group": "SNI",
        "baseline_label": "baseline",
        "interventions": [{"label": "drug", "name": "Drug", "reference_signature": True}],
    }
    sig = fit_disease_signature(
        pheno.inference_unit_level,
        pheno.feature_catalog,
        plan,
        config={
            "minimum_training_units_per_group": 6,
            "outer_cv_folds": 3,
            "inner_cv_folds": 2,
            "c_grid": [1.0],
            "l1_ratios": [0.5],
            "permutation_repeats": 0,
            "auc_bootstrap_repeats": 10,
        },
    )
    roc_auc = float(sig.model_performance.loc[0, "roc_auc"])
    assert np.isfinite(roc_auc) and roc_auc > 0.85
    base_scored = sig.sample_scores.loc[sig.sample_scores["analysis_label"] == "baseline"]
    assert base_scored["off_axis_distance"].notna().all()


def test_v207_validator_positive_and_negative_controls(tmp_path: Path) -> None:
    """Verify public classify_semantic_stage export and v2.0.7 validator positive/negative gates."""
    assert classify_semantic_stage("", "drug_washin", "KET") == "treatment"
    assert classify_semantic_stage("washout", "post_wash", "ACSF") == "washout"

    deriv = tmp_path / "deriv"
    (deriv / "metadata").mkdir(parents=True)
    rec_rows = []
    ev_rows = []
    for grp in ("Sham", "SNI"):
        for idx in range(1, 5):
            rid = f"{grp.lower()}_{idx}"
            rec_rows.append(
                {
                    "recording_id": rid,
                    "recording_path": f"/arch/{rid}.h5",
                    "experimental_unit_id": rid,
                    "subject_id": rid,
                    "group": grp,
                }
            )
            ev_rows.extend(
                [
                    {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                    {"recording_id": rid, "event_id": "e2", "phase": "high_k", "condition": "KCl", "role": "challenge_depolarizing", "start_s": 60.0, "stop_s": 120.0},
                ]
            )
            lay = ProjectLayout(deriv, rid, "kilosort4")
            for folder in (lay.qc, lay.artifacts, lay.sua, lay.features):
                folder.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([{"channel_id": "0", "x_um": 0.0, "y_um": 0.0, "is_good": True}]).to_parquet(
                lay.artifacts / "channel_qc_effective.parquet", index=False
            )
            pd.DataFrame(columns=["recording_id", "channel_id", "start_s", "stop_s", "reason", "source"]).to_parquet(
                lay.artifacts / "bad_intervals.parquet", index=False
            )
            (lay.artifacts / "artifact_scan_summary.json").write_text(
                json.dumps({"n_bad_intervals": 0, "full_recording_scanned": True}) + "\n", encoding="utf-8"
            )
            auto_df = pd.DataFrame(
                [
                    {
                        "recording_id": rid,
                        "unit_id": "u1",
                        "extremum_channel_id": "0",
                        "quality_tier": "SUA_strict",
                        "total_duration_s": 120.0,
                        "num_spikes": 20,
                    }
                ]
            )
            auto_p = lay.sua / AUTOMATIC_METRICS_NAME
            auto_df.to_parquet(auto_p, index=False)
            cur_df = auto_df.copy()
            cur_df[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(auto_p)
            cur_df.to_parquet(lay.sua / CURATED_METRICS_NAME, index=False)
            pd.DataFrame({"recording_id": rid, "unit_id": "u1", "time_s": np.linspace(1.0, 119.0, 20)}).to_parquet(
                lay.features / "sorted_unit_spikes.parquet", index=False
            )

    pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4")

    # Positive controls
    pos_dir = tmp_path / "val_pos"
    pos_dir.mkdir()
    pd.DataFrame(
        [
            {
                "endpoint": "firing_rate_hz",
                "group_first": "Sham",
                "group_second": "SNI",
                "n_first": 4,
                "n_second": 4,
                "n_pairs": 0,
                "p_value": 0.03,
            }
        ]
    ).to_parquet(pos_dir / "unpaired_two_group.parquet", index=False)
    pd.DataFrame(
        [{"endpoint": "firing_rate_hz", "n_subjects": 4, "n_obs": 12, "p_value": 0.02}]
    ).to_parquet(pos_dir / "lmm_repeated_measures.parquet", index=False)
    pd.DataFrame(
        [
            {"recording_id": r["recording_id"], "unit_id": "u1", "waveform_cluster": "W0", "posterior_probability": 0.97}
            for r in rec_rows
        ]
    ).to_parquet(pos_dir / "gmm_assignments.parquet", index=False)
    pd.DataFrame(
        [
            {"inference_unit_id": r["subject_id"], "group": r["group"], "analysis_label": "high_k", "peak_rate_hz": 12.0}
            for r in rec_rows
        ]
    ).to_parquet(pos_dir / "challenge_subject_kinetics.parquet", index=False)
    write_run_manifest(
        pos_dir / "run_manifest.json",
        command="custom:v207-pos",
        inputs=[bundle_lock_path(deriv)],
        config={"minimum_n_for_test": 4},
        extra={
            "expected_analysis_labels": ["baseline", "high_k"],
            "expected_table_analysis_labels": {"challenge_subject_kinetics": ["high_k"]},
        },
    )
    ok_pos, issues_pos = validate_custom_analysis_dir(pos_dir, deriv)
    assert ok_pos is True, f"Valid v2.0.7 positive controls failed: {issues_pos}"

    # Negative controls
    neg_dir = tmp_path / "val_neg"
    neg_dir.mkdir()
    pd.DataFrame(
        [{"source_unit_id": "u1", "target_unit_id": "u2", "n_subjects": 4, "causal_inhibitory_p": 0.001}]
    ).to_parquet(neg_dir / "pair_ccg_p.parquet", index=False)
    pd.DataFrame(
        [{"endpoint": "firing_rate_hz", "n_subjects": 2, "welch_p": 0.01}]
    ).to_parquet(neg_dir / "underpowered_welch.parquet", index=False)
    write_run_manifest(
        neg_dir / "run_manifest.json",
        command="custom:v207-neg",
        inputs=[bundle_lock_path(deriv)],
        config={"minimum_n_for_test": 4},
    )
    ok_neg, issues_neg = validate_custom_analysis_dir(neg_dir, deriv)
    codes_neg = {i["code"] for i in issues_neg}
    assert not ok_neg
    assert {"PSEUDOREPLICATION_VIOLATION", "UNDERPOWERED_PVALUE_REPORTED"} <= codes_neg


def test_v207_upstream_ccg_waveform_and_propagation_fixes() -> None:
    """Verify silenced CCG NaN guard, trough-first waveform polarity, and axonal velocity."""
    # 1) Completely silenced CCG (observed=0, expected=0) -> NaN, never +1.0 disinhibition
    zero_counts = np.zeros(len(analyze_sua_functional_coupling.EXT_LAG_CENTERS_S), dtype=int)
    m_zero = analyze_sua_functional_coupling.ccg_metrics(zero_counts)
    assert np.isnan(m_zero["causal_z"])
    assert np.isnan(m_zero["causal_log2_ratio"])
    assert np.isnan(m_zero["causal_inhibitory_p"])

    motif_df = pd.DataFrame(
        [
            {
                "source_unit_id": "u_inh",
                "target_unit_id": "u_tgt",
                "source_waveform_cluster": "W0",
                "is_disinhibition_motif_pair": True,
                "baseline_causal_expected": 30.0,
                "baseline_causal_z": -4.2,
                "baseline_anti_causal_z": 0.1,
                "baseline_half1_causal_log2_ratio": -1.0,
                "baseline_half2_causal_log2_ratio": -1.1,
                "baseline_causal_log2_ratio": -1.05,
                "baseline_causal_inhibitory_p": 0.0001,
                "baseline_causal_excitatory_p": 0.9999,
                "treatment_causal_expected": 0.0,
                "treatment_causal_log2_ratio": np.nan,
                "recovery_causal_log2_ratio": -0.9,
                "baseline_matched_causal_log2_ratio": -1.0,
                "treatment_matched_causal_log2_ratio": np.nan,
            }
        ]
    )
    classified = analyze_sua_functional_coupling.classify_edges(motif_df)
    assert np.isnan(classified.loc[0, "treatment_minus_baseline_coupling_log2"])
    assert bool(classified.loc[0, "exploratory_disinhibition_candidate"]) is False
    agg_empty = analyze_sua_functional_coupling.aggregate_motif_ccg(pd.DataFrame())
    summary_motif, _ = analyze_sua_functional_coupling.summarize_disinhibition_motif(classified, agg_empty)
    assert int(summary_motif.loc[0, "n_estimable_motif_pairs"]) == 0

    # 2) Somatic trough-first spike with taller positive rebound overshoot is NOT inverted
    t_idx = np.arange(60, dtype=float)
    somatic_overshoot = -10.0 * np.exp(-0.5 * ((t_idx - 20.0) / 1.5) ** 2) + 11.5 * np.exp(
        -0.5 * ((t_idx - 28.0) / 3.0) ** 2
    )
    _, _, _, was_inv = _canonical_waveform(somatic_overshoot)
    assert was_inv is False
    template_2d = np.column_stack([somatic_overshoot, 0.2 * somatic_overshoot])
    aligned, trough_amp, main_i = analyze_sua_detailed.canonical_aligned_waveform(template_2d)
    assert main_i == 0
    assert trough_amp == pytest.approx(10.0, abs=0.5)
    t_zero_idx = int(np.argmin(np.abs(analyze_sua_detailed.TARGET_TIME_MS)))
    assert aligned[t_zero_idx] == pytest.approx(-1.0, abs=0.05)
    assert float(np.nanmax(aligned[t_zero_idx:])) > 1.0

    # 3) Multi-electrode axonal conduction velocity (~1.0 m/s) & positive-first somatic exclusion
    fs = 20_000.0
    t_ms = np.arange(80, dtype=float) * 1000.0 / fs
    ch_locs = np.column_stack([np.arange(5, dtype=float) * 50.0, np.zeros(5, dtype=float)])
    prop_tpl = np.zeros((80, 5), dtype=float)
    for ch_i in range(5):
        delay_ms = 1.0 + ch_i * 0.05  # 50 um / 0.05 ms = 1000 um/ms = 1.0 m/s
        prop_tpl[:, ch_i] = -100.0 * (0.9**ch_i) * np.exp(-0.5 * ((t_ms - delay_ms) / 0.12) ** 2)
    comp = _raw_compartment_and_propagation_features(
        prop_tpl, ch_locs, 0, fs, inverted=False, half_width_ms=0.25
    )
    assert comp["footprint_propagation_velocity_m_per_s"] == pytest.approx(1.0, rel=0.15)
    assert comp["footprint_propagation_r2"] > 0.95

    pos_tpl = np.zeros((80, 5), dtype=float)
    pos_tpl[:, 0] = 120.0 * np.exp(-0.5 * ((t_ms - 1.0) / 0.12) ** 2) - 40.0 * np.exp(
        -0.5 * ((t_ms - 1.4) / 0.20) ** 2
    )
    _, _, _, pos_inv = _canonical_waveform(pos_tpl[:, 0])
    assert pos_inv is True
    comp_pos = _raw_compartment_and_propagation_features(
        pos_tpl, ch_locs, 0, fs, inverted=pos_inv, half_width_ms=0.25
    )
    assert comp_pos["waveform_compartment_putative"] == "positive_dominant_capacitive_or_return"

    wf_tbl = pd.DataFrame(
        [
            {"unit_id": "u_soma", "quality_tier": "SUA_strict", "waveform_was_inverted": False},
            {"unit_id": "u_pos", "quality_tier": "SUA_strict", "waveform_was_inverted": True},
        ]
    )
    elig = waveform_eligible_mask(
        wf_tbl, {"exclude_positive_inverted_from_somatic_fit": True}
    )
    assert list(elig) == [True, False]


def test_v207_excel_negative_time_and_formula_error_rejection() -> None:
    """Reject negative/out-of-range MM:SS strings and Excel formula error cells."""
    for bad_time in ("-05:00", "10:99", "01:60:00", "01:02:60"):
        with pytest.raises(ValueError):
            parse_flexible_time_spec(bad_time)
    assert parse_flexible_time_spec("10:30") == pytest.approx(630.0)

    bad_xml = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        b'<sheetData><row r="2"><c r="B2" t="e"><f>1/0</f><v>#DIV/0!</v></c></row></sheetData>'
        b"</worksheet>"
    )
    with pytest.raises(ValueError, match="formula error"):
        _assert_no_uncached_formulas_xml("xl/worksheets/sheet1.xml", bad_xml)
