"""v2.0.3 acceptance & fault-injection tests for all 3 post-2.0.2 recheck findings."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import maxone_mea
from maxone_mea.cli_human.reports import build_methods_draft, generate_summary_report_html
from maxone_mea.downstream import (
    BaselineAnchor,
    detrend_rundown,
    freeze_canonical_bundle,
    load_canonical_bundle,
)
from maxone_mea.recipes import run_standard_recipe
import maxone_mea.recipes.standard_recipes as standard_recipes_mod

from test_v202_recheck_fixes import _write_archived_cohort


# --------------------------------------------------------------------------- #
# 1. Finding #1 (P1): Stage-Aware Vehicle Matching Guard Inside Core Primitive
# --------------------------------------------------------------------------- #
def test_detrend_rundown_vehicle_cohort_enforces_stage_matching_and_reports_unmatched() -> None:
    assert maxone_mea.__version__ == "2.0.8"
    events = pd.DataFrame(
        [
            {"recording_id": "v1", "event_id": "b1", "phase": "baseline", "role": "baseline", "start_s": 0.0, "stop_s": 30.0},
            {"recording_id": "v1", "event_id": "d1", "phase": "drug", "role": "drug", "start_s": 30.0, "stop_s": 60.0},
            {"recording_id": "v1", "event_id": "w1", "phase": "washout", "role": "washout", "start_s": 60.0, "stop_s": 90.0},
            {"recording_id": "d_rec", "event_id": "b1", "phase": "baseline", "role": "baseline", "start_s": 0.0, "stop_s": 30.0},
            {"recording_id": "d_rec", "event_id": "b2", "phase": "baseline", "role": "baseline", "start_s": 30.0, "stop_s": 60.0},
            {"recording_id": "d_rec", "event_id": "d1", "phase": "drug", "role": "drug", "start_s": 60.0, "stop_s": 90.0},
        ]
    )
    anchor = BaselineAnchor.from_events(events)

    # Deliberately collide sequential `time_bin_index == 2` across Vehicle's `drug` and Drug's `baseline`!
    veh_df = pd.DataFrame(
        [
            {"recording_id": "v1", "unit_id": "u1", "event_id": "b1", "pkpd_epoch": "baseline", "time_bin_index": 1, "start_s": 0.0, "stop_s": 30.0, "firing_rate_hz": 10.0},
            {"recording_id": "v1", "unit_id": "u1", "event_id": "d1", "pkpd_epoch": "drug", "time_bin_index": 2, "start_s": 30.0, "stop_s": 60.0, "firing_rate_hz": 8.0},
            {"recording_id": "v1", "unit_id": "u1", "event_id": "w1", "pkpd_epoch": "washout", "time_bin_index": 3, "start_s": 60.0, "stop_s": 90.0, "firing_rate_hz": 6.5},
        ]
    )
    drug_df = pd.DataFrame(
        [
            {"recording_id": "d_rec", "unit_id": "u1", "event_id": "b1", "pkpd_epoch": "baseline", "time_bin_index": 1, "start_s": 0.0, "stop_s": 30.0, "firing_rate_hz": 10.0},
            {"recording_id": "d_rec", "unit_id": "u1", "event_id": "b2", "pkpd_epoch": "baseline", "time_bin_index": 2, "start_s": 30.0, "stop_s": 60.0, "firing_rate_hz": 10.0},
            {"recording_id": "d_rec", "unit_id": "u1", "event_id": "d1", "pkpd_epoch": "drug", "time_bin_index": 3, "start_s": 60.0, "stop_s": 90.0, "firing_rate_hz": 8.0},
        ]
    )
    veh_norm = anchor.normalize_features(veh_df, value_columns=("firing_rate_hz",))
    drug_norm = anchor.normalize_features(drug_df, value_columns=("firing_rate_hz",))

    out = detrend_rundown(
        drug_norm,
        anchor,
        value_column="firing_rate_hz",
        method="vehicle_cohort_curve",
        vehicle_reference_table=veh_norm,
    ).set_index("event_id")

    # b1 matches baseline bin 1 (exact 0.0); b2 MUST NOT cross-match Vehicle's drug bin 2!
    assert out.loc["b1", "vehicle_match_status"] == "matched"
    assert out.loc["b1", "firing_rate_hz_vehicle_adjusted_log2fc"] == pytest.approx(0.0, abs=1e-6)
    assert out.loc["b2", "vehicle_match_status"] == "unmatched_no_vehicle_window_in_stage"
    assert np.isnan(out.loc["b2", "firing_rate_hz_vehicle_adjusted_log2fc"])
    # d1 (drug bin 3) MUST NOT cross-match Vehicle's washout bin 3!
    assert out.loc["d1", "vehicle_match_status"] == "unmatched_no_vehicle_window_in_stage"
    assert np.isnan(out.loc["d1", "firing_rate_hz_vehicle_adjusted_log2fc"])

    # v2.0.4: Even if two windows share the same (pkpd_epoch, time_bin_index), disagreeing
    # relative window spans (`epoch_rel_start_s`, `epoch_rel_stop_s`) MUST be rejected!
    veh_span = veh_norm.assign(
        epoch_rel_start_s=[-30.0, 0.0, 0.0],
        epoch_rel_stop_s=[0.0, 30.0, 30.0],
    )
    drug_span = drug_norm.assign(
        epoch_rel_start_s=[-15.0, -45.0, 0.0],  # b1 is 15s partial [-15, 0) vs Vehicle's 30s [-30, 0)!
        epoch_rel_stop_s=[0.0, -15.0, 30.0],
    )
    out_span = detrend_rundown(
        drug_span,
        anchor,
        value_column="firing_rate_hz",
        method="vehicle_cohort_curve",
        vehicle_reference_table=veh_span,
    ).set_index("event_id")
    assert out_span.loc["b1", "vehicle_match_status"] == "unmatched_window_span_mismatch"
    assert np.isnan(out_span.loc["b1", "firing_rate_hz_vehicle_adjusted_log2fc"])
    assert int(out_span.loc["b1", "vehicle_match_n_obs"]) == 0


# --------------------------------------------------------------------------- #
# 2. Finding #2 (P1): Full Bundle Hash Verification in Reports (3 States)
# --------------------------------------------------------------------------- #
def test_reports_verify_locked_files_and_withdraw_tables_across_three_states(tmp_path: Path) -> None:
    specs = [
        ("sv_1", "SNI", "Vehicle", "baseline", "drug_Vehicle", 300, 290),
        ("sv_2", "SNI", "Vehicle", "baseline", "drug_Vehicle", 300, 295),
        ("sv_3", "SNI", "Vehicle", "baseline", "drug_Vehicle", 300, 285),
        ("sk_1", "SNI", "Ketamine", "baseline", "drug_Ketamine", 300, 120),
        ("sk_2", "SNI", "Ketamine", "baseline", "drug_Ketamine", 300, 115),
        ("sk_3", "SNI", "Ketamine", "baseline", "drug_Ketamine", 300, 125),
    ]
    deriv = tmp_path / "integrity_cohort"
    _write_archived_cohort(deriv, specs, include_num_spikes=True)
    freeze_canonical_bundle(deriv, sorter="kilosort4")
    res = run_standard_recipe(deriv, "cohort-compare", minimum_n_for_test=3)
    assert res["vehicle_did_executed"] is True
    assert (deriv / "recipes" / "cohort-compare" / "vehicle_did_statistics.csv").is_file()

    # Baseline clean check BEFORE tampering
    m_clean = build_methods_draft(deriv)
    assert "hash-verified canonical bundle" in m_clean
    html_clean_path, _ = generate_summary_report_html(deriv)
    html_clean = html_clean_path.read_text(encoding="utf-8")
    assert "vehicle_did_statistics.csv" in html_clean
    assert "BUNDLE INTEGRITY FAILED" not in html_clean

    # STATE 1 (EXACT review counterexample): Modify ONE `subject_id` in `metadata/recordings.csv`
    # WITHOUT re-freezing `bundle_lock.json`!
    rec_csv = deriv / "metadata" / "recordings.csv"
    rec_df = pd.read_csv(rec_csv)
    rec_df.loc[0, "subject_id"] = "tampered_subject_99"
    rec_df.to_csv(rec_csv, index=False)

    # Loader rejects tampered file
    with pytest.raises(RuntimeError, match="hash mismatch"):
        load_canonical_bundle(deriv, verify_hashes=True)

    # Report & Methods MUST detect failure, withdraw old DiD table, and retract `hash-verified` claims!
    m_tampered = build_methods_draft(deriv)
    assert "INVALID / TAMPERED BUNDLE" in m_tampered
    assert "VERIFICATION FAILED" in m_tampered
    assert "hash-verified canonical bundle" not in m_tampered
    assert "SHA-256 hash-bound human waveform inspection" not in m_tampered

    html_tampered_path, _ = generate_summary_report_html(deriv)
    html_tampered = html_tampered_path.read_text(encoding="utf-8")
    assert "BUNDLE INTEGRITY FAILED" in html_tampered
    assert "INVALID BUNDLE" in html_tampered
    assert "vehicle_did_statistics.csv" not in html_tampered
    assert "Ketamine" not in html_tampered

    # STATE 2: Re-freeze `bundle_lock.json`, WITHOUT re-running `cohort-compare`
    freeze_canonical_bundle(deriv, sorter="kilosort4")
    m_stale = build_methods_draft(deriv)
    assert "STALE RECIPES EXCLUDED" in m_stale
    assert "INVALID / TAMPERED BUNDLE" not in m_stale
    assert "hash-verified canonical bundle" not in m_stale
    html_stale_path, _ = generate_summary_report_html(deriv)
    html_stale = html_stale_path.read_text(encoding="utf-8")
    assert "STALE" in html_stale
    assert "BUNDLE INTEGRITY FAILED" not in html_stale
    assert "vehicle_did_statistics.csv" not in html_stale

    # STATE 3: Re-run `cohort-compare` against the re-frozen lock -> clean verified report restored!
    res_rerun = run_standard_recipe(deriv, "cohort-compare", minimum_n_for_test=3)
    assert res_rerun["vehicle_did_executed"] is True
    m_restored = build_methods_draft(deriv)
    assert "hash-verified canonical bundle" in m_restored
    assert "STALE" not in m_restored
    assert "INVALID" not in m_restored
    html_restored_path, _ = generate_summary_report_html(deriv)
    html_restored = html_restored_path.read_text(encoding="utf-8")
    assert "vehicle_did_statistics.csv" in html_restored
    assert "STALE" not in html_restored
    assert "BUNDLE INTEGRITY FAILED" not in html_restored


# --------------------------------------------------------------------------- #
# 3. Finding #3 (P2): Atomic Recipe Commit + Rollback Under Fault Injection
# --------------------------------------------------------------------------- #
def test_recipe_commit_preserves_previous_results_on_precommit_and_midcommit_io_errors(
    tmp_path: Path, monkeypatch
) -> None:
    specs = [
        ("sv_1", "SNI", "Vehicle", "baseline", "drug_Vehicle", 300, 290),
        ("sv_2", "SNI", "Vehicle", "baseline", "drug_Vehicle", 300, 295),
        ("sv_3", "SNI", "Vehicle", "baseline", "drug_Vehicle", 300, 285),
        ("sk_1", "SNI", "Ketamine", "baseline", "drug_Ketamine", 300, 120),
        ("sk_2", "SNI", "Ketamine", "baseline", "drug_Ketamine", 300, 115),
        ("sk_3", "SNI", "Ketamine", "baseline", "drug_Ketamine", 300, 125),
    ]
    deriv = tmp_path / "atomic_commit_cohort"
    _write_archived_cohort(deriv, specs, include_num_spikes=True)
    freeze_canonical_bundle(deriv, sorter="kilosort4")

    # Initial clean run
    run_standard_recipe(deriv, "cohort-compare", minimum_n_for_test=3)
    recipe_dir = deriv / "recipes" / "cohort-compare"

    def _snapshot(folder: Path) -> dict[str, bytes]:
        return {
            str(p.relative_to(folder)): p.read_bytes()
            for p in sorted(folder.rglob("*"))
            if p.is_file()
        }

    orig_snap = _snapshot(recipe_dir)
    assert "recipe_summary.json" in orig_snap
    assert "run_manifest.json" in orig_snap
    assert "vehicle_did_statistics.csv" in orig_snap
    assert "vehicle_did_statistics.parquet" in orig_snap

    # Fault Injection A: Pre-commit failure inside recipe computation
    real_cc = standard_recipes_mod._run_cohort_compare

    def _boom_precommit(*args, **kwargs):
        raise RuntimeError("simulated pre-commit failure")

    monkeypatch.setattr(standard_recipes_mod, "_run_cohort_compare", _boom_precommit)
    with pytest.raises(RuntimeError, match="simulated pre-commit failure"):
        run_standard_recipe(deriv, "cohort-compare", minimum_n_for_test=3)
    monkeypatch.setattr(standard_recipes_mod, "_run_cohort_compare", real_cc)
    assert _snapshot(recipe_dir) == orig_snap

    # Fault Injection B (EXACT review counterexample): OSError on 1st `shutil.move`
    real_move = shutil.move

    def _fail_first_move(src, dst, *args, **kwargs):
        raise OSError("simulated I/O error on first shutil.move")

    monkeypatch.setattr(standard_recipes_mod.shutil, "move", _fail_first_move)
    with pytest.raises(OSError, match="first shutil.move"):
        run_standard_recipe(deriv, "cohort-compare", minimum_n_for_test=3)
    monkeypatch.setattr(standard_recipes_mod.shutil, "move", real_move)
    assert _snapshot(recipe_dir) == orig_snap

    # Fault Injection C: Mid-commit failure on 2nd `shutil.move` (AFTER old `out` moved to backup!)
    call_counter = {"n": 0}

    def _fail_second_move(src, dst, *args, **kwargs):
        call_counter["n"] += 1
        if call_counter["n"] == 2:
            raise OSError("simulated mid-commit I/O error on second shutil.move")
        return real_move(src, dst, *args, **kwargs)

    monkeypatch.setattr(standard_recipes_mod.shutil, "move", _fail_second_move)
    with pytest.raises(OSError, match="second shutil.move"):
        run_standard_recipe(deriv, "cohort-compare", minimum_n_for_test=3)
    monkeypatch.setattr(standard_recipes_mod.shutil, "move", real_move)

    # Automatic rollback restored the ENTIRE previous recipe directory intact, with no stray temp dirs!
    assert _snapshot(recipe_dir) == orig_snap
    assert json.loads((recipe_dir / "recipe_summary.json").read_text(encoding="utf-8"))["vehicle_did_executed"] is True
    assert not pd.read_parquet(recipe_dir / "vehicle_did_statistics.parquet").empty
    leftover_tmp = [p for p in (deriv / "recipes").iterdir() if p.name.startswith(".cohort-compare.")]
    assert leftover_tmp == []
