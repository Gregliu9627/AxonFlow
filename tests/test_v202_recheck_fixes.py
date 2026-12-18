"""Comprehensive v2.0.2 acceptance & regression tests for all 10 recheck findings."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import maxone_mea
from maxone_mea.cli import app
from maxone_mea.cli_human.excel_sheet import (
    read_excel_workbook,
    write_excel_workbook,
)
from maxone_mea.cli_human.reports import build_methods_draft, generate_summary_report_html
from maxone_mea.config import load_config
from maxone_mea.downstream import freeze_canonical_bundle
from maxone_mea.paths import AUTOMATIC_METRICS_NAME, CURATED_METRICS_NAME, ProjectLayout
from maxone_mea.recipes import run_standard_recipe
from maxone_mea.waveform_review import SOURCE_METRICS_HASH_COLUMN, metrics_file_sha256

from test_v201_audit_remediation import _write_sortable_maxone_h5


def _write_archived_cohort(
    deriv: Path,
    specs: list[tuple[str, str, str, str, str, int, int]],
    *,
    include_num_spikes: bool = True,
    include_silent_unit: bool = False,
) -> None:
    """Create a synthetic archived derivative tree (no live sorting/ directory).

    Each tuple in `specs`: (rec_id, group, arm, baseline_phase, drug_phase, n_base_spikes, n_drug_spikes)
    """
    (deriv / "metadata").mkdir(parents=True, exist_ok=True)
    rec_rows, ev_rows = [], []
    for rec_id, grp, arm, b_phase, d_phase, n_base, n_drug in specs:
        rec_rows.append(
            {
                "recording_id": rec_id,
                "recording_path": f"/archived/{rec_id}.raw.h5",
                "experimental_unit_id": rec_id,
                "subject_id": rec_id,
                "group": grp,
                "treatment_arm": arm,
            }
        )
        ev_rows.extend(
            [
                {
                    "recording_id": rec_id,
                    "event_id": "e1",
                    "phase": b_phase,
                    "condition": "ACSF",
                    "role": "baseline",
                    "start_s": 0.0,
                    "stop_s": 60.0,
                },
                {
                    "recording_id": rec_id,
                    "event_id": "e2",
                    "phase": d_phase,
                    "condition": arm,
                    "role": "drug",
                    "start_s": 60.0,
                    "stop_s": 120.0,
                },
            ]
        )
        lay = ProjectLayout(deriv, rec_id, "kilosort4")
        for folder in (lay.qc, lay.artifacts, lay.sua, lay.features):
            folder.mkdir(parents=True, exist_ok=True)
        (lay.qc / "qc_summary.json").write_text(
            json.dumps({"n_channels": 16, "n_good_channels": 16, "sampling_rate_hz": 20000.0}) + "\n",
            encoding="utf-8",
        )
        pd.DataFrame({"channel_id": ["0"], "is_good": [True]}).to_parquet(
            lay.artifacts / "channel_qc_effective.parquet", index=False
        )
        pd.DataFrame(
            columns=[
                "bad_interval_id",
                "recording_id",
                "channel_id",
                "start_s",
                "stop_s",
                "duration_s",
                "reason",
                "source",
            ]
        ).to_parquet(lay.artifacts / "bad_intervals.parquet", index=False)
        (lay.artifacts / "artifact_scan_summary.json").write_text(
            json.dumps(
                {
                    "n_bad_intervals": 0,
                    "full_recording_scanned": True,
                    "scan_duration_s": 120.0,
                    "recording_duration_s": 120.0,
                }
            )
            + "\n",
            encoding="utf-8",
        )

        t_sp = np.concatenate(
            [
                np.linspace(1.0, 59.0, n_base) if n_base > 0 else np.empty(0, dtype=float),
                np.linspace(61.0, 119.0, n_drug) if n_drug > 0 else np.empty(0, dtype=float),
            ]
        )
        unit_rows = [
            {
                "recording_id": rec_id,
                "unit_id": "u1",
                "quality_tier": "SUA_strict",
                "total_duration_s": 120.0,
            }
        ]
        if include_num_spikes:
            unit_rows[0]["num_spikes"] = int(len(t_sp))
        if include_silent_unit:
            silent_row = {
                "recording_id": rec_id,
                "unit_id": "u_silent",
                "quality_tier": "SUA_lenient",
                "total_duration_s": 120.0,
            }
            if include_num_spikes:
                silent_row["num_spikes"] = 0
            unit_rows.append(silent_row)

        am = pd.DataFrame(unit_rows)
        am_path = lay.sua / AUTOMATIC_METRICS_NAME
        am.to_parquet(am_path, index=False)
        cm = am.copy()
        cm[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(am_path)
        cm.to_parquet(lay.sua / CURATED_METRICS_NAME, index=False)

        pd.DataFrame({"recording_id": rec_id, "unit_id": "u1", "time_s": t_sp}).to_parquet(
            lay.features / "sorted_unit_spikes.parquet", index=False
        )

    pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)


# --------------------------------------------------------------------------- #
# 1. Findings #1 (P0) & #2 (P1): Empty `bad_intervals.parquet` Schema +
#    Partial Scan Gate (`full_recording_scanned=False` Blocked in Freeze & Upstream)
# --------------------------------------------------------------------------- #
def test_empty_bad_intervals_schema_freezes_and_partial_scan_is_blocked(tmp_path: Path) -> None:
    assert maxone_mea.__version__ == "2.0.9"
    runner = CliRunner()

    raw_dir = tmp_path / "raw_clean"
    raw_dir.mkdir()
    h5_file = raw_dir / "clean01.raw.h5"
    _write_sortable_maxone_h5(h5_file, n_channels=8, duration_s=18.0, fs=2000.0, hpf_hz=300.0)

    proj = tmp_path / "clean_proj"
    res_init = runner.invoke(app, ["init", "--h5-dir", str(raw_dir), "--out", str(proj)])
    assert res_init.exit_code == 0, res_init.output

    # Single-phase protocol (no condition transitions, no artifacts -> 0-row bad_intervals.parquet!)
    sheet = proj / "experiment_sheet.xlsx"
    wb = read_excel_workbook(sheet)
    rid = str(wb["Recordings"]["recording_id"].iloc[0])
    wb["Phases"] = pd.DataFrame(
        [
            {
                "recording_id": rid,
                "event_id": "e1",
                "phase": "baseline_ACSF",
                "condition": "ACSF",
                "role": "baseline",
                "concentration_uM": 0.0,
                "start_time": "0",
                "stop_time": "END",
            }
        ]
    )
    wb["Phases"]["confirm_status"] = "confirmed"
    write_excel_workbook(sheet, wb)

    res_pre = runner.invoke(app, ["precheck", str(proj)])
    assert res_pre.exit_code == 0, res_pre.output

    deriv = proj / "derivatives"
    lay = ProjectLayout(deriv, rid, "kilosort4")
    bad_df = pd.read_parquet(lay.artifacts / "bad_intervals.parquet")
    assert len(bad_df) == 0
    expected_cols = [
        "bad_interval_id",
        "recording_id",
        "channel_id",
        "start_s",
        "stop_s",
        "duration_s",
        "reason",
        "source",
    ]
    assert list(bad_df.columns) == expected_cols

    scan_sum = json.loads((lay.artifacts / "artifact_scan_summary.json").read_text(encoding="utf-8"))
    assert scan_sum["full_recording_scanned"] is True
    assert scan_sum["recording_duration_s"] == pytest.approx(18.0, abs=0.1)

    # Materialize curated SUA + spikes and verify Finding #1: clean 0-row bad_intervals freezes cleanly!
    lay.sua.mkdir(parents=True, exist_ok=True)
    lay.features.mkdir(parents=True, exist_ok=True)
    am = pd.DataFrame(
        {"recording_id": [rid], "unit_id": ["u1"], "quality_tier": ["SUA_strict"], "total_duration_s": [18.0], "num_spikes": [10]}
    )
    am_p = lay.sua / AUTOMATIC_METRICS_NAME
    am.to_parquet(am_p, index=False)
    cm = am.copy()
    cm[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(am_p)
    cm.to_parquet(lay.sua / CURATED_METRICS_NAME, index=False)
    pd.DataFrame({"recording_id": [rid] * 10, "unit_id": ["u1"] * 10, "time_s": np.linspace(1.0, 17.0, 10)}).to_parquet(
        lay.features / "sorted_unit_spikes.parquet", index=False
    )

    bundle = freeze_canonical_bundle(deriv, sorter="kilosort4")
    assert bundle.recording_ids == [rid]

    # Finding #2: Overwrite with a partial scan (`--max-duration-s 6.0` on 18.0 s H5)
    res_partial = runner.invoke(
        app,
        [
            "scan-artifacts",
            "--recording",
            str(h5_file),
            "--channel-qc",
            str(lay.qc / "channel_qc.parquet"),
            "--events",
            str(deriv / "metadata" / "events.csv"),
            "--recording-id",
            rid,
            "--config",
            "maxwell_pharmacology.yaml",
            "--max-duration-s",
            "6.0",
            "-o",
            str(lay.artifacts),
        ],
    )
    assert res_partial.exit_code == 0, res_partial.output
    partial_sum = json.loads((lay.artifacts / "artifact_scan_summary.json").read_text(encoding="utf-8"))
    assert partial_sum["full_recording_scanned"] is False

    # (a) `freeze_canonical_bundle` MUST refuse locking a partial scan!
    with pytest.raises(ValueError, match="partial or unverified"):
        freeze_canonical_bundle(deriv, sorter="kilosort4")

    # (b) `mea upstream --dry-run` MUST NOT skip `scan-artifacts` when only a partial scan is on disk!
    dry_partial = subprocess.run(
        [sys.executable, "-m", "maxone_mea.cli", "upstream", str(proj), "--sorter", "mountainsort5", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "scan-artifacts" in dry_partial.stdout

    # Re-run full scan -> `mea upstream --dry-run` now skips `scan-artifacts` AND freeze succeeds again!
    res_full = runner.invoke(app, ["precheck", str(proj)])
    assert res_full.exit_code == 0, res_full.output
    dry_full = subprocess.run(
        [sys.executable, "-m", "maxone_mea.cli", "upstream", str(proj), "--sorter", "mountainsort5", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "scan-artifacts" not in dry_full.stdout
    freeze_canonical_bundle(deriv, sorter="kilosort4")


# --------------------------------------------------------------------------- #
# 2. Finding #3 (P1): Archived Missing Spikes Must Fail Freeze, Verified 0-Spike Units Pass
# --------------------------------------------------------------------------- #
def test_archived_missing_spikes_blocked_while_verified_silent_unit_passes(tmp_path: Path) -> None:
    specs = [
        ("r1", "WT", "Vehicle", "baseline", "drug", 100, 100),
        ("r2", "WT", "Vehicle", "baseline", "drug", 100, 100),
    ]

    # Case A: Verified silent unit (`u_silent`, `num_spikes == 0`) passes freeze and keeps 0 spikes!
    d_ok = tmp_path / "arch_ok"
    _write_archived_cohort(d_ok, specs, include_num_spikes=True, include_silent_unit=True)
    b_ok = freeze_canonical_bundle(d_ok, sorter="kilosort4")
    trains = b_ok.unit_spike_trains("r1")
    assert len(trains["u1"]) == 200
    assert len(trains["u_silent"]) == 0

    # Case B: Deleting `u1`'s spikes from `sorted_unit_spikes.parquet` while `num_spikes == 200` MUST fail freeze!
    d_dropped = tmp_path / "arch_dropped"
    _write_archived_cohort(d_dropped, specs, include_num_spikes=True, include_silent_unit=True)
    pd.DataFrame(columns=["recording_id", "unit_id", "time_s"]).to_parquet(
        ProjectLayout(d_dropped, "r1", "kilosort4").features / "sorted_unit_spikes.parquet",
        index=False,
    )
    with pytest.raises(ValueError, match="stale sorted_unit_spikes.parquet"):
        freeze_canonical_bundle(d_dropped, sorter="kilosort4")

    # Case C: Archived cohort with NO `sorting/`, NO `features/run_manifest.json`, and NO `num_spikes` MUST fail freeze!
    d_unverif = tmp_path / "arch_unverifiable"
    _write_archived_cohort(d_unverif, specs, include_num_spikes=False, include_silent_unit=False)
    with pytest.raises(ValueError, match="lacks per-unit spike verification evidence"):
        freeze_canonical_bundle(d_unverif, sorter="kilosort4")


# --------------------------------------------------------------------------- #
# 3. Findings #4 (P1) & #5 (P1): Distinct Per-Group Baseline Names, Explicit
#    Absent-Arm Errors, Stale Recipe Cleanup & Report Lock-Hash Binding
# --------------------------------------------------------------------------- #
def test_cohort_compare_distinct_baselines_absent_arm_and_stale_recipe_report_binding(tmp_path: Path) -> None:
    specs = [
        *[("sh_" + str(i), "Sham", "Vehicle", "baseline_Sham", "drug_Vehicle", 120, 118) for i in range(1, 5)],
        *[("sv_" + str(i), "SNI", "Vehicle", "baseline_SNI", "drug_Vehicle", 420, 410) for i in range(1, 5)],
        *[("sk_" + str(i), "SNI", "Ketamine", "baseline_SNI", "drug_Ketamine", 420, 130) for i in range(1, 5)],
        *[("sa_" + str(i), "SNI", "CmpdA", "baseline_SNI", "drug_CmpdA", 420, 140) for i in range(1, 5)],
        *[("sb_" + str(i), "SNI", "CmpdB", "baseline_SNI", "drug_CmpdB", 420, 395) for i in range(1, 5)],
    ]
    deriv = tmp_path / "cohort_distinct_base"
    _write_archived_cohort(deriv, specs, include_num_spikes=True)
    freeze_canonical_bundle(deriv, sorter="kilosort4")

    # Finding #4a: Distinct `baseline_Sham` vs `baseline_SNI` must NOT drop any group!
    res = run_standard_recipe(deriv, "cohort-compare", minimum_n_for_test=4)
    assert res["vehicle_did_executed"] is True
    assert set(res["groups"]) == {"Sham", "SNI"}
    base_stats = pd.read_parquet(deriv / "recipes" / "cohort-compare" / "between_group_baseline_statistics.parquet")
    assert not base_stats.empty
    did_stats = pd.read_parquet(deriv / "recipes" / "cohort-compare" / "vehicle_did_statistics.parquet")
    assert set(did_stats["treatment_arm"]) == {"Ketamine", "CmpdA", "CmpdB"}
    assert (did_stats["n_vehicle_subjects"] == 4).all()
    assert (did_stats["n_treatment_subjects"] == 4).all()

    # Finding #4b: Passing nonexistent `treatment_arm` or `healthy_group` raises explicit ValueError!
    with pytest.raises(ValueError, match="AbsentArm"):
        run_standard_recipe(deriv, "cohort-compare", treatment_arm="AbsentArm", minimum_n_for_test=4)
    with pytest.raises(ValueError, match="GhostGroup"):
        run_standard_recipe(deriv, "cohort-compare", healthy_group="GhostGroup", minimum_n_for_test=4)

    # Finding #5a: Modify all recordings to `Vehicle` and re-freeze WITHOUT re-running `cohort-compare`
    rec_csv = deriv / "metadata" / "recordings.csv"
    rec_df = pd.read_csv(rec_csv)
    rec_df["treatment_arm"] = "Vehicle"
    rec_df.to_csv(rec_csv, index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4")

    methods_stale = build_methods_draft(deriv)
    assert "STALE" in methods_stale
    assert "cohort-compare" in methods_stale
    assert "were executed against the locked Canonical MEA Bundle" not in methods_stale

    html_stale_path, _ = generate_summary_report_html(deriv)
    html_stale = html_stale_path.read_text(encoding="utf-8")
    assert "STALE" in html_stale
    # Old DiD numbers must NOT be rendered while the recipe is stale!
    assert "Ketamine" not in html_stale

    # Finding #5b: Re-run `cohort-compare` on the Vehicle-only cohort -> old `vehicle_did_statistics.*` MUST be deleted!
    res2 = run_standard_recipe(deriv, "cohort-compare", minimum_n_for_test=4)
    assert res2["vehicle_did_executed"] is False
    assert not (deriv / "recipes" / "cohort-compare" / "vehicle_did_statistics.csv").exists()
    assert not (deriv / "recipes" / "cohort-compare" / "vehicle_did_statistics.parquet").exists()

    html_fresh_path, _ = generate_summary_report_html(deriv)
    html_fresh = html_fresh_path.read_text(encoding="utf-8")
    assert "vehicle_did_statistics" not in html_fresh
    assert "STALE" not in html_fresh


# --------------------------------------------------------------------------- #
# 4. Finding #9 (P2): Reuse Compatible `prepared_ap` or Safely Rebuild Incompatible
#    Cache When Switching Sorters in `mea upstream`, Preserving Sibling `spikes/*`
# --------------------------------------------------------------------------- #
def test_upstream_reuses_or_rebuilds_prepared_ap_and_preserves_other_sorters(tmp_path: Path) -> None:
    runner = CliRunner()
    raw_dir = tmp_path / "raw_sort"
    raw_dir.mkdir()
    h5_file = raw_dir / "s01.raw.h5"
    u1_t = np.linspace(0.5, 11.5, 110)
    _write_sortable_maxone_h5(
        h5_file,
        n_channels=16,
        duration_s=12.0,
        fs=20_000.0,
        hpf_hz=300.0,
        unit_specs=[(3, u1_t, 105.0)],
    )

    cfg_file = tmp_path / "fast_sort.yaml"
    cfg_file.write_text(
        "extends: maxwell_pharmacology.yaml\n"
        "events:\n  transition_exclude_before_s: 0.2\n  transition_exclude_after_s: 0.2\n"
        "sorting:\n  primary_sorter: kilosort4\n  n_jobs: 2\n  chunk_duration: 3s\n  progress_bar: false\n"
        "postprocessing:\n  presence_ratio_bin_duration_s: 2.0\n  compute_spike_locations: false\n  compute_principal_components: false\n",
        encoding="utf-8",
    )

    proj = tmp_path / "switch_sorter_proj"
    assert runner.invoke(app, ["init", "--h5-dir", str(raw_dir), "--out", str(proj), "--config", str(cfg_file)]).exit_code == 0
    sheet = proj / "experiment_sheet.xlsx"
    wb = read_excel_workbook(sheet)
    rid = str(wb["Recordings"]["recording_id"].iloc[0])
    wb["Phases"] = pd.DataFrame(
        [
            {"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "concentration_uM": 0.0, "start_time": "0", "stop_time": "6"},
            {"recording_id": rid, "event_id": "e2", "phase": "drug", "condition": "DRG", "role": "drug", "concentration_uM": 1.0, "start_time": "6", "stop_time": "END"},
        ]
    )
    write_excel_workbook(sheet, wb)
    assert runner.invoke(app, ["precheck", str(proj)]).exit_code == 0

    deriv = proj / "derivatives"
    lay_ks4 = ProjectLayout(deriv, rid, "kilosort4")

    # Simulate step 1: `prepare` ran under `kilosort4`, then kilosort4 crashed leaving partial `spikes/kilosort4/sorting/`
    res_prep = runner.invoke(
        app,
        [
            "prepare",
            "--recording",
            str(h5_file),
            "--channel-qc",
            str(lay_ks4.qc / "channel_qc.parquet"),
            "--bad-intervals",
            str(lay_ks4.artifacts / "bad_intervals.parquet"),
            "--recording-id",
            rid,
            "--sorter",
            "kilosort4",
            "--config",
            str(cfg_file),
            "-o",
            str(lay_ks4.prepared_ap),
        ],
    )
    assert res_prep.exit_code == 0, res_prep.output
    lay_ks4.sorting.mkdir(parents=True, exist_ok=True)
    (lay_ks4.sorting / "failed_kilosort4.log").write_text("simulated CUDA OOM\n", encoding="utf-8")

    # Also drop a completed sibling sorter artifact that must NEVER be touched!
    other_sentinel = deriv / "recordings" / rid / "spikes" / "other_sorter" / "keep.txt"
    other_sentinel.parent.mkdir(parents=True, exist_ok=True)
    other_sentinel.write_text("preserve me\n", encoding="utf-8")

    prep_mtime_before = (lay_ks4.prepared_ap / "recording.dat").stat().st_mtime_ns

    # 1) `--dry-run` switching to `mountainsort5` MUST reuse the compatible centered AP binary (omit `prepare`)!
    dry_reuse = subprocess.run(
        [sys.executable, "-m", "maxone_mea.cli", "upstream", str(proj), "--sorter", "mountainsort5", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Reusing compatible prepared_ap cache" in dry_reuse.stdout
    assert " prepare " not in dry_reuse.stdout

    import spikeinterface.sorters as ss

    has_ms5 = "mountainsort5" in ss.installed_sorters()
    if has_ms5:
        # 2) REAL execution switching to `mountainsort5` MUST succeed while reusing `recording.dat` and preserving sibling `spikes/*`!
        res_up = runner.invoke(app, ["upstream", str(proj), "--sorter", "mountainsort5"])
        assert res_up.exit_code == 0, res_up.output
        assert (lay_ks4.prepared_ap / "recording.dat").stat().st_mtime_ns == prep_mtime_before
        assert (deriv / "recordings" / rid / "spikes" / "mountainsort5" / "sorting" / "sorting").is_dir()
        assert (deriv / "group" / "mountainsort5" / "waveform_review" / "spike_waveform_review.html").is_file()
        assert other_sentinel.read_text(encoding="utf-8") == "preserve me\n"

    # 3) If `prepared_ap` is incompatible (e.g. externally filtered binary when requesting `kilosort4`), `--dry-run` schedules rebuild cleanly!
    meta_path = lay_ks4.prepared_ap / "recording_metadata.json"
    meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_data["signal_preprocessing"] = "external_ap_filtered_referenced_masked"
    meta_path.write_text(json.dumps(meta_data, indent=2), encoding="utf-8")
    dry_rebuild = subprocess.run(
        [sys.executable, "-m", "maxone_mea.cli", "upstream", str(proj), "--sorter", "kilosort4", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "will be rebuilt on execute" in dry_rebuild.stdout
    assert " prepare " in dry_rebuild.stdout
    if not has_ms5:
        pytest.skip("Optional sorter 'mountainsort5' is not installed (install axonflow[sorting]); dry-run reuse and rebuild verified")


# --------------------------------------------------------------------------- #
# 5. Finding #10 (P2): Relative `extends:` Resolves Against Declaring File, Not CWD
# --------------------------------------------------------------------------- #
def test_relative_extends_prefers_declaring_config_dir_over_cwd(tmp_path: Path, monkeypatch) -> None:
    proj_cfgs = tmp_path / "proj_configs"
    other_cwd = tmp_path / "other_cwd"
    proj_cfgs.mkdir()
    other_cwd.mkdir()

    (proj_cfgs / "study_base.yaml").write_text(
        "extends: default.yaml\nsorting:\n  n_jobs: 2\n",
        encoding="utf-8",
    )
    (proj_cfgs / "study.yaml").write_text(
        "extends: study_base.yaml\nproject:\n  name: anchored_study\n",
        encoding="utf-8",
    )
    # Decoy file with the exact same name in the caller's working directory!
    (other_cwd / "study_base.yaml").write_text(
        "extends: default.yaml\nsorting:\n  n_jobs: 8\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(other_cwd)
    cfg = load_config(proj_cfgs / "study.yaml")
    assert cfg["sorting"]["n_jobs"] == 2
    assert cfg["project"]["name"] == "anchored_study"
