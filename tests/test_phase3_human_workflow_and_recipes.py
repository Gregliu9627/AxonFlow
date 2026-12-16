"""Phase 3 (P1) end-to-end tests for Excel wizard, 4 standard recipes, HTML reports, and `mea` CLI."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from maxone_mea.cli import app
from maxone_mea.cli_human.excel_sheet import (
    compile_experiment_sheet,
    init_experiment_project,
    parse_flexible_time_spec,
    read_excel_workbook,
    write_excel_workbook,
)
from maxone_mea.downstream import freeze_canonical_bundle
from maxone_mea.paths import AUTOMATIC_METRICS_NAME, CURATED_METRICS_NAME, ProjectLayout
from maxone_mea.recipes import run_standard_recipe
from maxone_mea.waveform_review import SOURCE_METRICS_HASH_COLUMN, metrics_file_sha256


def _create_synthetic_maxone_h5(
    path: Path,
    *,
    n_channels: int = 8,
    duration_s: float = 12.345,
    fs: float = 2000.0,
    hpf_hz: float = 1.0,
    event_frames: list[int] | None = None,
) -> None:
    """Write a branch-consistent synthetic MaxOne H5 file for fast end-to-end CLI tests."""
    n_frames = int(round(duration_s * fs))
    rng = np.random.default_rng(abs(hash(path.name)) % 100_000)
    raw = np.clip(512 + rng.normal(0.0, 3.0, size=(n_channels, n_frames)).round(), 10, 1010).astype(np.uint16)

    with h5py.File(path, "w") as h5:
        h5.create_dataset("/version", data=np.array([b"20190530"]))
        h5.create_dataset("/mxw_version", data=np.array([b"25.1.4.2"]))
        h5.create_dataset("/assay/inputs/spike_only", data=np.array([b"false"]))
        base = h5.create_group("/data_store/data0000")
        base.create_dataset("recording_id", data=np.array([b"rec0000"]))
        base.create_dataset("well_id", data=np.array([b"well000"]))
        base.create_dataset("groups/routed/raw", data=raw)
        base.create_dataset("groups/routed/frame_nos", data=np.arange(100, 100 + n_frames, dtype=np.int64))
        base.create_dataset("groups/routed/channels", data=np.arange(n_channels, dtype=np.uint16))
        map_dt = np.dtype([("channel", "<i4"), ("electrode", "<i4"), ("x", "<f4"), ("y", "<f4")])
        mapping = np.array([(i, 500 + i, i * 17.5, 0.0) for i in range(n_channels)], dtype=map_dt)
        base.create_dataset("settings/mapping", data=mapping)
        base.create_dataset("settings/sampling", data=np.array([fs], dtype=np.float64))
        base.create_dataset("settings/hpf", data=np.array([hpf_hz], dtype=np.float64))
        base.create_dataset("settings/gain", data=np.array([512.0], dtype=np.float64))
        base.create_dataset("settings/lsb", data=np.array([3.3 / 1024], dtype=np.float64))
        if event_frames:
            ev_dt = np.dtype([("frameno", "<i8")])
            base.create_dataset("events", data=np.array([(f,) for f in event_frames], dtype=ev_dt))
        # Link /wells/well000/rec0000 to /data_store/data0000 just like MaxLab files
        wells = h5.create_group("/wells/well000")
        wells["rec0000"] = base


# --------------------------------------------------------------------------- #
# 1. Flexible Time Parser & Zero-Dependency Excel `.xlsx` Round-Trip
# --------------------------------------------------------------------------- #
def test_flexible_time_parser_and_xlsx_roundtrip_preserves_leading_zero_ids(tmp_path: Path, monkeypatch) -> None:
    assert parse_flexible_time_spec("0") == 0.0
    assert parse_flexible_time_spec("20m") == pytest.approx(1200.0)
    assert parse_flexible_time_spec("01:30") == pytest.approx(90.0)
    assert parse_flexible_time_spec("1.5h") == pytest.approx(5400.0)
    assert parse_flexible_time_spec("END", duration_s=4960.15) == pytest.approx(4960.15)
    with pytest.raises(ValueError):
        parse_flexible_time_spec("END", duration_s=100.0, allow_end=False)

    # Test stdlib OpenXML fallback explicitly even if openpyxl is installed!
    import builtins

    real_import = builtins.__import__

    def _no_openpyxl(name, *args, **kwargs):
        if name == "openpyxl":
            raise ImportError("simulated missing openpyxl")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_openpyxl)

    raw_dir = tmp_path / "raw_h5"
    raw_dir.mkdir()
    _create_synthetic_maxone_h5(raw_dir / "001.raw.h5", duration_s=12.345, event_frames=[300, 500])
    _create_synthetic_maxone_h5(raw_dir / "002.raw.h5", duration_s=15.678)

    proj = tmp_path / "study_proj"
    meta = init_experiment_project(raw_dir, proj, protocol_template="washin-washout")
    assert meta["n_recordings_discovered"] == 2

    wb = read_excel_workbook(Path(meta["sheet_path"]))
    assert wb["Recordings"]["recording_id"].tolist() == ["001", "002"]
    # Edit Pulses sheet to add a regular train spec on '002'
    wb["Pulses"] = pd.DataFrame(
        [
            {
                "recording_id": "002",
                "train_id": "t_opto",
                "stim_type": "optogenetic",
                "pulse_time_s": pd.NA,
                "start_time": "2s",
                "stop_time": "6s",
                "frequency_hz": 2.0,
                "n_pulses": 4,
                "blank_before_ms": 0.2,
                "blank_after_ms": 0.5,
            }
        ]
    )
    write_excel_workbook(Path(meta["sheet_path"]), wb)

    compiled = compile_experiment_sheet(meta["sheet_path"], proj / "derivatives" / "metadata")
    rec_df = pd.read_csv(compiled["recordings_csv"], dtype=str)
    ev_df = pd.read_csv(compiled["events_csv"], dtype={"recording_id": str})
    pul_df = pd.read_csv(compiled["pulses_csv"], dtype={"recording_id": str})

    assert rec_df["recording_id"].tolist() == ["001", "002"]
    # 'END' snapped cleanly to uneven H5 durations 12.345s and 15.678s!
    assert ev_df.loc[ev_df["recording_id"] == "001", "stop_s"].max() == pytest.approx(12.345, abs=1e-3)
    assert ev_df.loc[ev_df["recording_id"] == "002", "stop_s"].max() == pytest.approx(15.678, abs=1e-3)
    # 2 H5 events from '001' + 4 train pulses from '002' = 6 total pulses!
    assert len(pul_df) == 6


# --------------------------------------------------------------------------- #
# 2. End-to-End `mea` CLI State Machine, All 4 Recipes, HTML Reports & Safe Clean
# --------------------------------------------------------------------------- #
def test_mea_cli_precheck_four_recipes_html_reports_and_safe_clean(tmp_path: Path) -> None:
    runner = CliRunner()

    # 1) Doctor check
    doc_res = runner.invoke(app, ["doctor", "--dir", str(tmp_path), "--json"])
    assert doc_res.exit_code == 0, doc_res.output
    doc_payload = json.loads(doc_res.stdout)
    assert doc_payload["ready_for_qc_and_downstream"] is True

    # 2) Build a 2-recording synthetic cohort & run `mea init` -> `mea precheck`
    raw_dir = tmp_path / "h5_cohort"
    raw_dir.mkdir()
    _create_synthetic_maxone_h5(raw_dir / "001.h5", n_channels=8, duration_s=30.0, fs=2000.0, hpf_hz=1.0)
    _create_synthetic_maxone_h5(raw_dir / "002.h5", n_channels=8, duration_s=30.0, fs=2000.0, hpf_hz=300.0)

    proj = tmp_path / "pharma_study"
    # Custom fast config so LFP & drift audit run quickly on a 30s 2kHz synthetic file
    fast_cfg = tmp_path / "fast_pharma.yaml"
    fast_cfg.write_text(
        "extends: maxwell_pharmacology.yaml\n"
        "events:\n  transition_exclude_before_s: 0.5\n  transition_exclude_after_s: 0.5\n"
        "preprocessing:\n  freq_min_hz: 100.0\n  freq_max_hz: 800.0\n"
        "drift_audit:\n  window_s: 10.0\n  min_valid_window_s: 4.0\n  apply_ap_bandpass: false\n"
        "lfp:\n  freq_max_hz: 200.0\n  target_fs_hz: 500.0\n  welch_segment_s: 2.0\n  min_window_s: 2.0\n",
        encoding="utf-8",
    )

    init_res = runner.invoke(
        app,
        ["init", "--h5-dir", str(raw_dir), "--out", str(proj), "--config", str(fast_cfg)],
    )
    assert init_res.exit_code == 0, init_res.output

    # Customize sheet for 2 groups (Sham/Vehicle vs SNI/Drug) + wash-in / high-K+ / pulses
    sheet_path = proj / "experiment_sheet.xlsx"
    wb = read_excel_workbook(sheet_path)
    wb["Recordings"]["group"] = ["Sham", "SNI"]
    wb["Recordings"]["treatment_arm"] = ["Vehicle", "Ketamine"]
    wb["Phases"] = pd.DataFrame(
        [
            {"recording_id": "001", "event_id": "e1", "role": "baseline", "phase": "baseline_VEH", "condition": "VEH", "concentration_uM": 0.0, "start_time": "0", "stop_time": "10"},
            {"recording_id": "001", "event_id": "e2", "role": "drug", "phase": "drug_TREAT", "condition": "VEH", "concentration_uM": 1.0, "start_time": "10", "stop_time": "20"},
            {"recording_id": "001", "event_id": "e3", "role": "challenge_depolarizing", "phase": "washout_challenge_KCl", "condition": "KCl", "concentration_uM": 25000.0, "start_time": "20", "stop_time": "END"},
            {"recording_id": "002", "event_id": "e1", "role": "baseline", "phase": "baseline_VEH", "condition": "VEH", "concentration_uM": 0.0, "start_time": "0", "stop_time": "10"},
            {"recording_id": "002", "event_id": "e2", "role": "drug", "phase": "drug_TREAT", "condition": "KET", "concentration_uM": 1.0, "start_time": "10", "stop_time": "20"},
            {"recording_id": "002", "event_id": "e3", "role": "challenge_depolarizing", "phase": "washout_challenge_KCl", "condition": "KCl", "concentration_uM": 25000.0, "start_time": "20", "stop_time": "END"},
        ]
    )
    wb["Pulses"] = pd.DataFrame(
        [
            {"recording_id": "001", "train_id": "t1", "stim_type": "electrical", "pulse_time_s": pd.NA, "start_time": "2", "stop_time": "8", "frequency_hz": 1.0, "n_pulses": 5, "blank_before_ms": 0.2, "blank_after_ms": 1.5},
            {"recording_id": "001", "train_id": "t2", "stim_type": "electrical", "pulse_time_s": pd.NA, "start_time": "12", "stop_time": "18", "frequency_hz": 1.0, "n_pulses": 5, "blank_before_ms": 0.2, "blank_after_ms": 1.5},
            {"recording_id": "002", "train_id": "t1", "stim_type": "electrical", "pulse_time_s": pd.NA, "start_time": "2", "stop_time": "8", "frequency_hz": 1.0, "n_pulses": 5, "blank_before_ms": 0.2, "blank_after_ms": 1.5},
            {"recording_id": "002", "train_id": "t2", "stim_type": "electrical", "pulse_time_s": pd.NA, "start_time": "12", "stop_time": "18", "frequency_hz": 1.0, "n_pulses": 5, "blank_before_ms": 0.2, "blank_after_ms": 1.5},
        ]
    )
    wb["Phases"]["confirm_status"] = "confirmed"
    write_excel_workbook(sheet_path, wb)

    pre_res = runner.invoke(app, ["precheck", str(proj)])
    assert pre_res.exit_code == 0, pre_res.output
    deriv = proj / "derivatives"
    assert (deriv / "qc_report.html").is_file()
    qc_html_text = (deriv / "qc_report.html").read_text(encoding="utf-8")
    assert "001" in qc_html_text and "002" in qc_html_text

    # 3) Verify `mea clean --apply` REFUSES to delete prepared_ap/recording.dat BEFORE bundle_lock.json!
    for rid in ("001", "002"):
        layout = ProjectLayout(deriv, rid, "kilosort4")
        layout.prepared_ap.mkdir(parents=True, exist_ok=True)
        (layout.prepared_ap / "recording.dat").write_bytes(b"\x00" * 4096)

    premature_clean = runner.invoke(app, ["clean", str(proj), "--apply", "--minimum-gib", "0"])
    assert premature_clean.exit_code != 0
    assert (ProjectLayout(deriv, "001", "kilosort4").prepared_ap / "recording.dat").is_file()

    # 4) Populate synthetic sorted + manually curated units for '001' & '002' and lock Canonical MEA Bundle
    for rid, rate_scale in (("001", 1.0), ("002", 2.0)):
        layout = ProjectLayout(deriv, rid, "kilosort4")
        layout.sua.mkdir(parents=True, exist_ok=True)
        layout.features.mkdir(parents=True, exist_ok=True)
        # Copy pulses into layout.pulses
        pul_all = pd.read_csv(deriv / "metadata" / "pulses.csv", dtype={"recording_id": str})
        layout.pulses.mkdir(parents=True, exist_ok=True)
        pul_all.loc[pul_all["recording_id"] == rid].to_parquet(layout.pulses / "stim_pulses.parquet", index=False)

        scan_summary_file = layout.artifacts / "artifact_scan_summary.json"
        if not scan_summary_file.is_file():
            scan_summary_file.write_text(
                json.dumps(
                    {
                        "n_bad_intervals": len(pd.read_parquet(layout.artifacts / "bad_intervals.parquet")),
                        "full_recording_scanned": True,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
        # Include spontaneous spikes, +4 ms evoked spikes, and High-K+ burst spikes in [20, 30)
        sp_u1 = np.concatenate(
            [
                np.arange(0.5, 9.5, 0.5 / rate_scale),
                np.array([2.004, 3.004, 4.004, 5.004, 6.004]),
                np.arange(11.0, 19.0, 1.0 / rate_scale),
                np.arange(21.0, 26.0, 0.08),
            ]
        )
        auto_m = pd.DataFrame(
            {
                "recording_id": [rid, rid],
                "unit_id": ["u1", "u2"],
                "quality_tier": ["SUA_strict", "SUA_lenient"],
                "total_duration_s": [30.0, 30.0],
                "num_spikes": [int(len(sp_u1)), 0],
            }
        )
        auto_p = layout.sua / AUTOMATIC_METRICS_NAME
        auto_m.to_parquet(auto_p, index=False)
        cur_m = auto_m.copy()
        cur_m[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(auto_p)
        cur_m.to_parquet(layout.sua / CURATED_METRICS_NAME, index=False)

        pd.DataFrame({"recording_id": rid, "unit_id": "u1", "time_s": np.sort(sp_u1)}).to_parquet(
            layout.features / "sorted_unit_spikes.parquet", index=False
        )

    freeze_canonical_bundle(deriv, sorter="kilosort4")

    # 5) Run ALL FOUR built-in standard recipes via `mea analyze` / `run_standard_recipe`
    for r_name in ("washin-washout", "dose-response", "cohort-compare"):
        ans = runner.invoke(app, ["analyze", str(proj), "--recipe", r_name])
        assert ans.exit_code == 0, ans.output
        assert (deriv / "recipes" / r_name / "recipe_summary.json").is_file()

    # Run BOTH blocker-challenge submodes (pulse_evoked AND chemical_challenge)
    ans_pulse = run_standard_recipe(deriv, "blocker-challenge", submode="pulse_evoked")
    assert ans_pulse["challenge_submode"] == "pulse_evoked"
    ans_chem = run_standard_recipe(
        deriv, "blocker-challenge", output_dir=deriv / "recipes" / "blocker-challenge-chem", submode="chemical_challenge"
    )
    assert ans_chem["challenge_submode"] == "chemical_challenge"

    # 6) Check `mea status --json` and `mea report`
    st_res = runner.invoke(app, ["status", str(proj), "--json"])
    assert st_res.exit_code == 0, st_res.output
    st_payload = json.loads(st_res.stdout)
    assert st_payload["bundle_locked"] is True
    assert {"washin-washout", "dose-response", "blocker-challenge", "cohort-compare"} <= set(st_payload["completed_recipes"])

    rep_res = runner.invoke(app, ["report", str(proj)])
    assert rep_res.exit_code == 0, rep_res.output
    assert (deriv / "summary_report.html").is_file()
    assert (deriv / "methods_draft.md").is_file()
    methods_txt = (deriv / "methods_draft.md").read_text(encoding="utf-8")
    assert "AxonFlow" in methods_txt
    assert "n = 2 subjects" in methods_txt

    # 7) Now that bundle_lock.json exists, `mea clean --apply` safely deletes ONLY prepared_ap/recording.dat!
    clean_res = runner.invoke(app, ["clean", str(proj), "--apply", "--minimum-gib", "0"])
    assert clean_res.exit_code == 0, clean_res.output
    assert not (ProjectLayout(deriv, "001", "kilosort4").prepared_ap / "recording.dat").exists()
    # Curated SUA and bundle_lock remain 100% intact!
    assert (deriv / "bundle_lock.json").is_file()
    assert (ProjectLayout(deriv, "001", "kilosort4").sua / CURATED_METRICS_NAME).is_file()
