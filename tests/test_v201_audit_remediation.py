"""Comprehensive v2.0.1 acceptance & regression tests for Findings #1–#5, #7–#8, #10–#14."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import maxone_mea
from maxone_mea.cli import app
from maxone_mea.cli_human.excel_sheet import (
    init_experiment_project,
    read_excel_workbook,
    write_excel_workbook,
)
from maxone_mea.cli_human.reports import build_methods_draft
from maxone_mea.downstream import (
    SubjectInferenceEngine,
    freeze_canonical_bundle,
    load_canonical_bundle,
)
from maxone_mea.lfp import build_lfp_recording
from maxone_mea.paths import AUTOMATIC_METRICS_NAME, CURATED_METRICS_NAME, ProjectLayout
from maxone_mea.recipes import run_standard_recipe
from maxone_mea.waveform_review import SOURCE_METRICS_HASH_COLUMN, metrics_file_sha256


def _write_sortable_maxone_h5(
    path: Path,
    *,
    n_channels: int = 16,
    duration_s: float = 18.0,
    fs: float = 20_000.0,
    hpf_hz: float = 300.0,
    unit_specs: list[tuple[int, np.ndarray, float]] | None = None,
    pulse_times_s: list[float] | None = None,
    seed: int = 20261203,
) -> None:
    """Create a 20 kHz MaxOne .raw.h5 with realistic sortable biphasic AP waveforms and saturating stim pulses."""
    rng = np.random.default_rng(seed)
    n_frames = int(round(duration_s * fs))
    traces = 512.0 + rng.normal(0.0, 2.8, size=(n_channels, n_frames))

    # Standard 1.5 ms biphasic extracellular action potential template (30 samples at 20 kHz)
    t_wf = np.linspace(-0.0005, 0.0010, int(round(0.0015 * fs)))
    biphasic = -np.exp(-((t_wf + 0.00005) ** 2) / (2 * (0.00011**2))) + 0.38 * np.exp(
        -((t_wf - 0.00032) ** 2) / (2 * (0.00018**2))
    )
    biphasic /= np.abs(np.min(biphasic))

    for center_ch, spike_times_s, amp_counts in unit_specs or []:
        for t_s in spike_times_s:
            f0 = int(round(float(t_s) * fs)) - int(round(0.0005 * fs))
            f1 = f0 + len(biphasic)
            if 0 <= f0 and f1 <= n_frames:
                traces[center_ch, f0:f1] += float(amp_counts) * biphasic
                if center_ch > 0:
                    traces[center_ch - 1, f0:f1] += 0.45 * float(amp_counts) * biphasic
                if center_ch + 1 < n_channels:
                    traces[center_ch + 1, f0:f1] += 0.45 * float(amp_counts) * biphasic

    # Inject saturating 0.4 ms rail artifacts (`1023` ADC counts) across all channels at pulse_times_s
    pulse_width_frames = max(2, int(round(0.0004 * fs)))
    for p_s in pulse_times_s or []:
        pf0 = int(round(float(p_s) * fs))
        pf1 = min(n_frames, pf0 + pulse_width_frames)
        if 0 <= pf0 < pf1:
            traces[:, pf0:pf1] = 1023.0

    raw = np.clip(np.rint(traces), 0, 1023).astype(np.uint16)
    with h5py.File(path, "w") as h5:
        h5.create_dataset("/version", data=np.array([b"20190530"]))
        h5.create_dataset("/mxw_version", data=np.array([b"25.1.4.2"]))
        h5.create_dataset("/assay/inputs/spike_only", data=np.array([b"false"]))
        base = h5.create_group("/data_store/data0000")
        base.create_dataset("recording_id", data=np.array([b"rec0000"]))
        base.create_dataset("well_id", data=np.array([b"well000"]))
        base.create_dataset("groups/routed/raw", data=raw)
        base.create_dataset("groups/routed/frame_nos", data=np.arange(0, n_frames, dtype=np.int64))
        base.create_dataset("groups/routed/channels", data=np.arange(n_channels, dtype=np.uint16))
        map_dt = np.dtype([("channel", "<i4"), ("electrode", "<i4"), ("x", "<f4"), ("y", "<f4")])
        mapping = np.array(
            [(i, 1000 + i, (i % 4) * 35.0, (i // 4) * 35.0) for i in range(n_channels)],
            dtype=map_dt,
        )
        base.create_dataset("settings/mapping", data=mapping)
        base.create_dataset("settings/sampling", data=np.array([fs], dtype=np.float64))
        base.create_dataset("settings/hpf", data=np.array([hpf_hz], dtype=np.float64))
        base.create_dataset("settings/gain", data=np.array([512.0], dtype=np.float64))
        base.create_dataset("settings/lsb", data=np.array([3.3 / 1024], dtype=np.float64))
        wells = h5.create_group("/wells/well000")
        wells["rec0000"] = base


# --------------------------------------------------------------------------- #
# 1. Findings #1, #2, #3, #4, #13: Real Parallel Prepare, Stim Blanking,
#    High-K+ Challenge Protection, Non-Default Sorter (`mountainsort5`),
#    Export Review HTML, and Re-Curation Spike Refresh in `mea resume`
# --------------------------------------------------------------------------- #
def test_real_upstream_parallel_prepare_sorting_stim_highk_and_recuration_refresh(tmp_path: Path) -> None:
    assert maxone_mea.__version__ == "2.0.9"
    runner = CliRunner()

    raw_dir = tmp_path / "raw_h5"
    raw_dir.mkdir()
    rng = np.random.default_rng(77)

    # 10 saturating 20 Hz pulses starting at 7.0s (inside blocker phase [6, 12)s)
    pulses_s = [7.0 + k * 0.05 for k in range(10)]
    # Unit A on ch 2: steady 20 Hz in baseline [0, 6)s + blocker [6, 12)s + evoked spikes 4 ms after each pulse,
    # then enters complete depolarization block (0 spikes) during High-K+ challenge [12, 18)s!
    u_a_base = np.arange(0.25, 5.75, 1.0 / 20.0)
    u_a_blk = np.arange(6.25, 11.75, 1.0 / 20.0)
    u_a_times = np.sort(
        np.concatenate(
            [
                u_a_base + rng.uniform(-0.003, 0.003, size=len(u_a_base)),
                u_a_blk + rng.uniform(-0.003, 0.003, size=len(u_a_blk)),
                np.array([p + 0.004 for p in pulses_s]),
            ]
        )
    )
    # Unit B on ch 13: fires steadily at ~25 Hz across [0, 12)s as a second distinct high-SNR neuron
    u_b_times = np.linspace(0.3, 11.7, 280)

    h5_file = raw_dir / "rec01.raw.h5"
    _write_sortable_maxone_h5(
        h5_file,
        n_channels=16,
        duration_s=18.0,
        fs=20_000.0,
        hpf_hz=300.0,
        unit_specs=[(2, u_a_times, 115.0), (13, u_b_times, 115.0)],
        pulse_times_s=pulses_s,
    )

    # Write compact test config using parallel n_jobs=2 to verify multiprocessing BasePreprocessor serialization!
    cfg_file = tmp_path / "fast_sort.yaml"
    cfg_file.write_text(
        "\n".join(
            [
                "extends: maxwell_pharmacology.yaml",
                "events:",
                "  transition_exclude_before_s: 0.2",
                "  transition_exclude_after_s: 0.2",
                "sorting:",
                "  n_jobs: 2",
                "  chunk_duration: 3s",
                "  progress_bar: false",
                "postprocessing:",
                "  presence_ratio_bin_duration_s: 2.0",
                "  compute_spike_locations: false",
                "  compute_principal_components: false",
                "",
            ]
        ),
        encoding="utf-8",
    )

    proj = tmp_path / "blocker_proj"
    res_init = runner.invoke(
        app,
        ["init", "--h5-dir", str(raw_dir), "--out", str(proj), "--template", "blocker-challenge", "--config", str(cfg_file)],
    )
    assert res_init.exit_code == 0, res_init.output

    # Configure explicit 3-phase blocker + High-K+ challenge + 10-pulse 20 Hz train in Excel
    sheet_path = proj / "experiment_sheet.xlsx"
    wb = read_excel_workbook(sheet_path)
    rec_id = str(wb["Recordings"]["recording_id"].iloc[0])
    wb["Phases"] = pd.DataFrame(
        [
            {"recording_id": rec_id, "event_id": "ev_base", "phase": "baseline_ACSF", "condition": "ACSF", "role": "baseline", "concentration_uM": 0.0, "start_time": "0", "stop_time": "6"},
            {"recording_id": rec_id, "event_id": "ev_blk", "phase": "blocker_NBQX", "condition": "NBQX", "role": "pretreatment_blocker", "concentration_uM": 10.0, "start_time": "6", "stop_time": "12"},
            {"recording_id": rec_id, "event_id": "ev_hk", "phase": "challenge_high_k", "condition": "HighK", "role": "challenge_depolarizing", "concentration_uM": 25000.0, "start_time": "12", "stop_time": "END"},
        ]
    )
    wb["Phases"]["confirm_status"] = "confirmed"
    wb["Pulses"] = pd.DataFrame(
        [
            {
                "recording_id": rec_id,
                "train_id": "t_20hz",
                "stim_type": "electrical",
                "pulse_time_s": pd.NA,
                "start_time": "7.0",
                "stop_time": "8.0",
                "frequency_hz": 20.0,
                "n_pulses": 10,
                "blank_before_ms": 0.2,
                "blank_after_ms": 1.0,
            }
        ]
    )
    write_excel_workbook(sheet_path, wb)

    # Run `mea precheck`: verifies closed-loop QC + pulse-exempt artifact scan
    res_pre = runner.invoke(app, ["precheck", str(proj)])
    assert res_pre.exit_code == 0, res_pre.output

    deriv = proj / "derivatives"
    bad_precheck = pd.read_parquet(deriv / "recordings" / rec_id / "artifacts" / "bad_intervals.parquet")
    # None of the 10 saturating pulses in [7.0, 7.45]s may trigger wide saturation masks!
    sat_in_train = bad_precheck.loc[(bad_precheck["stop_s"] > 6.9) & (bad_precheck["start_s"] < 7.6)]
    assert sat_in_train.empty, f"Pulse train falsely masked during precheck: {sat_in_train}"

    # Verify Finding #13 on `--dry-run`: `--sorter mountainsort5` directs EVERY stage path to `mountainsort5`
    dry_proc = subprocess.run(
        [sys.executable, "-m", "maxone_mea.cli", "upstream", str(proj), "--sorter", "mountainsort5", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "spikes/mountainsort5/sorting" in dry_proc.stdout
    assert "group/mountainsort5/waveform_review" in dry_proc.stdout
    assert "spikes/kilosort4" not in dry_proc.stdout

    import spikeinterface.sorters as ss

    if "mountainsort5" not in ss.installed_sorters():
        pytest.skip("Optional sorter 'mountainsort5' is not installed (install axonflow[sorting])")

    # Run REAL `mea upstream --sorter mountainsort5` (executes parallel `prepare` + `mountainsort5` + `postprocess` + `export-waveform-review`)!
    res_up = runner.invoke(app, ["upstream", str(proj), "--sorter", "mountainsort5"])
    assert res_up.exit_code == 0, res_up.output

    lay_ms5 = ProjectLayout(deriv, rec_id, "mountainsort5", deriv / "metadata" / "events.csv")
    assert (lay_ms5.prepared_ap / "recording.dat").is_file()
    assert (lay_ms5.sorting / "sorting").is_dir()
    assert (deriv / "group" / "mountainsort5" / "waveform_review" / "spike_waveform_review.html").is_file()

    # Finding #2 check: bad_intervals stayed identical after upstream (pulses preserved) AND 4 ms post-pulse spikes survived prepare!
    bad_after_up = pd.read_parquet(lay_ms5.artifacts / "bad_intervals.parquet")
    pd.testing.assert_frame_equal(bad_precheck, bad_after_up)
    prep_man = json.loads((lay_ms5.prepared_ap / "run_manifest.json").read_text(encoding="utf-8"))
    assert prep_man["extra"]["n_pulses_blanked"] == 10
    prep_rec, _ = maxone_mea.sorting.load_prepared_binary(
        lay_ms5.prepared_ap / "recording.dat",
        lay_ms5.prepared_ap / "recording_metadata.json",
    )
    # Check evoked spike trough 4.0 ms after pulse #1 (7.004s -> frame 140080) on channel 2 is intact, while pulse rail at 7.0002s was blanked!
    evoked_win = prep_rec.get_traces(start_frame=140065, end_frame=140105)[:, 2]
    blanked_rail = prep_rec.get_traces(start_frame=140000, end_frame=140008)[:, 2]
    assert float(np.max(np.abs(evoked_win))) > 25.0
    assert float(np.max(np.abs(blanked_rail))) < 25.0

    # Finding #3 check: `postprocess/run_manifest.json` binds `events.csv` and computes `presence_ratio_reference_span`!
    post_man = json.loads((lay_ms5.sua / "run_manifest.json").read_text(encoding="utf-8"))
    assert str((deriv / "metadata" / "events.csv").resolve()) in post_man["input_fingerprints"]
    auto_metrics = pd.read_parquet(lay_ms5.sua / AUTOMATIC_METRICS_NAME)
    assert "presence_ratio_reference_span" in auto_metrics.columns
    assert (auto_metrics["presence_ratio_reference_span"] >= auto_metrics["presence_ratio_valid_time"]).all()

    # Finding #4 check: Exclude first reviewable unit in `resume`, then re-curate to RE-INCLUDE it -> spikes must NOT become 0!
    rev_index = pd.read_csv(
        deriv / "group" / "mountainsort5" / "waveform_review" / "waveform_review_index.csv",
        dtype=str,
    )
    assert len(rev_index) >= 1
    target_ukey = str(rev_index.iloc[0]["unit_key"])
    target_uid = str(rev_index.iloc[0]["unit_id"])
    fp_str = str(rev_index.iloc[0]["review_fingerprint"])

    csv_exclude_one = tmp_path / "review_drop_first.csv"
    def reviewed_row(r):
        return {
            "reviewer": "Regression fixture", "note": "",
            **{field: str(r[field]) for field in (
                "unit_key", "no", "recording_id", "unit_id", "source_metrics_sha256"
            )},
        }

    rows_drop = [
        {
            **reviewed_row(r),
            "manual_decision": "delete" if str(r["unit_key"]) == target_ukey else "pass",
            "review_fingerprint": fp_str,
        }
        for _, r in rev_index.iterrows()
    ]
    pd.DataFrame(rows_drop).to_csv(csv_exclude_one, index=False)
    res_resume1 = runner.invoke(app, ["resume", str(proj), "--review-csv", str(csv_exclude_one)])
    assert res_resume1.exit_code == 0, res_resume1.output
    b1 = load_canonical_bundle(deriv)
    assert target_uid not in b1.unit_spike_trains(rec_id)

    # Now re-review keeping ALL units (`target_uid` restored!).
    # First verify that if someone calls `freeze_canonical_bundle` directly right after `apply-waveform-curation`
    # WITHOUT refreshing `sorted_unit_spikes.parquet`, `freeze_canonical_bundle` REFUSES the stale spike table!
    csv_keep_all = tmp_path / "review_keep_all.csv"
    pd.DataFrame(
        [{**reviewed_row(r), "manual_decision": "pass", "review_fingerprint": fp_str} for _, r in rev_index.iterrows()]
    ).to_csv(csv_keep_all, index=False)
    assert (
        runner.invoke(
            app,
            [
                "apply-waveform-curation",
                "--derivatives",
                str(deriv),
                "--sorter",
                "mountainsort5",
                "--browser-csv",
                str(csv_keep_all),
            ],
        ).exit_code
        == 0
    )
    with pytest.raises(ValueError, match="stale sorted_unit_spikes.parquet"):
        freeze_canonical_bundle(deriv, sorter="mountainsort5")

    # Now run `mea resume --review-csv review_keep_all.csv` -> automatically refreshes `unit-features` and restores all spikes!
    res_resume2 = runner.invoke(app, ["resume", str(proj), "--review-csv", str(csv_keep_all)])
    assert res_resume2.exit_code == 0, res_resume2.output
    b2 = load_canonical_bundle(deriv)
    restored_trains = b2.unit_spike_trains(rec_id)
    assert target_uid in restored_trains
    assert len(restored_trains[target_uid]) > 50, "Re-included unit lost its spikes after re-curation!"


# --------------------------------------------------------------------------- #
# 2. Finding #1 (LFP Preprocessor Serialization), Finding #5 (Missing Mask
#    Refusal), and Finding #12 (Cleared Pulse Sheet Cleanup)
# --------------------------------------------------------------------------- #
def test_lfp_custom_reference_multiprocessing_and_missing_mask_and_zero_pulse_guards(tmp_path: Path) -> None:
    h5_lfp = tmp_path / "wideband_1hz.raw.h5"
    _write_sortable_maxone_h5(h5_lfp, n_channels=12, duration_s=4.0, fs=2000.0, hpf_hz=1.0)
    qc_df = pd.DataFrame(
        {
            "channel_id": [str(i) for i in range(12)],
            "is_good": [True] * 12,
            "x_um": [(i % 4) * 60.0 for i in range(12)],
            "y_um": [(i // 4) * 60.0 for i in range(12)],
            "mad_sigma_count": [2.0] * 12,
        }
    )
    # Test multiprocessing `recording.save(..., n_jobs=2)` on `local_annulus` LFP preprocessor
    lfp_rec = build_lfp_recording(
        h5_lfp,
        {
            "reference": "median",
            "reference_scope": "local_annulus",
            "annulus_radius_um": [40.0, 200.0],
            "freq_min_hz": 1.0,
            "freq_max_hz": 100.0,
            "target_fs_hz": 500.0,
            "filter_margin_ms": 200.0,
        },
        channel_qc=qc_df,
    )
    saved_lfp = lfp_rec.save(folder=tmp_path / "lfp_mp_cache", format="binary", n_jobs=2, chunk_duration="2s", progress_bar=False)
    assert saved_lfp.get_num_channels() == 12

    # Finding #12: Compile with 2s pulse -> clear Pulses sheet -> recompile -> stale pulses.csv & stim_pulses.parquet removed!
    proj = tmp_path / "pulse_clean_proj"
    init_experiment_project(h5_lfp, proj, protocol_template="washin-washout")
    sheet = proj / "experiment_sheet.xlsx"
    wb = read_excel_workbook(sheet)
    lfp_rid = str(wb["Recordings"]["recording_id"].iloc[0])
    wb["Pulses"] = pd.DataFrame(
        [{"recording_id": lfp_rid, "train_id": "t1", "stim_type": "electrical", "pulse_time_s": 2.0, "start_time": pd.NA, "stop_time": pd.NA, "frequency_hz": pd.NA, "n_pulses": pd.NA, "blank_before_ms": 0.2, "blank_after_ms": 1.0}]
    )
    write_excel_workbook(sheet, wb)
    runner = CliRunner()
    assert runner.invoke(app, ["precheck", str(proj)]).exit_code == 0
    meta_dir = proj / "derivatives" / "metadata"
    art_dir = proj / "derivatives" / "recordings" / lfp_rid / "artifacts"
    assert (meta_dir / "pulses.csv").is_file()
    assert (art_dir / "stim_pulses.parquet").is_file()

    # Now clear Pulses sheet and rerun precheck -> both pulses.csv and stim_pulses.parquet MUST disappear!
    wb["Pulses"] = wb["Pulses"].iloc[0:0].copy()
    write_excel_workbook(sheet, wb)
    assert runner.invoke(app, ["precheck", str(proj)]).exit_code == 0
    assert not (meta_dir / "pulses.csv").exists()
    assert not (art_dir / "stim_pulses.parquet").exists()

    # Finding #5: Removing `bad_intervals.parquet` from 1 of 3 recordings MUST block `freeze_canonical_bundle` AND `load_canonical_bundle`
    deriv3 = tmp_path / "deriv3"
    (deriv3 / "metadata").mkdir(parents=True)
    recs, evs = [], []
    for rid in ("r1", "r2", "r3"):
        recs.append({"recording_id": rid, "recording_path": f"/arch/{rid}.h5", "experimental_unit_id": rid, "subject_id": rid, "group": "WT"})
        evs.append({"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0})
        lay = ProjectLayout(deriv3, rid, "kilosort4")
        for d in (lay.qc, lay.artifacts, lay.sua, lay.features):
            d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"channel_id": ["0"], "is_good": [True]}).to_parquet(lay.artifacts / "channel_qc_effective.parquet", index=False)
        pd.DataFrame(columns=["recording_id", "channel_id", "start_s", "stop_s", "reason", "source"]).to_parquet(
            lay.artifacts / "bad_intervals.parquet", index=False
        )
        (lay.artifacts / "artifact_scan_summary.json").write_text(
            '{"n_bad_intervals": 0, "full_recording_scanned": true}\n', encoding="utf-8"
        )
        am = pd.DataFrame(
            {"recording_id": [rid], "unit_id": ["u1"], "quality_tier": ["SUA_strict"], "total_duration_s": [60.0], "num_spikes": [1]}
        )
        am_p = lay.sua / AUTOMATIC_METRICS_NAME
        am.to_parquet(am_p, index=False)
        cm = am.copy()
        cm[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(am_p)
        cm.to_parquet(lay.sua / CURATED_METRICS_NAME, index=False)
        pd.DataFrame({"recording_id": [rid], "unit_id": ["u1"], "time_s": [5.0]}).to_parquet(
            lay.features / "sorted_unit_spikes.parquet", index=False
        )
    pd.DataFrame(recs).to_csv(deriv3 / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(evs).to_csv(deriv3 / "metadata" / "events.csv", index=False)

    missing_bad = deriv3 / "recordings" / "r2" / "artifacts" / "bad_intervals.parquet"
    saved_bytes = missing_bad.read_bytes()
    missing_bad.unlink()
    with pytest.raises(FileNotFoundError, match="Missing required artifact mask"):
        freeze_canonical_bundle(deriv3, sorter="kilosort4")

    missing_bad.write_bytes(saved_bytes)
    freeze_canonical_bundle(deriv3, sorter="kilosort4")
    missing_bad.unlink()
    with pytest.raises(RuntimeError, match="missing r2:bad_intervals"):
        load_canonical_bundle(deriv3, verify_hashes=True)


# --------------------------------------------------------------------------- #
# 3. Findings #7, #8, #10, #14: Multi-Arm `cohort-compare`, Zero-Exposure NaN,
#    4-State Evidence-Gated Methods Draft, and Fold-Local RobustScaler
# --------------------------------------------------------------------------- #
def test_multiarm_cohort_compare_zero_exposure_methods_states_and_fold_scaler(tmp_path: Path) -> None:
    # A) Finding #8: Zero observable duration (`valid_duration_s == 0`, `firing_rate_hz == NaN`) -> `active_entity_fraction` is NaN, NEVER 0.0!
    rec_meta = pd.DataFrame(
        [{"recording_id": "r1", "experimental_unit_id": "s1", "subject_id": "m1", "group": "SNI"}]
    )
    eng = SubjectInferenceEngine(rec_meta)
    zero_exp_units = pd.DataFrame(
        [
            {"recording_id": "r1", "unit_id": "u1", "phase": "masked_drug", "valid_duration_s": 0.0, "firing_rate_hz": np.nan},
            {"recording_id": "r1", "unit_id": "u2", "phase": "masked_drug", "valid_duration_s": 0.0, "firing_rate_hz": np.nan},
            {"recording_id": "r1", "unit_id": "u1", "phase": "baseline", "valid_duration_s": 60.0, "firing_rate_hz": 4.0},
            {"recording_id": "r1", "unit_id": "u2", "phase": "baseline", "valid_duration_s": 60.0, "firing_rate_hz": 0.0},
        ]
    )
    agg = eng.aggregate_to_inference_units(zero_exp_units, label_column="phase").set_index("analysis_label")
    assert agg.loc["masked_drug", "n_observable_entities"] == 0
    assert np.isnan(agg.loc["masked_drug", "active_entity_fraction"])
    assert agg.loc["baseline", "n_observable_entities"] == 2
    assert agg.loc["baseline", "active_entity_fraction"] == pytest.approx(0.5)

    # B) Finding #7 & #14: 20-animal multi-arm cohort with arm-specific drug phase names (`drug_Vehicle`, `drug_Ketamine`, ...)
    deriv = tmp_path / "cohort20"
    (deriv / "metadata").mkdir(parents=True)
    rec_rows, ev_rows = [], []
    arms_spec = [
        *[("Sham", "Vehicle", f"sh_{i}") for i in range(1, 5)],
        *[("SNI", "Vehicle", f"sv_{i}") for i in range(1, 5)],
        *[("SNI", "Ketamine", f"sk_{i}") for i in range(1, 5)],
        *[("SNI", "CmpdA", f"sc_{i}") for i in range(1, 5)],
        *[("SNI", "CmpdB", f"sb_{i}") for i in range(1, 5)],
    ]
    for grp, arm, sid in arms_spec:
        rec_rows.append(
            {
                "recording_id": sid,
                "recording_path": f"/arch/{sid}.h5",
                "experimental_unit_id": sid,
                "subject_id": sid,
                "group": grp,
                "treatment_arm": arm,
            }
        )
        ev_rows.extend(
            [
                {"recording_id": sid, "event_id": "e1", "phase": "baseline_VEH", "condition": "VEH", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                {"recording_id": sid, "event_id": "e2", "phase": f"drug_{arm}", "condition": arm, "role": "drug", "start_s": 60.0, "stop_s": 120.0},
            ]
        )
        lay = ProjectLayout(deriv, sid, "kilosort4")
        for d in (lay.qc, lay.artifacts, lay.sua, lay.features):
            d.mkdir(parents=True, exist_ok=True)
        (lay.qc / "qc_summary.json").write_text('{"n_channels": 25, "n_good_channels": 24, "sampling_rate_hz": 20000}\n', encoding="utf-8")
        pd.DataFrame({"channel_id": ["0"], "is_good": [True]}).to_parquet(lay.artifacts / "channel_qc_effective.parquet", index=False)
        pd.DataFrame(columns=["recording_id", "channel_id", "start_s", "stop_s", "reason", "source"]).to_parquet(
            lay.artifacts / "bad_intervals.parquet", index=False
        )
        (lay.artifacts / "artifact_scan_summary.json").write_text(
            '{"n_bad_intervals": 0, "full_recording_scanned": true}\n', encoding="utf-8"
        )
        b_n = 120 if grp == "Sham" else 420
        p_n = 120 if arm in {"Ketamine", "CmpdA"} else (400 if grp == "SNI" else 115)
        t_sp = np.concatenate([np.linspace(1.0, 59.0, b_n), np.linspace(61.0, 119.0, p_n)])
        am = pd.DataFrame(
            {
                "recording_id": [sid],
                "unit_id": ["u1"],
                "quality_tier": ["SUA_strict"],
                "total_duration_s": [120.0],
                "num_spikes": [int(len(t_sp))],
            }
        )
        am_p = lay.sua / AUTOMATIC_METRICS_NAME
        am.to_parquet(am_p, index=False)
        cm = am.copy()
        cm[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(am_p)
        cm.to_parquet(lay.sua / CURATED_METRICS_NAME, index=False)
        pd.DataFrame({"recording_id": sid, "unit_id": "u1", "time_s": t_sp}).to_parquet(
            lay.features / "sorted_unit_spikes.parquet", index=False
        )

    pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)

    # Finding #10 State 2 check BEFORE lock (sorted/curated on disk, no bundle_lock.json yet -> PARTIAL / UNLOCKED)
    m_unlocked = build_methods_draft(deriv)
    assert "PARTIAL / UNLOCKED" in m_unlocked
    assert "underwent mandatory, SHA-256 hash-bound human waveform inspection" not in m_unlocked

    # Finding #10 State 1 check (precheck-only project -> PENDING — NOT YET EXECUTED)
    deriv_pre_only = tmp_path / "pre_only"
    (deriv_pre_only / "metadata").mkdir(parents=True)
    pd.DataFrame(rec_rows[:2]).to_csv(deriv_pre_only / "metadata" / "recordings.csv", index=False)
    for r_item in rec_rows[:2]:
        rid = r_item["recording_id"]
        q_d = deriv_pre_only / "recordings" / rid / "qc"
        a_d = deriv_pre_only / "recordings" / rid / "artifacts"
        q_d.mkdir(parents=True)
        a_d.mkdir(parents=True)
        (q_d / "qc_summary.json").write_text('{"n_channels": 25, "n_good_channels": 25, "sampling_rate_hz": 20000}\n', encoding="utf-8")
        (a_d / "artifact_scan_summary.json").write_text('{"n_bad_intervals": 0}\n', encoding="utf-8")
    m_pre = build_methods_draft(deriv_pre_only)
    assert "PENDING — NOT YET EXECUTED" in m_pre
    assert "was sorted across all experimental phases" not in m_pre

    # Finding #10 State 3 check (locked with `ignore_manual_curation=True` -> discloses bypass!)
    freeze_canonical_bundle(deriv, sorter="kilosort4", ignore_manual_curation=True)
    m_bypass = build_methods_draft(deriv)
    assert "Manual Review Bypassed" in m_bypass
    assert "have NOT undergone human waveform inspection" in m_bypass

    # Finding #10 State 4 check (locked with full manual curation -> publication text)
    freeze_canonical_bundle(deriv, sorter="kilosort4", ignore_manual_curation=False)
    res_cc = run_standard_recipe(deriv, "cohort-compare", minimum_n_for_test=4)
    m_full = build_methods_draft(deriv)
    # The legacy fixture has no record of whether stale metrics were allowed.
    assert "Review-to-source binding requires verification" in m_full
    assert "SHA-256 hash-bound human waveform inspection" not in m_full

    # Verify Finding #7: `cohort-compare` matched all 3 SNI treatment arms (4 animals each) against SNI Vehicle (4 animals, NOT 8!)
    assert res_cc["vehicle_did_executed"] is True
    did_tbl = pd.read_parquet(deriv / "recipes" / "cohort-compare" / "vehicle_did_statistics.parquet")
    assert set(did_tbl["group"]) == {"SNI"}
    assert set(did_tbl["treatment_arm"]) == {"Ketamine", "CmpdA", "CmpdB"}
    assert (did_tbl["n_vehicle_subjects"] == 4).all()
    assert (did_tbl["n_treatment_subjects"] == 4).all()

    # Verify Finding #14: `score_drug_rescue_trajectories` reports `fold_local_train_subjects_only`
    subj_stage = pd.read_parquet(deriv / "recipes" / "cohort-compare" / "subject_semantic_stage_summary.parquet")
    eng20 = SubjectInferenceEngine(pd.DataFrame(rec_rows), minimum_n_for_test=4)
    _, model_info = eng20.score_drug_rescue_trajectories(
        subj_stage,
        feature_columns=["firing_rate_hz", "active_entity_fraction"],
        healthy_group="Sham",
        disease_group="SNI",
        baseline_label="baseline",
        post_label="post_treatment",
        vehicle_arm="Vehicle",
        reference_rescue_arm="Ketamine",
    )
    assert model_info["oof_scaling_scope"] == "fold_local_train_subjects_only"


# --------------------------------------------------------------------------- #
# 4. Finding #11: Build Pure 2.0.1 Wheel & Execute Project Commands Outside Repo
# --------------------------------------------------------------------------- #
def test_built_wheel_executes_project_commands_outside_source_tree(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    wheel_dir = tmp_path / "dist_wheel"
    wheel_dir.mkdir()

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            str(repo_root),
            "--no-deps",
            "--no-build-isolation",
            "-w",
            str(wheel_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = list(wheel_dir.glob("axonflow_mea-2.0.9-*.whl"))
    assert len(wheels) == 1, f"Expected axonflow_mea 2.0.9 wheel, got {list(wheel_dir.iterdir())}"

    # Extract wheel into an isolated site-packages folder completely outside the source repository!
    isolated_site = tmp_path / "isolated_site"
    with zipfile.ZipFile(wheels[0]) as zf:
        zf.extractall(isolated_site)

    # Verify packaged configs and workflows exist inside the wheel itself
    assert (isolated_site / "maxone_mea" / "bundled_configs" / "default.yaml").is_file()
    assert (isolated_site / "maxone_mea" / "bundled_configs" / "maxwell_pharmacology.yaml").is_file()
    assert (isolated_site / "maxone_mea" / "bundled_workflows" / "run_mea_pipeline.py").is_file()
    assert (isolated_site / "maxone_mea" / "cli_human" / "cache_cleaner.py").is_file()

    work_outside = tmp_path / "external_user_workspace"
    work_outside.mkdir()
    raw_dir = work_outside / "raw"
    raw_dir.mkdir()
    _write_sortable_maxone_h5(raw_dir / "w01.raw.h5", n_channels=8, duration_s=12.0, fs=2000.0, hpf_hz=300.0)

    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    clean_env["PYTHONPATH"] = str(isolated_site)

    def _run_isolated(*cli_args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-I" if False else "-m", "maxone_mea.cli", *cli_args],
            cwd=str(work_outside),
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )

    # Confirm imports resolve strictly from `isolated_site`, NOT `repo_root/src`!
    loc_check = subprocess.run(
        [sys.executable, "-c", "import maxone_mea; print(maxone_mea.__file__)"],
        cwd=str(work_outside),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert str(isolated_site) in loc_check.stdout.strip()

    proj = work_outside / "wheel_proj"
    r1 = _run_isolated("init", "--h5-dir", str(raw_dir), "--out", str(proj))
    assert r1.returncode == 0, r1.stderr + r1.stdout

    r2 = _run_isolated("precheck", str(proj))
    assert r2.returncode == 0, r2.stderr + r2.stdout
    assert (proj / "derivatives" / "qc_report.html").is_file()

    r3 = _run_isolated("upstream", str(proj), "--sorter", "mountainsort5", "--dry-run")
    assert r3.returncode == 0, r3.stderr + r3.stdout
    assert "spikes/mountainsort5/sorting" in r3.stdout

    r4 = _run_isolated("clean", str(proj))
    assert r4.returncode == 0, r4.stderr + r4.stdout
    assert "DRY RUN" in r4.stdout
    r4_json = _run_isolated("clean", str(proj), "--json")
    assert r4_json.returncode == 0, r4_json.stderr + r4_json.stdout
    assert '"mode": "dry_run"' in r4_json.stdout

    # v2.0.2 Finding #8: Bare bundled config name (`--config maxwell_pharmacology.yaml`) works
    # directly in `bundled_workflows.run_mea_pipeline` from an external working directory!
    deriv_wheel = proj / "derivatives"
    r5 = subprocess.run(
        [
            sys.executable,
            "-m",
            "maxone_mea.bundled_workflows.run_mea_pipeline",
            "--recordings",
            str(deriv_wheel / "metadata" / "recordings.csv"),
            "--events",
            str(deriv_wheel / "metadata" / "events.csv"),
            "--config",
            "maxwell_pharmacology.yaml",
            "--output-root",
            str(deriv_wheel),
            "--stages",
            "qc",
        ],
        cwd=str(work_outside),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r5.returncode == 0, r5.stderr + r5.stdout
    assert "maxwell_pharmacology.yaml" in r5.stdout

    # Also test `--stages lfp-pac --execute` with bare config name on the 300 Hz recording (executes and records eligibility cleanly)
    r6 = subprocess.run(
        [
            sys.executable,
            "-m",
            "maxone_mea.bundled_workflows.run_mea_pipeline",
            "--recordings",
            str(deriv_wheel / "metadata" / "recordings.csv"),
            "--events",
            str(deriv_wheel / "metadata" / "events.csv"),
            "--config",
            "maxwell_pharmacology.yaml",
            "--output-root",
            str(deriv_wheel),
            "--stages",
            "lfp-pac",
            "--execute",
        ],
        cwd=str(work_outside),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r6.returncode == 0, r6.stderr + r6.stdout
