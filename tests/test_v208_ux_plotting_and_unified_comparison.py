"""v2.0.8 UX & scientific reliability regressions: publication plotting, preflight inspector,
unified methodology-locked cohort comparison, CustomAnalysisSession subset scope, and resume network."""

from __future__ import annotations

import json
from pathlib import Path

import axonflow
import axonflow_mea
import maxone_mea
import numpy as np
import pandas as pd
import pytest

from maxone_mea.downstream import (
    ComparisonSpec,
    CustomAnalysisSession,
    ExposureClock,
    SubjectInferenceEngine,
    build_cohort_palette,
    format_bundle_inspection_markdown,
    freeze_canonical_bundle,
    inspect_bundle_capabilities,
    load_canonical_bundle,
    plot_paired_trajectory_and_shift_panel,
    plot_raster_and_dual_psth,
    plot_unified_group_comparison_grid,
    plot_waveform_and_array_atlas,
    run_unified_cohort_comparison,
    validate_custom_analysis_dir,
)
from maxone_mea.paths import AUTOMATIC_METRICS_NAME, CURATED_METRICS_NAME, ProjectLayout
from maxone_mea.waveform_review import SOURCE_METRICS_HASH_COLUMN, metrics_file_sha256


def _det_spikes(start_s: float, stop_s: float, rate_hz: float) -> np.ndarray:
    dur = max(0.0, stop_s - start_s)
    n = round(dur * rate_hz)
    if n <= 0:
        return np.empty(0, dtype=float)
    step = dur / n
    return start_s + (np.arange(n, dtype=float) + 0.5) * step


def _make_locked_cohort(tmp_path: Path) -> Path:
    deriv = tmp_path / "derivatives"
    (deriv / "metadata").mkdir(parents=True)
    rec_rows, ev_rows = [], []
    specs = [
        *[("WT", "Vehicle", f"wt_v{i}", 2.0, 2.0, 2.0) for i in range(1, 5)],
        *[("KO", "Vehicle", f"ko_v{i}", 6.0, 5.8, 5.7) for i in range(1, 5)],
        *[("KO", "DrugX", f"ko_d{i}", 6.2, 2.4, 4.5) for i in range(1, 5)],
    ]
    coords = [("u1", 20.0, 30.0, 0.30, 0.18), ("u2", 90.0, 40.0, 0.62, 0.33), ("u3", 400.0, 200.0, 0.55, 0.29)]
    for grp, arm, rid, r_b, r_d, r_w in specs:
        rec_rows.append(
            {
                "recording_id": rid,
                "recording_path": f"/arch/{rid}.h5",
                "experimental_unit_id": rid,
                "subject_id": rid,
                "group": grp,
                "treatment_arm": arm,
            }
        )
        ev_rows.extend(
            [
                {"recording_id": rid, "event_id": "e1", "phase": "baseline_ACSF", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
                {"recording_id": rid, "event_id": "e2", "phase": "drug_main", "condition": arm, "role": "drug", "start_s": 60.0, "stop_s": 120.0},
                {"recording_id": rid, "event_id": "e3", "phase": "washout", "condition": "ACSF", "role": "washout", "start_s": 120.0, "stop_s": 180.0},
            ]
        )
        lay = ProjectLayout(deriv, rid, "kilosort4")
        for folder in (lay.qc, lay.artifacts, lay.sua, lay.features):
            folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [{"channel_id": str(i), "x_um": x, "y_um": y, "is_good": True} for i, (_, x, y, _, _) in enumerate(coords)]
        ).to_parquet(lay.artifacts / "channel_qc_effective.parquet", index=False)
        pd.DataFrame(columns=["recording_id", "channel_id", "start_s", "stop_s", "reason", "source"]).to_parquet(
            lay.artifacts / "bad_intervals.parquet", index=False
        )
        (lay.artifacts / "artifact_scan_summary.json").write_text(
            json.dumps({"n_bad_intervals": 0, "full_recording_scanned": True}) + "\n",
            encoding="utf-8",
        )
        sp_all, qm_rows, wf_rows = [], [], []
        for idx_u, (uid, x, y, tp, hw) in enumerate(coords):
            ts = np.concatenate(
                [_det_spikes(0.0, 60.0, r_b), _det_spikes(60.0, 120.0, r_d), _det_spikes(120.0, 180.0, r_w)]
            )
            qm_rows.append(
                {
                    "recording_id": rid,
                    "unit_id": uid,
                    "extremum_channel_id": str(idx_u),
                    "x_um": x,
                    "y_um": y,
                    "quality_tier": "SUA_strict",
                    "total_duration_s": 180.0,
                    "num_spikes": int(len(ts)),
                }
            )
            wf_rows.append(
                {
                    "recording_id": rid,
                    "unit_id": uid,
                    "main_channel_id": str(idx_u),
                    "unit_x_um": x,
                    "unit_y_um": y,
                    "waveform_metric_valid": True,
                    "trough_to_peak_ms_upsampled": tp,
                    "negative_half_width_ms_upsampled": hw,
                }
            )
            sp_all.append(
                pd.DataFrame({"recording_id": rid, "unit_id": uid, "time_s": ts, "time_is_good": True})
            )
        auto_p = lay.sua / AUTOMATIC_METRICS_NAME
        auto_df = pd.DataFrame(qm_rows)
        auto_df.to_parquet(auto_p, index=False)
        cur_df = auto_df.copy()
        cur_df[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(auto_p)
        cur_df.to_parquet(lay.sua / CURATED_METRICS_NAME, index=False)
        pd.DataFrame(wf_rows).to_parquet(lay.sua / "unit_waveform_features.parquet", index=False)
        pd.concat(sp_all, ignore_index=True).to_parquet(lay.features / "sorted_unit_spikes.parquet", index=False)

    pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4")
    return deriv


def test_unlocked_sliding_pkpd_never_advertises_ready(tmp_path: Path) -> None:
    deriv = _make_locked_cohort(tmp_path)
    assert inspect_bundle_capabilities(deriv)["feasibility"]["sliding_pkpd"]["feasible"]
    (deriv / "bundle_lock.json").unlink()
    status = inspect_bundle_capabilities(deriv)["feasibility"]["sliding_pkpd"]
    assert not status["feasible"] and not status["recommended_cli"]
    assert "bundle_lock.json" in status["reason"] and "Ready" not in status["reason"]


def test_v208_version_preflight_and_unified_comparison(tmp_path: Path) -> None:
    assert maxone_mea.__version__ == "2.0.8"
    assert axonflow.__version__ == "2.0.8"
    assert axonflow_mea.__version__ == "2.0.8"

    deriv = _make_locked_cohort(tmp_path)

    # 1) Preflight inspector
    report = inspect_bundle_capabilities(deriv)
    assert report["bundle_locked"] is True
    assert report["n_recordings"] == 12
    assert report["detected_healthy_group"] == "WT"
    assert report["detected_disease_group"] == "KO"
    assert report["detected_vehicle_arm"] == "Vehicle"
    assert report["feasibility"]["unified_comparison"]["feasible"] is True
    assert report["feasibility"]["lfp_analysis"]["feasible"] == bool(report["lfp_band_power_recordings"])
    assert "already generated" not in report["feasibility"]["lfp_analysis"]["reason"]
    md = format_bundle_inspection_markdown(report)
    assert "Cohort Replicate Matrix" in md
    assert "axonflow-agent compare" in md

    # 2) Unified methodology-locked cohort comparison (median & mean reducers)
    for reducer_val in ("median", "mean"):
        out_dir = tmp_path / f"unified_{reducer_val}"
        res = run_unified_cohort_comparison(
            deriv,
            out_dir,
            spec=ComparisonSpec(entity_reducer=reducer_val, minimum_n_for_test=4),
        )
        assert res["between_group_test_family"] == "uniform_independent_mannwhitney"
        assert res["omnibus_test_family"] == "kruskal_wallis"
        ok, issues = validate_custom_analysis_dir(out_dir, deriv)
        assert ok is True, f"Unified comparison ({reducer_val}) failed validator: {issues}"
        lock = json.loads((out_dir / "comparison_methodology_lock.json").read_text(encoding="utf-8"))
        assert lock["spec"]["entity_reducer"] == reducer_val
        between_df = pd.read_parquet(out_dir / "between_group_contrasts.parquet")
        assert set(between_df["test_family"].unique()) == {"uniform_independent_mannwhitney"}
        assert (out_dir / "figures" / "unified_group_comparison_dashboard.png").is_file()
        assert (out_dir / "figures" / "unified_phase_trajectories.png").is_file()


def test_v208_custom_analysis_session_and_explicit_subset_scope(tmp_path: Path) -> None:
    deriv = _make_locked_cohort(tmp_path)
    bundle = load_canonical_bundle(deriv)
    subset_recs = [r for r in bundle.recording_ids if r.startswith("ko_")]
    ev_map = {r: ["e1", "e2"] for r in subset_recs}

    # Positive control: explicit declared_subset_scope with rationale passes validator
    out_ok = tmp_path / "custom_subset_ok"
    with CustomAnalysisSession(bundle, out_ok, command="custom:ko-subset", minimum_n_for_test=4) as session:
        session.declare_subset_scope(
            recordings=subset_recs,
            events_by_recording=ev_map,
            rationale="Targeted KO Vehicle vs DrugX baseline-to-drug comparison requested by researcher.",
        )
        parts = []
        for rid in subset_recs:
            clk = ExposureClock(rid, bundle.recording_duration_s(rid), bad_intervals=bundle.bad_intervals(rid))
            rec_ev = bundle.events.loc[
                (bundle.events["recording_id"] == rid) & (bundle.events["event_id"].isin(["e1", "e2"]))
            ]
            parts.append(clk.measure_spike_trains(bundle.unit_spike_trains(rid, clean_only=True), rec_ev))
        u_df = pd.concat(parts, ignore_index=True)
        session.write_table("ko_subset_unit_rates", u_df)
        eng = SubjectInferenceEngine(
            bundle.recordings.loc[bundle.recordings["recording_id"].isin(subset_recs)], minimum_n_for_test=4
        )
        s_df = eng.aggregate_to_inference_units(u_df, label_column="phase")
        session.write_table("ko_subset_subject_summary", s_df)
        session.finalize(validate=True, strict=True)

    # Negative control: missing rationale in declared_subset_scope MUST be rejected
    out_bad = tmp_path / "custom_subset_bad"
    with pytest.raises(ValueError, match="rationale"):
        sess_bad = CustomAnalysisSession(bundle, out_bad, command="custom:bad")
        sess_bad.declare_subset_scope(recordings=subset_recs, rationale="   ")


def test_v208_publication_plotting_primitives(tmp_path: Path) -> None:
    deriv = _make_locked_cohort(tmp_path)
    bundle = load_canonical_bundle(deriv)
    pal = build_cohort_palette(["KO · DrugX", "WT · Vehicle", "KO · Vehicle"])
    assert len(pal) == 3 and len(set(pal.values())) == 3

    fig_root = tmp_path / "pub_figs"
    fig_root.mkdir()
    rid = bundle.recording_ids[0]
    p1, psth_df = plot_raster_and_dual_psth(
        fig_root,
        "test_raster_psth",
        recording_id=rid,
        trains=bundle.unit_spike_trains(rid, clean_only=True),
        events_df=bundle.events,
        bad_intervals=bundle.bad_intervals(rid),
        duration_s=bundle.recording_duration_s(rid),
        bin_s=10.0,
    )
    assert len(p1) == 2 and not psth_df.empty and "representative_recording" in psth_df.columns

    p2, _ = plot_waveform_and_array_atlas(
        fig_root,
        "test_wf_atlas",
        waveform_features_df=bundle.waveform_features(rid),
        channel_qc_df=bundle.channel_qc(rid),
    )
    assert len(p2) == 2

    subj_demo = pd.DataFrame(
        [
            {"inference_unit_id": "s1", "group": "WT", "treatment_arm": "Vehicle", "analysis_label": "baseline", "firing_rate_hz": 2.0, "firing_rate_hz_log2fc_vs_baseline": 0.0},
            {"inference_unit_id": "s1", "group": "WT", "treatment_arm": "Vehicle", "analysis_label": "drug", "firing_rate_hz": 2.1, "firing_rate_hz_log2fc_vs_baseline": 0.05},
            {"inference_unit_id": "s2", "group": "KO", "treatment_arm": "DrugX", "analysis_label": "baseline", "firing_rate_hz": 6.0, "firing_rate_hz_log2fc_vs_baseline": 0.0},
            {"inference_unit_id": "s2", "group": "KO", "treatment_arm": "DrugX", "analysis_label": "drug", "firing_rate_hz": 2.5, "firing_rate_hz_log2fc_vs_baseline": -1.2},
        ]
    )
    p3 = plot_paired_trajectory_and_shift_panel(
        fig_root, "test_paired", subj_demo, x_col="analysis_label", y_col="firing_rate_hz", title="Demo", y_label="Rate (Hz)"
    )
    p4 = plot_unified_group_comparison_grid(fig_root, "test_grid", subj_demo)
    assert len(p3) == 2 and len(p4) == 2


def test_v208_mea_resume_auto_computes_network_summary(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from maxone_mea.cli import app as cli_app

    deriv = _make_locked_cohort(tmp_path)
    # Remove bundle_lock.json and network/ to verify `mea resume` auto-computes network/ before locking!
    (deriv / "bundle_lock.json").unlink()
    runner = CliRunner()
    res = runner.invoke(cli_app, ["resume", str(deriv)])
    assert res.exit_code == 0, res.output
    bundle = load_canonical_bundle(deriv, verify_hashes=True)
    first_rid = bundle.recording_ids[0]
    net_file = ProjectLayout(deriv, first_rid, "kilosort4").network / "network_condition_summary.parquet"
    assert net_file.is_file()
    assert "network_summary" in bundle.entry(first_rid)["artifacts"]

