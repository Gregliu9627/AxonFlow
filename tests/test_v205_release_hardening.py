"""Comprehensive v2.0.5 release hardening regression tests."""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

import maxone_mea
from maxone_mea.cli import _check_events_binding
from maxone_mea.cli_human.commands import _sheet_needs_recompile
from maxone_mea.cli_human.excel_sheet import (
    compile_experiment_sheet,
    parse_flexible_time_spec,
    read_excel_workbook,
    write_excel_workbook,
)
from maxone_mea.cli_human.reports import _sanitize_and_scope_svg
from maxone_mea.config import load_config
from maxone_mea.contracts import read_table, validate_analysis_contracts
from maxone_mea.core.bundle import load_canonical_bundle
from maxone_mea.downstream.baseline import BaselineAnchor, detrend_rundown
from maxone_mea.downstream.evoked import EvokedResponseExtractor
from maxone_mea.io import inspect_maxwell_h5
from maxone_mea.signatures import screen_reversible_features, summarize_intervention_scores
from maxone_mea.stim_blanking import apply_stimulus_pulse_blanking, extract_maxwell_h5_pulses
from maxone_mea.vendor_spikes import export_vendor_spikes


def _write_synthetic_maxone_h5(
    path: Path,
    *,
    n_channels: int = 4,
    n_frames: int = 2000,
    fs: float = 20_000.0,
    gain: float = 512.0,
    lsb: float = 6.2e-6,
    hpf: float = 1.0,
    frame_nos: np.ndarray | None = None,
    events: list[tuple[int, str, str]] | None = None,
    vendor_spikes: list[tuple[int, int, float]] | None = None,
) -> Path:
    with h5py.File(path, "w") as handle:
        base = "/data_store/data0000"
        handle.create_dataset("/version", data=np.array([b"20190530"]))
        handle.create_dataset("/mxw_version", data=np.array([b"2023.1"]))
        raw = np.full((n_channels, n_frames), 512, dtype=np.uint16)
        handle.create_dataset(f"{base}/groups/routed/raw", data=raw)
        handle.create_dataset(f"{base}/groups/routed/channels", data=np.arange(n_channels, dtype=np.int32))
        fno = (
            np.arange(100, 100 + n_frames, dtype=np.int64)
            if frame_nos is None
            else np.asarray(frame_nos, dtype=np.int64)
        )
        handle.create_dataset(f"{base}/groups/routed/frame_nos", data=fno)
        mapping_dt = np.dtype([("channel", "<i4"), ("electrode", "<i4"), ("x", "<f4"), ("y", "<f4")])
        mapping = np.array([(i, i, float(i * 20), 0.0) for i in range(n_channels)], dtype=mapping_dt)
        handle.create_dataset(f"{base}/settings/mapping", data=mapping)
        handle.create_dataset(f"{base}/settings/sampling", data=np.array([fs], dtype=np.float64))
        handle.create_dataset(f"{base}/settings/gain", data=np.array([gain], dtype=np.float64))
        handle.create_dataset(f"{base}/settings/lsb", data=np.array([lsb], dtype=np.float64))
        handle.create_dataset(f"{base}/settings/hpf", data=np.array([hpf], dtype=np.float64))
        handle.create_dataset("/assay/inputs/spike_only", data=np.array([b"false"]))
        if events is not None:
            ev_dt = np.dtype([("frameno", "<i8"), ("eventtype", "S32"), ("message", "S64")])
            ev_arr = np.array(
                [(int(f), et.encode("utf-8"), msg.encode("utf-8")) for f, et, msg in events],
                dtype=ev_dt,
            )
            handle.create_dataset(f"{base}/events", data=ev_arr)
        if vendor_spikes is not None:
            sp_dt = np.dtype([("frameno", "<i8"), ("channel", "<i4"), ("amplitude", "<f4")])
            sp_arr = np.array(vendor_spikes, dtype=sp_dt)
            handle.create_dataset(f"{base}/spikes", data=sp_arr)
    return path


def test_version_is_205() -> None:
    assert maxone_mea.__version__ == "2.0.5"


def test_stim_blanking_domain_guard_and_maxlab_text_note_filter(tmp_path: Path) -> None:
    # 1) Signed/centered traces with negative values must NOT trigger false 0-count ADC rail blanking
    fs = 20_000.0
    n_frames = 2000
    t = np.arange(n_frames) / fs
    centered = (20.0 * np.sin(2.0 * np.pi * 200.0 * t))[:, None].astype(np.float32)
    # Place a single pulse at sample 1000 ([996, 1020)) without any real saturation
    out = apply_stimulus_pulse_blanking(
        centered.copy(),
        chunk_start_frame=0,
        pulse_periods=np.array([[996, 1020]], dtype=np.int64),
        adc_min=0.0,
        adc_max=1023.0,
    )
    # Samples well past pulse end (sample 1060 = 3.0 ms after pulse) must remain untouched
    assert np.allclose(out[1060:, 0], centered[1060:, 0])

    # 2) extract_maxwell_h5_pulses skips MaxLab text notes/annotations while keeping real TTL markers
    h5_file = _write_synthetic_maxone_h5(
        tmp_path / "stim_notes.raw.h5",
        n_frames=4000,
        fs=20_000.0,
        events=[
            (200, "note", "Drug washin started"),
            (500, "ttl", ""),
            (1000, "stim", "pulse_1"),
            (1500, "comment", "User annotation"),
        ],
    )
    pulses_df = extract_maxwell_h5_pulses(h5_file)
    # Only the 2 non-note events (frames 500 and 1000 relative to frame_nos[0]=100) should survive
    assert len(pulses_df) == 2
    assert pulses_df["pulse_time_s"].to_numpy(float) == pytest.approx([400 / 20_000.0, 900 / 20_000.0])


def test_multi_h5_gain_mismatch_event_binding_and_vendor_spikes_seam(tmp_path: Path) -> None:
    # 1) Cross-segment gain mismatch in multi-H5 must raise ValueError
    seg_a = _write_synthetic_maxone_h5(tmp_path / "seg_a.raw.h5", gain=512.0, n_frames=1000)
    seg_b = _write_synthetic_maxone_h5(tmp_path / "seg_b.raw.h5", gain=1024.0, n_frames=1000)
    with pytest.raises(ValueError, match="gain"):
        inspect_maxwell_h5(f"{seg_a};{seg_b}", hash_mode="none")

    # 2) _check_events_binding resolves via manifest["metadata_inputs"]["events"] on `;`-joined H5
    ev_csv = tmp_path / "events.csv"
    ev_csv.write_text(
        "recording_id,event_id,start_s,stop_s,condition,phase\nrec1,e1,0,0.1,ACSF,baseline\n",
        encoding="utf-8",
    )
    from maxone_mea.provenance import write_run_manifest

    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    write_run_manifest(
        art_dir / "run_manifest.json",
        command="scan-artifacts",
        inputs=[seg_a, seg_b, ev_csv],
        metadata_inputs={"events": ev_csv},
        config={},
    )
    # Must NOT raise even though inputs contain 2 H5 paths
    _check_events_binding(art_dir / "bad_intervals.parquet", ev_csv)

    # 3) export_vendor_spikes handles dropped-frame monotonic timestamps + 0 in-range spikes cleanly
    fno_gap = np.concatenate([np.arange(100, 600), np.arange(601, 1101)])  # 1-frame drop at index 500 (within 0.01% contract)
    h5_gap = _write_synthetic_maxone_h5(
        tmp_path / "gap.raw.h5",
        n_frames=1000,
        fs=20_000.0,
        frame_nos=fno_gap,
        vendor_spikes=[(550, 0, -50.0), (650, 0, -55.0)],
    )
    ev_df = pd.DataFrame(
        [{"recording_id": "gap", "event_id": "e1", "condition": "ACSF", "phase": "baseline", "start_s": 0.0, "stop_s": 0.05}]
    )
    qc_df = pd.DataFrame([{"channel_id": "0", "is_good": True}])
    sp_df, rates_df, _, _ = export_vendor_spikes(
        h5_gap,
        ev_df,
        qc_df,
        recording_id="gap",
        allow_unmasked_frame_drops=True,
    )
    assert len(sp_df) == 2
    assert sp_df["time_s"].is_monotonic_increasing
    # Frame 650 sits at sample index 549 (after 1 dropped frame), NOT (650-100)=550!
    assert float(sp_df["time_s"].iloc[1]) == pytest.approx(549.0 / 20_000.0)
    assert not rates_df.empty

    # 0 in-range spikes returns schema-valid empty DataFrame without crashing
    h5_zero = _write_synthetic_maxone_h5(
        tmp_path / "zero_sp.raw.h5",
        n_frames=1000,
        fs=20_000.0,
        vendor_spikes=[],
    )
    sp_empty, _, _, _ = export_vendor_spikes(
        h5_zero,
        ev_df.assign(recording_id="zero_sp"),
        qc_df,
        recording_id="zero_sp",
    )
    assert sp_empty.empty
    assert {"recording_id", "channel_id", "time_s", "amplitude_vendor", "amplitude_unit"} <= set(sp_empty.columns)


def test_contracts_na_preservation_empty_channel_nan_and_unsafe_recording_id(tmp_path: Path) -> None:
    # Literal "NA" (Noradrenaline) stays "NA", leading zeros stay strings, empty "" -> NaN
    ev_path = tmp_path / "events.csv"
    ev_path.write_text(
        "recording_id,event_id,start_s,stop_s,condition,phase,slice_id,channel_id\n"
        "001,e01,0,60,NA,drug_NA,012,\n"
        "001,e02,60,120,ACSF,baseline,012,007\n",
        encoding="utf-8",
    )
    tbl = read_table(ev_path)
    assert tbl["recording_id"].tolist() == ["001", "001"]
    assert tbl["slice_id"].tolist() == ["012", "012"]
    assert tbl["condition"].iloc[0] == "NA"
    assert pd.isna(tbl["channel_id"].iloc[0])
    assert tbl["channel_id"].iloc[1] == "007"

    # Unsafe recording_id (`../evil`) must fail validate_analysis_contracts
    recs = pd.DataFrame(
        [{"recording_id": "../evil", "recording_path": "/arch/x.h5", "experimental_unit_id": "s1"}]
    )
    evs = pd.DataFrame(
        [{"recording_id": "../evil", "event_id": "e1", "start_s": 0.0, "stop_s": 60.0, "condition": "ACSF", "phase": "baseline"}]
    )
    _, _, issues, report = validate_analysis_contracts(recs, evs, require_source_files=False)
    assert report["valid"] is False
    assert issues["message"].str.contains("unsafe recording_id").any()


def test_excel_sheet_text_protection_clock_rejection_and_freshness(tmp_path: Path) -> None:
    import importlib.util
    import zipfile

    xlsx_path = tmp_path / "experiment_sheet.xlsx"
    rec_df = pd.DataFrame(
        [
            {
                "recording_id": "001",
                "subject_id": "001",
                "slice_id": "001",
                "experimental_unit_id": "001",
                "group": "WT",
                "treatment_arm": "Vehicle",
                "duration_s": 1200.0,
                "recording_path": "/archived/001.raw.h5",
            }
        ]
    )
    ph_df = pd.DataFrame(
        [
            {
                "recording_id": "001",
                "event_id": "phase_01",
                "role": "baseline",
                "phase": "baseline_ACSF",
                "condition": "ACSF",
                "start_time": "0",
                "stop_time": "END",
            }
        ]
    )
    write_excel_workbook(xlsx_path, {"Recordings": rec_df, "Phases": ph_df})
    wb_roundtrip = read_excel_workbook(xlsx_path)
    assert wb_roundtrip["Recordings"]["recording_id"].iloc[0] == "001"

    # Reject Excel datetime.time(20, 0) clock-time objects directly in time parser
    with pytest.raises(ValueError, match="clock-time"):
        parse_flexible_time_spec(datetime.time(20, 0))

    # Compile and verify source_sheet_sha256 freshness tracking
    meta_dir = tmp_path / "metadata"
    manifest = compile_experiment_sheet(xlsx_path, meta_dir, auto_read_h5_pulses=False)
    assert manifest["source_sheet_sha256"]
    needs_rec, _ = _sheet_needs_recompile(xlsx_path, meta_dir)
    assert needs_rec is False

    # Mutate Excel file -> _sheet_needs_recompile detects stale compiled metadata!
    ph_df2 = ph_df.copy()
    ph_df2["condition"] = "NA"
    write_excel_workbook(xlsx_path, {"Recordings": rec_df, "Phases": ph_df2})
    needs_rec2, reason2 = _sheet_needs_recompile(xlsx_path, meta_dir)
    assert needs_rec2 is True and "modified after last compile" in reason2

    # Preflight zip audit runs unconditionally (even when openpyxl is installed):
    # 1) Reject unsafe DOCTYPE/ENTITY declarations
    xxe_xlsx = tmp_path / "xxe.xlsx"
    with zipfile.ZipFile(xxe_xlsx, "w") as zf:
        zf.writestr("xl/workbook.xml", '<!DOCTYPE foo [<!ENTITY xxe "bad">]><workbook/>')
        zf.writestr("xl/_rels/workbook.xml.rels", "<Relationships/>")
    with pytest.raises(ValueError, match="DOCTYPE/ENTITY"):
        read_excel_workbook(xxe_xlsx)

    # 2) Reject oversized zip-bomb XML members before openpyxl opens them
    from maxone_mea.cli_human import excel_sheet as _excel_mod

    bomb_xlsx = tmp_path / "bomb.xlsx"
    with zipfile.ZipFile(bomb_xlsx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/workbook.xml", b"0" * (_excel_mod._MAX_XLSX_MEMBER_BYTES + 4096))
    with pytest.raises(ValueError, match="oversized"):
        read_excel_workbook(bomb_xlsx)

    if importlib.util.find_spec("openpyxl") is not None:
        import openpyxl

        wb = openpyxl.load_workbook(xlsx_path)
        assert wb["Recordings"]["A2"].number_format == "@"
        assert wb["Phases"]["F2"].number_format == "@"
        wb.close()

        bad_xlsx = tmp_path / "clock_time.xlsx"
        wb_bad = openpyxl.Workbook()
        ws_rec = wb_bad.active
        ws_rec.title = "Recordings"
        ws_rec.append(["recording_id", "recording_path", "duration_s"])
        ws_rec.append(["r1", "/arch/r1.h5", 1200.0])
        ws_ph = wb_bad.create_sheet("Phases")
        ws_ph.append(["recording_id", "start_time", "stop_time", "condition"])
        ws_ph.append(["r1", 0, datetime.time(20, 0), "ACSF"])
        wb_bad.save(bad_xlsx)
        with pytest.raises(ValueError, match="clock-time"):
            read_excel_workbook(bad_xlsx)


def test_bundle_confinement_when_unverified_and_config_cycle_detection(tmp_path: Path) -> None:
    # 1) CanonicalMEABundle must reject `../` relpath EVEN when verify_hashes=False
    deriv = tmp_path / "derivatives"
    (deriv / "metadata").mkdir(parents=True)
    secret = tmp_path / "secret.csv"
    secret.write_text("recording_id,recording_path,experimental_unit_id\nr1,/a.h5,s1\n", encoding="utf-8")
    (deriv / "metadata" / "events.csv").write_text(
        "recording_id,event_id,start_s,stop_s,condition,phase\nr1,e1,0,10,ACSF,baseline\n",
        encoding="utf-8",
    )
    lock_payload = {
        "schema_version": "2.0",
        "sorter": "kilosort4",
        "metadata": {
            "recordings": {"relpath": "../secret.csv", "kind": "file", "sha256": "0" * 64},
            "events": {"relpath": "metadata/events.csv", "kind": "file", "sha256": "0" * 64},
        },
        "recordings": {},
    }
    (deriv / "bundle_lock.json").write_text(json.dumps(lock_payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="escapes bundle root"):
        load_canonical_bundle(deriv, verify_hashes=False)

    # 2) Circular `extends:` config chain must raise ValueError instead of RecursionError
    cfg_a = tmp_path / "a.yaml"
    cfg_b = tmp_path / "b.yaml"
    cfg_a.write_text("extends: b.yaml\nproject:\n  random_seed: 1\n", encoding="utf-8")
    cfg_b.write_text("extends: a.yaml\nproject:\n  random_seed: 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Circular config extends"):
        load_config(cfg_a)


def test_reports_svg_xml_whitelist_sanitizer() -> None:
    malicious_svg = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">'
        '<defs><clipPath id="cp1"><rect width="10" height="10"/></clipPath></defs>'
        "<script>alert(1)</script>"
        "<foreignObject><body><img src='x' onerror='alert(2)'/></body></foreignObject>"
        '<set attributeName="onbegin" to="alert(3)"/>'
        '<a xlink:href="javascript:alert(4)"><rect id="r1" onclick="evil()" clip-path="url(#cp1)" '
        'style="fill:url(https://evil.example/x);stroke:#000"/></a>'
        '<g style="clip-path:url(#cp1); fill:#123456"><use xlink:href="#r1"/></g>'
        "</svg>"
    )
    safe = _sanitize_and_scope_svg(malicious_svg, "fig7")
    assert "<script" not in safe.lower()
    assert "foreignobject" not in safe.lower()
    assert "<set" not in safe.lower()
    assert "onclick" not in safe.lower()
    assert "javascript:" not in safe.lower()
    assert "https://evil.example" not in safe
    assert 'id="fig7_cp1"' in safe
    assert "url(#fig7_cp1)" in safe
    assert 'href="#fig7_r1"' in safe

    with pytest.raises(ValueError, match="ENTITY"):
        _sanitize_and_scope_svg('<!DOCTYPE svg [<!ENTITY xxe "bad">]><svg/>', "fig8")

    mpl_svg = (
        '<?xml version="1.0" encoding="utf-8" standalone="no"?>\n'
        '<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN"\n'
        '  "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">\n'
        '<svg xmlns="http://www.w3.org/2000/svg"><rect id="p1" width="5" height="5"/></svg>\n'
    )
    cleaned_mpl = _sanitize_and_scope_svg(mpl_svg, "fig_mpl")
    assert 'id="fig_mpl_p1"' in cleaned_mpl


def test_downstream_detrend_index_alignment_3stage_rollup_and_high_freq_evoked() -> None:
    # 1) detrend_rundown on non-RangeIndex DataFrame (subsetted index=[10, 20, 30])
    events = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
            {"recording_id": "r1", "event_id": "e2", "phase": "drug", "condition": "DRUG", "role": "drug", "start_s": 60.0, "stop_s": 120.0},
            {"recording_id": "r1", "event_id": "e3", "phase": "washout", "condition": "ACSF", "role": "washout", "start_s": 120.0, "stop_s": 180.0},
        ]
    )
    anchor = BaselineAnchor.from_events(events)
    win_df = pd.DataFrame(
        [
            {"recording_id": "r1", "unit_id": "u1", "event_id": "e1", "start_s": 0.0, "stop_s": 60.0, "valid_duration_s": 60.0, "firing_rate_hz": 10.0},
            {"recording_id": "r1", "unit_id": "u1", "event_id": "e2", "start_s": 60.0, "stop_s": 120.0, "valid_duration_s": 60.0, "firing_rate_hz": 8.0},
            {"recording_id": "r1", "unit_id": "u1", "event_id": "e3", "start_s": 120.0, "stop_s": 180.0, "valid_duration_s": 60.0, "firing_rate_hz": 6.0},
        ],
        index=[10, 20, 30],
    )
    det = detrend_rundown(win_df, anchor, method="baseline_washout_linear", washout_event_ids=["e3"])
    assert det["firing_rate_hz_detrended_log2fc"].notna().all()
    # Linear rundown from 10 (center 30) to 6 (center 150) predicts exactly 8.0 at center 90 -> detrended log2fc == 0!
    assert float(det.loc[det["event_id"] == "e2", "firing_rate_hz_detrended_log2fc"].iloc[0]) == pytest.approx(0.0, abs=1e-6)

    # 2) EvokedResponseExtractor at 20 Hz (50 ms IPI) and 200 Hz (5 ms IPI)
    ev_ev = pd.DataFrame(
        [{"recording_id": "r1", "event_id": "e1", "phase": "stim", "condition": "STIM", "role": "evoked_train", "start_s": 0.0, "stop_s": 10.0}]
    )
    # 20 Hz train: 5 pulses at 1.00, 1.05, 1.10, 1.15, 1.20 s; strong evoked response at +10 ms after each pulse, 0 baseline!
    pulses_20hz = pd.DataFrame(
        [
            {"recording_id": "r1", "pulse_id": f"p{i}", "train_id": "t20", "stim_type": "electrical", "pulse_time_s": 1.0 + 0.05 * i, "blank_before_ms": 0.2, "blank_after_ms": 1.5}
            for i in range(5)
        ]
    )
    spikes_20hz = {"u1": np.array([1.0 + 0.05 * i + 0.010 for i in range(5)])}
    _, u20, _ = EvokedResponseExtractor("r1", 10.0).extract(spikes_20hz, pulses_20hz, ev_ev)
    # Leading pulse at 1.00 s has 0 spikes in [-50, -5] ms -> pre_pulse_rate_hz MUST be 0.0 (not contaminated by pulse k-1's +10 ms spike!)
    assert float(u20["pre_pulse_rate_hz"].iloc[0]) == pytest.approx(0.0)
    assert np.isfinite(float(u20["synaptic_net_rate_hz"].iloc[0]))

    # 200 Hz train (5 ms IPI < 8 ms synaptic window start): synaptic_net_rate_hz MUST be NaN (unobservable)
    pulses_200hz = pd.DataFrame(
        [
            {"recording_id": "r1", "pulse_id": f"p{i}", "train_id": "t200", "stim_type": "electrical", "pulse_time_s": 2.0 + 0.005 * i, "blank_before_ms": 0.2, "blank_after_ms": 1.5}
            for i in range(5)
        ]
    )
    _, u200, _ = EvokedResponseExtractor("r1", 10.0).extract({"u1": np.array([2.012])}, pulses_200hz, ev_ev)
    assert pd.isna(u200["synaptic_net_rate_hz"].iloc[0])


def test_signatures_ttx_floor_silencing_and_overshoot_penalty() -> None:
    # 1) screen_reversible_features flags TTX floor-clamped silencing (healthy=1.0 -> 0.0, disease=5.0 -> 0.0)
    rows = []
    for i in range(6):
        rows.append({"inference_unit_id": f"h{i}", "subject_id": f"h{i}", "group": "healthy", "analysis_label": "baseline", "fr": 1.0 + 0.02 * i})
        rows.append({"inference_unit_id": f"h{i}", "subject_id": f"h{i}", "group": "healthy", "analysis_label": "ttx", "fr": 0.02 + 0.002 * i})
        rows.append({"inference_unit_id": f"d{i}", "subject_id": f"d{i}", "group": "disease", "analysis_label": "baseline", "fr": 5.0 + 0.05 * i})
        rows.append({"inference_unit_id": f"d{i}", "subject_id": f"d{i}", "group": "disease", "analysis_label": "ttx", "fr": 0.02 + 0.002 * i})
    pheno = pd.DataFrame(rows)
    catalog = pd.DataFrame([{"feature": "fr", "recommended_for_model": True, "role": "biological_endpoint"}])
    plan = {
        "healthy_group": "healthy",
        "disease_group": "disease",
        "baseline_label": "baseline",
        "interventions": [{"name": "TTX", "label": "ttx"}],
    }
    rev = screen_reversible_features(pheno, catalog, plan, {"minimum_n": 6, "bootstrap_repeats": 50})
    assert bool(rev["floor_clamped_silencing_suspect"].iloc[0]) is True
    assert bool(rev["selected_reversible_feature"].iloc[0]) is False

    # 2) summarize_intervention_scores penalizes extreme overshoot past healthy centroid
    scored = pd.DataFrame(
        [
            {"group": "healthy", "analysis_label": "baseline", "disease_probability": 0.2, "phenotypic_rescue_score": 1.0, "off_axis_distance": 0.2, "axis_overshoot_past_healthy": 0.1},
            {"group": "healthy", "analysis_label": "baseline", "disease_probability": 0.2, "phenotypic_rescue_score": 1.0, "off_axis_distance": 0.25, "axis_overshoot_past_healthy": 0.15},
            {"group": "disease", "analysis_label": "true_rescue", "disease_probability": 0.2, "phenotypic_rescue_score": 1.0, "off_axis_distance": 0.2, "axis_overshoot_past_healthy": 0.0},
            {"group": "disease", "analysis_label": "overshoot_ttx", "disease_probability": 0.01, "phenotypic_rescue_score": 1.32, "off_axis_distance": 0.2, "axis_overshoot_past_healthy": 3.5},
        ]
    )
    summary = summarize_intervention_scores(
        scored,
        {
            "healthy_group": "healthy",
            "disease_group": "disease",
            "baseline_label": "baseline",
            "interventions": [
                {"name": "TrueRescue", "label": "true_rescue"},
                {"name": "OvershootTTX", "label": "overshoot_ttx"},
            ],
        },
        {"validation_scope": "unit_test"},
    )
    by_lbl = summary.set_index("intervention_label")
    assert float(by_lbl.loc["overshoot_ttx", "overshoot_excess"]) > 2.0
    assert float(by_lbl.loc["true_rescue", "exploratory_rescue_minus_off_axis_score"]) > float(
        by_lbl.loc["overshoot_ttx", "exploratory_rescue_minus_off_axis_score"]
    )


def test_v205_vendor_spikes_pulses_qc_reconcile_and_hpf_artifact_immunity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import warnings

    from maxone_mea.artifacts import reconcile_channel_qc_with_artifacts, scan_artifacts

    # 1) export_vendor_spikes with non-empty pulses must NOT raise ImportError and must exclude pulsed spikes
    h5_p = _write_synthetic_maxone_h5(
        tmp_path / "pulsed.raw.h5",
        n_frames=4000,
        fs=20_000.0,
        vendor_spikes=[
            (100 + 400, 0, -50.0),   # t = 0.020 s (clean)
            (100 + 1005, 0, -55.0),  # t = 0.05025 s (inside pulse blank around 0.050 s)
            (100 + 2500, 0, -52.0),  # t = 0.125 s (clean)
        ],
    )
    ev_df = pd.DataFrame(
        [{"recording_id": "pulsed", "event_id": "e1", "condition": "STIM", "phase": "stim", "start_s": 0.0, "stop_s": 0.2}]
    )
    qc_df = pd.DataFrame([{"channel_id": "0", "is_good": True}])
    pulses_df = pd.DataFrame(
        [{"recording_id": "pulsed", "pulse_id": "p1", "pulse_time_s": 0.050, "blank_before_ms": 0.5, "blank_after_ms": 2.0}]
    )
    sp_df, rates_df, _, summary = export_vendor_spikes(
        h5_p, ev_df, qc_df, recording_id="pulsed", pulses=pulses_df
    )
    assert len(sp_df) == 3
    assert sp_df["included_in_condition_rates"].tolist() == [True, False, True]
    assert int(rates_df["n_spikes"].iloc[0]) == 2
    assert summary["n_spikes_in_bad_intervals"] == 1
    assert summary["n_spikes_in_condition_rates"] == 2
    assert float(rates_df["valid_duration_s"].iloc[0]) == pytest.approx(0.2 - 0.0025, abs=1e-4)

    # 2) reconcile_channel_qc_with_artifacts on CSV-style float64 all-NaN exclusion_reason (no "nan;", zero warnings)
    qc_csv_like = pd.DataFrame(
        [
            {"channel_id": "0", "is_good": True, "qc_label": "good", "exclusion_reason": np.nan},
            {"channel_id": "1", "is_good": True, "qc_label": "good", "exclusion_reason": np.nan},
        ]
    )
    qc_csv_like["exclusion_reason"] = qc_csv_like["exclusion_reason"].astype("float64")
    bad_demote = pd.DataFrame(
        [
            {
                "recording_id": "r1",
                "channel_id": "0",
                "start_s": 0.0,
                "stop_s": 60.0,
                "reason": "rail_pinned",
                "source": "channel_rail_scan",
            }
        ]
    )
    art_cfg = {**load_config("default.yaml")["artifact_scan"], "max_channel_local_bad_fraction": 0.2}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        eff_qc, _, _ = reconcile_channel_qc_with_artifacts(
            qc_csv_like,
            bad_demote,
            {"recording_id": "r1", "scan_duration_s": 60.0, "rms_scan_window_s": 5.0},
            art_cfg,
        )
    assert not any("Pandas4Warning" in str(w.category) or "incompatible dtype" in str(w.message) for w in caught)
    row0 = eff_qc.loc[eff_qc["channel_id"] == "0"].iloc[0]
    assert bool(row0["is_good"]) is False
    assert "chronic_local_saturation" in str(row0["exclusion_reason"])
    assert "nan;" not in str(row0["exclusion_reason"]).lower()

    # 3) 1 Hz LFP oscillation must NOT trigger channel_noise_review when rms_hpf_count is available
    import spikeinterface.core as si

    fs = 20_000.0
    n_samples = int(4.0 * fs)
    t = np.arange(n_samples) / fs
    rng = np.random.default_rng(123)
    traces = np.full((n_samples, 4), 512.0, dtype=np.float32) + rng.normal(0.0, 1.5, size=(n_samples, 4)).astype(np.float32)
    # Inject large 1 Hz slow LFP wave into second half (t >= 2 s) on channel 0 only
    traces[int(2.0 * fs) :, 0] += (40.0 * np.sin(2.0 * np.pi * 1.0 * t[int(2.0 * fs) :])).astype(np.float32)
    rec = si.NumpyRecording([traces], sampling_frequency=fs, channel_ids=["0", "1", "2", "3"])
    monkeypatch.setattr("maxone_mea.artifacts.load_recording", lambda *a, **kw: rec)
    qc_hpf = pd.DataFrame(
        [
            {
                "channel_id": str(i),
                "is_good": True,
                "x_um": float(i * 20),
                "y_um": 0.0,
                "mad_sigma_count": 1.5,
                "median_count": 512.0,
                "rms_count": 1.5,
                "rms_hpf_count": 1.5,
            }
            for i in range(4)
        ]
    )
    ev_scan = pd.DataFrame(
        [{"recording_id": "lfp_test", "event_id": "e1", "condition": "KCL", "phase": "drug", "start_s": 0.0, "stop_s": 4.0}]
    )
    scan_cfg = {
        **load_config("default.yaml")["artifact_scan"],
        "adc_min_count": 0,
        "adc_max_count": 1023,
        "scan_chunk_duration_s": 1.0,
        "rms_review_ratio": 3.0,
        "include_condition_transitions": False,
    }
    _, cand_scan, _ = scan_artifacts(
        tmp_path / "lfp_test.raw.h5",
        qc_hpf,
        scan_cfg,
        events=ev_scan,
        recording_id="lfp_test",
    )
    assert not (
        (cand_scan["source"].astype(str) == "channel_noise_review")
        & (cand_scan["reason"].astype(str) == "high_rms")
    ).any()


def test_v205_dose_response_linear_hill_and_zero_unit_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import spikeinterface.core as si

    from maxone_mea.core.bundle import freeze_canonical_bundle
    from maxone_mea.paths import AUTOMATIC_METRICS_NAME, CURATED_METRICS_NAME, ProjectLayout
    from maxone_mea.postprocessing import analyze_sorting
    from maxone_mea.recipes.standard_recipes import run_standard_recipe
    from maxone_mea.waveform_review import SOURCE_METRICS_HASH_COLUMN, metrics_file_sha256

    # 1) Exact linear Hill inhibitor R(C) = 5.0 / (1 + C / 100.0) recovers IC50 ~ 100 nM
    deriv = tmp_path / "deriv_dose"
    (deriv / "metadata").mkdir(parents=True)
    doses = [10.0, 30.0, 100.0, 300.0, 1000.0]
    rec_rows, ev_rows = [], []
    for idx in range(1, 5):
        rid = f"dose_{idx}"
        rec_rows.append(
            {
                "recording_id": rid,
                "recording_path": f"/arch/{rid}.h5",
                "experimental_unit_id": rid,
                "subject_id": rid,
                "group": "WT",
            }
        )
        t_cur = 0.0
        sp_parts = []
        # Baseline 5.0 Hz for 60 s
        ev_rows.append(
            {
                "recording_id": rid,
                "event_id": "e0",
                "phase": "baseline",
                "condition": "ACSF",
                "role": "baseline",
                "concentration_nM": 0.0,
                "start_s": t_cur,
                "stop_s": t_cur + 60.0,
            }
        )
        sp_parts.append(t_cur + (np.arange(300) + 0.5) * (60.0 / 300.0))
        t_cur += 60.0
        for d_i, conc in enumerate(doses, start=1):
            rate = 5.0 / (1.0 + conc / 100.0)
            n_sp = round(rate * 60.0)
            ev_rows.append(
                {
                    "recording_id": rid,
                    "event_id": f"e{d_i}",
                    "phase": f"dose_{int(conc)}nM",
                    "condition": f"DRUG_{int(conc)}",
                    "role": "drug",
                    "concentration_nM": conc,
                    "start_s": t_cur,
                    "stop_s": t_cur + 60.0,
                }
            )
            if n_sp > 0:
                sp_parts.append(t_cur + (np.arange(n_sp) + 0.5) * (60.0 / n_sp))
            t_cur += 60.0

        layout = ProjectLayout(deriv, rid, "kilosort4")
        for folder in (layout.qc, layout.artifacts, layout.sua, layout.features):
            folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"channel_id": "0", "x_um": 0.0, "y_um": 0.0, "is_good": True}]).to_parquet(
            layout.artifacts / "channel_qc_effective.parquet", index=False
        )
        pd.DataFrame(columns=["recording_id", "channel_id", "start_s", "stop_s", "reason", "source"]).to_parquet(
            layout.artifacts / "bad_intervals.parquet", index=False
        )
        (layout.artifacts / "artifact_scan_summary.json").write_text(
            json.dumps({"n_bad_intervals": 0, "full_recording_scanned": True}) + "\n", encoding="utf-8"
        )
        spikes_all = np.concatenate(sp_parts)
        auto_df = pd.DataFrame(
            [{"recording_id": rid, "unit_id": "u1", "quality_tier": "SUA_strict", "total_duration_s": t_cur, "num_spikes": len(spikes_all)}]
        )
        auto_path = layout.sua / AUTOMATIC_METRICS_NAME
        auto_df.to_parquet(auto_path, index=False)
        cur_df = auto_df.copy()
        cur_df[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(auto_path)
        cur_df.to_parquet(layout.sua / CURATED_METRICS_NAME, index=False)
        pd.DataFrame({"recording_id": rid, "unit_id": "u1", "time_s": spikes_all}).to_parquet(
            layout.features / "sorted_unit_spikes.parquet", index=False
        )

    pd.DataFrame(rec_rows).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(deriv / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv, sorter="kilosort4")

    out_dose = tmp_path / "out_dose"
    res_dose = run_standard_recipe(deriv, "dose-response", output_dir=out_dose, minimum_n_for_test=4)
    assert res_dose["hill_ec50_nM"] == pytest.approx(100.0, rel=0.15)
    assert res_dose["hill_r2"] is not None and res_dose["hill_r2"] > 0.99

    # 2) _run_cohort_compare on a 0-curated-unit bundle must NOT crash
    deriv_zero = tmp_path / "deriv_zero_units"
    (deriv_zero / "metadata").mkdir(parents=True)
    z_recs, z_evs = [], []
    for rid, grp in (("z1", "Ctrl"), ("z2", "Treated")):
        z_recs.append({"recording_id": rid, "recording_path": f"/arch/{rid}.h5", "experimental_unit_id": rid, "subject_id": rid, "group": grp})
        z_evs.append({"recording_id": rid, "event_id": "e1", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0})
        layout = ProjectLayout(deriv_zero, rid, "kilosort4")
        for folder in (layout.qc, layout.artifacts, layout.sua, layout.features):
            folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"channel_id": "0", "x_um": 0.0, "y_um": 0.0, "is_good": True}]).to_parquet(
            layout.artifacts / "channel_qc_effective.parquet", index=False
        )
        pd.DataFrame(columns=["recording_id", "channel_id", "start_s", "stop_s", "reason", "source"]).to_parquet(
            layout.artifacts / "bad_intervals.parquet", index=False
        )
        (layout.artifacts / "artifact_scan_summary.json").write_text(
            json.dumps({"n_bad_intervals": 0, "full_recording_scanned": True}) + "\n", encoding="utf-8"
        )
        auto_empty = pd.DataFrame(columns=["recording_id", "unit_id", "quality_tier", "total_duration_s", "num_spikes"])
        auto_path = layout.sua / AUTOMATIC_METRICS_NAME
        auto_empty.to_parquet(auto_path, index=False)
        cur_empty = auto_empty.copy()
        cur_empty[SOURCE_METRICS_HASH_COLUMN] = pd.Series(dtype="object")
        cur_empty.to_parquet(layout.sua / CURATED_METRICS_NAME, index=False)
        pd.DataFrame(columns=["recording_id", "unit_id", "time_s"]).to_parquet(
            layout.features / "sorted_unit_spikes.parquet", index=False
        )
    pd.DataFrame(z_recs).to_csv(deriv_zero / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(z_evs).to_csv(deriv_zero / "metadata" / "events.csv", index=False)
    freeze_canonical_bundle(deriv_zero, sorter="kilosort4")
    res_zero = run_standard_recipe(
        deriv_zero, "cohort-compare", output_dir=tmp_path / "out_zero_cohort", minimum_n_for_test=4
    )
    assert res_zero["n_inference_units"] == 0

    # 3) analyze_sorting on a 0-unit sorting returns empty schema-valid metrics without crashing
    rec_0 = si.NumpyRecording(
        [np.zeros((4000, 4), dtype=np.float32)],
        sampling_frequency=20_000.0,
        channel_ids=["0", "1", "2", "3"],
    )
    rec_0.set_channel_locations(np.array([[0.0, 0.0], [20.0, 0.0], [40.0, 0.0], [60.0, 0.0]], dtype=np.float32))
    monkeypatch.setattr("maxone_mea.postprocessing.build_ap_recording", lambda *a, **kw: rec_0)
    sort_0_dir = tmp_path / "sort_0"
    si.NumpySorting.from_unit_dict({}, sampling_frequency=20_000.0).save(folder=sort_0_dir)
    metrics_0, analyzer_0 = analyze_sorting(
        tmp_path / "dummy.raw.h5",
        sort_0_dir,
        tmp_path / "analyzer_zero",
        {"apply_bandpass": False, "common_reference": "none"},
        {},
        postprocessing_config={"n_jobs": 1},
    )
    assert list(analyzer_0.unit_ids) == []
    assert metrics_0.empty and {"unit_id", "quality_tier", "num_spikes"} <= set(metrics_0.columns)
    assert analyzer_0._maxone_duplicate_candidate_pairs.empty


def test_v205_evoked_ppr_subtrains_and_prestim_peak_psth() -> None:
    ev_df = pd.DataFrame(
        [{"recording_id": "r1", "event_id": "e1", "phase": "stim", "condition": "STIM", "role": "evoked_train", "start_s": 0.0, "stop_s": 400.0}]
    )
    # 1) 30 paired-pulse trials (50 ms ISI, 10 s inter-trial interval) all tagged train_id="h5_events"
    # Pulse 1 evokes 1 spike at +10 ms; Pulse 2 evokes 2 spikes at +10 ms & +15 ms -> true PPR = 2.0!
    # Also place a huge spontaneous burst at -10 ms before each pulse -> peak_psth_hz must ignore pre-stimulus!
    pulse_rows = []
    spike_times = []
    for k in range(30):
        t0 = 10.0 + k * 10.0
        pulse_rows.append({"recording_id": "r1", "pulse_id": f"p{k}_1", "train_id": "h5_events", "stim_type": "electrical", "pulse_time_s": t0, "blank_before_ms": 0.2, "blank_after_ms": 1.5})
        pulse_rows.append({"recording_id": "r1", "pulse_id": f"p{k}_2", "train_id": "h5_events", "stim_type": "electrical", "pulse_time_s": t0 + 0.050, "blank_before_ms": 0.2, "blank_after_ms": 1.5})
        # Pre-stim burst at -10 ms before pulse 1 (should NOT inflate peak_psth_hz!)
        spike_times.extend([t0 - 0.010, t0 - 0.0099, t0 - 0.0098, t0 - 0.0097, t0 - 0.0096])
        # Pulse 1 evoked spike (+10 ms)
        spike_times.append(t0 + 0.010)
        # Pulse 2 evoked spikes (+10 ms, +15 ms) -> PPR = 2.0
        spike_times.extend([t0 + 0.050 + 0.010, t0 + 0.050 + 0.015])
    _, unit_sum, _ = EvokedResponseExtractor("r1", 400.0, max_ppr_isi_s=0.5).extract(
        {"u1": np.sort(np.asarray(spike_times))},
        pd.DataFrame(pulse_rows),
        ev_df,
    )
    assert float(unit_sum["paired_pulse_ratio"].iloc[0]) == pytest.approx(2.0, rel=1e-6)
    # 1 spike per pulse in 1 ms bin -> 1000 Hz at +10 ms, NOT 5000 Hz from pre-stim burst at -10 ms!
    assert float(unit_sum["peak_psth_hz"].iloc[0]) <= 1100.0

    # 2) 0.1 Hz single pulses (10 s apart, > max_ppr_isi_s=0.5 s) -> paired_pulse_ratio MUST be NaN
    single_pulses = pd.DataFrame(
        [
            {"recording_id": "r1", "pulse_id": f"s{k}", "train_id": "h5_events", "stim_type": "electrical", "pulse_time_s": 5.0 + k * 10.0, "blank_before_ms": 0.2, "blank_after_ms": 1.5}
            for k in range(10)
        ]
    )
    single_spikes = {"u1": np.array([5.0 + k * 10.0 + 0.010 for k in range(10)])}
    _, u_single, _ = EvokedResponseExtractor("r1", 400.0, max_ppr_isi_s=0.5).extract(single_spikes, single_pulses, ev_df)
    assert pd.isna(u_single["paired_pulse_ratio"].iloc[0])


def test_v205_cache_cleaner_dry_run_and_apply_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from typer.testing import CliRunner

    from maxone_mea.cli import app as cli_app
    from maxone_mea.cli_human import cache_cleaner

    deriv = tmp_path / "derivatives"
    prep_dir = deriv / "recordings" / "rec01" / "kilosort4" / "prepared_ap"
    prep_dir.mkdir(parents=True)
    dat_file = prep_dir / "recording.dat"
    dat_file.write_bytes(b"x" * 2_000_000)

    # Dry-run reports real reclaimable total_gib > 0 and applied=False
    rc_dry = cache_cleaner.main([str(deriv), "--minimum-gib", "0"])
    assert rc_dry == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["applied"] is False
    assert dry_payload["n_candidates"] == 1
    assert float(dry_payload["total_gib"]) > 0.0
    assert dat_file.exists()

    # CLI `mea clean --json` dry-run also reports non-zero total_gib
    runner = CliRunner()
    cli_dry = runner.invoke(cli_app, ["clean", str(deriv), "--minimum-gib", "0", "--json"])
    assert cli_dry.exit_code == 0, cli_dry.output
    cli_dry_payload = json.loads(cli_dry.output)
    assert cli_dry_payload["applied"] is False
    assert float(cli_dry_payload["total_gib"]) > 0.0

    # --apply emits ONE single valid JSON document with applied=True and deletes cache file
    rc_apply = cache_cleaner.main([str(deriv), "--minimum-gib", "0", "--apply", "--confirm-root", str(deriv)])
    assert rc_apply == 0
    apply_payload = json.loads(capsys.readouterr().out)
    assert apply_payload["applied"] is True
    assert len(apply_payload["deleted"]) == 1
    assert not dat_file.exists()


def test_v205_downstream_seams_wilcoxon_ties_network_and_celltypes() -> None:
    from maxone_mea.celltypes import refit_pooled_waveform_pca
    from maxone_mea.cluster_downstream import run_cluster_downstream
    from maxone_mea.downstream.exposure import ExposureClock
    from maxone_mea.downstream.inference import _wilcoxon_two_sided_exact_ties
    from maxone_mea.network import detect_network_bursts
    from maxone_mea.response_patterns import classify_activity_patterns

    # 1) Exact two-sided Wilcoxon with zero ties: 5 negative non-zero deltas -> 2 * (1/2^5) = 0.0625
    assert _wilcoxon_two_sided_exact_ties(np.array([0.0, -0.1, -0.2, -0.3, -0.4, -0.5])) == pytest.approx(0.0625, abs=1e-12)

    # 2) ExposureClock.build_sliding_windows -> BaselineAnchor.normalize_features & detrend_rundown
    events = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e_base", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
            {"recording_id": "r1", "event_id": "e_drug", "phase": "drug", "condition": "DRUG", "role": "drug", "start_s": 60.0, "stop_s": 120.0},
            {"recording_id": "r1", "event_id": "e_wash", "phase": "washout", "condition": "ACSF", "role": "washout", "start_s": 120.0, "stop_s": 180.0},
        ]
    )
    anchor = BaselineAnchor.from_events(events)
    clk = ExposureClock("r1", 180.0)
    w_base = clk.build_sliding_windows(0.0, 60.0, 30.0, phase="baseline", role="baseline", prefix="b")
    w_drug = clk.build_sliding_windows(60.0, 120.0, 30.0, phase="drug", role="drug", prefix="d")
    w_wash = clk.build_sliding_windows(120.0, 180.0, 30.0, phase="washout", role="washout", prefix="w")
    all_w = pd.concat([w_base, w_drug, w_wash], ignore_index=True)
    sp = {
        "u1": np.concatenate(
            [
                np.linspace(0.5, 59.5, 300),
                np.linspace(60.5, 119.5, 120),
                np.linspace(120.5, 179.5, 300),
            ]
        )
    }
    sw_df = clk.measure_spike_trains(sp, all_w, window_id_column="window_id")
    sw_norm = anchor.normalize_features(sw_df, value_columns=("firing_rate_hz",), window_id_column="window_id")
    assert sw_norm["firing_rate_hz_baseline"].notna().all()
    sw_det = detrend_rundown(
        sw_norm,
        anchor,
        method="baseline_washout_linear",
        washout_event_ids=w_wash["window_id"].tolist(),
    )
    assert sw_det["firing_rate_hz_detrended_log2fc"].notna().all()

    # 3) ExposureClock.measure_spike_trains -> classify_activity_patterns without phase column collision
    ev_df = clk.measure_spike_trains(sp, events)
    assign_df = pd.DataFrame([{"recording_id": "r1", "unit_id": "u1", "waveform_cluster": "W1"}])
    pat = classify_activity_patterns(
        ev_df,
        assign_df,
        events,
        baseline_phase="baseline",
        treatment_phase="drug",
        recovery_phase="washout",
        config={},
    )
    assert not pat.empty and "activity_pattern" in pat.columns

    # 4) run_cluster_downstream(paired=True) with cv2=NaN + longitudinal single-group cross-phase pairing
    recs_long = pd.DataFrame(
        [
            {"recording_id": f"r{i}", "subject_id": f"s{i}", "experimental_unit_id": f"s{i}", "group": "WT"}
            for i in range(1, 7)
        ]
    )
    uf_rows, assign_rows = [], []
    for i in range(1, 7):
        for u_idx, w_lbl in enumerate(("waveform_1", "waveform_2"), start=1):
            uid = f"u{u_idx}"
            assign_rows.append({"recording_id": f"r{i}", "unit_id": uid, "waveform_cluster": w_lbl})
            uf_rows.append(
                {
                    "recording_id": f"r{i}",
                    "unit_id": uid,
                    "phase": "baseline",
                    "firing_rate_hz": 2.0 + 0.1 * i,
                    "cv2": np.nan,  # low-spike unit with NaN cv2 must NOT drop rows from within_phenotype_summary!
                }
            )
            uf_rows.append(
                {
                    "recording_id": f"r{i}",
                    "unit_id": uid,
                    "phase": "drug",
                    "firing_rate_hz": 4.0 + 0.2 * i,
                    "cv2": np.nan,
                }
            )
    tables = run_cluster_downstream(
        recs_long,
        pd.DataFrame(uf_rows),
        {"waveform": pd.DataFrame(assign_rows)},
        primary_view="waveform",
        paired=True,
        n_permutations=100,
        minimum_n_for_test=5,
        analysis_label_column="phase",
    )
    assert not tables.within_phenotype_inference_unit.empty
    assert not tables.within_phenotype_contrasts.empty
    assert (tables.within_phenotype_contrasts["n_pairs"] == 6).all()

    # 5) detect_network_bursts auto-anchors threshold on verified baseline events when burst_reference_phases is empty
    nb_ev = pd.DataFrame(
        [
            {"recording_id": "r1", "event_id": "e_base", "phase": "baseline", "condition": "ACSF", "role": "baseline", "start_s": 0.0, "stop_s": 20.0},
            {"recording_id": "r1", "event_id": "e_drug", "phase": "drug_kcl", "condition": "KCL", "role": "drug", "start_s": 20.0, "stop_s": 40.0},
        ]
    )
    nb_spikes = pd.DataFrame(
        [
            {"recording_id": "r1", "unit_id": f"u{u}", "time_s": t_val}
            for t_val in np.concatenate([np.linspace(0.2, 19.8, 20), np.linspace(21.0, 21.1, 10), np.linspace(25.0, 25.1, 10)])
            for u in range(5)
        ]
    )
    net_cfg = {**load_config("default.yaml")["network"], "burst_reference_phases": []}
    bursts = detect_network_bursts(nb_spikes, nb_ev, net_cfg, node_column="unit_id")
    assert not bursts.empty
    assert (bursts["threshold_reference"] == "auto_baseline_events").all()

    # 6) refit_pooled_waveform_pca ignores waveform_valid=False outliers when fitting PCA axes
    t_ms = np.linspace(-1.0, 2.0, 61)
    wf_rows, tpl_rows = [], []
    for k in range(10):
        uid = f"u{k}"
        width = 0.18 + 0.02 * (k % 5)
        wave = -np.exp(-0.5 * (t_ms / width) ** 2) + 0.35 * np.exp(-0.5 * ((t_ms - 0.55) / 0.25) ** 2)
        wf_rows.append({"recording_id": "r1", "unit_id": f"r1::{uid}", "waveform_valid": True})
        for tm, val in zip(t_ms, wave):
            tpl_rows.append({"recording_id": "r1", "unit_id": uid, "time_ms": float(tm), "normalized_value": float(val)})
    clean_pca, _ = refit_pooled_waveform_pca(pd.DataFrame(wf_rows), pd.DataFrame(tpl_rows))

    wf_rows_with_bad = wf_rows + [{"recording_id": "r1", "unit_id": "r1::u_corrupt", "waveform_valid": False}]
    bad_wave = np.where(np.abs(t_ms) < 0.05, -1.0, 1e4 * np.sin(10.0 * t_ms))
    tpl_rows_with_bad = tpl_rows + [
        {"recording_id": "r1", "unit_id": "u_corrupt", "time_ms": float(tm), "normalized_value": float(val)}
        for tm, val in zip(t_ms, bad_wave)
    ]
    polluted_pca, _ = refit_pooled_waveform_pca(pd.DataFrame(wf_rows_with_bad), pd.DataFrame(tpl_rows_with_bad))
    clean_valid = clean_pca.sort_values("unit_id")["waveform_pc1"].to_numpy(float)
    polluted_valid = (
        polluted_pca.loc[polluted_pca["waveform_valid"]].sort_values("unit_id")["waveform_pc1"].to_numpy(float)
    )
    np.testing.assert_allclose(np.abs(polluted_valid), np.abs(clean_valid), rtol=1e-6, atol=1e-6)


def test_v205_svg_style_sanitization_and_methods_hpf_fallback(tmp_path: Path) -> None:
    from maxone_mea.cli_human.reports import build_methods_draft

    # 1) <style> sanitization strips malicious @import / external url(...) blocks
    #    while scoping #id CSS selectors in safe <style> blocks without mangling hex colors
    styled_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<style>@import url("https://evil.example/a.css"); #evil { fill: red; }</style>'
        "<style>#ext { background-image: url(https://evil.example/bg.png); }</style>"
        "<style>#box1 { fill: #123456; stroke: #abcdef; }</style>"
        '<rect id="box1" width="10" height="10"/>'
        "</svg>"
    )
    cleaned = _sanitize_and_scope_svg(styled_svg, "fig9")
    assert "@import" not in cleaned.lower()
    assert "https://evil.example" not in cleaned
    assert "#evil" not in cleaned
    assert "#ext" not in cleaned
    assert "#fig9_box1" in cleaned
    assert "#123456" in cleaned
    assert "#abcdef" in cleaned

    # 2) build_methods_draft reads hpf_hz from compiled metadata/recordings.csv when hardware_summary.json is absent
    deriv = tmp_path / "deriv_methods"
    (deriv / "metadata").mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "recording_id": "rec_a",
                "subject_id": "s1",
                "experimental_unit_id": "s1",
                "group": "WT",
                "sampling_rate_hz": 20000.0,
                "hpf_hz": 1.0,
                "duration_s": 600.0,
            }
        ]
    ).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    rec_qc_dir = deriv / "recordings" / "rec_a" / "qc"
    rec_art_dir = deriv / "recordings" / "rec_a" / "artifacts"
    rec_qc_dir.mkdir(parents=True)
    rec_art_dir.mkdir(parents=True)
    (rec_qc_dir / "qc_summary.json").write_text(
        json.dumps({"sampling_rate_hz": 20000.0, "n_channels": 1000, "n_good_channels": 980}),
        encoding="utf-8",
    )
    (rec_art_dir / "artifact_scan_summary.json").write_text(
        json.dumps({"n_bad_intervals": 0, "full_recording_scanned": True}),
        encoding="utf-8",
    )
    draft = build_methods_draft(deriv)
    assert "hardware high-pass filter 1 Hz" in draft


def test_v205_final_release_closure_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import zipfile

    import maxone_mea.artifacts as artifacts_mod
    import maxone_mea.qc as qc_mod
    from maxone_mea.cli_human.excel_sheet import read_excel_workbook
    from maxone_mea.cli_human.reports import _sanitize_and_scope_svg, build_methods_draft
    from maxone_mea.cluster_downstream import pairwise_inference_contrasts
    from maxone_mea.core.bundle import freeze_canonical_bundle, load_canonical_bundle
    from maxone_mea.downstream.evoked import ChallengeKineticsExtractor, EvokedResponseExtractor
    from maxone_mea.downstream.exposure import ExposureClock
    from maxone_mea.downstream.inference import SubjectInferenceEngine
    from maxone_mea.network import compute_sttc_edges, detect_network_bursts
    from maxone_mea.signatures import (
        fit_disease_signature,
        score_external_signature,
        screen_reversible_features,
    )
    from maxone_mea.stim_blanking import apply_stimulus_pulse_blanking

    # 1) CanonicalMEABundle.waveform_features() reads unit coordinates from unit_waveform_features.parquet
    deriv = tmp_path / "deriv_wf"
    (deriv / "metadata").mkdir(parents=True)
    rec_root = deriv / "recordings" / "rec1"
    (rec_root / "qc").mkdir(parents=True)
    (rec_root / "artifacts").mkdir(parents=True)
    (rec_root / "spikes" / "kilosort4" / "sua").mkdir(parents=True)
    (rec_root / "spikes" / "kilosort4" / "features").mkdir(parents=True)
    pd.DataFrame(
        [{"recording_id": "rec1", "recording_path": str(tmp_path / "rec1.h5"), "subject_id": "s1", "experimental_unit_id": "s1", "group": "WT", "duration_s": 60.0}]
    ).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(
        [{"recording_id": "rec1", "event_id": "e1", "phase": "baseline", "condition": "base", "role": "baseline", "start_s": 0.0, "stop_s": 60.0}]
    ).to_csv(deriv / "metadata" / "events.csv", index=False)
    pd.DataFrame([{"channel_id": "0", "is_good": True, "x_um": 10.0, "y_um": 20.0}]).to_parquet(rec_root / "qc" / "channel_qc.parquet", index=False)
    pd.DataFrame(columns=["bad_interval_id", "recording_id", "channel_id", "start_s", "stop_s", "duration_s", "reason", "source"]).to_parquet(
        rec_root / "artifacts" / "bad_intervals.parquet", index=False
    )
    (rec_root / "artifacts" / "artifact_scan_summary.json").write_text(
        json.dumps({"full_recording_scanned": True, "scan_duration_s": 60.0, "recording_duration_s": 60.0, "n_bad_intervals": 0}),
        encoding="utf-8",
    )
    # Real postprocess schema: unit_quality_metrics has NO x_um/y_um; unit_waveform_features has unit_x_um/unit_y_um
    pd.DataFrame([{"unit_id": "u1", "quality_tier": "SUA_strict", "quality_tier_enhanced": "SUA_strict", "num_spikes": 2}]).to_parquet(
        rec_root / "spikes" / "kilosort4" / "sua" / "unit_quality_metrics.parquet", index=False
    )
    pd.DataFrame([{"unit_id": "u1", "unit_x_um": 120.0, "unit_y_um": 240.0}]).to_parquet(
        rec_root / "spikes" / "kilosort4" / "sua" / "unit_waveform_features.parquet", index=False
    )
    pd.DataFrame([{"unit_id": "u1", "time_s": 10.0}, {"unit_id": "u1", "time_s": 20.0}]).to_parquet(
        rec_root / "spikes" / "kilosort4" / "features" / "sorted_unit_spikes.parquet", index=False
    )
    freeze_canonical_bundle(deriv, sorter="kilosort4", ignore_manual_curation=True)
    bundle = load_canonical_bundle(deriv, verify_hashes=True)
    wf_loaded = bundle.waveform_features("rec1")
    assert wf_loaded is not None and float(wf_loaded.loc[0, "unit_x_um"]) == pytest.approx(120.0)

    # 2) EvokedResponseExtractor (>=150 Hz unobservable & >=20 Hz closely preceded first pulse) + ChallengeKineticsExtractor masked NaN honesty
    ev_evoked = pd.DataFrame(
        [
            {"recording_id": "rec1", "event_id": "e_hf", "phase": "hf_200hz", "condition": "stim", "start_s": 10.0, "stop_s": 20.0},
        ]
    )
    pulses_hf = pd.DataFrame(
        [{"recording_id": "rec1", "pulse_time_s": 10.0 + k * 0.005, "blank_before_ms": 0.5, "blank_after_ms": 4.5} for k in range(10)]
    )
    ext_hf = EvokedResponseExtractor("rec1", 60.0, response_window_ms=(2.0, 50.0))
    _, _, sum_hf = ext_hf.extract({"u1": np.array([10.003, 10.008])}, pulses_hf, ev_evoked)
    assert np.isnan(float(sum_hf.loc[0, "recruited_entity_fraction"]))

    # Closely preceded first pulse in a 20 Hz phase (prior pulse 50 ms before first clean pulse) -> pre-pulse baseline clipped to NaN
    ev_20 = pd.DataFrame(
        [
            {"recording_id": "rec1", "event_id": "e_pre", "phase": "pre", "condition": "stim", "start_s": 0.0, "stop_s": 10.0},
            {"recording_id": "rec1", "event_id": "e_20", "phase": "stim_20hz", "condition": "stim", "start_s": 10.0, "stop_s": 15.0},
        ]
    )
    pulses_20 = pd.DataFrame(
        [{"recording_id": "rec1", "pulse_time_s": 9.95, "blank_before_ms": 0.2, "blank_after_ms": 1.5}]
        + [{"recording_id": "rec1", "pulse_time_s": 10.0 + k * 0.05, "blank_before_ms": 0.2, "blank_after_ms": 1.5} for k in range(5)]
    )
    ext_20 = EvokedResponseExtractor("rec1", 60.0, pre_window_ms=(-25.0, -2.0), response_window_ms=(2.0, 50.0))
    _, met_20, sum_20 = ext_20.extract({"u1": np.array([9.97, 9.98, 10.01, 10.06])}, pulses_20, ev_20)
    row_20 = met_20.loc[met_20["event_id"] == "e_20"].iloc[0]
    assert np.isnan(float(row_20["pre_pulse_rate_hz"]))
    assert np.isnan(float(sum_20.loc[sum_20["event_id"] == "e_20", "recruited_entity_fraction"].iloc[0]))

    # Fully masked High-K+ challenge window must emit NaN (not 0.0) for recruited/depolarization_block fractions
    bad_all_chal = pd.DataFrame([{"recording_id": "rec1", "channel_id": None, "start_s": 30.0, "stop_s": 60.0}])
    clk_chal = ExposureClock("rec1", 60.0, bad_intervals=bad_all_chal)
    ev_chal = pd.DataFrame(
        [
            {"recording_id": "rec1", "event_id": "e1", "phase": "baseline", "condition": "veh", "role": "baseline", "start_s": 0.0, "stop_s": 30.0},
            {"recording_id": "rec1", "event_id": "e2", "phase": "high_k", "condition": "kcl", "role": "challenge_depolarizing", "start_s": 30.0, "stop_s": 60.0},
        ]
    )
    _, ent_c, sum_c = ChallengeKineticsExtractor(clk_chal).extract({"u1": np.array([5.0, 10.0])}, ev_chal)
    assert pd.isna(ent_c.loc[0, "recruited"])
    assert np.isnan(float(sum_c.loc[0, "recruited_entity_fraction"]))
    assert np.isnan(float(sum_c.loc[0, "depolarization_block_entity_fraction"]))

    # 3) Split-donor multi-group design through aggregate_to_inference_units, paired_contrasts, score_drug_rescue_trajectories
    rng = np.random.default_rng(77)
    rec_rows, ent_rows = [], []
    for d_i in range(6):
        donor = f"donor_{d_i}"
        for grp in ("WT_iso", "Mut_iso"):
            rid = f"{donor}_{grp}"
            rec_rows.append({"recording_id": rid, "subject_id": donor, "experimental_unit_id": rid, "group": grp, "treatment_arm": "Drug"})
            for stage, rate in (("baseline", 2.0 if grp == "WT_iso" else 6.0), ("post", 2.1 if grp == "WT_iso" else 3.0)):
                ent_rows.append(
                    {
                        "recording_id": rid,
                        "unit_id": "u1",
                        "phase": stage,
                        "firing_rate_hz": rate + float(rng.normal(0.0, 0.15)),
                        "burst_rate_per_min": rate * 0.5 + float(rng.normal(0.0, 0.05)),
                    }
                )
    eng_split = SubjectInferenceEngine(pd.DataFrame(rec_rows), minimum_n_for_test=4)
    subj_split = eng_split.aggregate_to_inference_units(pd.DataFrame(ent_rows), label_column="phase", passthrough_recording_cols=("treatment_arm",))
    assert (subj_split["n_recordings_in_unit"] == 1).all()
    pc_split = eng_split.paired_contrasts(subj_split, contrasts=[("baseline", "post")], endpoints=["firing_rate_hz"])
    assert "group" in pc_split.columns and set(pc_split["group"]) == {"WT_iso", "Mut_iso"}
    sc_split, _ = eng_split.score_drug_rescue_trajectories(
        subj_split,
        feature_columns=["firing_rate_hz", "burst_rate_per_min"],
        healthy_group="WT_iso",
        disease_group="Mut_iso",
        baseline_label="baseline",
        post_label="post",
        vehicle_arm="Vehicle",
        reference_rescue_arm="Drug",
    )
    assert len(sc_split) == 12  # 6 donors x 2 groups retained without silent overwrite

    # 4) Partially-paired DiD block-stratified permutation + high-dim LOO Healthy Mahalanobis calibration (n_healthy=4, p=12)
    pp_recs, pp_rows = [], []
    # 3 paired animals + 4 Vehicle-only + 4 Drug-only -> n_veh=7, n_trt=7, n_pairs=3
    for i in range(3):
        sid = f"pair_{i}"
        for arm, shift in (("Vehicle", 0.0), ("Drug", -4.0)):
            rid = f"{sid}_{arm}"
            pp_recs.append({"recording_id": rid, "subject_id": sid, "experimental_unit_id": rid, "group": "SNI", "treatment_arm": arm})
            pp_rows.append({"recording_id": rid, "unit_id": "u1", "phase": "baseline", "firing_rate_hz": 8.0})
            pp_rows.append({"recording_id": rid, "unit_id": "u1", "phase": "post", "firing_rate_hz": 8.0 + shift + 0.1 * i})
    for i in range(4):
        for arm, shift in (("Vehicle", 0.1 * i), ("Drug", -4.2 - 0.1 * i)):
            sid = f"unp_{arm}_{i}"
            pp_recs.append({"recording_id": sid, "subject_id": sid, "experimental_unit_id": sid, "group": "SNI", "treatment_arm": arm})
            pp_rows.append({"recording_id": sid, "unit_id": "u1", "phase": "baseline", "firing_rate_hz": 8.0})
            pp_rows.append({"recording_id": sid, "unit_id": "u1", "phase": "post", "firing_rate_hz": 8.0 + shift})
    eng_pp = SubjectInferenceEngine(pd.DataFrame(pp_recs), minimum_n_for_test=6)
    subj_pp = eng_pp.aggregate_to_inference_units(pd.DataFrame(pp_rows), label_column="phase", passthrough_recording_cols=("treatment_arm",))
    did_pp = eng_pp.difference_in_differences(subj_pp, pre_label="baseline", post_label="post", vehicle_arm="Vehicle", treatment_arm="Drug", endpoints=["firing_rate_hz"])
    assert did_pp.loc[0, "test_status"] == "tested_stratified_permutation_partially_paired_did"
    assert int(did_pp.loc[0, "n_vehicle_subjects"]) == 7 and int(did_pp.loc[0, "n_treatment_subjects"]) == 7 and int(did_pp.loc[0, "n_paired_subjects"]) == 3
    assert float(did_pp.loc[0, "p_value"]) < 0.01

    # High-dimensional LOO Mahalanobis: n_healthy=4, p=12 -> Healthy+Vehicle with small noise must NOT trigger off_manifold_excursion
    rng_hd = np.random.default_rng(123)
    hd_feats = [f"f{k}" for k in range(12)]
    hd_recs, hd_rows = [], []
    for grp, offset in (("Sham", 0.0), ("SNI", 5.0)):
        for i in range(4):
            sid = f"{grp}_{i}"
            hd_recs.append({"recording_id": sid, "subject_id": sid, "experimental_unit_id": sid, "group": grp, "treatment_arm": "Vehicle"})
            base_v = offset + rng_hd.normal(0.0, 1.0, size=12)
            post_v = base_v + rng_hd.normal(0.0, 0.25, size=12)
            hd_rows.append({"recording_id": sid, "unit_id": "u1", "phase": "baseline", **dict(zip(hd_feats, base_v))})
            hd_rows.append({"recording_id": sid, "unit_id": "u1", "phase": "post", **dict(zip(hd_feats, post_v))})
    eng_hd = SubjectInferenceEngine(pd.DataFrame(hd_recs), minimum_n_for_test=4)
    subj_hd = eng_hd.aggregate_to_inference_units(pd.DataFrame(hd_rows), label_column="phase", passthrough_recording_cols=("treatment_arm",))
    sc_hd, _ = eng_hd.score_drug_rescue_trajectories(
        subj_hd,
        feature_columns=hd_feats,
        healthy_group="Sham",
        disease_group="SNI",
        baseline_label="baseline",
        post_label="post",
        vehicle_arm="Vehicle",
        reference_rescue_arm="Ketamine",
        activity_floor_column=None,
        synchrony_column=None,
    )
    sham_hd = sc_hd.loc[sc_hd["group"] == "Sham"]
    assert not sham_hd["abnormal_flags"].str.contains("off_manifold_excursion").any()

    # 5) signatures.py: external disease-only cohort gets finite frozen off_axis_excess; TTX guard works with 0.0 healthy replicate; final_sign==0 is not stable_nonzero_feature
    sig_rows = []
    rng_s = np.random.default_rng(2026)
    for i in range(6):
        # One healthy subject has 0.0 Hz firing_rate_hz; others have 4-6 Hz
        h_rate = 0.0 if i == 0 else float(4.5 + 0.3 * i)
        d_rate = float(14.0 + 0.5 * i)
        sig_rows.append({"inference_unit_id": f"H{i}", "subject_id": f"H{i}", "group": "Sham", "analysis_label": "baseline", "firing_rate_hz": h_rate, "burst_hz": 1.0 + 0.1 * i})
        sig_rows.append({"inference_unit_id": f"H{i}", "subject_id": f"H{i}", "group": "Sham", "analysis_label": "ttx", "firing_rate_hz": 0.0, "burst_hz": 0.0})
        sig_rows.append({"inference_unit_id": f"D{i}", "subject_id": f"D{i}", "group": "SNI", "analysis_label": "baseline", "firing_rate_hz": d_rate, "burst_hz": 4.0 + 0.2 * i})
        sig_rows.append({"inference_unit_id": f"D{i}", "subject_id": f"D{i}", "group": "SNI", "analysis_label": "ttx", "firing_rate_hz": 0.0, "burst_hz": 0.0})
        sig_rows.append({"inference_unit_id": f"D{i}", "subject_id": f"D{i}", "group": "SNI", "analysis_label": "ket", "firing_rate_hz": 4.5 + float(rng_s.normal(0, 0.2)), "burst_hz": 1.1 + float(rng_s.normal(0, 0.1))})
    sig_df = pd.DataFrame(sig_rows)
    cat_df = pd.DataFrame(
        [
            {"feature": "firing_rate_hz", "source": "sua", "role": "biological_endpoint", "phase_scope": "all_phases", "recommended_for_model": True},
            {"feature": "burst_hz", "source": "sua", "role": "biological_endpoint", "phase_scope": "all_phases", "recommended_for_model": True},
        ]
    )
    plan_ttx = {
        "healthy_group": "Sham",
        "disease_group": "SNI",
        "baseline_label": "baseline",
        "interventions": [{"name": "TTX", "label": "ttx", "reference_signature": True}],
    }
    rev_ttx = screen_reversible_features(sig_df, cat_df, plan_ttx, {"minimum_n": 4, "bootstrap_repeats": 50})
    fr_row = rev_ttx.loc[rev_ttx["feature"] == "firing_rate_hz"].iloc[0]
    assert bool(fr_row["floor_clamped_silencing_suspect"]) is True
    assert bool(fr_row["selected_reversible_feature"]) is False

    plan_ket = {
        "healthy_group": "Sham",
        "disease_group": "SNI",
        "baseline_label": "baseline",
        "interventions": [{"name": "Ketamine", "label": "ket", "reference_signature": True}],
    }
    fit_res = fit_disease_signature(
        sig_df,
        cat_df,
        plan_ket,
        {"minimum_training_units_per_group": 4, "outer_cv_folds": 3, "inner_cv_folds": 2, "permutation_repeats": 5},
    )
    assert np.isfinite(float(fit_res.model_artifact["healthy_baseline_off_axis_q95"]))
    # Zeroed-out final coefficients must never be marked stable_nonzero_feature=True
    zero_coef = fit_res.coefficients.loc[np.isclose(fit_res.coefficients["final_coefficient"], 0.0)]
    assert not zero_coef["stable_nonzero_feature"].any()
    # External disease-only cohort (NO Sham slices) must still produce finite off_axis_excess & rank score
    ext_disease_only = sig_df.loc[(sig_df["group"] == "SNI") & (sig_df["analysis_label"].isin({"baseline", "ket"}))].copy()
    _, ext_sum = score_external_signature(ext_disease_only, fit_res.model_artifact, intervention_plan=plan_ket)
    assert ext_sum.loc[0, "healthy_baseline_off_axis_reference"] == "frozen_training_model"
    assert np.isfinite(float(ext_sum.loc[0, "off_axis_excess"]))
    assert np.isfinite(float(ext_sum.loc[0, "exploratory_rescue_minus_off_axis_score"]))

    # 6) Upstream: artifacts 20 Hz 5.5 ms tails leave 0 hard masks; qc pulse exemption; stim_blanking next-pulse cap & signed guard; network channel_is_good; cluster_downstream zero-variance
    pulses_art = pd.DataFrame(
        [{"recording_id": "r20", "pulse_time_s": 1.0 + 0.05 * k, "blank_before_ms": 1.0, "blank_after_ms": 5.0} for k in range(10)]
    )
    cands_20 = pd.DataFrame(
        [
            {"recording_id": "r20", "channel_id": None, "start_s": 1.0 + 0.05 * k, "stop_s": 1.0 + 0.05 * k + 0.0055, "reason": "saturation", "source": "voltage_scan"}
            for k in range(10)
        ]
    )
    bad_20, _ = artifacts_mod.build_bad_intervals_from_candidates(
        cands_20,
        "r20",
        10.0,
        {"pad_before_s": 0.01, "pad_after_s": 0.02, "merge_gap_s": 0.05, "include_condition_transitions": False, "stim_exempt_before_s": 0.001, "stim_exempt_after_s": 0.005},
        pulses=pulses_art,
    )
    assert bad_20.empty

    # compute_sampled_qc with periodic stimulation pulses keeps all channels good
    fs_q = 20_000.0
    n_q = int(10.0 * fs_q)
    rng_q = np.random.default_rng(5)
    raw_q = np.clip(np.rint(512.0 + rng_q.normal(0.0, 2.0, size=(n_q, 8))), 0, 1023).astype(np.uint16)
    p_times_q = np.arange(0.25, 9.8, 0.25)
    for tp in p_times_q:
        p0 = int(round(tp * fs_q))
        raw_q[p0 : p0 + 40, :] = 1023  # 2 ms rail saturation every 250 ms (hits every 0.5 s QC chunk!)
    pulses_q = pd.DataFrame([{"recording_id": "rq", "pulse_time_s": float(tp)} for tp in p_times_q])

    class _FakeRec:
        sampling_frequency = fs_q
        channel_ids = np.array([str(i) for i in range(8)], dtype=object)

        def get_num_frames(self) -> int:
            return n_q

        def get_num_channels(self) -> int:
            return 8

        def get_total_duration(self) -> float:
            return n_q / fs_q

        def get_traces(self, start_frame: int = 0, end_frame: int | None = None, return_in_uV: bool = False):
            return raw_q[start_frame:end_frame]

        def get_channel_locations(self) -> np.ndarray:
            return np.column_stack([np.arange(8) * 20.0, np.zeros(8)])

    monkeypatch.setattr(qc_mod, "load_recording", lambda *a, **k: _FakeRec())
    qc_cfg_test = {
        "chunk_duration_s": 0.5,
        "n_uniform_chunks": 12,
        "include_condition_midpoints": False,
        "adc_min_count": 0,
        "adc_max_count": 1023,
        "flat_fraction_max": 0.95,
        "saturation_fraction_max": 0.0001,
        "noisy_log_rms_robust_z": 4.0,
        "dead_log_rms_robust_z": -4.0,
    }
    _, _, qc_sum_no_pulse = qc_mod.compute_sampled_qc(
        tmp_path / "rq.h5", qc_cfg_test, recording_id="rq", pulses=None
    )
    assert qc_sum_no_pulse["n_good_channels"] == 0
    qc_tbl, _, qc_sum = qc_mod.compute_sampled_qc(
        tmp_path / "rq.h5", qc_cfg_test, recording_id="rq", pulses=pulses_q
    )
    assert qc_sum["n_good_channels"] == 8 and qc_tbl["is_good"].all()

    # stim_blanking: scan_limit never crosses next pulse at 200 Hz, and signed trace near 0 does not trigger 0-rail blanking
    tr_200 = np.full((400, 1), 512.0, dtype=np.float32)
    tr_200[50:120, 0] = 1023.0  # pulse 1 pins right through pulse 2 at frame 100
    tr_200[130:, 0] = 512.0
    out_200 = apply_stimulus_pulse_blanking(
        tr_200,
        chunk_start_frame=0,
        pulse_periods=np.array([[48, 70], [100, 122]], dtype=np.int64),
        adc_min=0.0,
        adc_max=1023.0,
        max_right_scan_samples=100,
    )
    assert np.allclose(out_200[135:, 0], 512.0)
    signed_pos_left = np.full((300, 1), 0.5, dtype=np.float32)
    signed_pos_left[110:200, 0] = -8.0  # negative voltage in signed centered domain
    out_signed = apply_stimulus_pulse_blanking(
        signed_pos_left.copy(),
        chunk_start_frame=0,
        pulse_periods=np.array([[90, 110]], dtype=np.int64),
        adc_min=0.0,
        adc_max=1023.0,
    )
    assert np.allclose(out_signed[112:180, 0], -8.0)

    # network.py filters channel_is_good=False in MUA mode
    ev_net = pd.DataFrame([{"recording_id": "rn", "event_id": "e1", "phase": "baseline", "condition": "base", "start_s": 0.0, "stop_s": 20.0}])
    mua_sp = pd.DataFrame(
        [
            {"recording_id": "rn", "channel_id": "c_good_1", "time_s": 1.0 + 0.5 * k, "time_is_good": True, "channel_is_good": True}
            for k in range(15)
        ]
        + [
            {"recording_id": "rn", "channel_id": "c_good_2", "time_s": 1.25 + 0.5 * k, "time_is_good": True, "channel_is_good": True}
            for k in range(15)
        ]
        + [
            {"recording_id": "rn", "channel_id": "c_bad_demoted", "time_s": 2.0 + 0.005 * k, "time_is_good": True, "channel_is_good": False}
            for k in range(100)
        ]
    )
    net_cfg = {"sttc_dt_s": 0.05, "sttc_min_spikes_per_event": 5, "sttc_min_spikes_total": 5, "sttc_node_scope": "recording", "bin_s": 0.05, "burst_threshold_mad": 3.0, "burst_min_duration_s": 0.05, "burst_merge_gap_s": 0.1, "burst_min_participants": 2}
    edges_n = compute_sttc_edges(mua_sp, ev_net, net_cfg, node_column="channel_id")
    assert "c_bad_demoted" not in set(edges_n["source"]) | set(edges_n["target"])
    bursts_n = detect_network_bursts(mua_sp, ev_net, net_cfg, node_column="channel_id")
    assert bursts_n.empty

    # cluster_downstream zero-variance guard avoids p_primary == 0.0
    zv_rows = [
        {"view": "waveform", "phenotype": "W1", "group": "A", "inference_unit_id": f"a{i}", "value": 1.0} for i in range(6)
    ] + [
        {"view": "waveform", "phenotype": "W1", "group": "B", "inference_unit_id": f"b{i}", "value": 0.0} for i in range(6)
    ]
    zv_res = pairwise_inference_contrasts(pd.DataFrame(zv_rows), value_column="value", family_columns=["view", "phenotype"], paired=False)
    assert float(zv_res.loc[0, "p_primary"]) > 0.0

    # 7) SVG sanitizer blocks CSS escapes, unquoted single-quote URLs, and scopes global class rules; xlsx blocks UTF-16 ENTITY
    evil_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg">'
        '<style>@\\69mport "https://evil.example/x.css";</style>'
        '<style>.alert-danger { display: none !important; }</style>'
        '<rect style="fill: url(https://evil.example/a\'b.svg)" width="10" height="10"/>'
        "</svg>"
    )
    safe_svg = _sanitize_and_scope_svg(evil_svg, "sec7")
    assert "evil.example" not in safe_svg
    assert "@\\69mport" not in safe_svg
    assert "#sec7_svg_root .alert-danger" in safe_svg

    utf16_xlsx = tmp_path / "utf16_xxe.xlsx"
    utf16_payload = '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE lolz [<!ENTITY x "a">]><workbook/>'.encode("utf-16")
    with zipfile.ZipFile(utf16_xlsx, "w") as zf:
        zf.writestr("xl/workbook.xml", utf16_payload)
    with pytest.raises(ValueError, match="unsafe DOCTYPE/ENTITY"):
        read_excel_workbook(utf16_xlsx)

    # build_methods_draft discloses 0-SUA excluded subjects when recipe n_inference_units < total subjects
    rec_dir_m = deriv / "recipes" / "washin-washout"
    rec_dir_m.mkdir(parents=True)
    from maxone_mea.core.bundle import bundle_lock_path
    from maxone_mea.paths import run_manifest_path
    from maxone_mea.provenance import write_run_manifest

    rec2_root = deriv / "recordings" / "rec2"
    (rec2_root / "qc").mkdir(parents=True)
    (rec2_root / "artifacts").mkdir(parents=True)
    (rec2_root / "spikes" / "kilosort4" / "sua").mkdir(parents=True)
    (rec2_root / "spikes" / "kilosort4" / "features").mkdir(parents=True)
    pd.DataFrame(
        [
            {"recording_id": "rec1", "recording_path": str(tmp_path / "rec1.h5"), "subject_id": "s1", "experimental_unit_id": "s1", "group": "WT", "duration_s": 60.0},
            {"recording_id": "rec2", "recording_path": str(tmp_path / "rec2.h5"), "subject_id": "s2", "experimental_unit_id": "s2", "group": "WT", "duration_s": 60.0},
        ]
    ).to_csv(deriv / "metadata" / "recordings.csv", index=False)
    pd.DataFrame(
        [
            {"recording_id": "rec1", "event_id": "e1", "phase": "baseline", "condition": "base", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
            {"recording_id": "rec2", "event_id": "e1", "phase": "baseline", "condition": "base", "role": "baseline", "start_s": 0.0, "stop_s": 60.0},
        ]
    ).to_csv(deriv / "metadata" / "events.csv", index=False)
    pd.DataFrame([{"channel_id": "0", "is_good": True, "x_um": 10.0, "y_um": 20.0}]).to_parquet(rec2_root / "qc" / "channel_qc.parquet", index=False)
    pd.DataFrame(columns=["bad_interval_id", "recording_id", "channel_id", "start_s", "stop_s", "duration_s", "reason", "source"]).to_parquet(
        rec2_root / "artifacts" / "bad_intervals.parquet", index=False
    )
    (rec2_root / "artifacts" / "artifact_scan_summary.json").write_text(
        json.dumps({"full_recording_scanned": True, "scan_duration_s": 60.0, "recording_duration_s": 60.0, "n_bad_intervals": 0}),
        encoding="utf-8",
    )
    pd.DataFrame(columns=["unit_id", "quality_tier", "quality_tier_enhanced", "num_spikes"]).to_parquet(
        rec2_root / "spikes" / "kilosort4" / "sua" / "unit_quality_metrics.parquet", index=False
    )
    pd.DataFrame(columns=["unit_id", "time_s"]).to_parquet(
        rec2_root / "spikes" / "kilosort4" / "features" / "sorted_unit_spikes.parquet", index=False
    )
    freeze_canonical_bundle(deriv, sorter="kilosort4", ignore_manual_curation=True)
    (rec_dir_m / "recipe_summary.json").write_text(json.dumps({"recipe": "washin-washout", "n_inference_units": 1}), encoding="utf-8")
    write_run_manifest(run_manifest_path(rec_dir_m), command="recipe:washin-washout", inputs=[bundle_lock_path(deriv)], config={"minimum_n_for_test": 6})
    draft_zero = build_methods_draft(deriv)
    assert "1 SUA-evaluable subjects of 2 total subjects" in draft_zero
    assert "1 zero-SUA subject(s) had no curated single units" in draft_zero
