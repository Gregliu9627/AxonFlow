"""Regression cases from 20 kHz Maxwell recordings. No private data required."""
import numpy as np
import pandas as pd
import h5py
import pytest

from maxone_mea import network
from maxone_mea.artifacts import _expand_flat_seeds
from maxone_mea.cli_human.excel_sheet import _try_infer_phase_rows_from_name
from maxone_mea.core.bundle import _require_reviewed_events
from maxone_mea.io import _stored_sample_indices, _validated_frame_runs


@pytest.mark.parametrize("accelerated", [False, True])
def test_sttc_inclusive_sample_boundary_is_translation_invariant(monkeypatch, accelerated):
    if not accelerated:
        monkeypatch.setattr(network, "_count_close_numba", None)
        monkeypatch.setattr(network, "_merged_window_length_numba", None)
    for lag in (399, 400, 401):
        scores = []
        for offset in (-19730000, 0, 20000, 2000000):
            t = 19730656 + offset
            a = np.array([t / 20000])
            b = np.array([(t + lag) / 20000])
            assert network._proportion_close(a, b, 0.020) == float(lag <= 400)
            assert network._proportion_close(b, a, 0.020) == float(lag <= 400)
            scores.append(network.sttc(a, b, .020, (t - 1000) / 20000, (t + 2000) / 20000))
        np.testing.assert_allclose(scores, scores[0], atol=1e-10, rtol=0)


def test_clock_matches_searchsorted_and_invalidates_on_internal_reversal(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("AXONFLOW_FRAME_CACHE", raising=False)
    path = tmp_path / "clock.h5"
    clock = np.arange(500_020) + 100
    clock[5] -= 1
    clock[400_000:] += 3
    with h5py.File(path, "w") as f:
        f["frames"] = clock
    with h5py.File(path) as f:
        frames = f["frames"]
        runs = _validated_frame_runs(frames)
        np.testing.assert_array_equal(_validated_frame_runs(frames), runs)
        cache = next(tmp_path.rglob("*.json"))
        cache.write_text("corrupt")
        np.testing.assert_array_equal(_validated_frame_runs(frames), runs)
        query = np.arange(clock[0], clock[-1] + 1)
        indices, missing = _stored_sample_indices(runs, len(clock), query)
        np.testing.assert_array_equal(indices, np.searchsorted(clock, query))
        np.testing.assert_array_equal(missing, clock[indices] != query)
    with h5py.File(path, "r+") as f:
        f["frames"][200] = 101
    with h5py.File(path) as f, pytest.raises(ValueError, match="backwards"):
        _validated_frame_runs(f["frames"])


def test_plateau_expansion_matches_full_run_scan():
    rng = np.random.default_rng(448)
    for n in (1, 73, 4000):
        flat = rng.random((n, 10)) < .65
        flat[:, 0:3] = True
        seeds = flat & (rng.random(flat.shape) < .04)
        seeds[0, 0] = seeds[-1, 1] = True
        seeds[:, 2] = False
        ref = np.zeros_like(flat)
        for ch, mask in enumerate(flat.T):
            for i, j in np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2):
                ref[i:j, ch] = seeds[i:j, ch].any()
        np.testing.assert_array_equal(_expand_flat_seeds(flat, seeds), ref)


def test_implicit_medium_schedule_and_confirmation_barrier():
    rows = _try_infer_phase_rows_from_name("000448_SNI_PRL_acsf_30_300um_ket_60_acsf", "r", 7220.05)
    assert len(rows) == 3
    assert "KET" in str(rows[1]) and "300" in str(rows[1])
    df = pd.DataFrame({"condition": ["ACSF", "KET"], "phase_source": ["filename"] * 2,
                       "confirm_status": ["confirmed", "pending"]})
    with pytest.raises(ValueError, match="unconfirmed"):
        _require_reviewed_events(df)
    df["confirm_status"] = "confirmed"
    _require_reviewed_events(df)
    old = pd.DataFrame([dict(condition="DRUG", source="experiment_sheet:old", confirm_status="confirmed")])
    with pytest.raises(ValueError, match="unconfirmed"):
        _require_reviewed_events(old)


@pytest.mark.parametrize("status", [
    "corrected_from_signal_20260907_pending_log_confirmation",
    "Pending-log-confirmation", "external DRAFT", "not_confirmed", "external_unconfirmed",
])
def test_external_protocol_with_pending_qualifier_cannot_freeze(status):
    events = pd.DataFrame({
        "condition": ["ACSF", "KET", "ACSF"],
        "confirm_status": ["confirmed_from_filename", status, "confirmed_from_study_description"],
    })
    with pytest.raises(ValueError, match="1 unconfirmed phase"):
        _require_reviewed_events(events)
    events.loc[1, "confirm_status"] = "confirmed_by_user_20260908"
    _require_reviewed_events(events)


def test_dose_preflight_checks_distinct_drug_levels_within_recording():
    from maxone_mea.downstream.preflight import _dose_ladder_recordings

    events = pd.DataFrame({
        "recording_id": ["a", "a", "a", "b", "b", "c", "c", "d", "d"],
        "role": ["drug", "drug", "washout", "baseline", "drug", "drug", "drug", "drug", "drug"],
        "concentration_nM": [300000, 300000, 100, 0, 200000, "100", "500", float("inf"), 100],
    })
    assert _dose_ladder_recordings(events) == ["c"]
    assert _dose_ladder_recordings(events.drop(columns="concentration_nM")) == []


def test_comparison_rejects_simultaneously_modified_tables_or_lock(tmp_path):
    from test_v208_ux_plotting_and_unified_comparison import _make_locked_cohort
    from maxone_mea.downstream.comparison import run_unified_cohort_comparison
    from maxone_mea.downstream.validator import validate_custom_analysis_dir

    deriv = _make_locked_cohort(tmp_path)
    out = tmp_path / "analysis"
    run_unified_cohort_comparison(deriv, out)
    assert validate_custom_analysis_dir(out, deriv)[0]
    (out / "comparison_methodology_lock.json").unlink()
    path = out / "unified_subject_summary.parquet"
    table = pd.read_parquet(path)
    table.loc[0, "firing_rate_hz"] += 7
    table.to_parquet(path, index=False)
    table.to_csv(path.with_suffix(".csv"), index=False)
    ok, issues = validate_custom_analysis_dir(out, deriv)
    assert not ok
    assert {"MISSING_METHODOLOGY_LOCK", "OUTPUT_DIGEST_MISMATCH", "SUBJECT_AGGREGATION_MISMATCH"} <= {
        issue["code"] for issue in issues
    }


def test_noncontiguous_intervals_do_not_create_a_fictitious_time_span():
    from maxone_mea.downstream.inference import SubjectInferenceEngine

    rec = pd.DataFrame({"recording_id": ["r"], "subject_id": ["mouse"], "experimental_unit_id": ["slice"], "group": ["group"]})
    frame = pd.DataFrame({"recording_id": ["r", "r"], "unit_id": ["same", "same"],
                          "stage": ["drug", "drug"], "start_s": [900., 2700.], "stop_s": [1800., 3600.],
                          "firing_rate_hz": [1., 3.]})
    out = SubjectInferenceEngine(rec).aggregate_to_inference_units(frame, label_column="stage")
    assert out["firing_rate_hz"].item() == 2.
    assert out[["start_s", "stop_s"]].isna().all().all()


def test_lfp_reuse_requires_identical_filter_margins_and_respects_memory_cap():
    from maxone_mea.lfp import ExactWindowCache

    class Recording:
        calls = 0

        def get_traces(self, start_frame, end_frame, **kwargs):
            self.calls += 1
            return np.full((end_frame - start_frame, 2), self.calls, dtype=float)

    raw = Recording()
    cache = ExactWindowCache(raw, 160)
    first = cache.read(0, 10)
    assert cache.read(0, 10) is first and cache.hits == 1
    assert cache.read(1, 9)[0, 0] == 2
    assert cache.read(0, 10)[0, 0] == 3
    assert cache.bytes_used <= 160
