"""Function-level tests for the audited plot_summary fixes.

Run from scripts/pipeline with:
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python -m pytest tests/test_plot_summary_transitions.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.collections as mcollections
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

PIPELINE_DIR = Path(__file__).resolve().parents[1]
for entry in (PIPELINE_DIR / "src", PIPELINE_DIR / "workflows"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import plot_summary  # noqa: E402


EMPTY_BAD = pd.DataFrame(columns=["start_s", "stop_s", "reason"])


def make_spikes(times_by_unit: dict[str, list[float]]) -> pd.DataFrame:
    rows = [
        {"unit_id": unit, "time_s": time}
        for unit, times in times_by_unit.items()
        for time in times
    ]
    return pd.DataFrame(rows, columns=["unit_id", "time_s"])


# Recording: pre-phase 0..600 s, post-phase 600..1000 s (only 400 s long, i.e.
# shorter than the +900 s transition window), next phase 1000..1600 s.
ONSET = 600.0
PRE_BOUNDS = (0.0, 600.0)
POST_BOUNDS = (600.0, 1000.0)
REC_BOUNDS = (0.0, 1600.0)
REL_EDGES = np.arange(
    plot_summary.TRANSITION_WINDOW_S[0],
    plot_summary.TRANSITION_WINDOW_S[1] + plot_summary.TRANSITION_BIN_S,
    plot_summary.TRANSITION_BIN_S,
)


def run_matrix(spikes: pd.DataFrame, order: list[str], bad: pd.DataFrame = EMPTY_BAD):
    return plot_summary.transition_bin_matrix(
        spikes, order, ONSET, REL_EDGES, PRE_BOUNDS, POST_BOUNDS, REC_BOUNDS, bad
    )


# ---------------------------------------------------------------- FIX 1

def test_clip_transition_window_mirrors_detailed_workflow():
    # Negative offsets only draw from the pre-phase, positive only from the
    # post-phase; a short post-phase truncates the positive segment.
    segments = plot_summary.clip_transition_window(
        ONSET, -300.0, 900.0, PRE_BOUNDS, POST_BOUNDS, REC_BOUNDS
    )
    assert segments == [(300.0, 600.0), (600.0, 1000.0)]
    # A window that leaves the recording contributes no time.
    assert plot_summary.clip_transition_window(
        ONSET, 1100.0, 1200.0, PRE_BOUNDS, POST_BOUNDS, REC_BOUNDS
    ) == []


def test_short_post_phase_bins_are_nan_not_zero():
    order = ["u0"]
    spikes = make_spikes({"u0": [610.0, 650.0]})
    binned = run_matrix(spikes, order)
    centers = (REL_EDGES[:-1] + REL_EDGES[1:]) / 2
    past_post = centers > (POST_BOUNDS[1] - ONSET)  # beyond rel +400 s
    assert past_post.any()
    # Bins wholly past the post-phase end carry no exposure and NaN rates,
    # never a fake zero-rate deep-suppression signal.
    assert np.all(binned["exposure"][past_post] == 0.0)
    assert np.all(np.isnan(binned["rate"][0, past_post]))
    assert np.all(np.isnan(binned["z"][0, past_post]))
    assert np.all(np.isnan(binned["population"][past_post]))
    in_post = (centers > 0) & (centers < (POST_BOUNDS[1] - ONSET))
    assert np.all(np.isfinite(binned["rate"][0, in_post]))


def test_spikes_after_post_phase_are_never_counted():
    order = ["u0"]
    # Dense next-phase activity right after the post-phase ends.
    washout_times = list(np.arange(1000.5, 1400.0, 1.0))
    spikes = make_spikes({"u0": [610.0] + washout_times})
    binned = run_matrix(spikes, order)
    centers = (REL_EDGES[:-1] + REL_EDGES[1:]) / 2
    past_post = centers > (POST_BOUNDS[1] - ONSET)
    assert binned["counts"][0, past_post].sum() == 0
    assert binned["counts"][0].sum() == 1  # only the in-post spike


def test_partially_covered_bin_uses_actual_valid_exposure():
    # Post-phase ending mid-bin: 600..1005 s, so the rel 400..410 bin keeps 5 s.
    post_bounds = (600.0, 1005.0)
    binned = plot_summary.transition_bin_matrix(
        make_spikes({"u0": [1002.0, 1004.0, 1008.0]}),
        ["u0"],
        ONSET,
        REL_EDGES,
        PRE_BOUNDS,
        post_bounds,
        REC_BOUNDS,
        EMPTY_BAD,
    )
    partial = int(np.searchsorted(REL_EDGES, 400.0, side="right") - 1)
    assert binned["exposure"][partial] == pytest.approx(5.0)
    # The 1008 s spike belongs to the next phase and is excluded; the two
    # in-phase spikes are rated over the 5 s of valid exposure.
    assert binned["counts"][0, partial] == 2
    assert binned["rate"][0, partial] == pytest.approx(2 / 5.0)


def test_z_statistics_use_valid_bins_only():
    rng = np.random.default_rng(0)
    order = ["u0"]
    # Variable in-window activity plus heavy next-phase activity that must not
    # influence the within-unit statistics.
    in_window = list(rng.uniform(310.0, 995.0, size=300))
    spikes = make_spikes({"u0": in_window + list(np.arange(1001.0, 1500.0, 0.5))})
    binned = run_matrix(spikes, order)
    valid = binned["exposure"] > 0.5
    log_rate = np.log10(binned["rate"][0] + plot_summary.PSEUDO_RATE)
    expected_mean = np.nanmean(log_rate[valid])
    expected_sd = np.nanstd(log_rate[valid])
    z_from_valid = (log_rate[valid] - expected_mean) / expected_sd
    np.testing.assert_allclose(binned["z"][0, valid], z_from_valid)
    assert np.all(np.isnan(binned["z"][0, ~valid]))
    # Sanity: with valid-only statistics the z scores are centered on zero.
    assert np.nanmean(binned["z"][0]) == pytest.approx(0.0, abs=1e-12)


def test_bad_intervals_reduce_bin_exposure():
    bad = pd.DataFrame(
        {"start_s": [590.0], "stop_s": [660.0], "reason": ["condition_transition"]}
    )
    binned = run_matrix(make_spikes({"u0": [400.0]}), ["u0"], bad=bad)
    centers = (REL_EDGES[:-1] + REL_EDGES[1:]) / 2
    masked = (centers > -10.0) & (centers < 60.0)
    assert np.all(binned["exposure"][masked] == 0.0)
    assert np.all(np.isnan(binned["rate"][0, masked]))


# ---------------------------------------------------------------- FIX 4

def test_constant_rate_unit_gets_nan_z_not_zero():
    order = ["flat", "varying"]
    # "flat" fires exactly once per 10-s bin over every valid bin -> zero sd.
    centers = (REL_EDGES[:-1] + REL_EDGES[1:]) / 2
    valid_centers = centers[(centers > -300.0) & (centers < 400.0)]
    flat_times = [ONSET + c for c in valid_centers]
    varying_times = [ONSET + c for c in valid_centers[:10] for _ in range(5)]
    binned = run_matrix(make_spikes({"flat": flat_times, "varying": varying_times}), order)
    valid = binned["exposure"] > 0.5
    assert np.all(np.isnan(binned["z"][0]))  # flat unit: missing, not at-mean
    assert np.isfinite(binned["z"][1, valid]).all()


# ---------------------------------------------------------------- FIX 2

def test_paired_scatter_fraction_ignores_nan_pairs_and_reports_n():
    fig, ax = plt.subplots()
    try:
        baseline = np.array([1.0, 2.0, np.nan, 4.0])
        treatment = np.array([0.5, np.nan, 3.0, 8.0])
        plot_summary.paired_scatter(ax, baseline, treatment, "test", "#B64342")
        texts = [t.get_text() for t in ax.texts if "below identity" in t.get_text()]
        assert texts == ["50.0% below identity (n=2)"]
    finally:
        plt.close(fig)


# ---------------------------------------------------------------- FIX 3

def test_custom_violin_filters_nan_and_skips_tiny_groups(monkeypatch):
    events = ["e0", "e1", "e2"]
    monkeypatch.setattr(plot_summary, "EVENTS", events)
    monkeypatch.setattr(plot_summary, "COLORS", {e: "#405B8A" for e in events})
    monkeypatch.setattr(plot_summary, "SHORT_LABEL", {e: e for e in events})
    fig, ax = plt.subplots()
    try:
        arrays = [
            np.array([0.1, 0.5, np.nan, 2.0, 4.0]),  # violin (NaN dropped)
            np.array([np.nan, np.nan]),  # skipped entirely
            np.array([1.0, np.nan]),  # single finite value -> a point
        ]
        plot_summary.custom_violin(ax, arrays, "rate", "test")
        violins = [
            c for c in ax.collections if isinstance(c, mcollections.PolyCollection)
        ]
        assert len(violins) == 1
        # No non-finite vertices ever reach the axes.
        for collection in ax.collections:
            for path in collection.get_paths():
                assert np.isfinite(path.vertices).all()
    finally:
        plt.close(fig)
