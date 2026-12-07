"""Phase-amplitude coupling and spike-field locking on synthetic signals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from maxone_mea.lfp_coupling import (
    assign_lfp_channels,
    circular_summary,
    compute_pac,
    compute_spike_field,
    equal_count_ppc,
    modulation_index,
    pairwise_phase_consistency,
    phase_bin_centers_deg,
    phase_binned_amplitude,
    plot_pac_profiles,
    plot_spike_field_summary,
    preferred_phase_from_profile,
    rayleigh_test,
)

FS = 1000.0
DURATION_S = 150.0
THETA_HZ = 6.0


class _StubRecording:
    def __init__(self, traces: np.ndarray, sampling_frequency: float = FS) -> None:
        self._traces = np.asarray(traces, dtype=float)
        self.sampling_frequency = float(sampling_frequency)
        self.channel_ids = [f"ch{index}" for index in range(self._traces.shape[1])]

    def get_num_frames(self) -> int:
        return int(self._traces.shape[0])

    def get_traces(self, start_frame: int, end_frame: int, **_: object) -> np.ndarray:
        return self._traces[start_frame:end_frame]


def _time() -> np.ndarray:
    return np.arange(int(DURATION_S * FS)) / FS


def _coupled_trace(preferred_deg: float, depth: float, seed: int) -> np.ndarray:
    """Theta whose phase modulates 60 Hz amplitude, maximal at ``preferred_deg``."""
    rng = np.random.default_rng(seed)
    t = _time()
    # A real slow rhythm drifts in frequency. A perfectly periodic one keeps its
    # coupling under any circular shift, which would make the shift null blind.
    drift = np.cumsum(rng.standard_normal(t.size)) * (0.6 / np.sqrt(FS))
    drift -= np.linspace(0.0, drift[-1], t.size)
    frequency = THETA_HZ + np.clip(drift, -1.2, 1.2)
    theta_phase = 2 * np.pi * np.cumsum(frequency) / FS
    envelope = 1.0 + depth * np.cos(theta_phase - np.radians(preferred_deg))
    return (
        np.cos(theta_phase)
        + 0.3 * envelope * np.cos(2 * np.pi * 60.0 * t)
        + 0.05 * rng.standard_normal(t.size)
    )


EVENTS = pd.DataFrame(
    {
        "recording_id": "r1",
        "event_id": ["baseline_1", "drug_1"],
        "condition": ["baseline", "drug"],
        "start_s": [0.0, 75.0],
        "stop_s": [75.0, 150.0],
    }
)
PAC_CONFIG = {
    "phase_bands": {"theta": [4, 8]},
    "amplitude_bands": {"low_gamma": [40, 80]},
    "n_surrogates": 40,
    "channel_count": 2,
    "window_s": 30.0,
    "min_window_s": 10.0,
    "edge_trim_s": 1.0,
    "min_total_s": 20.0,
    "random_seed": 1,
}


# --------------------------------------------------------------------------- #
# Primitives
# --------------------------------------------------------------------------- #
def test_modulation_index_separates_coupled_from_uncoupled() -> None:
    rng = np.random.default_rng(0)
    phase = rng.uniform(-np.pi, np.pi, 50_000)
    coupled = 1.0 + 0.8 * np.cos(phase - np.pi / 2)
    flat = np.ones_like(phase)
    assert modulation_index(phase, coupled) > 50 * modulation_index(phase, flat + 1e-9)
    profile = phase_binned_amplitude(phase, coupled)
    preferred = preferred_phase_from_profile(profile)
    assert preferred["preferred_phase_deg"] == pytest.approx(90.0, abs=3.0)
    assert preferred["bimodal"] is False
    assert phase_bin_centers_deg(18).size == profile.size


def test_bimodal_profile_is_flagged() -> None:
    centers = np.radians(phase_bin_centers_deg(18))
    profile = 1.0 + 0.8 * np.cos(2 * centers)  # two opposite peaks
    assert preferred_phase_from_profile(profile)["bimodal"] is True


def test_ppc_is_unbiased_by_spike_count_and_detects_locking() -> None:
    rng = np.random.default_rng(1)
    uniform = [pairwise_phase_consistency(rng.uniform(-np.pi, np.pi, 30)) for _ in range(400)]
    assert abs(float(np.mean(uniform))) < 0.01  # R^2 would sit near 1/30
    locked = rng.vonmises(np.pi, 2.0, 400)
    assert pairwise_phase_consistency(locked) > 0.3
    assert circular_summary(locked)["mean_phase_deg"] == pytest.approx(180.0, abs=8.0)
    assert rayleigh_test(locked)["p"] < 1e-6
    assert rayleigh_test(rng.uniform(-np.pi, np.pi, 400))["p"] > 0.01


def test_equal_count_ppc_uses_the_smallest_condition() -> None:
    rng = np.random.default_rng(2)
    result = equal_count_ppc(
        {"baseline": rng.vonmises(0, 2.0, 2000), "drug": rng.vonmises(0, 2.0, 120)},
        n_resamples=20,
        min_spikes=50,
        rng=rng,
    )
    assert result["baseline"]["n_spikes_equal_n"] == 120 == result["drug"]["n_spikes_equal_n"]
    assert result["baseline"]["ppc_equal_n"] == pytest.approx(result["drug"]["ppc_equal_n"], abs=0.12)
    too_few = equal_count_ppc({"a": np.zeros(10), "b": np.zeros(500)}, min_spikes=50)
    assert np.isnan(too_few["a"]["ppc_equal_n"])


# --------------------------------------------------------------------------- #
# Phase-amplitude coupling
# --------------------------------------------------------------------------- #
def test_pac_recovers_coupling_preferred_phase_and_null() -> None:
    coupled = _coupled_trace(preferred_deg=180.0, depth=0.8, seed=3)
    uncoupled = _coupled_trace(preferred_deg=0.0, depth=0.0, seed=4)
    recording = _StubRecording(np.column_stack([coupled, uncoupled]))
    pac, profiles, summary_table, summary = compute_pac(
        recording, EVENTS, {}, PAC_CONFIG, recording_id="r1", output_class="standard_lfp"
    )
    assert pac["estimable"].all() and len(pac) == 4  # 2 events x 2 channels
    strong = pac.loc[pac["channel_id"] == "ch0"]
    weak = pac.loc[pac["channel_id"] == "ch1"]
    assert (strong["modulation_index"] > 20 * weak["modulation_index"].max()).all()
    assert (strong["surrogate_p"] <= 1 / 41 + 1e-12).all()
    assert (strong["surrogate_z"] > 5).all()
    assert (weak["surrogate_p"] > 0.01).all()
    # The fast activity is strongest at the theta trough, which the MI alone hides.
    assert np.allclose(strong["preferred_phase_deg"], 180.0, atol=12.0)
    assert len(profiles) == 4 * 18
    assert set(pac["output_class"]) == {"standard_lfp"} == set(profiles["output_class"])
    assert len(summary_table) == 2 and summary["n_estimable_rows"] == 4
    assert "0 deg = peak" in summary["phase_convention"]


def test_pac_never_bridges_masked_gaps_and_reports_short_events() -> None:
    recording = _StubRecording(np.column_stack([_coupled_trace(90.0, 0.8, 5)]))
    bad = pd.DataFrame({"recording_id": "r1", "start_s": [20.0], "stop_s": [70.0]})
    pac, _, _, _ = compute_pac(
        recording, EVENTS, {}, {**PAC_CONFIG, "channel_count": 1, "min_total_s": 30.0},
        bad_intervals=bad, recording_id="r1", output_class="standard_lfp",
    )
    baseline = pac.loc[pac["event_id"] == "baseline_1"].iloc[0]
    drug = pac.loc[pac["event_id"] == "drug_1"].iloc[0]
    # 20 s of clean baseline minus trims is below min_total_s: reported, not estimated.
    assert bool(baseline["estimable"]) is False and np.isnan(baseline["modulation_index"])
    assert bool(drug["estimable"]) is True


def test_pac_rejects_overlapping_or_invalid_bands() -> None:
    recording = _StubRecording(np.column_stack([_coupled_trace(0.0, 0.5, 6)]))
    with pytest.raises(ValueError, match="must not overlap"):
        compute_pac(
            recording, EVENTS, {}, {**PAC_CONFIG, "amplitude_bands": {"beta": [6, 30]}},
            recording_id="r1", output_class="standard_lfp",
        )
    with pytest.raises(ValueError, match="not valid"):
        compute_pac(
            recording, EVENTS, {}, {**PAC_CONFIG, "amplitude_bands": {"ripple": [400, 600]}},
            recording_id="r1", output_class="standard_lfp",
        )


# --------------------------------------------------------------------------- #
# Spike-field locking
# --------------------------------------------------------------------------- #
def _locked_spike_times(rng: np.random.Generator, phase_deg: float, n_cycles_used: float) -> np.ndarray:
    """One spike per chosen theta cycle near ``phase_deg`` (theta = cos(2 pi f t))."""
    cycles = np.flatnonzero(rng.random(int(DURATION_S * THETA_HZ)) < n_cycles_used)
    jitter = rng.normal(0.0, 0.008, cycles.size)
    return np.sort((cycles + phase_deg / 360.0) / THETA_HZ + jitter)


SPIKE_FIELD_CONFIG = {
    "bands": {"theta": [4, 8], "beta": [13, 30]},
    "min_spikes": 50,
    "n_surrogates": 60,
    "equal_n_resamples": 10,
    "window_s": 30.0,
    "min_window_s": 10.0,
    "edge_trim_s": 1.0,
    "random_seed": 2,
}


def _spike_table(rng: np.random.Generator) -> pd.DataFrame:
    locked = _locked_spike_times(rng, 180.0, 0.6)
    random = np.sort(rng.uniform(0, DURATION_S, 500))
    sparse = np.sort(rng.uniform(0, DURATION_S, 20))
    parts = [("locked", locked), ("random", random), ("sparse", sparse), ("orphan", random)]
    return pd.concat(
        [
            pd.DataFrame({"recording_id": "r1", "unit_id": name, "time_s": times, "time_is_good": True})
            for name, times in parts
        ],
        ignore_index=True,
    )


def test_spike_field_detects_locking_phase_and_unlocked_units() -> None:
    rng = np.random.default_rng(7)
    t = _time()
    field = np.cos(2 * np.pi * THETA_HZ * t) + 0.2 * rng.standard_normal(t.size)
    recording = _StubRecording(np.column_stack([field, rng.standard_normal(t.size)]))
    unit_channels = pd.DataFrame(
        {
            "unit_id": ["locked", "random", "sparse", "orphan"],
            "lfp_channel_id": ["ch0", "ch0", "ch0", None],
            "lfp_channel_distance_um": [60.0, 60.0, 60.0, np.nan],
        }
    )
    units, histograms, summary_table, summary = compute_spike_field(
        recording, _spike_table(rng), EVENTS, unit_channels, {}, SPIKE_FIELD_CONFIG,
        recording_id="r1", output_class="standard_lfp",
    )
    theta = units.loc[units["band"] == "theta"].set_index(["unit_id", "event_id"])
    locked = theta.loc["locked"]
    assert locked["estimable"].all()
    assert (locked["ppc"] > 0.5).all()
    assert np.allclose(locked["mean_phase_deg"], 180.0, atol=15.0)
    assert (locked["surrogate_p"] <= 1 / 61 + 1e-12).all()
    assert locked["ppc_equal_n"].notna().all()
    random = theta.loc["random"]
    assert (random["ppc"].abs() < 0.05).all()
    assert (random["surrogate_p"] > 0.01).all()
    # Locking is band-specific: the same unit is not locked to beta.
    beta_locked = units.loc[(units["band"] == "beta") & (units["unit_id"] == "locked")]
    assert (beta_locked["ppc"] < 0.1).all()
    sparse = theta.loc["sparse"]
    assert not sparse["estimable"].any()
    assert sparse["not_estimable_reason"].str.contains("fewer_than_50_spikes").all()
    orphan = theta.loc["orphan"]
    assert (orphan["not_estimable_reason"] == "no_field_channel_within_distance_limits").all()
    assert histograms.groupby(["unit_id", "event_id", "band"])["spike_fraction"].sum().round(6).eq(1).all()
    assert summary["n_units_with_field_channel"] == 3 and summary["n_field_channels"] == 1
    assert set(summary_table["band"]) == {"theta", "beta"}


def test_spike_field_ignores_masked_spikes() -> None:
    rng = np.random.default_rng(8)
    t = _time()
    recording = _StubRecording(np.column_stack([np.cos(2 * np.pi * THETA_HZ * t)]))
    spikes = _spike_table(rng)
    spikes.loc[spikes["unit_id"] == "locked", "time_is_good"] = False
    unit_channels = pd.DataFrame(
        {"unit_id": ["locked"], "lfp_channel_id": ["ch0"], "lfp_channel_distance_um": [60.0]}
    )
    units, _, _, _ = compute_spike_field(
        recording, spikes, EVENTS, unit_channels, {}, SPIKE_FIELD_CONFIG,
        recording_id="r1", output_class="standard_lfp",
    )
    assert "locked" not in set(units["unit_id"])


def test_field_channel_is_never_the_units_own_electrode() -> None:
    geometry = pd.DataFrame(
        {"channel_id": ["a", "b", "c"], "x_um": [0.0, 17.5, 400.0], "y_um": [0.0, 0.0, 0.0]}
    )
    units = pd.DataFrame(
        {
            "unit_id": ["u1", "u2"],
            "main_channel_x_um": [0.0, 1000.0],
            "main_channel_y_um": [0.0, 0.0],
        }
    )
    near = assign_lfp_channels(units, geometry, min_distance_um=10.0, max_distance_um=300.0)
    assert near.set_index("unit_id").loc["u1", "lfp_channel_id"] == "b"  # not "a" at 0 um
    assert pd.isna(near.set_index("unit_id").loc["u2", "lfp_channel_id"])  # nothing in range
    far = assign_lfp_channels(units, geometry, min_distance_um=50.0, max_distance_um=300.0)
    assert pd.isna(far.set_index("unit_id").loc["u1", "lfp_channel_id"])


def test_figures_are_written(tmp_path) -> None:
    rng = np.random.default_rng(9)
    t = _time()
    field = np.cos(2 * np.pi * THETA_HZ * t)
    recording = _StubRecording(np.column_stack([_coupled_trace(180.0, 0.8, 10), field]))
    pac, profiles, _, _ = compute_pac(
        recording, EVENTS, {}, PAC_CONFIG, recording_id="r1", output_class="standard_lfp"
    )
    assert plot_pac_profiles(profiles, pac, tmp_path / "pac.png")
    unit_channels = pd.DataFrame(
        {"unit_id": ["locked", "random"], "lfp_channel_id": ["ch1", "ch1"],
         "lfp_channel_distance_um": [60.0, 60.0]}
    )
    units, _, _, _ = compute_spike_field(
        recording, _spike_table(rng), EVENTS, unit_channels, {}, SPIKE_FIELD_CONFIG,
        recording_id="r1", output_class="standard_lfp",
    )
    assert plot_spike_field_summary(units, tmp_path / "sf.png")
    assert (tmp_path / "pac.png").stat().st_size > 0 and (tmp_path / "sf.png").stat().st_size > 0
    assert plot_pac_profiles(profiles.iloc[0:0], pac, tmp_path / "none.png") is False
