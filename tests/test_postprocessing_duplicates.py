from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from maxone_mea.postprocessing import (
    PAIR_REASON_BOTH,
    PAIR_REASON_SPATIAL,
    PAIR_REASON_TEMPLATE,
    PAIR_STATUS_EVALUATED,
    PAIR_STATUS_INSUFFICIENT_OVERLAP,
    PAIR_STATUS_INSUFFICIENT_SPIKES,
    _coincidence_fractions,
    identify_duplicate_unit_candidates,
)

# 0.2 s between spikes at 20 kHz.  Synthetic trains are spaced so that a few
# hundred spikes span well past the ``duplicate_min_overlap_s`` gate (60 s):
# the screen refuses to judge pairs that were barely observed together, so a
# train packed into a couple of seconds would be "unknown", not "clean".
_SPACING = 4_000


class _FakeExtension:
    def __init__(self, data: np.ndarray) -> None:
        self._data = data

    def get_data(self) -> np.ndarray:
        return self._data


class _FakeSorting:
    def __init__(self, spike_trains: dict[str, np.ndarray]) -> None:
        self._spike_trains = spike_trains

    def get_unit_spike_train(self, unit_id: str) -> np.ndarray:
        return self._spike_trains[unit_id]


class _FakeAnalyzer:
    sampling_frequency = 20_000.0

    def __init__(
        self,
        similarity: np.ndarray,
        spike_trains: dict[str, np.ndarray],
        unit_locations: np.ndarray | None = None,
    ) -> None:
        self.unit_ids = np.array(list(spike_trains), dtype=object)
        self._similarity = similarity
        self._unit_locations = unit_locations
        self.sorting = _FakeSorting(spike_trains)

    def get_extension(self, name: str):
        if name == "template_similarity":
            return _FakeExtension(self._similarity)
        if name == "unit_locations" and self._unit_locations is not None:
            return _FakeExtension(np.asarray(self._unit_locations, dtype=float))
        return None


def _metrics(units: dict[str, tuple[str, float, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "unit_id": list(units),
            "quality_tier": [tier for tier, _, _ in units.values()],
            "snr": [snr for _, snr, _ in units.values()],
            "num_spikes": [n for _, _, n in units.values()],
        }
    )


_CONFIG = {
    "enabled": True,
    "template_similarity_min": 0.95,
    "coincidence_fraction_min": 0.50,
    "coincidence_tolerance_ms": 0.2,
    "duplicate_min_overlap_s": 60.0,
    "duplicate_min_pair_spikes": 50,
    "duplicate_neighbor_radius_um": 50.0,
}

# The same screen with the exposure knobs omitted: used to prove the built-in
# defaults (60 s / 50 spikes) are the ones documented in the config file.
_CONFIG_WITHOUT_GATE_KEYS = {
    "enabled": True,
    "template_similarity_min": 0.95,
    "coincidence_fraction_min": 0.50,
    "coincidence_tolerance_ms": 0.2,
}


def test_contained_duplicate_is_flagged() -> None:
    # Unit "big" fires 1000 spikes; unit "small" fires 350 spikes that all
    # coincide with a subset of "big".  min(fractions) = 0.35 missed this pair;
    # the smaller train's fraction (1.0) must flag it.  Shared exposure is
    # 69.8 s, comfortably past the exposure gate.
    big = np.arange(1000, dtype=np.int64) * _SPACING
    small = big[:350].copy()
    analyzer = _FakeAnalyzer(
        similarity=np.array([[1.0, 0.97], [0.97, 1.0]]),
        spike_trains={"big": big, "small": small},
    )
    metrics = _metrics(
        {"big": ("SUA_strict", 12.0, 1000), "small": ("SUA_strict", 6.0, 350)}
    )
    pairs, flags = identify_duplicate_unit_candidates(analyzer, metrics, _CONFIG)

    assert len(pairs) == 1
    row = pairs.iloc[0]
    assert row["pair_status"] == PAIR_STATUS_EVALUATED
    assert row["pair_evaluation_reason"] == PAIR_REASON_TEMPLATE
    assert row["shared_exposure_s"] == pytest.approx(69.8)
    assert int(row["n_spikes_in_overlap_a"]) == 350
    assert int(row["n_spikes_in_overlap_b"]) == 350
    assert min(row["coincidence_fraction_a"], row["coincidence_fraction_b"]) == 0.35
    assert "minimum_coincidence_fraction" not in pairs.columns
    assert row["coincidence_fraction_smaller_train"] == 1.0
    assert bool(row["duplicate_candidate"]) is True
    assert row["recommended_keep_unit_id"] == "big"
    assert row["recommended_exclude_unit_id"] == "small"
    flags = flags.set_index("unit_id")
    assert bool(flags.loc["small", "duplicate_candidate_exclude"]) is True
    assert bool(flags.loc["big", "duplicate_candidate_exclude"]) is False
    assert int(flags.loc["small", "duplicate_candidate_partner_count"]) == 1
    assert int(flags.loc["small", "duplicate_unevaluated_partner_count"]) == 0


def test_similar_templates_without_coincidence_are_not_flagged() -> None:
    # Templates pass the similarity gate but firing never coincides within the
    # 0.2 ms tolerance (4 frames at 20 kHz): offset by 50 frames.
    a = np.arange(500, dtype=np.int64) * _SPACING
    b = a + 50
    analyzer = _FakeAnalyzer(
        similarity=np.array([[1.0, 0.96], [0.96, 1.0]]),
        spike_trains={"a": a, "b": b},
    )
    metrics = _metrics({"a": ("SUA_strict", 10.0, 500), "b": ("SUA_lenient", 5.0, 500)})
    pairs, flags = identify_duplicate_unit_candidates(analyzer, metrics, _CONFIG)

    assert len(pairs) == 1
    row = pairs.iloc[0]
    assert row["pair_status"] == PAIR_STATUS_EVALUATED
    assert row["coincidence_fraction_smaller_train"] == 0.0
    assert bool(row["duplicate_candidate"]) is False
    assert pd.isna(row["recommended_exclude_unit_id"])
    assert not flags["duplicate_candidate_exclude"].any()
    assert (flags["duplicate_candidate_partner_count"] == 0).all()


def test_template_similarity_gate_unchanged() -> None:
    # Identical spike trains never reach the coincidence stage when the
    # template similarity is below the threshold AND no geometry is available
    # to bring the pair in as a spatial neighbour.
    train = np.arange(400, dtype=np.int64) * _SPACING
    analyzer = _FakeAnalyzer(
        similarity=np.array([[1.0, 0.50], [0.50, 1.0]]),
        spike_trains={"a": train, "b": train.copy()},
    )
    metrics = _metrics({"a": ("SUA_strict", 10.0, 400), "b": ("SUA_strict", 9.0, 400)})
    pairs, flags = identify_duplicate_unit_candidates(analyzer, metrics, _CONFIG)

    assert pairs.empty
    assert "coincidence_fraction_smaller_train" in pairs.columns
    assert "pair_status" in pairs.columns
    assert not flags["duplicate_candidate_exclude"].any()


def test_nan_snr_never_wins_the_keep_recommendation() -> None:
    # A NaN SNR must sort as worst-quality, not poison the tuple comparison
    # (NaN comparisons are False in whatever direction, making the outcome
    # depend on unit order instead of quality).
    train = np.arange(400, dtype=np.int64) * _SPACING
    analyzer = _FakeAnalyzer(
        similarity=np.array([[1.0, 0.97], [0.97, 1.0]]),
        spike_trains={"nan_unit": train, "good_unit": train.copy()},
    )
    metrics = _metrics(
        {
            "nan_unit": ("SUA_strict", np.nan, 500),
            "good_unit": ("SUA_strict", 3.0, 400),
        }
    )
    pairs, flags = identify_duplicate_unit_candidates(analyzer, metrics, _CONFIG)

    row = pairs.iloc[0]
    assert row["recommended_keep_unit_id"] == "good_unit"
    assert row["recommended_exclude_unit_id"] == "nan_unit"
    flags = flags.set_index("unit_id")
    assert bool(flags.loc["nan_unit", "duplicate_candidate_exclude"]) is True
    assert bool(flags.loc["good_unit", "duplicate_candidate_exclude"]) is False


def test_transitive_chain_excludes_only_the_bridging_unit() -> None:
    # A~B and B~C are duplicate pairs (A best, then B, then C); A and C never
    # coincide. Per-pair recommendations would exclude {B, C}, although
    # removing B alone resolves both pairs; the greedy resolution keeps A,
    # excludes B, and thereby resolves B~C too, so C survives.
    a = np.arange(500, dtype=np.int64) * _SPACING
    c = a + 500  # 25 ms away from every A spike: never coincident with A
    b = np.sort(np.concatenate([a, c]))
    analyzer = _FakeAnalyzer(
        similarity=np.array(
            [
                [1.00, 0.97, 0.96],
                [0.97, 1.00, 0.96],
                [0.96, 0.96, 1.00],
            ]
        ),
        spike_trains={"a": a, "b": b, "c": c},
    )
    metrics = _metrics(
        {
            "a": ("SUA_strict", 12.0, 500),
            "b": ("SUA_strict", 8.0, 1000),
            "c": ("SUA_strict", 6.0, 500),
        }
    )
    pairs, flags = identify_duplicate_unit_candidates(analyzer, metrics, _CONFIG)

    assert (pairs["pair_status"] == PAIR_STATUS_EVALUATED).all()
    duplicate_rows = pairs.loc[pairs["duplicate_candidate"]]
    assert sorted(
        tuple(sorted((row.unit_id_a, row.unit_id_b)))
        for row in duplicate_rows.itertuples(index=False)
    ) == [("a", "b"), ("b", "c")]
    # Pairwise statements are unchanged (B~C alone would drop C) ...
    keyed = duplicate_rows.set_index(["unit_id_a", "unit_id_b"])
    assert keyed.loc[("a", "b"), "recommended_exclude_unit_id"] == "b"
    assert keyed.loc[("b", "c"), "recommended_exclude_unit_id"] == "c"
    # ... but the FINAL resolved set drops only the bridging unit B.
    assert keyed.loc[("a", "b"), "final_excluded_unit_id"] == "b"
    assert keyed.loc[("b", "c"), "final_excluded_unit_id"] == "b"
    flags = flags.set_index("unit_id")
    assert flags["duplicate_candidate_exclude"].to_dict() == {
        "a": False,
        "b": True,
        "c": False,
    }
    assert int(flags.loc["b", "duplicate_resolution_order"]) == 1
    assert pd.isna(flags.loc["a", "duplicate_resolution_order"])
    assert pd.isna(flags.loc["c", "duplicate_resolution_order"])
    assert int(flags.loc["b", "duplicate_candidate_partner_count"]) == 2


def test_short_shared_exposure_is_unknown_not_a_clean_pair() -> None:
    # Two identical trains, but they were only observed together for ~30 s.
    # Nothing here says "different neurons": the pair is UNKNOWN.  It must
    # stay in the audit table with its status, keep NaN coincidence columns
    # (a 0.0 would read as "measured, never fires together"), and never
    # exclude a unit.  No gate keys in the config: the 60 s default applies.
    train = np.arange(300, dtype=np.int64) * 2_000  # 0.1 s spacing -> 29.9 s
    analyzer = _FakeAnalyzer(
        similarity=np.array([[1.0, 0.99], [0.99, 1.0]]),
        spike_trains={"a": train, "b": train.copy()},
    )
    metrics = _metrics({"a": ("SUA_strict", 10.0, 300), "b": ("SUA_strict", 9.0, 300)})
    pairs, flags = identify_duplicate_unit_candidates(
        analyzer, metrics, _CONFIG_WITHOUT_GATE_KEYS
    )

    assert len(pairs) == 1
    row = pairs.iloc[0]
    assert row["pair_status"] == PAIR_STATUS_INSUFFICIENT_OVERLAP
    assert row["shared_exposure_s"] == pytest.approx(29.9)
    assert bool(row["duplicate_candidate"]) is False
    assert pd.isna(row["coincidence_fraction_smaller_train"])
    assert pd.isna(row["n_coincident_spikes"])
    assert pd.isna(row["recommended_exclude_unit_id"])
    assert pd.isna(row["final_excluded_unit_id"])
    assert not flags["duplicate_candidate_exclude"].any()
    assert (flags["duplicate_candidate_partner_count"] == 0).all()
    # ... and the unknown is visible on the unit table, not swallowed.
    assert (flags["duplicate_unevaluated_partner_count"] == 1).all()


def test_too_few_spikes_in_the_overlap_is_unknown() -> None:
    # Long shared exposure (95 s) but only 20 spikes each: a coincidence
    # fraction computed on 20 events is not evidence of anything.
    train = np.arange(20, dtype=np.int64) * 100_000  # 5 s spacing -> 95 s
    analyzer = _FakeAnalyzer(
        similarity=np.array([[1.0, 0.99], [0.99, 1.0]]),
        spike_trains={"a": train, "b": train.copy()},
    )
    metrics = _metrics({"a": ("SUA_strict", 10.0, 20), "b": ("SUA_strict", 9.0, 20)})
    pairs, flags = identify_duplicate_unit_candidates(
        analyzer, metrics, _CONFIG_WITHOUT_GATE_KEYS
    )

    assert len(pairs) == 1
    row = pairs.iloc[0]
    assert row["pair_status"] == PAIR_STATUS_INSUFFICIENT_SPIKES
    assert row["shared_exposure_s"] == pytest.approx(95.0)
    assert int(row["n_spikes_in_overlap_a"]) == 20
    assert int(row["n_spikes_in_overlap_b"]) == 20
    assert bool(row["duplicate_candidate"]) is False
    assert pd.isna(row["coincidence_fraction_a"])
    assert not flags["duplicate_candidate_exclude"].any()
    assert (flags["duplicate_unevaluated_partner_count"] == 1).all()


def test_bad_intervals_shrink_the_shared_exposure_below_the_gate() -> None:
    # The very same pair is a duplicate on unmasked time, but 70 s of the
    # 99.8 s they share is artifact-masked: only 29.8 s of real shared
    # exposure remains, so the pair falls back to UNKNOWN.
    train = np.arange(500, dtype=np.int64) * _SPACING
    analyzer = _FakeAnalyzer(
        similarity=np.array([[1.0, 0.99], [0.99, 1.0]]),
        spike_trains={"a": train, "b": train.copy()},
    )
    metrics = _metrics({"a": ("SUA_strict", 10.0, 500), "b": ("SUA_strict", 9.0, 500)})

    unmasked, _ = identify_duplicate_unit_candidates(analyzer, metrics, _CONFIG)
    assert unmasked.iloc[0]["pair_status"] == PAIR_STATUS_EVALUATED
    assert bool(unmasked.iloc[0]["duplicate_candidate"]) is True
    assert (
        unmasked.iloc[0]["shared_exposure_definition"]
        == "spike_span_intersection_no_mask_available"
    )

    bad_intervals = pd.DataFrame(
        {"recording_id": ["rec"], "start_s": [20.0], "stop_s": [90.0]}
    )
    masked, flags = identify_duplicate_unit_candidates(
        analyzer,
        metrics,
        _CONFIG,
        bad_intervals=bad_intervals,
        recording_id="rec",
    )
    row = masked.iloc[0]
    assert row["pair_status"] == PAIR_STATUS_INSUFFICIENT_OVERLAP
    assert row["shared_exposure_s"] == pytest.approx(29.8)
    assert (
        row["shared_exposure_definition"]
        == "spike_span_intersection_minus_bad_intervals"
    )
    assert bool(row["duplicate_candidate"]) is False
    assert not flags["duplicate_candidate_exclude"].any()


def test_bad_intervals_without_recording_id_fail_loudly() -> None:
    # Silently filtering a bad-interval table by a missing recording id would
    # score a masked recording as fully observed.
    train = np.arange(500, dtype=np.int64) * _SPACING
    analyzer = _FakeAnalyzer(
        similarity=np.array([[1.0, 0.99], [0.99, 1.0]]),
        spike_trains={"a": train, "b": train.copy()},
    )
    metrics = _metrics({"a": ("SUA_strict", 10.0, 500), "b": ("SUA_strict", 9.0, 500)})
    with pytest.raises(ValueError, match="recording_id is required"):
        identify_duplicate_unit_candidates(
            analyzer,
            metrics,
            _CONFIG,
            bad_intervals=pd.DataFrame(
                {"recording_id": ["rec"], "start_s": [0.0], "stop_s": [1.0]}
            ),
        )


def test_spatially_adjacent_subthreshold_pair_is_evaluated_but_not_a_duplicate() -> None:
    # Similarity 0.60 is far below the 0.95 gate, so the old code never even
    # computed coincidence for this pair.  Main channels one electrode apart
    # (17.5 um) now buy the pair an evaluation, and the audit table shows it —
    # but template similarity remains a REQUIRED condition, so identical spike
    # trains still do not make it a duplicate call.
    train = np.arange(500, dtype=np.int64) * _SPACING
    analyzer = _FakeAnalyzer(
        similarity=np.array([[1.0, 0.60], [0.60, 1.0]]),
        spike_trains={"a": train, "b": train.copy()},
    )
    metrics = _metrics({"a": ("SUA_strict", 10.0, 500), "b": ("SUA_strict", 9.0, 500)})
    pairs, flags = identify_duplicate_unit_candidates(
        analyzer,
        metrics,
        _CONFIG,
        unit_positions_um={"a": (0.0, 0.0), "b": (17.5, 0.0)},
    )

    assert len(pairs) == 1
    row = pairs.iloc[0]
    assert row["pair_evaluation_reason"] == PAIR_REASON_SPATIAL
    assert row["pair_geometry_source"] == "main_channel_locations"
    assert row["pair_distance_um"] == pytest.approx(17.5)
    assert row["pair_status"] == PAIR_STATUS_EVALUATED
    # Coincidence WAS measured (that is the whole point of widening the
    # universe) and is perfect ...
    assert row["coincidence_fraction_smaller_train"] == 1.0
    assert int(row["n_coincident_spikes"]) == 500
    # ... yet the call still requires template similarity.
    assert bool(row["duplicate_candidate"]) is False
    assert not flags["duplicate_candidate_exclude"].any()


def test_distant_subthreshold_pair_is_not_evaluated() -> None:
    # Outside the neighbour radius and below the similarity gate: nothing
    # justifies spending a coincidence pass on this pair.
    train = np.arange(500, dtype=np.int64) * _SPACING
    analyzer = _FakeAnalyzer(
        similarity=np.array([[1.0, 0.60], [0.60, 1.0]]),
        spike_trains={"a": train, "b": train.copy()},
    )
    metrics = _metrics({"a": ("SUA_strict", 10.0, 500), "b": ("SUA_strict", 9.0, 500)})
    pairs, _ = identify_duplicate_unit_candidates(
        analyzer,
        metrics,
        _CONFIG,
        unit_positions_um={"a": (0.0, 0.0), "b": (200.0, 0.0)},
    )

    assert pairs.empty


def test_similar_and_adjacent_pair_reports_both_reasons() -> None:
    train = np.arange(500, dtype=np.int64) * _SPACING
    analyzer = _FakeAnalyzer(
        similarity=np.array([[1.0, 0.97], [0.97, 1.0]]),
        spike_trains={"a": train, "b": train.copy()},
    )
    metrics = _metrics({"a": ("SUA_strict", 10.0, 500), "b": ("SUA_strict", 9.0, 500)})
    pairs, flags = identify_duplicate_unit_candidates(
        analyzer,
        metrics,
        _CONFIG,
        unit_positions_um={"a": (0.0, 0.0), "b": (0.0, 35.0)},
    )

    row = pairs.iloc[0]
    assert row["pair_evaluation_reason"] == PAIR_REASON_BOTH
    assert bool(row["duplicate_candidate"]) is True
    assert bool(flags.set_index("unit_id").loc["b", "duplicate_candidate_exclude"])


def test_unit_locations_extension_is_the_geometry_fallback() -> None:
    # When the caller passes no main-channel positions, the analyzer's own
    # unit_locations extension still supplies a physical position; the source
    # is labelled distinctly because it is a center of mass, not the site.
    train = np.arange(500, dtype=np.int64) * _SPACING
    analyzer = _FakeAnalyzer(
        similarity=np.array([[1.0, 0.60], [0.60, 1.0]]),
        spike_trains={"a": train, "b": train.copy()},
        unit_locations=np.array([[0.0, 0.0], [0.0, 20.0]]),
    )
    metrics = _metrics({"a": ("SUA_strict", 10.0, 500), "b": ("SUA_strict", 9.0, 500)})
    pairs, _ = identify_duplicate_unit_candidates(analyzer, metrics, _CONFIG)

    row = pairs.iloc[0]
    assert row["pair_geometry_source"] == "unit_locations_extension"
    assert row["pair_evaluation_reason"] == PAIR_REASON_SPATIAL
    assert row["pair_distance_um"] == pytest.approx(20.0)


def test_neighbor_radius_zero_restores_similarity_only_universe() -> None:
    train = np.arange(500, dtype=np.int64) * _SPACING
    analyzer = _FakeAnalyzer(
        similarity=np.array([[1.0, 0.60], [0.60, 1.0]]),
        spike_trains={"a": train, "b": train.copy()},
    )
    metrics = _metrics({"a": ("SUA_strict", 10.0, 500), "b": ("SUA_strict", 9.0, 500)})
    pairs, _ = identify_duplicate_unit_candidates(
        analyzer,
        metrics,
        {**_CONFIG, "duplicate_neighbor_radius_um": 0.0},
        unit_positions_um={"a": (0.0, 0.0), "b": (17.5, 0.0)},
    )

    assert pairs.empty


def test_coincidence_fractions_directionality() -> None:
    big = np.arange(10, dtype=np.int64) * 100
    small = big[:4]
    fraction_big, fraction_small, matches = _coincidence_fractions(big, small, 4)
    assert matches == 4
    assert fraction_big == 0.4
    assert fraction_small == 1.0
