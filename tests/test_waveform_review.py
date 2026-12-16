from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from maxone_mea.waveform_review import (
    DECISION_DELETE,
    DECISION_PASS,
    MANUAL_EXCLUDED_TIER,
    SOURCE_METRICS_HASH_COLUMN,
    apply_manual_exclusions,
    baseline_scale,
    build_review_index,
    build_review_units,
    check_curation_source_metrics,
    curate_quality_metrics,
    metrics_file_sha256,
    parse_browser_csv,
    parse_numbers_file,
    payload_fingerprint,
    render_review_html,
    snippet_summary,
    triage_sort,
    unit_key,
    verify_manual_curation_freshness,
)


def _quality_metrics() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "recording_id": ["r1"] * 4,
            "unit_id": ["1", "2", "3", "4"],
            "quality_tier": [
                "SUA_strict",
                "SUA_lenient",
                "SUA_strict",
                "multi_unit_or_noise",
            ],
            "quality_tier_reason": ["ok", "ok", "ok", "snr"],
            "quality_tier_enhanced": [
                "SUA_high_confidence_sensitivity",
                "SUA_lenient",
                "SUA_strict",
                "multi_unit_or_noise",
            ],
            "quality_tier_enhanced_reason": ["ok", "ok", "ok", "snr"],
            "snr": [8.0, 3.0, 5.0, 1.0],
            "firing_rate": [1.0, 2.0, 3.0, 4.0],
            "num_spikes": [900, 800, 700, 600],
            "presence_ratio": [0.99, 0.95, 0.97, 0.5],
            "isi_violations_ratio": [0.001, 0.02, 0.005, 0.3],
            "duplicate_candidate_exclude": [False, False, True, False],
        }
    )


def _waveform_features() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "recording_id": ["r1"] * 4,
            "unit_id": ["1", "2", "3", "4"],
            "main_channel_id": ["10", "11", "12", "13"],
            "waveform_valid": [True, False, True, True],
            "trough_to_peak_ms_upsampled": [0.5, 0.6, 0.7, 0.8],
        }
    )


def test_snippet_summary_drops_nonfinite_rows() -> None:
    waveforms = np.array(
        [
            [0.0, -1.0, 0.0],
            [0.0, -3.0, 0.0],
            [0.0, np.nan, 0.0],
        ]
    )

    summary = snippet_summary(waveforms, quantile_low=0.0, quantile_high=1.0)

    assert summary["n_waveforms"] == 2
    assert summary["mean"].tolist() == [0.0, -2.0, 0.0]
    assert summary["low"].tolist() == [0.0, -3.0, 0.0]
    assert summary["high"].tolist() == [0.0, -1.0, 0.0]


def test_snippet_summary_rejects_an_empty_unit() -> None:
    with pytest.raises(ValueError, match="no finite spike waveforms"):
        snippet_summary(np.array([[np.nan, np.nan]]))


def test_baseline_scale_tracks_the_tail_not_the_spike() -> None:
    time_ms = np.linspace(-1.0, 1.0, 41)
    mean = np.zeros_like(time_ms)
    mean[20] = -100.0  # the spike itself
    mean[0] = 2.0  # baseline noise

    assert baseline_scale(mean, time_ms) == pytest.approx(3.0)


def test_triage_sort_puts_the_most_suspicious_units_first() -> None:
    units = build_review_units(_quality_metrics(), _waveform_features())

    ordered = triage_sort(units)

    # duplicate candidate, then the invalid-metric unit, then strict by SNR.
    assert ordered["unit_id"].tolist() == ["3", "2", "1"]
    assert ordered["no"].tolist() == [1, 2, 3]


def test_build_review_units_keeps_primary_tiers_unless_all_units() -> None:
    quality, features = _quality_metrics(), _waveform_features()

    primary = build_review_units(quality, features)
    everything = build_review_units(quality, features, all_units=True)

    assert primary["unit_id"].tolist() == ["1", "2", "3"]
    assert everything["unit_id"].tolist() == ["1", "2", "3", "4"]
    assert primary["unit_key"].tolist() == ["r1|1", "r1|2", "r1|3"]


def test_numbers_file_and_browser_csv_agree() -> None:
    index = build_review_index(triage_sort(build_review_units(_quality_metrics(), _waveform_features())))

    from_numbers = parse_numbers_file("1, 3\n", index)
    csv_text = "unit_key,no,manual_decision\nr1|3,1,delete\nr1|2,2,pass\nr1|1,3,delete\n"
    from_csv = parse_browser_csv(csv_text, index)

    expected = {"r1|3": DECISION_DELETE, "r1|2": DECISION_PASS, "r1|1": DECISION_DELETE}
    for decisions in (from_numbers, from_csv):
        assert dict(zip(decisions["unit_key"], decisions["manual_decision"])) == expected


def test_unlisted_units_default_to_pass() -> None:
    index = build_review_index(triage_sort(build_review_units(_quality_metrics(), _waveform_features())))

    decisions = parse_numbers_file("", index)

    # An abandoned review must retain every unit, never silently drop them.
    assert set(decisions["manual_decision"]) == {DECISION_PASS}
    assert len(decisions) == 3


def test_numbers_file_rejects_free_text_and_ranges() -> None:
    index = build_review_index(triage_sort(build_review_units(_quality_metrics(), _waveform_features())))

    # Digit-run extraction used to read "3" out of the prose and delete it.
    with pytest.raises(ValueError, match="non-integer tokens"):
        parse_numbers_file("removed 3 bad units: 1, 2", index)
    with pytest.raises(ValueError, match="non-integer tokens"):
        parse_numbers_file("1-3", index)
    with pytest.raises(ValueError, match="CSV"):
        parse_numbers_file("unit #2", index)
    # Comma/whitespace/newline separated pure integers stay accepted.
    decisions = parse_numbers_file("1,\n 3", index)
    assert (decisions["manual_decision"] == DECISION_DELETE).sum() == 2


def test_decision_inputs_are_validated_against_the_index() -> None:
    index = build_review_index(triage_sort(build_review_units(_quality_metrics(), _waveform_features())))

    with pytest.raises(ValueError, match="repeats review numbers"):
        parse_numbers_file("2 2", index)
    with pytest.raises(ValueError, match="not in the index"):
        parse_numbers_file("99", index)
    with pytest.raises(ValueError, match="not in the index"):
        parse_browser_csv("unit_key,manual_decision\nr9|9,delete\n", index)
    with pytest.raises(ValueError, match="unrecognized manual_decision"):
        parse_browser_csv("unit_key,manual_decision\nr1|1,maybe\nr1|2,pass\nr1|3,pass\n", index)


def test_curated_metrics_rewrite_both_tiers_and_preserve_the_automated_ones() -> None:
    metrics = _quality_metrics()
    index = build_review_index(triage_sort(build_review_units(metrics, _waveform_features())))
    decisions = parse_numbers_file("1", index)  # review number 1 is unit 3
    original = metrics.copy()

    curated = curate_quality_metrics(metrics, decisions)

    dropped = curated.set_index("unit_id").loc["3"]
    kept = curated.set_index("unit_id").loc["1"]
    nonprimary = curated.set_index("unit_id").loc["4"]

    # Both tier columns must change: unit-features accepts a unit if either one
    # is in the selected tiers.
    assert dropped["quality_tier"] == MANUAL_EXCLUDED_TIER
    assert dropped["quality_tier_enhanced"] == MANUAL_EXCLUDED_TIER
    assert dropped["automated_quality_tier"] == "SUA_strict"
    assert dropped["automated_quality_tier_enhanced"] == "SUA_strict"
    assert "manual spike waveform review" in dropped["quality_tier_reason"]
    assert not dropped["include_in_primary_sua_manual"]

    assert kept["quality_tier"] == "SUA_strict"
    assert kept["include_in_primary_sua_manual"]
    assert kept["manual_waveform_reviewed"]

    # Units outside the review cohort are neither reviewed nor penalized here.
    assert nonprimary["manual_waveform_decision"] == "not_reviewed"
    assert not nonprimary["manual_waveform_exclude"]
    assert not nonprimary["manual_waveform_reviewed"]
    assert not nonprimary["include_in_primary_sua_manual"]

    pd.testing.assert_frame_equal(metrics, original)


def test_apply_manual_exclusions_filters_a_pooled_table() -> None:
    index = build_review_index(triage_sort(build_review_units(_quality_metrics(), _waveform_features())))
    decisions = parse_numbers_file("1", index)
    pooled = pd.DataFrame(
        {
            "recording_id": ["r1", "r1", "r2"],
            "unit_id": ["1", "3", "3"],
            "waveform_cluster": ["waveform_a", "waveform_b", "waveform_b"],
        }
    )

    filtered = apply_manual_exclusions(pooled, decisions)

    # Only r1's unit 3 was reviewed and deleted; r2's unit 3 is a different unit.
    assert list(zip(filtered["recording_id"], filtered["unit_id"])) == [("r1", "1"), ("r2", "3")]


def test_render_review_html_is_self_contained_and_states_the_semantics() -> None:
    payload = [
        {
            "no": 1,
            "key": unit_key("r1", "1"),
            "rec": "r1",
            "uid": "1",
            "ch": "10",
            "tier": "SUA_strict",
            "dup": False,
            "wfok": True,
            "snr": 8.0,
            "rate": 1.0,
            "pres": 0.99,
            "isi": 0.001,
            "n": 900,
            "nw": 500,
            "ttp": 0.5,
            "base": 1.0,
            "t": [-1.0, 0.0, 1.0],
            "m": [0.0, -10.0, 2.0],
            "lo": [-1.0, -12.0, 1.0],
            "hi": [1.0, -8.0, 3.0],
        }
    ]

    html = render_review_html(payload)

    assert "<img" not in html and "base64" not in html
    assert "http://" not in html and "https://" not in html
    assert '"key":"r1|1"' in html
    assert "Unmarked units pass curation by default" not in html
    assert 'id="nextPending"' in html and 'id="reviewer"' in html
    assert 'decision:"pending"' in html and 'pending(true)' in html
    assert 'manual_waveform_review.csv' in html
    assert "manual_decision" in html


def _fingerprinted_index() -> tuple[pd.DataFrame, str]:
    index = build_review_index(triage_sort(build_review_units(_quality_metrics(), _waveform_features())))
    index = index.copy()
    index["review_fingerprint"] = "abc123def456"
    return index, "abc123def456"


def test_payload_fingerprint_tracks_the_exact_export() -> None:
    payload = [{"no": 1, "key": "r1|1", "rec": "r1", "uid": "1", "m": [0.0, -10.0]}]
    other = [{"no": 1, "key": "r1|1", "rec": "r1", "uid": "1", "m": [0.0, -9.0]}]

    # Same content -> same fingerprint; a re-sorted page (different waveforms
    # behind the same unit_key) -> different fingerprint.
    assert payload_fingerprint(payload) == payload_fingerprint(list(payload))
    assert payload_fingerprint(payload) != payload_fingerprint(other)


def test_review_page_namespaces_browser_storage_by_fingerprint() -> None:
    payload = [{"no": 1, "key": "r1|1", "rec": "r1", "uid": "1", "tier": "SUA_strict",
                "t": [-1.0, 0.0, 1.0], "m": [0.0, -10.0, 2.0],
                "lo": [-1.0, -12.0, 1.0], "hi": [1.0, -8.0, 3.0]}]

    html = render_review_html(payload)
    fingerprint = payload_fingerprint(payload)

    # A stale page's localStorage marks must not preload onto a new export.
    assert f"maxone_mea_waveform_review_{fingerprint}" in html
    assert "maxone_mea_waveform_review_v1" not in html
    assert "review_fingerprint" in html


def test_browser_csv_from_another_page_is_rejected() -> None:
    index, fingerprint = _fingerprinted_index()
    good = (
        "unit_key,manual_decision,review_fingerprint\n"
        f"r1|3,delete,{fingerprint}\nr1|1,pass,{fingerprint}\nr1|2,pass,{fingerprint}\n"
    )
    stale = "unit_key,manual_decision,review_fingerprint\nr1|3,delete,999999999999\n"

    with pytest.raises(ValueError, match="incomplete review CSV"):
        parse_browser_csv(good.rsplit("r1|2", 1)[0], index, expected_fingerprint=fingerprint)
    decisions = parse_browser_csv(good, index, expected_fingerprint=fingerprint)
    assert dict(zip(decisions["unit_key"], decisions["manual_decision"]))["r1|3"] == DECISION_DELETE

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        parse_browser_csv(stale, index, expected_fingerprint=fingerprint)
    with pytest.raises(ValueError, match="no review_fingerprint column"):
        parse_browser_csv(
            "unit_key,manual_decision\nr1|3,delete\n", index, expected_fingerprint=fingerprint
        )


def test_numbers_file_requires_the_matching_page_fingerprint() -> None:
    index, fingerprint = _fingerprinted_index()

    decisions = parse_numbers_file(
        "1", index, expected_fingerprint=fingerprint, provided_fingerprint=fingerprint
    )
    assert (decisions["manual_decision"] == DECISION_DELETE).sum() == 1

    with pytest.raises(ValueError, match="pass the fingerprint"):
        parse_numbers_file("1", index, expected_fingerprint=fingerprint)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        parse_numbers_file(
            "1", index, expected_fingerprint=fingerprint, provided_fingerprint="000000000000"
        )


# --------------------------------------------------------------------------- #
# Binding the review/curation to the metrics table it was generated from
# --------------------------------------------------------------------------- #
def _write_metrics(path, seed: int = 0) -> None:
    _quality_metrics().assign(seed=seed).to_parquet(path, index=False)


def _hashed_index(metrics_path) -> pd.DataFrame:
    index = build_review_index(
        triage_sort(build_review_units(_quality_metrics(), _waveform_features()))
    )
    index[SOURCE_METRICS_HASH_COLUMN] = metrics_file_sha256(metrics_path)
    return index


def test_apply_hash_check_happy_path_and_mismatch(tmp_path) -> None:
    metrics_path = tmp_path / "unit_quality_metrics.parquet"
    _write_metrics(metrics_path)
    index = _hashed_index(metrics_path)

    audit = check_curation_source_metrics(index, "r1", metrics_path)
    assert audit["stale_metrics_override"] is False
    assert audit["current_metrics_sha256"] == audit["recorded_metrics_sha256"]

    # Regenerated metrics (a re-sort/re-postprocess) must abort the apply.
    _write_metrics(metrics_path, seed=1)
    with pytest.raises(ValueError, match="different postprocessing run"):
        check_curation_source_metrics(index, "r1", metrics_path)

    # The explicit escape hatch proceeds but records the override.
    audit = check_curation_source_metrics(
        index, "r1", metrics_path, allow_stale_metrics=True
    )
    assert audit["stale_metrics_override"] is True
    assert audit["stale_metrics_reason"] == "hash_mismatch"


def test_apply_hash_check_fails_closed_without_a_recorded_hash(tmp_path) -> None:
    metrics_path = tmp_path / "unit_quality_metrics.parquet"
    _write_metrics(metrics_path)
    legacy_index = build_review_index(
        triage_sort(build_review_units(_quality_metrics(), _waveform_features()))
    )

    with pytest.raises(ValueError, match="records no source_metrics_sha256"):
        check_curation_source_metrics(legacy_index, "r1", metrics_path)
    audit = check_curation_source_metrics(
        legacy_index, "r1", metrics_path, allow_stale_metrics=True
    )
    assert audit["stale_metrics_override"] is True
    assert audit["stale_metrics_reason"] == "missing_recorded_hash"

    # A recording absent from a hashed index is equally unbound.
    hashed = _hashed_index(metrics_path)
    with pytest.raises(ValueError, match="records no source_metrics_sha256"):
        check_curation_source_metrics(hashed, "other_recording", metrics_path)


def test_verify_manual_curation_freshness(tmp_path) -> None:
    automatic = tmp_path / "unit_quality_metrics.parquet"
    curated = tmp_path / "unit_quality_metrics_manual_curated.parquet"
    _write_metrics(automatic)

    # Fresh curated table: stored hash matches the automatic table.
    _quality_metrics().assign(
        **{SOURCE_METRICS_HASH_COLUMN: metrics_file_sha256(automatic)}
    ).to_parquet(curated, index=False)
    verify_manual_curation_freshness(curated, automatic)

    # Regenerating the automatic table makes the curated one stale.
    _write_metrics(automatic, seed=1)
    with pytest.raises(ValueError, match="manual curation is stale"):
        verify_manual_curation_freshness(curated, automatic)

    # A legacy curated table without the column fails closed.
    _quality_metrics().to_parquet(curated, index=False)
    with pytest.raises(ValueError, match="no source_metrics_sha256 column"):
        verify_manual_curation_freshness(curated, automatic)


def test_curated_table_propagates_the_source_hash(tmp_path) -> None:
    # The export->apply chain: the index records the automatic table's hash,
    # the apply validates it and stamps the same hash into the curated table,
    # and the freshness helper then accepts curated-vs-automatic.
    automatic = tmp_path / "unit_quality_metrics.parquet"
    metrics = _quality_metrics()
    metrics.to_parquet(automatic, index=False)
    index = _hashed_index(automatic)
    decisions = parse_numbers_file("1", index)

    audit = check_curation_source_metrics(index, "r1", automatic)
    curated = curate_quality_metrics(metrics, decisions)
    curated[SOURCE_METRICS_HASH_COLUMN] = audit["current_metrics_sha256"]
    curated_path = tmp_path / "unit_quality_metrics_manual_curated.parquet"
    curated.to_parquet(curated_path, index=False)

    verify_manual_curation_freshness(curated_path, automatic)


def test_explicit_review_requires_identity_and_complete_keyed_decisions():
    from maxone_mea.waveform_review import REVIEW_SCHEMA

    index, fp = _fingerprinted_index()
    index["review_schema"] = REVIEW_SCHEMA
    index[SOURCE_METRICS_HASH_COLUMN] = "a" * 64
    frame = index[["unit_key", "recording_id", "unit_id", "no", "review_fingerprint", SOURCE_METRICS_HASH_COLUMN]].copy()
    frame["reviewer"] = "陈一"
    frame["note"] = ['"双引号",第一行\n第二行', "", "NA"]
    frame["manual_decision"] = ["delete", "pass", "pass"]
    results = parse_browser_csv("\ufeff" + frame.iloc[::-1].to_csv(index=False), index)
    assert results["note"].tolist() == frame["note"].tolist()
    assert results["reviewer"].tolist() == ["陈一"] * len(index)
    assert results["manual_decision"].tolist() == ["delete", "pass", "pass"]
    manual = curate_quality_metrics(_quality_metrics(), results)
    assert set(manual["manual_reviewer"]) == {"", "陈一"}
    assert manual.set_index("unit_id").loc[frame.iloc[0].unit_id, "manual_review_note"] == frame.iloc[0].note
    for field, invalid in [
        ("reviewer", "   "), ("reviewer", "changed"), ("manual_decision", "pending"),
        ("manual_decision", ""), ("recording_id", "r2"), ("unit_id", "101"),
        ("no", 42), ("review_fingerprint", "old"), (SOURCE_METRICS_HASH_COLUMN, "0"*64),
    ]:
        damaged = frame.copy()
        damaged.loc[0, field] = invalid
        with pytest.raises(ValueError):
            parse_browser_csv(damaged.to_csv(index=False), index)
    with pytest.raises(ValueError, match="reviewer"):
        parse_browser_csv(frame.drop(columns="reviewer").to_csv(index=False), index)
    with pytest.raises(ValueError, match="browser-csv"):
        parse_numbers_file("", index, expected_fingerprint=fp, provided_fingerprint=fp)


def test_masked_isi_and_correlograms_keep_physical_time_and_exclude_self_pairs():
    from maxone_mea.review_evidence import time_evidence, lag_counts, joint_pca

    # One short ISI and one exactly 2 ms. The gap and spikes inside it must not enter either plot.
    frames = np.array([0, 1, 3, 4, 5, 6, 8], dtype=np.int64)
    e = time_evidence(frames, 1000, .01, [(0, .003), (.005, .01)], frames, np.arange(7))
    assert e["short"] == 2 and e["intervals"] == 3
    assert sum(e["isi"]) == 3 and e["isi"][2] == 2 and e["isi"][4] == 1
    assert e["hz"][3:5] == [None, None] and e["hz"][9] == 0
    assert e["ptp"][3:5] == [None, None] and e["ptp"][5] == 4
    assert sum(e["acg"]) == 8 and e["acg"][50] == 0
    acg = lag_counts(frames, frames, 1000, autocorrelation=True)
    assert sum(acg) == 42 and acg == acg[::-1]
    ccg = lag_counts(np.array([100]), np.array([99, 100, 102]), 1000)
    assert ccg[48] == ccg[50] == ccg[54] == 1
    assert joint_pca(np.ones((2, 4)), np.ones((10, 4))) is None


def test_review_escapes_inline_payload_and_keeps_zero_unit_recordings():
    html = render_review_html([{"key": "</script><script>alert(1)</script>"}], recordings={"empty": 0})
    assert html.count("</script>") == 1
    assert '"empty":0' in html
