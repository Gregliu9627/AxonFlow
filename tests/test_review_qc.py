"""QC evidence tests intentionally use no real recording or human decisions."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from maxone_mea import review_qc as qc
from maxone_mea.postprocessing import append_valid_time_quality_metrics


def test_no_matches_across_gaps_or_waveforms_touching_a_mask():
    iv = qc.intersect([(0, 1), (1.001, 2)], [(0.2, 1.8)])
    assert iv == [(0.2, 1), (1.001, 1.8)]
    assert not qc.inside(np.array([999, 1000, 1001]), iv, 1000, 2, 2).any()
    assert qc.inside(np.array([998, 1003]), iv, 1000, 2, 2).all()
    assert qc.timing_peak(np.array([999]), np.array([1001]), 1000, iv, 3, 1) is None


@pytest.mark.parametrize("lag", [0, 34, -34])
def test_same_channel_delay_includes_unselected_peer_and_retains_contrast(lag):
    x = np.arange(2500, 102500, 1000)
    peer = x[:40] + lag
    iv = lambda i: [(0, 6)]  # noqa: E731
    scan = qc.timing_scan(
        iv, np.array([[0, 0], [70, 0]]), np.array([0, 0, 1]), {}, 20000, [x, peer, x].__getitem__, iv
    )
    w = np.zeros((len(x), 60))
    w[:40, 20] = -36
    w[40:, 20] = -1
    report = scan(0, x, w)
    assert report["neighbors"] == report["screened"] == 1
    assert report["peer_index"] == 1
    p = report["timing"]
    assert p["lag_ms"] == lag / 20 and p["alert"]
    assert (p["hits"], p["n"], p["reverse_hits"], p["reverse_n"]) == (40, 100, 40, 40)
    assert p["hit_n"] == 40 and p["rest_n"] == 60
    assert p["hit"][20] == -36 and p["rest"][20] == -1


def test_frequent_coincidence_alone_is_not_an_alert():
    t = np.arange(200, 19800, 100)
    times = [t, np.arange(0, 20000, 5)]

    def windows(i):
        return [(0, 1)]

    scan = qc.timing_scan(windows, np.zeros((1, 2)), np.array([0, 0]), {}, 20000, times.__getitem__, windows)
    pair = scan(0, None, None)["timing"]
    assert pair["control"] == 1 and not pair["alert"]
    assert "rest" not in pair


def test_no_neighbor_and_missing_samples_are_distinct_from_no_overlap():
    def windows(i):
        return [(0, 1)]

    scan = qc.timing_scan(
        windows, np.zeros((1, 2)), np.array([0]), {}, 20000, lambda i: np.arange(100), windows
    )
    assert scan(0, None, None) == dict(neighbors=0, screened=0, truncated=False)
    assert qc.snippet_evidence(np.empty((0, 60)), 12) == {}


def test_channel_denominators_separate_and_persisted():
    y = np.array([[0.0, 0.0], [7, 0], [-8, -12], [0, 0]])
    ch = np.array(["28", "14"])
    row = SimpleNamespace(
        unit_id=2, snr_valid_noise=6.0, snr_channel_id="14", ptp_channel_id="28", ptp_channel_valid_noise=4.0
    )
    ev = qc.channel_evidence(row, ch, 1, 0, y, {}, None, {}, 2)
    assert ev["channel_diff"] and ev["snr_channel"] == "14"
    assert ev["display_snr"] == 2 and min(ev["snr_wave"]) == -12 and min(ev["main_wave"]) == -8
    row.ptp_channel_valid_noise = np.nan
    assert qc.channel_evidence(row, ch, 1, 0, y, {}, np.ones(2), {}, 2)["display_snr"] is None
    row.snr_channel_id = "28"
    with pytest.raises(ValueError, match="snr_channel_id"):
        qc.channel_evidence(row, ch, 1, 0, y, {}, None, {}, 2)


def test_extra_noise_column_preserves_original_snr():
    class Recording:
        sampling_frequency = 1000.0
        channel_ids = ["28", "14"]

        def get_num_frames(self):
            return 1000

        def get_traces(self, start_frame, end_frame, **kw):
            return np.tile([[-4, -2], [4, 2]], (500, 1))[start_frame:end_frame]

    params = dict(
        recording=Recording(),
        spike_times_s_by_unit={"u": np.array([0.1, 0.4])},
        extremum_amplitude_by_unit={"u": 12},
        extremum_channel_index_by_unit={"u": 1},
        bad_intervals=None,
        recording_id="rec",
        postprocessing_config={"valid_noise_num_chunks": 1},
    )
    table = pd.DataFrame({"unit_id": ["u"]})
    old = append_valid_time_quality_metrics(table, **params)
    new = append_valid_time_quality_metrics(table, display_channels={"u": 0}, **params)
    pd.testing.assert_frame_equal(old, new[old.columns])
    assert new.loc[0, "ptp_channel_id"] == "28"
    assert new.loc[0, "ptp_channel_valid_noise"] == pytest.approx(4 * 1.4826)


def test_native_and_processed_use_identical_events_no_recentering_in_time():
    class Raw:
        channel_ids = ["0", "14"]

        def get_traces(self, start_frame, end_frame, channel_ids, return_in_uV):
            assert channel_ids == ["14"] and return_in_uV
            return np.arange(start_frame, end_frame)[:, None]

    w = np.arange(10 * 6).reshape(10, 6)
    ev = qc.native_evidence(Raw(), 1, np.arange(10) + 20, w, 2, True, 2)
    assert ev["processed"] == np.mean(w[[0, -1]], axis=0).tolist()
    assert ev["native"] == list(range(6)) and ev["native_n"] == 2
    assert qc.native_evidence(None, 0, None, None, 0, False, 2) == {}


def test_shape_warning_never_flips_positive_lead_or_rejects_small_rebound():
    trace = np.zeros(60)
    trace[19:22] = [8, -6, 0.2]
    out = qc.shape_evidence(trace, 20, 20000, {})
    assert out["positive_dominant"] and not out["trough_offset"]
    assert out["post_ratio"] == pytest.approx(0.0333)
    trace[-1] = -10
    out = qc.shape_evidence(trace, 20, 20000, {})
    assert out["trough_offset"] and out["edge"]
    ev = qc.snippet_evidence(np.tile(trace, (20, 1)), 12)
    assert len(ev["examples"]) == 12 and ev["sample_mean"] == ev["median"]
