"""Long-recording regression cases for 50 ms network-burst bins."""
import numpy as np
import pandas as pd
import pytest

from maxone_mea.downstream.comparison import comparison_network_config
from maxone_mea.network import _drop_partial_trailing_bin, _time_bin_edges, detect_network_bursts


@pytest.mark.parametrize("start,stop,count", [
    (3660., 7220.05, 71201),
    (3360., 7004.64, 72892),
    (7500., 7500.10, 2),
    (7500., 7500.04, 0),
    (0., 0.10, 2),
])
def test_full_bins_at_late_clock_times(start, stop, count):
    bins = _time_bin_edges(start, stop, .05)
    assert bins[0] == start and bins[-1] == stop
    complete = _drop_partial_trailing_bin(bins, .05)
    assert len(complete) == count + 1
    np.testing.assert_allclose(np.diff(complete), .05, atol=2e-12, rtol=0)


def test_exclude_spikes_exactly_on_start_of_partial_tail():
    events = pd.DataFrame([dict(recording_id="r", event_id="e", condition="ACSF",
                                start_s=0., stop_s=1.02)])
    # The final 20 ms do not contribute to the last full bin [0.95, 1).
    spikes = pd.DataFrame({"recording_id": ["r"] * 8, "unit_id": list("abcd") * 2,
                           "time_s": [.97] * 4 + [1.] * 4})
    cfg = dict(comparison_network_config(4), burst_threshold_scope="event",
               burst_threshold_mad=5., burst_min_duration_s=.05)
    result = detect_network_bursts(spikes, events, cfg, node_column="unit_id")
    assert result.empty
    assert result.attrs["analyzed_duration_by_event"]["r"]["e"] == pytest.approx(1.)
