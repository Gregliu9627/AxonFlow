from __future__ import annotations

import pandas as pd
import pytest

from maxone_mea.intervals import subtract_bad_intervals, total_interval_duration
from maxone_mea.preprocessing import silence_period_frames


def test_subtract_bad_intervals() -> None:
    bad = pd.DataFrame({"start_s": [2.0, 6.0], "stop_s": [3.0, 8.0]})
    clean = subtract_bad_intervals(0.0, 10.0, bad)
    assert clean == [(0.0, 2.0), (3.0, 6.0), (8.0, 10.0)]
    assert total_interval_duration(clean) == 7.0


def test_silence_period_frames_filters_by_recording() -> None:
    bad_intervals = pd.DataFrame(
        {
            "recording_id": ["r1", "r2", "r1"],
            "start_s": [1.0, 5.0, 3.0],
            "stop_s": [2.0, 6.0, 3.5],
        }
    )

    periods = silence_period_frames(bad_intervals, "r1", fs=1000.0, n_frames=10_000)

    # Only this recording's intervals become silence periods, and they are
    # returned in sorted order.
    assert periods.tolist() == [[1000, 2000], [3000, 3500]]


def test_silence_period_frames_clips_to_the_recording() -> None:
    bad_intervals = pd.DataFrame(
        {"recording_id": ["r1"], "start_s": [9.5], "stop_s": [30.0]}
    )

    periods = silence_period_frames(bad_intervals, "r1", fs=1000.0, n_frames=10_000)

    assert periods.tolist() == [[9500, 10_000]]


def test_silence_period_frames_rejects_a_table_from_another_recording() -> None:
    # Silently silencing nothing would ship unmasked artifacts into sorting.
    bad_intervals = pd.DataFrame(
        {"recording_id": ["r2"], "start_s": [1.0], "stop_s": [2.0]}
    )

    with pytest.raises(ValueError, match="no rows for recording"):
        silence_period_frames(bad_intervals, "r1", fs=1000.0, n_frames=10_000)
