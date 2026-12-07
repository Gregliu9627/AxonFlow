from __future__ import annotations

import numpy as np
import pandas as pd


def bad_for_recording(bad_intervals: pd.DataFrame | None, recording_id: str,
                      channel_ids: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Union of shared and specified channel masks. None requests common clean time."""
    if bad_intervals is None or bad_intervals.empty:
        return pd.DataFrame(columns=["start_s", "stop_s"])
    result = bad_intervals
    if "recording_id" in result.columns:
        result = result.loc[result["recording_id"].astype(str) == str(recording_id)]
    if channel_ids is not None and "channel_id" in result:
        ids = result["channel_id"]
        result = result.loc[ids.isna() | ids.astype(str).isin(channel_ids)]
    result = result[["start_s", "stop_s"]].sort_values("start_s").reset_index(drop=True)
    if len(result) < 2:
        return result
    groups = result["start_s"] > result["stop_s"].astype(float).cummax().shift(fill_value=-np.inf)
    return result.groupby(groups.cumsum(), sort=False).agg(
        start_s=("start_s", "min"), stop_s=("stop_s", "max")
    ).reset_index(drop=True)


def clean_time_clock(bad_intervals: pd.DataFrame | None, recording_id: str):
    """Map recording times to cumulative clean seconds. Differences give bin exposures."""
    merged = bad_for_recording(bad_intervals, recording_id)
    starts = merged["start_s"].to_numpy(float)
    ends = merged["stop_s"].to_numpy(float)
    masked = np.r_[0.0, np.cumsum(ends - starts)]
    next_starts = np.r_[starts, np.inf]

    def clock(times):
        times = np.asarray(times, dtype=float)
        finished = np.searchsorted(ends, times, side="right")
        next_start = next_starts[finished]
        return times - masked[finished] - np.maximum(0.0, times - next_start)

    return clock


def subtract_bad_intervals(
    start_s: float,
    stop_s: float,
    bad_intervals: pd.DataFrame | None,
) -> list[tuple[float, float]]:
    """Return clean half-open intervals inside [start_s, stop_s)."""
    if stop_s <= start_s:
        return []
    clean: list[tuple[float, float]] = []
    cursor = float(start_s)
    if bad_intervals is None or bad_intervals.empty:
        return [(cursor, float(stop_s))]
    for bad in bad_intervals.itertuples(index=False):
        bad_start = max(float(bad.start_s), start_s)
        bad_stop = min(float(bad.stop_s), stop_s)
        if bad_stop <= cursor or bad_start >= stop_s:
            continue
        if bad_start > cursor:
            clean.append((cursor, bad_start))
        cursor = max(cursor, bad_stop)
        if cursor >= stop_s:
            break
    if cursor < stop_s:
        clean.append((cursor, float(stop_s)))
    return [(left, right) for left, right in clean if right > left]


def mask_times_to_intervals(times_s: np.ndarray, intervals: list[tuple[float, float]]) -> np.ndarray:
    times_s = np.asarray(times_s, dtype=float)
    keep = np.zeros(len(times_s), dtype=bool)
    for start_s, stop_s in intervals:
        keep |= (times_s >= start_s) & (times_s < stop_s)
    return keep


def total_interval_duration(intervals: list[tuple[float, float]]) -> float:
    return float(sum(stop - start for start, stop in intervals))
