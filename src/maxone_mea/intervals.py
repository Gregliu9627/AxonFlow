from __future__ import annotations

import numpy as np
import pandas as pd


def normalize_id_str(value: object) -> str:
    """Normalize an ID value to canonical string form (strip whitespace & `.0` float suffix)."""
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return ""
        if float(value).is_integer():
            return str(int(value))
        return str(float(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    text = str(value).strip()
    if text.endswith(".0"):
        head = text[:-2]
        if head and (head.isdigit() or (head[0] == "-" and head[1:].isdigit())):
            return head
    return text


def normalize_id_series(series: pd.Series) -> pd.Series:
    """Vectorized canonical ID string normalization preserving NA positions as empty string."""
    return series.map(lambda v: "" if pd.isna(v) else normalize_id_str(v))


def bad_for_recording(bad_intervals: pd.DataFrame | None, recording_id: str,
                      channel_ids: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Union of shared and specified channel masks. None requests common clean time."""
    if bad_intervals is None or bad_intervals.empty:
        return pd.DataFrame(columns=["start_s", "stop_s"])
    result = bad_intervals
    rec_key = normalize_id_str(recording_id)
    if "recording_id" in result.columns:
        result = result.loc[normalize_id_series(result["recording_id"]) == rec_key]
    if channel_ids is not None and "channel_id" in result:
        ids = result["channel_id"]
        norm_targets = {normalize_id_str(ch) for ch in channel_ids}
        result = result.loc[ids.isna() | normalize_id_series(ids).isin(norm_targets)]
    result = result[["start_s", "stop_s"]].copy()
    result["start_s"] = pd.to_numeric(result["start_s"], errors="coerce")
    result["stop_s"] = pd.to_numeric(result["stop_s"], errors="coerce")
    valid = (
        np.isfinite(result["start_s"].to_numpy(float))
        & np.isfinite(result["stop_s"].to_numpy(float))
        & (result["stop_s"].to_numpy(float) > result["start_s"].to_numpy(float))
    )
    result = result.loc[valid].sort_values("start_s").reset_index(drop=True)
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
    bad_work = bad_intervals[["start_s", "stop_s"]].copy()
    bad_work["start_s"] = pd.to_numeric(bad_work["start_s"], errors="coerce")
    bad_work["stop_s"] = pd.to_numeric(bad_work["stop_s"], errors="coerce")
    bad_work = bad_work.dropna(subset=["start_s", "stop_s"])
    if bad_work.empty:
        return [(cursor, float(stop_s))]
    bad_ordered = bad_work.sort_values("start_s") if len(bad_work) > 1 else bad_work
    for bad in bad_ordered.itertuples(index=False):
        bad_start = max(float(bad.start_s), start_s)
        bad_stop = min(float(bad.stop_s), stop_s)
        if not (np.isfinite(bad_start) and np.isfinite(bad_stop)) or bad_stop <= bad_start:
            continue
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
    if len(times_s) == 0 or not intervals:
        return np.zeros(len(times_s), dtype=bool)
    # Sort and merge intervals in O(M log M) so searchsorted is exact even on unsorted/overlapping inputs.
    valid_iv = sorted(
        (float(s), float(e))
        for s, e in intervals
        if np.isfinite(s) and np.isfinite(e) and float(e) > float(s)
    )
    if not valid_iv:
        return np.zeros(len(times_s), dtype=bool)
    merged_starts: list[float] = [valid_iv[0][0]]
    merged_stops: list[float] = [valid_iv[0][1]]
    for s, e in valid_iv[1:]:
        if s <= merged_stops[-1]:
            if e > merged_stops[-1]:
                merged_stops[-1] = e
        else:
            merged_starts.append(s)
            merged_stops.append(e)
    starts = np.asarray(merged_starts, dtype=float)
    stops = np.asarray(merged_stops, dtype=float)
    idx = np.searchsorted(starts, times_s, side="right") - 1
    in_bounds = (idx >= 0) & np.isfinite(times_s)
    keep = np.zeros(len(times_s), dtype=bool)
    if np.any(in_bounds):
        valid_idx = idx[in_bounds]
        keep[in_bounds] = times_s[in_bounds] < stops[valid_idx]
    return keep


def total_interval_duration(intervals: list[tuple[float, float]]) -> float:
    return float(sum(stop - start for start, stop in intervals))


def pulse_blank_intervals(
    pulses: pd.DataFrame | None,
    recording_id: str,
    default_before_ms: float = 0.2,
    default_after_ms: float = 1.5,
) -> pd.DataFrame:
    """Convert stimulus pulse timestamps into half-open blanking intervals ``[start_s, stop_s)``."""
    if pulses is None or pulses.empty:
        return pd.DataFrame(columns=["recording_id", "start_s", "stop_s"])
    rows = pulses
    if "recording_id" in rows.columns:
        rows = rows.loc[rows["recording_id"].astype(str) == str(recording_id)]
    if rows.empty:
        return pd.DataFrame(columns=["recording_id", "start_s", "stop_s"])
    t_col = "pulse_time_s" if "pulse_time_s" in rows.columns else "time_s"
    if t_col not in rows.columns:
        return pd.DataFrame(columns=["recording_id", "start_s", "stop_s"])
    times = pd.to_numeric(rows[t_col], errors="coerce").to_numpy(float)
    before_s = (
        pd.to_numeric(rows["blank_before_ms"], errors="coerce")
        .fillna(default_before_ms)
        .to_numpy(float)
        / 1000.0
        if "blank_before_ms" in rows.columns
        else np.full(len(times), default_before_ms / 1000.0, dtype=float)
    )
    after_s = (
        pd.to_numeric(rows["blank_after_ms"], errors="coerce")
        .fillna(default_after_ms)
        .to_numpy(float)
        / 1000.0
        if "blank_after_ms" in rows.columns
        else np.full(len(times), default_after_ms / 1000.0, dtype=float)
    )
    dur_s = (
        pd.to_numeric(rows["pulse_duration_ms"], errors="coerce")
        .fillna(0.0)
        .clip(lower=0.0)
        .to_numpy(float)
        / 1000.0
        if "pulse_duration_ms" in rows.columns
        else np.zeros(len(times), dtype=float)
    )
    valid = np.isfinite(times) & (after_s + before_s > 0)
    if not np.any(valid):
        return pd.DataFrame(columns=["recording_id", "start_s", "stop_s"])
    starts = [times[valid] - before_s[valid]]
    stops = [times[valid] + after_s[valid]]
    has_dur = valid & np.isfinite(dur_s) & (dur_s > 0.0)
    if np.any(has_dur):
        off_t = times[has_dur] + dur_s[has_dur]
        starts.append(off_t - before_s[has_dur])
        stops.append(off_t + after_s[has_dur])
    return pd.DataFrame(
        {
            "recording_id": str(recording_id),
            "start_s": np.concatenate(starts),
            "stop_s": np.concatenate(stops),
        }
    )
