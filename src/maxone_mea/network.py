from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from .intervals import (
    bad_for_recording,
    normalize_id_series,
    normalize_id_str,
    pulse_blank_intervals,
    subtract_bad_intervals,
    total_interval_duration,
)


def _recording_bad_with_pulses(
    bad_intervals: pd.DataFrame | None,
    pulses: pd.DataFrame | None,
    recording_id: str,
    *,
    channel_ids: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    rec_key = normalize_id_str(recording_id)
    rec_bad = bad_for_recording(bad_intervals, rec_key, channel_ids=channel_ids)
    pulse_bad = pulse_blank_intervals(pulses, rec_key)
    if pulse_bad.empty:
        return rec_bad
    parts = [pulse_bad]
    if not rec_bad.empty:
        parts.append(rec_bad.assign(recording_id=rec_key))
    return bad_for_recording(pd.concat(parts, ignore_index=True), rec_key)


def _split_macro_and_micro_bad(
    bad_intervals: pd.DataFrame | None,
    pulses: pd.DataFrame | None,
    recording_id: str,
    *,
    micro_threshold_s: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(macro_bad, micro_bad)`` over shared array-wide masks and pulse blanks.

    Brief stimulus pulse micro-blanks (<= ``micro_threshold_s``) do not shatter
    network burst bins or split a continuous biological burst into two; instead
    their lost bin exposure is weighted and active runs merge across them.
    """
    rec_key = normalize_id_str(recording_id)
    shared_bad = bad_for_recording(bad_intervals, rec_key, channel_ids=())
    pulse_bad = pulse_blank_intervals(pulses, rec_key)
    if pulse_bad.empty:
        return shared_bad, pd.DataFrame(columns=["start_s", "stop_s"])
    merged_pulse = bad_for_recording(pulse_bad, rec_key)
    if merged_pulse.empty:
        return shared_bad, pd.DataFrame(columns=["start_s", "stop_s"])
    durs = merged_pulse["stop_s"].to_numpy(float) - merged_pulse["start_s"].to_numpy(float)
    is_macro = durs > float(micro_threshold_s)
    macro_parts: list[pd.DataFrame] = []
    if not shared_bad.empty:
        macro_parts.append(shared_bad.assign(recording_id=rec_key))
    if np.any(is_macro):
        macro_parts.append(merged_pulse.loc[is_macro].assign(recording_id=rec_key))
    macro_bad = (
        bad_for_recording(pd.concat(macro_parts, ignore_index=True), rec_key)
        if macro_parts
        else pd.DataFrame(columns=["start_s", "stop_s"])
    )
    micro_bad = (
        merged_pulse.loc[~is_macro, ["start_s", "stop_s"]].reset_index(drop=True)
        if np.any(~is_macro)
        else pd.DataFrame(columns=["start_s", "stop_s"])
    )
    return macro_bad, micro_bad


def _time_bin_edges(start: float, stop: float, bin_s: float) -> np.ndarray:
    if not np.isfinite(bin_s) or bin_s <= 0:
        raise ValueError("Network bin_s must be finite and positive.")
    if stop <= start:
        return np.asarray([start], dtype=float)
    # At 7,200 s the default np.isclose tolerance exceeds a full 50 ms
    # bin. Build from integer offsets to avoid accumulating a rounded step.
    n = int(np.floor((stop - start) / bin_s))
    edges = start + np.arange(n + 1, dtype=float) * bin_s
    tol = 8 * np.finfo(float).eps * max(1.0, abs(start), abs(stop))
    if n and abs(edges[-1] - stop) <= tol:
        edges[-1] = stop
        return edges
    return np.append(edges, stop)


def _drop_partial_trailing_bin(edges: np.ndarray, bin_s: float) -> np.ndarray:
    """Drop a trailing bin narrower than the configured ``bin_s`` (float tolerance).

    ``_time_bin_edges`` closes each valid interval with its exact stop time, so
    an interval whose length is not a multiple of ``bin_s`` ends in a partial
    bin holding a deflated spike count. Including it would bias the median/MAD
    burst-threshold statistics downward — worst in heavily masked conditions,
    where many short valid intervals each contribute a partial bin — so partial
    bins are excluded both from the pooled reference counts and from burst
    detection itself: a burst reaching the interval edge is truncated at the
    last full-bin edge, exactly as it would be at an event boundary. (Dropping
    the partial bin outright is the simplest correct option; keeping it only
    for run termination would complicate the run grouping for negligible gain.)
    Only the trailing bin can be partial by construction.
    """
    if len(edges) >= 2 and (edges[-1] - edges[-2]) < float(bin_s) * (1.0 - 1e-9):
        return edges[:-1]
    return edges


try:
    from numba import njit as _njit
except ImportError:  # pragma: no cover - optional acceleration
    _njit = None


if _njit is not None:

    @_njit(cache=True)
    def _merged_window_length_numba(times: np.ndarray, dt: float, start: float, stop: float) -> float:
        n = times.size
        if n == 0 or stop <= start:
            return 0.0
        total = 0.0
        has_cur = False
        cur_l = start
        cur_r = start
        for i in range(n):
            nxt_l = times[i] - dt
            nxt_r = times[i] + dt
            if nxt_r <= start or nxt_l >= stop:
                continue
            if nxt_l < start:
                nxt_l = start
            if nxt_r > stop:
                nxt_r = stop
            if not has_cur:
                cur_l = nxt_l
                cur_r = nxt_r
                has_cur = True
            elif nxt_l <= cur_r:
                if nxt_r > cur_r:
                    cur_r = nxt_r
            else:
                total += cur_r - cur_l
                cur_l = nxt_l
                cur_r = nxt_r
        return total + (cur_r - cur_l) if has_cur else 0.0

    @_njit(cache=True)
    def _count_close_numba(source: np.ndarray, target: np.ndarray, dt: float) -> int:
        na = source.size
        nb = target.size
        if na == 0 or nb == 0:
            return 0
        count = 0
        j = 0
        for i in range(na):
            t = source[i]
            # Inclusive endpoints: allow rounding of two absolute timestamps
            # and their difference, never a scientifically meaningful extra lag.
            limit = dt + 4.0 * np.finfo(np.float64).eps * max(1.0, abs(t), abs(dt))
            while j < nb and t - target[j] > limit:
                j += 1
            if j < nb and target[j] - t <= limit:
                count += 1
        return count

else:  # pragma: no cover
    _merged_window_length_numba = None
    _count_close_numba = None


def _merged_window_length(times: np.ndarray, dt: float, start: float, stop: float) -> float:
    if len(times) == 0 or stop <= start:
        return 0.0
    if _merged_window_length_numba is not None:
        arr = np.ascontiguousarray(times, dtype=np.float64)
        if arr.size > 1 and np.any(arr[1:] < arr[:-1]):
            arr = np.sort(arr)
        return float(_merged_window_length_numba(arr, float(dt), float(start), float(stop)))
    left = np.clip(times - dt, start, stop)
    right = np.clip(times + dt, start, stop)
    valid = right > left
    if not np.any(valid):
        return 0.0
    left, right = left[valid], right[valid]
    order = np.argsort(left)
    left, right = left[order], right[order]
    total = 0.0
    current_left, current_right = left[0], right[0]
    for next_left, next_right in zip(left[1:], right[1:], strict=True):
        if next_left <= current_right:
            current_right = max(current_right, next_right)
        else:
            total += current_right - current_left
            current_left, current_right = next_left, next_right
    return total + current_right - current_left


def _proportion_close(source: np.ndarray, target: np.ndarray, dt: float) -> float:
    if len(source) == 0 or len(target) == 0:
        return 0.0
    if _count_close_numba is not None:
        a = np.ascontiguousarray(source, dtype=np.float64)
        b = np.ascontiguousarray(target, dtype=np.float64)
        if a.size > 1 and np.any(a[1:] < a[:-1]):
            a = np.sort(a)
        if b.size > 1 and np.any(b[1:] < b[:-1]):
            b = np.sort(b)
        return float(_count_close_numba(a, b, float(dt)) / a.size)
    t_sorted = np.sort(target) if len(target) > 1 and np.any(target[1:] < target[:-1]) else target
    indices = np.searchsorted(t_sorted, source)
    left = np.full(len(source), np.inf)
    right = np.full(len(source), np.inf)
    has_left = indices > 0
    has_right = indices < len(t_sorted)
    left[has_left] = np.abs(source[has_left] - t_sorted[indices[has_left] - 1])
    right[has_right] = np.abs(source[has_right] - t_sorted[indices[has_right]])
    limit = dt + 4.0 * np.finfo(np.float64).eps * np.maximum(max(1.0, abs(dt)), np.abs(source))
    return float(np.mean(np.minimum(left, right) <= limit))


def sttc(
    spikes_a: np.ndarray,
    spikes_b: np.ndarray,
    dt: float,
    start: float,
    stop: float,
) -> float:
    """Spike Time Tiling Coefficient for one uninterrupted valid interval."""
    return sttc_intervals(spikes_a, spikes_b, dt, [(start, stop)])


def sttc_intervals(
    spikes_a: np.ndarray,
    spikes_b: np.ndarray,
    dt: float,
    valid_intervals: list[tuple[float, float]],
) -> float:
    """Mask-aware STTC over one or more disjoint valid intervals."""
    spikes_a = np.sort(np.asarray(spikes_a, dtype=float))
    spikes_b = np.sort(np.asarray(spikes_b, dtype=float))
    duration = total_interval_duration(valid_intervals)
    if len(spikes_a) == 0 or len(spikes_b) == 0 or duration <= 0:
        return np.nan
    ta_length = 0.0
    tb_length = 0.0
    close_a = 0.0
    close_b = 0.0
    count_a = 0
    count_b = 0
    for start, stop in valid_intervals:
        interval_a = spikes_a[(spikes_a >= start) & (spikes_a < stop)]
        interval_b = spikes_b[(spikes_b >= start) & (spikes_b < stop)]
        ta_length += _merged_window_length(interval_a, dt, start, stop)
        tb_length += _merged_window_length(interval_b, dt, start, stop)
        close_a += _proportion_close(interval_a, interval_b, dt) * len(interval_a)
        close_b += _proportion_close(interval_b, interval_a, dt) * len(interval_b)
        count_a += len(interval_a)
        count_b += len(interval_b)
    if count_a == 0 or count_b == 0:
        return np.nan
    ta = ta_length / duration
    tb = tb_length / duration
    pa = close_a / count_a
    pb = close_b / count_b
    denom_a = 1 - pa * tb
    denom_b = 1 - pb * ta
    term_a = 1.0 if np.isclose(denom_a, 0.0) else (pa - tb) / denom_a
    term_b = 1.0 if np.isclose(denom_b, 0.0) else (pb - ta) / denom_b
    return float(0.5 * (term_a + term_b))


def _prepare_sttc_node(
    spikes: np.ndarray,
    dt: float,
    valid_intervals: list[tuple[float, float]],
    duration: float,
) -> tuple[list[np.ndarray], float, int]:
    """Cache interval slices and tiled-time proportion for one node."""
    spikes = np.sort(np.asarray(spikes, dtype=float))
    by_interval = [spikes[(spikes >= start) & (spikes < stop)] for start, stop in valid_intervals]
    tiled_length = sum(
        _merged_window_length(interval_spikes, dt, start, stop)
        for interval_spikes, (start, stop) in zip(by_interval, valid_intervals, strict=True)
    )
    count = sum(len(interval_spikes) for interval_spikes in by_interval)
    return by_interval, tiled_length / duration, count


def _sttc_prepared_pair(
    prepared_a: tuple[list[np.ndarray], float, int],
    prepared_b: tuple[list[np.ndarray], float, int],
    dt: float,
) -> float:
    intervals_a, ta, count_a = prepared_a
    intervals_b, tb, count_b = prepared_b
    if count_a == 0 or count_b == 0:
        return np.nan
    close_a = 0.0
    close_b = 0.0
    for spikes_a, spikes_b in zip(intervals_a, intervals_b, strict=True):
        close_a += _proportion_close(spikes_a, spikes_b, dt) * len(spikes_a)
        close_b += _proportion_close(spikes_b, spikes_a, dt) * len(spikes_b)
    pa = close_a / count_a
    pb = close_b / count_b
    denom_a = 1 - pa * tb
    denom_b = 1 - pb * ta
    term_a = 1.0 if np.isclose(denom_a, 0.0) else (pa - tb) / denom_a
    term_b = 1.0 if np.isclose(denom_b, 0.0) else (pb - ta) / denom_b
    return float(0.5 * (term_a + term_b))


def _clip_events_to_duration(events: pd.DataFrame, spikes: pd.DataFrame) -> pd.DataFrame:
    """Clip declared event bounds to [0, sorting_duration_s] when spikes carry it."""
    if events.empty or spikes.empty or "sorting_duration_s" not in spikes.columns:
        return events
    clipped = events.copy()
    dur_by_rec: dict[str, float] = {}
    for rid, grp in spikes.groupby("recording_id", observed=True):
        vals = pd.to_numeric(grp["sorting_duration_s"], errors="coerce").dropna()
        if not vals.empty and float(vals.max()) > 0:
            dur_by_rec[str(rid)] = float(vals.max())
    if not dur_by_rec:
        return clipped
    starts = clipped["start_s"].to_numpy(float).copy()
    stops = clipped["stop_s"].to_numpy(float).copy()
    for idx, rid in enumerate(clipped["recording_id"].astype(str)):
        dur = dur_by_rec.get(rid)
        if dur is not None:
            starts[idx] = min(max(starts[idx], 0.0), dur)
            stops[idx] = min(max(stops[idx], starts[idx]), dur)
    clipped["start_s"] = starts
    clipped["stop_s"] = stops
    return clipped


def compute_sttc_edges(
    spikes: pd.DataFrame,
    events: pd.DataFrame,
    config: dict[str, Any],
    node_column: str = "unit_id",
    bad_intervals: pd.DataFrame | None = None,
    pulses: pd.DataFrame | None = None,
    unit_channels: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    events = _clip_events_to_duration(events, spikes)
    dt = float(config["sttc_dt_s"])
    min_spikes_event = (
        int(config["sttc_min_spikes_per_event"])
        if "sttc_min_spikes_per_event" in config
        else int(config["sttc_min_spikes"])
    )
    min_spikes_total = (
        int(config["sttc_min_spikes_total"])
        if "sttc_min_spikes_total" in config
        else int(config["sttc_min_spikes"])
    )
    node_scope = str(config.get("sttc_node_scope", "event"))
    if node_scope not in {"event", "recording"}:
        raise ValueError("network.sttc_node_scope must be 'event' or 'recording'")
    max_pairs = int(config.get("max_pairs", 1_000_000))
    edge_columns = [
        "recording_id",
        "event_id",
        "condition",
        "node_type",
        "source",
        "target",
        "metric",
        "value",
        "dt_s",
        "valid_duration_s",
        "source_n_spikes",
        "target_n_spikes",
        "estimable",
        "node_universe_scope",
        "n_nodes_universe",
    ]
    rows: list[dict[str, Any]] = []
    recording_nodes: dict[str, list[str]] = {}
    spikes = spikes.copy()
    events = events.copy()
    if "recording_id" in spikes.columns:
        spikes["recording_id"] = normalize_id_series(spikes["recording_id"])
    if "recording_id" in events.columns:
        events["recording_id"] = normalize_id_series(events["recording_id"])
    if "event_id" in events.columns:
        events["event_id"] = normalize_id_series(events["event_id"])
    if node_column in spikes.columns:
        spikes[node_column] = normalize_id_series(spikes[node_column])
    if "channel_is_good" in spikes.columns:
        spikes = spikes.loc[spikes["channel_is_good"].fillna(False).astype(bool)]
    if node_scope == "recording":
        usable = (
            spikes.loc[spikes["time_is_good"]].copy()
            if "time_is_good" in spikes.columns
            else spikes.copy()
        )
        for recording_id, recording_events in events.groupby("recording_id", observed=True):
            rec_key = normalize_id_str(recording_id)
            within_recording = usable.loc[usable["recording_id"] == rec_key]
            if not recording_events.empty:
                event_mask = np.zeros(len(within_recording), dtype=bool)
                times = within_recording["time_s"].to_numpy(float)
                for event in recording_events.itertuples(index=False):
                    event_mask |= (times >= event.start_s) & (times < event.stop_s)
                within_recording = within_recording.loc[event_mask]
            counts = within_recording.groupby(node_column, observed=True).size()
            recording_nodes[rec_key] = sorted(
                str(node) for node in counts[counts >= min_spikes_total].index
            )
    norm_unit_ch: dict[str, str] | None = (
        {normalize_id_str(k): normalize_id_str(v) for k, v in unit_channels.items()}
        if unit_channels is not None
        else None
    )
    norm_rec_unit_ch: dict[tuple[str, str], str] | None = None
    if norm_unit_ch is None:
        for ch_col in ("extremum_channel_id", "main_channel_id", "channel_id"):
            if ch_col in spikes.columns and ch_col != node_column and not spikes.empty:
                if "recording_id" in spikes.columns:
                    pairs_ch = (
                        spikes[["recording_id", node_column, ch_col]]
                        .dropna()
                        .drop_duplicates(subset=["recording_id", node_column])
                    )
                    if not pairs_ch.empty:
                        norm_rec_unit_ch = {
                            (normalize_id_str(r), normalize_id_str(u)): normalize_id_str(c)
                            for r, u, c in zip(
                                pairs_ch["recording_id"], pairs_ch[node_column], pairs_ch[ch_col]
                            )
                        }
                        break
                else:
                    pairs_ch = spikes[[node_column, ch_col]].dropna().drop_duplicates(subset=[node_column])
                    if not pairs_ch.empty:
                        norm_unit_ch = {
                            normalize_id_str(u): normalize_id_str(c)
                            for u, c in zip(pairs_ch[node_column], pairs_ch[ch_col])
                        }
                        break
        if (
            norm_unit_ch is None
            and norm_rec_unit_ch is None
            and node_column == "channel_id"
            and "channel_id" in spikes.columns
            and not spikes.empty
        ):
            norm_unit_ch = {
                normalize_id_str(c): normalize_id_str(c)
                for c in spikes["channel_id"].dropna().unique()
            }
    has_local_masks = bool(
        (norm_unit_ch is not None or norm_rec_unit_ch is not None)
        and bad_intervals is not None
        and not bad_intervals.empty
        and "channel_id" in bad_intervals.columns
        and bad_intervals["channel_id"].notna().any()
    )
    for event in events.itertuples(index=False):
        rec_id_str = normalize_id_str(event.recording_id)
        shared_only_bad = (
            _recording_bad_with_pulses(bad_intervals, pulses, rec_id_str, channel_ids=())
            if has_local_masks
            else _recording_bad_with_pulses(bad_intervals, pulses, rec_id_str)
        )
        valid_intervals = subtract_bad_intervals(event.start_s, event.stop_s, shared_only_bad)
        valid_duration = total_interval_duration(valid_intervals)
        within = spikes.loc[
            (spikes["recording_id"] == rec_id_str)
            & (spikes["time_s"] >= event.start_s)
            & (spikes["time_s"] < event.stop_s)
        ]
        if "time_is_good" in within.columns:
            within = within.loc[within["time_is_good"]]
        observed = {
            str(node): group["time_s"].to_numpy(float)
            for node, group in within.groupby(node_column, observed=True)
        }
        if node_scope == "event":
            nodes = sorted(
                node for node, times in observed.items() if len(times) >= min_spikes_event
            )
        else:
            nodes = recording_nodes.get(rec_id_str, [])
        grouped = {node: observed.get(node, np.array([], dtype=float)) for node in nodes}
        pairs = len(grouped) * (len(grouped) - 1) // 2
        if pairs > max_pairs:
            raise ValueError(
                f"Event {event.event_id} has {pairs} node pairs, exceeding network.max_pairs={max_pairs}"
            )
        affected_local_chs: set[str] = set()
        if has_local_masks and bad_intervals is not None:
            loc_b = bad_intervals.dropna(subset=["channel_id"])
            if "recording_id" in loc_b.columns:
                loc_b = loc_b.loc[normalize_id_series(loc_b["recording_id"]) == rec_id_str]
            affected_local_chs = set(normalize_id_series(loc_b["channel_id"]))
        prepared = (
            {
                node: _prepare_sttc_node(times, dt, valid_intervals, valid_duration)
                for node, times in grouped.items()
            }
            if valid_duration > 0
            else {}
        )
        _pair_iv_cache: dict[tuple[str, ...], tuple[list[tuple[float, float]], float]] = {}
        for node_a, node_b in combinations(sorted(grouped), 2):
            pair_chs: tuple[str, ...] = ()
            if has_local_masks and (norm_rec_unit_ch is not None or norm_unit_ch is not None):
                if norm_rec_unit_ch is not None:
                    ch_a = norm_rec_unit_ch.get((rec_id_str, normalize_id_str(node_a)))
                    ch_b = norm_rec_unit_ch.get((rec_id_str, normalize_id_str(node_b)))
                else:
                    assert norm_unit_ch is not None
                    ch_a = norm_unit_ch.get(normalize_id_str(node_a))
                    ch_b = norm_unit_ch.get(normalize_id_str(node_b))
                pair_chs = tuple(
                    sorted({c for c in (ch_a, ch_b) if c is not None and c in affected_local_chs})
                )
            if pair_chs:
                if pair_chs not in _pair_iv_cache:
                    p_bad = _recording_bad_with_pulses(
                        bad_intervals, pulses, rec_id_str, channel_ids=pair_chs
                    )
                    p_ivs = subtract_bad_intervals(event.start_s, event.stop_s, p_bad)
                    _pair_iv_cache[pair_chs] = (p_ivs, total_interval_duration(p_ivs))
                p_ivs, pair_valid_dur = _pair_iv_cache[pair_chs]
                if pair_valid_dur > 0:
                    pa = _prepare_sttc_node(grouped[node_a], dt, p_ivs, pair_valid_dur)
                    pb = _prepare_sttc_node(grouped[node_b], dt, p_ivs, pair_valid_dur)
                    n_clean_a, n_clean_b = int(pa[2]), int(pb[2])
                    estimable = n_clean_a >= min_spikes_event and n_clean_b >= min_spikes_event
                    value = _sttc_prepared_pair(pa, pb, dt) if estimable else np.nan
                else:
                    n_clean_a = n_clean_b = 0
                    estimable = False
                    value = np.nan
            else:
                pair_valid_dur = valid_duration
                n_clean_a = int(prepared[node_a][2]) if node_a in prepared else 0
                n_clean_b = int(prepared[node_b][2]) if node_b in prepared else 0
                estimable = (
                    pair_valid_dur > 0
                    and n_clean_a >= min_spikes_event
                    and n_clean_b >= min_spikes_event
                )
                value = (
                    _sttc_prepared_pair(prepared[node_a], prepared[node_b], dt)
                    if estimable
                    else np.nan
                )
            rows.append(
                {
                    "recording_id": event.recording_id,
                    "event_id": event.event_id,
                    "condition": event.condition,
                    "node_type": "sorted_unit" if node_column == "unit_id" else "electrode_mua",
                    "source": node_a,
                    "target": node_b,
                    "metric": "sttc",
                    "value": value,
                    "dt_s": dt,
                    "valid_duration_s": pair_valid_dur,
                    "source_n_spikes": n_clean_a,
                    "target_n_spikes": n_clean_b,
                    "estimable": bool(estimable and np.isfinite(value)),
                    "node_universe_scope": node_scope,
                    "n_nodes_universe": len(nodes),
                }
            )
    # Preserve a stable output schema when no event yields two eligible nodes.
    # The empty edge table is still a valid result and is consumed by
    # summarize_network's groupby on recording_id/event_id/condition.
    return pd.DataFrame.from_records(rows, columns=edge_columns)


def detect_network_bursts(
    spikes: pd.DataFrame,
    events: pd.DataFrame,
    config: dict[str, Any],
    node_column: str = "unit_id",
    bad_intervals: pd.DataFrame | None = None,
    pulses: pd.DataFrame | None = None,
) -> pd.DataFrame:
    events = _clip_events_to_duration(events, spikes)
    burst_columns = [
        "recording_id",
        "event_id",
        "condition",
        "burst_id",
        "node_type",
        "start_s",
        "stop_s",
        "duration_s",
        "n_spikes",
        "n_participants",
        "peak_bin_count",
        "threshold_bin_count",
        "threshold_scope",
        "threshold_reference",
    ]
    bin_s = float(config["bin_s"])
    threshold_mad = float(config["burst_threshold_mad"])
    min_duration = float(config["burst_min_duration_s"])
    merge_gap = float(config["burst_merge_gap_s"])
    min_participants = int(config["burst_min_participants"])
    threshold_scope = str(config.get("burst_threshold_scope", "event"))
    if threshold_scope not in {"event", "recording"}:
        raise ValueError("network.burst_threshold_scope must be 'event' or 'recording'")
    burst_spread_mode = str(config.get("burst_spread_mode", "mad")).strip().lower()
    if burst_spread_mode not in {"mad", "continuous_mad"}:
        raise ValueError("network.burst_spread_mode must be 'mad' or 'continuous_mad'")

    def _burst_threshold_from_counts(counts_arr: np.ndarray) -> float:
        center_v = float(np.median(counts_arr))
        if burst_spread_mode == "continuous_mad":
            spread_v = float(1.253314 * np.mean(np.abs(counts_arr - center_v)))
            return center_v + threshold_mad * max(spread_v, 1.0)
        mad_v = float(1.4826 * np.median(np.abs(counts_arr - center_v)))
        return center_v + threshold_mad * max(mad_v, 1.0)
    if "channel_is_good" in spikes.columns:
        spikes = spikes.loc[spikes["channel_is_good"].fillna(False).astype(bool)]
    reference_phases = {str(item) for item in config.get("burst_reference_phases", [])}
    spikes = spikes.copy()
    events = events.copy()
    if "recording_id" in spikes.columns:
        spikes["recording_id"] = normalize_id_series(spikes["recording_id"])
    if "recording_id" in events.columns:
        events["recording_id"] = normalize_id_series(events["recording_id"])
    if "event_id" in events.columns:
        events["event_id"] = normalize_id_series(events["event_id"])
    if "phase" in events.columns:
        events["phase"] = events["phase"].astype(str)
    micro_thresh_s = min(bin_s, merge_gap, 0.025)

    def _bin_event_clean_counts(
        ev_start: float,
        ev_stop: float,
        ev_spikes: pd.DataFrame,
        macro_bad: pd.DataFrame,
        micro_bad: pd.DataFrame,
    ) -> tuple[list[tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]], list[np.ndarray], float]:
        macro_ivs = subtract_bad_intervals(ev_start, ev_stop, macro_bad)
        micro_starts = (
            micro_bad["start_s"].to_numpy(float) if not micro_bad.empty else np.empty(0, dtype=float)
        )
        micro_stops = (
            micro_bad["stop_s"].to_numpy(float) if not micro_bad.empty else np.empty(0, dtype=float)
        )
        interval_bins_out: list[tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]] = []
        count_parts_out: list[np.ndarray] = []
        analyzed_dur_s = 0.0
        for valid_start, valid_stop in macro_ivs:
            edges = _drop_partial_trailing_bin(
                _time_bin_edges(valid_start, valid_stop, bin_s), bin_s
            )
            if len(edges) < 2:
                continue
            within = ev_spikes.loc[
                (ev_spikes["time_s"] >= valid_start)
                # np.histogram closes its final bin. Exclude spikes exactly
                # at the start of a discarded partial bin before counting.
                & (ev_spikes["time_s"] < edges[-1])
            ]
            times_arr = within["time_s"].to_numpy(float)
            if len(micro_starts):
                clean_sub = subtract_bad_intervals(valid_start, valid_stop, micro_bad)
                if clean_sub and len(times_arr):
                    from .intervals import mask_times_to_intervals as _mti

                    keep_sp = _mti(times_arr, clean_sub)
                    within = within.loc[keep_sp]
                    times_arr = times_arr[keep_sp]
            raw_counts, edges = np.histogram(times_arr, bins=edges)
            bin_lefts = edges[:-1]
            bin_rights = edges[1:]
            exposures = bin_rights - bin_lefts
            if len(micro_starts):
                overlap = np.maximum(
                    0.0,
                    np.minimum(bin_rights[:, None], micro_stops[None, :])
                    - np.maximum(bin_lefts[:, None], micro_starts[None, :]),
                ).sum(axis=1)
                exposures = np.maximum(0.0, exposures - overlap)
            usable_bin = exposures >= (0.5 * bin_s - 1e-12)
            if not np.any(usable_bin):
                continue
            eff_counts = np.where(
                usable_bin,
                raw_counts.astype(float) * (bin_s / np.maximum(exposures, 1e-12)),
                0.0,
            )
            analyzed_dur_s += float(np.sum(exposures[usable_bin]))
            count_parts_out.append(eff_counts[usable_bin])
            if not within.empty:
                interval_bins_out.append((within, eff_counts, edges, usable_bin))
        return interval_bins_out, count_parts_out, analyzed_dur_s

    fixed_thresholds: dict[str, tuple[float, str]] = {}
    if threshold_scope == "recording":
        _forbidden_pref = (
            "drug_",
            "treatment_",
            "washout_",
            "recovery_",
            "challenge_",
            "blocker_",
            "high_k",
            "kcl_",
        )

        def _collect_ref_counts(
            ev_frame: pd.DataFrame,
            rec_sp: pd.DataFrame,
            macro_bad: pd.DataFrame,
            micro_bad: pd.DataFrame,
        ) -> list[np.ndarray]:
            counts_out: list[np.ndarray] = []
            for event in ev_frame.itertuples(index=False):
                _, c_parts, _ = _bin_event_clean_counts(
                    float(event.start_s),
                    float(event.stop_s),
                    rec_sp,
                    macro_bad,
                    micro_bad,
                )
                counts_out.extend(c_parts)
            return counts_out

        for recording_id, recording_events in events.groupby("recording_id", observed=True):
            rec_key = normalize_id_str(recording_id)
            recording_spikes = spikes.loc[spikes["recording_id"] == rec_key]
            if "time_is_good" in recording_spikes.columns:
                recording_spikes = recording_spikes.loc[recording_spikes["time_is_good"]]
            macro_bad, micro_bad = _split_macro_and_micro_bad(
                bad_intervals, pulses, rec_key, micro_threshold_s=micro_thresh_s
            )
            if reference_phases:
                # Never fall back to all events (drug phases included): a silent
                # fallback calibrates one recording's threshold on a different
                # reference than its peers, biasing between-recording contrasts.
                if "phase" not in recording_events.columns:
                    raise ValueError(
                        "network.burst_reference_phases is configured but the events table "
                        "has no 'phase' column"
                    )
                norm_ref_phases = {str(p) for p in reference_phases}
                reference_events = recording_events.loc[
                    recording_events["phase"].astype(str).isin(norm_ref_phases)
                ]
                if reference_events.empty:
                    available = sorted(
                        {str(item) for item in recording_events["phase"].dropna().unique()}
                    )
                    raise ValueError(
                        f"recording {rec_key}: none of the configured "
                        f"burst_reference_phases {sorted(reference_phases)} are present; "
                        f"phases found: {available}"
                    )
                reference_counts = _collect_ref_counts(reference_events, recording_spikes, macro_bad, micro_bad)
                source = f"phases:{','.join(sorted(reference_phases))}"
            else:
                # Auto-anchor on verified baseline events whenever present so post-drug
                # or High-K+ challenge activity never leaks into baseline burst thresholds.
                base_mask = pd.Series(False, index=recording_events.index, dtype=bool)
                if "role" in recording_events.columns:
                    base_mask = recording_events["role"].astype(str).str.strip().str.lower().eq("baseline")
                if not base_mask.any() and "phase" in recording_events.columns:
                    base_mask = recording_events["phase"].astype(str).str.strip().str.lower().str.startswith("baseline")
                if base_mask.any():
                    ph_l = (
                        recording_events["phase"].astype(str).str.strip().str.lower()
                        if "phase" in recording_events.columns
                        else pd.Series("", index=recording_events.index)
                    )
                    cd_l = (
                        recording_events["condition"].astype(str).str.strip().str.lower()
                        if "condition" in recording_events.columns
                        else pd.Series("", index=recording_events.index)
                    )
                    clean_base = base_mask & ~ph_l.str.startswith(_forbidden_pref) & ~cd_l.str.startswith(_forbidden_pref)
                    base_events = recording_events.loc[clean_base]
                else:
                    base_events = recording_events.iloc[0:0]
                reference_counts = (
                    _collect_ref_counts(base_events, recording_spikes, macro_bad, micro_bad)
                    if not base_events.empty
                    else []
                )
                if reference_counts:
                    source = "auto_baseline_events"
                else:
                    reference_counts = _collect_ref_counts(recording_events, recording_spikes, macro_bad, micro_bad)
                    source = "all_recording_events"
            if not reference_counts:
                raise ValueError(
                    f"recording {rec_key}: burst threshold reference has no usable bins "
                    "(all reference events are shorter than one bin or fully masked)"
                )
            pooled = np.concatenate(reference_counts)
            fixed_thresholds[rec_key] = (
                _burst_threshold_from_counts(pooled),
                source,
            )

    rows: list[dict[str, Any]] = []
    analyzed_duration_by_event: dict[str, dict[str, float]] = {}
    burst_index = 0
    for event in events.itertuples(index=False):
        rec_key = normalize_id_str(event.recording_id)
        ev_key = normalize_id_str(event.event_id)
        macro_bad, micro_bad = _split_macro_and_micro_bad(
            bad_intervals, pulses, rec_key, micro_threshold_s=micro_thresh_s
        )
        event_spikes_all = spikes.loc[
            (spikes["recording_id"] == rec_key)
            & (spikes["time_s"] >= event.start_s)
            & (spikes["time_s"] < event.stop_s)
        ]
        if "time_is_good" in event_spikes_all.columns:
            event_spikes_all = event_spikes_all.loc[event_spikes_all["time_is_good"]]
        interval_bins, event_count_parts, ev_analyzed_s = _bin_event_clean_counts(
            float(event.start_s),
            float(event.stop_s),
            event_spikes_all,
            macro_bad,
            micro_bad,
        )
        analyzed_duration_by_event.setdefault(rec_key, {})[ev_key] = float(ev_analyzed_s)
        if not interval_bins:
            continue
        if threshold_scope == "recording":
            threshold, threshold_reference = fixed_thresholds[rec_key]
        else:
            pooled_ev = np.concatenate(event_count_parts)
            threshold = _burst_threshold_from_counts(pooled_ev)
            threshold_reference = f"event:{ev_key}"
        # Collect and merge active bins strictly within each clean sub-interval so
        # disjoint activity is never merged across macro_bad gaps and burst counts use
        # already mask-filtered spikes.
        for within_sub, counts, edges, usable_bin in interval_bins:
            active = np.flatnonzero(usable_bin & (counts >= threshold))
            if active.size == 0:
                continue
            active_spans: list[tuple[float, float, float]] = [
                (float(edges[idx_b]), float(edges[idx_b + 1]), float(counts[idx_b]))
                for idx_b in active
            ]
            active_spans.sort(key=lambda item: item[0])
            merged_runs: list[list[tuple[float, float, float]]] = [[active_spans[0]]]
            for span in active_spans[1:]:
                if span[0] - merged_runs[-1][-1][1] <= merge_gap + 1e-12:
                    merged_runs[-1].append(span)
                else:
                    merged_runs.append([span])
            for run in merged_runs:
                start_s = float(run[0][0])
                stop_s = float(run[-1][1])
                if stop_s - start_s < min_duration - 1e-12:
                    continue
                burst_spikes = within_sub.loc[
                    (within_sub["time_s"] >= start_s) & (within_sub["time_s"] < stop_s)
                ]
                participants = int(burst_spikes[node_column].nunique())
                if participants < min_participants:
                    continue
                burst_index += 1
                rows.append(
                    {
                        "recording_id": rec_key,
                        "event_id": ev_key,
                        "condition": event.condition,
                        "burst_id": f"network_burst_{burst_index:06d}",
                        "node_type": "sorted_unit" if node_column == "unit_id" else "electrode_mua",
                        "start_s": start_s,
                        "stop_s": stop_s,
                        "duration_s": stop_s - start_s,
                        "n_spikes": int(len(burst_spikes)),
                        "n_participants": participants,
                        "peak_bin_count": int(round(max(item[2] for item in run))),
                        "threshold_bin_count": threshold,
                        "threshold_scope": threshold_scope,
                        "threshold_reference": threshold_reference,
                    }
                )
    # Preserve a stable output schema when no burst passes the thresholds.  The
    # empty table is still a valid result and is consumed by network summaries.
    out_df = pd.DataFrame.from_records(rows, columns=burst_columns)
    out_df.attrs["analyzed_duration_by_event"] = analyzed_duration_by_event
    return out_df


def summarize_network(
    edges: pd.DataFrame,
    bursts: pd.DataFrame,
    descriptive_threshold: float,
    events: pd.DataFrame | None = None,
    bad_intervals: pd.DataFrame | None = None,
    pulses: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create descriptive graph summaries without treating a fixed cutoff as significance.

    ``bad_intervals`` lets events with zero eligible STTC pairs (no edge rows)
    still report a mask-aware ``valid_duration_s`` computed from the event
    window minus bad intervals — otherwise ``network_bursts_per_min`` would be
    NaN exactly when bursts exist but no pairs do.
    """
    import networkx as nx

    if not {"recording_id", "event_id"}.issubset(bursts.columns):
        bursts = pd.DataFrame(
            columns=["recording_id", "event_id", "duration_s", "n_participants"]
        )
    summary_rows: list[dict[str, Any]] = []
    node_tables: list[pd.DataFrame] = []
    group_columns = ["recording_id", "event_id", "condition"]
    if not set(group_columns).issubset(edges.columns):
        # A column-less empty edge table (no event produced two eligible nodes)
        # must not crash the summary: normalize it to the expected schema so the
        # groupby below simply yields no groups and the per-event fallback
        # emits NaN network metrics instead.
        edges = pd.DataFrame(
            columns=group_columns + ["source", "target", "value", "valid_duration_s"]
        )
    for keys, group in edges.groupby(group_columns, observed=True, sort=False):
        recording_id, event_id, condition = keys
        all_pairs = group.copy()
        nodes = sorted(set(all_pairs["source"]).union(all_pairs["target"]))
        group = all_pairs.loc[np.isfinite(all_pairs["value"])].copy()
        graph = nx.Graph()
        graph.add_nodes_from(nodes)
        retained = group.loc[group["value"] >= descriptive_threshold]
        graph.add_weighted_edges_from(
            retained[["source", "target", "value"]].itertuples(index=False, name=None)
        )

        long_edges = pd.concat(
            [
                group[["source", "value"]].rename(columns={"source": "unit_id"}),
                group[["target", "value"]].rename(columns={"target": "unit_id"}),
            ],
            ignore_index=True,
        )
        if long_edges.empty:
            node_metrics = pd.DataFrame(index=pd.Index(nodes, name="unit_id"))
            for column in ("mean_incident_sttc", "positive_strength", "max_incident_sttc"):
                node_metrics[column] = np.nan
        else:
            long_edges["positive_value"] = long_edges["value"].clip(lower=0.0)
            node_metrics = long_edges.groupby("unit_id", observed=True).agg(
                mean_incident_sttc=("value", "mean"),
                positive_strength=("positive_value", "sum"),
                max_incident_sttc=("value", "max"),
            )
        node_metrics = node_metrics.reindex(nodes)
        has_estimable_pairs = len(group) > 0
        if has_estimable_pairs:
            node_metrics["degree_at_descriptive_threshold"] = pd.Series(dict(graph.degree())).reindex(nodes)
        else:
            node_metrics["degree_at_descriptive_threshold"] = np.nan
        node_metrics["recording_id"] = recording_id
        node_metrics["event_id"] = event_id
        node_metrics["condition"] = condition
        node_metrics["descriptive_threshold"] = descriptive_threshold
        node_tables.append(node_metrics.reset_index())

        burst_group = bursts.loc[
            (normalize_id_series(bursts["recording_id"]) == normalize_id_str(recording_id))
            & (normalize_id_series(bursts["event_id"]) == normalize_id_str(event_id))
        ]
        ev_lookup_key = (normalize_id_str(recording_id), normalize_id_str(event_id))
        burst_analyzed_map = bursts.attrs.get("analyzed_duration_by_event") or {}
        if events is not None and not events.empty:
            ev_match = events.loc[
                (normalize_id_series(events["recording_id"]) == ev_lookup_key[0])
                & (normalize_id_series(events["event_id"]) == ev_lookup_key[1])
            ]
        else:
            ev_match = pd.DataFrame()
        if not ev_match.empty:
            ev_row_0 = ev_match.iloc[0]
            valid_duration_s = total_interval_duration(
                subtract_bad_intervals(
                    float(ev_row_0["start_s"]),
                    float(ev_row_0["stop_s"]),
                    _recording_bad_with_pulses(bad_intervals, pulses, ev_lookup_key[0], channel_ids=()),
                )
            )
            has_any_local_mask = bool(
                bad_intervals is not None
                and not bad_intervals.empty
                and "channel_id" in bad_intervals.columns
                and bad_intervals["channel_id"].notna().any()
            )
            if (
                not has_any_local_mask
                and len(all_pairs)
                and "valid_duration_s" in all_pairs.columns
            ):
                edge_max_vd = float(pd.to_numeric(all_pairs["valid_duration_s"], errors="coerce").max())
                if np.isfinite(edge_max_vd) and edge_max_vd < valid_duration_s - 1e-6:
                    valid_duration_s = edge_max_vd
        elif len(all_pairs):
            valid_duration_s = float(all_pairs["valid_duration_s"].max())
        else:
            valid_duration_s = np.nan
        def _lookup_burst_dur(bmap: Any, r_k: str, e_k: str) -> float | None:
            if not isinstance(bmap, Mapping):
                return None
            if (r_k, e_k) in bmap:
                return float(bmap[(r_k, e_k)])
            rec_entry = bmap.get(r_k)
            if isinstance(rec_entry, Mapping) and e_k in rec_entry:
                return float(rec_entry[e_k])
            return None

        _bd = _lookup_burst_dur(burst_analyzed_map, ev_lookup_key[0], ev_lookup_key[1])
        burst_denom_s = _bd if _bd is not None else valid_duration_s
        components = list(nx.connected_components(graph))
        rate_var_warning = False
        if has_estimable_pairs and {"source_n_spikes", "target_n_spikes"}.issubset(group.columns):
            pair_min_n = np.minimum(
                pd.to_numeric(group["source_n_spikes"], errors="coerce").to_numpy(float),
                pd.to_numeric(group["target_n_spikes"], errors="coerce").to_numpy(float),
            )
            node_counts_series = pd.concat(
                [
                    group[["source", "source_n_spikes"]].rename(columns={"source": "node", "source_n_spikes": "n"}),
                    group[["target", "target_n_spikes"]].rename(columns={"target": "node", "target_n_spikes": "n"}),
                ],
                ignore_index=True,
            ).groupby("node", observed=True)["n"].first()
            nc_vals = pd.to_numeric(node_counts_series, errors="coerce").dropna().to_numpy(float)
            sparse_frac = float(np.mean(pair_min_n < 30.0)) if pair_min_n.size else 0.0
            ratio_spread = (
                float(np.max(nc_vals) / max(np.min(nc_vals), 1.0)) if nc_vals.size >= 2 else 1.0
            )
            rate_var_warning = bool(sparse_frac >= 0.25 or ratio_spread >= 20.0)
        summary_rows.append(
            {
                "recording_id": recording_id,
                "event_id": event_id,
                "condition": condition,
                "n_nodes": len(nodes),
                "n_all_pairs": len(all_pairs),
                "n_estimable_pairs": len(group),
                "estimable_pair_fraction": len(group) / len(all_pairs) if len(all_pairs) else np.nan,
                "mean_sttc": float(group["value"].mean()) if has_estimable_pairs else np.nan,
                "median_sttc": float(group["value"].median()) if has_estimable_pairs else np.nan,
                "sttc_q95": float(group["value"].quantile(0.95)) if has_estimable_pairs else np.nan,
                "sttc_q99": float(group["value"].quantile(0.99)) if has_estimable_pairs else np.nan,
                "sttc_rate_variance_warning": rate_var_warning,
                "descriptive_threshold": descriptive_threshold,
                "n_edges_at_descriptive_threshold": len(retained) if has_estimable_pairs else 0,
                "density_at_descriptive_threshold": float(nx.density(graph)) if has_estimable_pairs else np.nan,
                "n_connected_components": len(components) if has_estimable_pairs else np.nan,
                "largest_component_nodes": max((len(item) for item in components), default=0) if has_estimable_pairs else np.nan,
                "transitivity_at_descriptive_threshold": float(nx.transitivity(graph)) if has_estimable_pairs else np.nan,
                "valid_duration_s": valid_duration_s,
                "n_network_bursts": len(burst_group),
                "network_bursts_per_min": (
                    len(burst_group) / (burst_denom_s / 60.0)
                    if np.isfinite(burst_denom_s) and burst_denom_s > 0
                    else np.nan
                ),
                "median_burst_duration_s": (
                    float(burst_group["duration_s"].median()) if len(burst_group) else np.nan
                ),
                "median_burst_participants": (
                    float(burst_group["n_participants"].median()) if len(burst_group) else np.nan
                ),
            }
        )
    if events is not None and not events.empty:
        existing = {
            (normalize_id_str(row["recording_id"]), normalize_id_str(row["event_id"]))
            for row in summary_rows
        }
        burst_analyzed_map = bursts.attrs.get("analyzed_duration_by_event") or {}
        for event in events.itertuples(index=False):
            key = (normalize_id_str(event.recording_id), normalize_id_str(event.event_id))
            if key in existing:
                continue
            burst_group = bursts.loc[
                (normalize_id_series(bursts["recording_id"]) == key[0])
                & (normalize_id_series(bursts["event_id"]) == key[1])
            ]
            # Zero-pair events have no edge row to inherit a duration from, so
            # compute the mask-aware valid duration directly from the event
            # window; burst rates stay reported when bursts exist but no pairs.
            event_valid_duration_s = total_interval_duration(
                subtract_bad_intervals(
                    float(event.start_s),
                    float(event.stop_s),
                    _recording_bad_with_pulses(bad_intervals, pulses, key[0], channel_ids=()),
                )
            )
            _ev_bd = None
            if isinstance(burst_analyzed_map, Mapping):
                if key in burst_analyzed_map:
                    _ev_bd = float(burst_analyzed_map[key])
                elif isinstance(burst_analyzed_map.get(key[0]), Mapping) and key[1] in burst_analyzed_map[key[0]]:
                    _ev_bd = float(burst_analyzed_map[key[0]][key[1]])
            ev_burst_denom_s = _ev_bd if _ev_bd is not None else event_valid_duration_s
            summary_rows.append(
                {
                    "recording_id": key[0],
                    "event_id": key[1],
                    "condition": event.condition,
                    "n_nodes": 0,
                    "n_all_pairs": 0,
                    "n_estimable_pairs": 0,
                    "estimable_pair_fraction": np.nan,
                    "mean_sttc": np.nan,
                    "median_sttc": np.nan,
                    "sttc_q95": np.nan,
                    "sttc_q99": np.nan,
                    "sttc_rate_variance_warning": False,
                    "descriptive_threshold": descriptive_threshold,
                    "n_edges_at_descriptive_threshold": 0,
                    "density_at_descriptive_threshold": np.nan,
                    "n_connected_components": 0,
                    "largest_component_nodes": 0,
                    "transitivity_at_descriptive_threshold": np.nan,
                    "valid_duration_s": event_valid_duration_s,
                    "n_network_bursts": len(burst_group),
                    "network_bursts_per_min": (
                        len(burst_group) / (ev_burst_denom_s / 60.0)
                        if np.isfinite(ev_burst_denom_s) and ev_burst_denom_s > 0
                        else np.nan
                    ),
                    "median_burst_duration_s": (
                        float(burst_group["duration_s"].median())
                        if len(burst_group)
                        else np.nan
                    ),
                    "median_burst_participants": (
                        float(burst_group["n_participants"].median())
                        if len(burst_group)
                        else np.nan
                    ),
                }
            )
    summary_columns = [
        "recording_id",
        "event_id",
        "condition",
        "n_nodes",
        "n_all_pairs",
        "n_estimable_pairs",
        "estimable_pair_fraction",
        "mean_sttc",
        "median_sttc",
        "sttc_q95",
        "sttc_q99",
        "sttc_rate_variance_warning",
        "descriptive_threshold",
        "n_edges_at_descriptive_threshold",
        "density_at_descriptive_threshold",
        "n_connected_components",
        "largest_component_nodes",
        "transitivity_at_descriptive_threshold",
        "valid_duration_s",
        "n_network_bursts",
        "network_bursts_per_min",
        "median_burst_duration_s",
        "median_burst_participants",
    ]
    node_columns = [
        "unit_id",
        "mean_incident_sttc",
        "positive_strength",
        "max_incident_sttc",
        "degree_at_descriptive_threshold",
        "recording_id",
        "event_id",
        "condition",
        "descriptive_threshold",
    ]
    nodes = pd.concat(node_tables, ignore_index=True) if node_tables else pd.DataFrame(columns=node_columns)
    summary_df = pd.DataFrame(summary_rows) if summary_rows else pd.DataFrame(columns=summary_columns)
    return summary_df, nodes
