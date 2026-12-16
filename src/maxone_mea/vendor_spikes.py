from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .io import (
    _LegacyFrameClock, _legacy_maxone,
    _discover_maxwell_datastore, _open_h5_read, _stored_sample_indices,
    _validated_frame_runs, inspect_maxwell_h5, read_mapping, split_recording_paths,
)
from .intervals import (
    bad_for_recording,
    mask_times_to_intervals,
    normalize_id_series,
    normalize_id_str,
    pulse_blank_intervals,
    subtract_bad_intervals,
    total_interval_duration,
)


def _assign_conditions(times_s: np.ndarray, events: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Assign half-open windows without expanding a pandas index per detection."""
    conditions = np.empty(len(times_s), dtype=object)
    event_ids = np.empty(len(times_s), dtype=object)
    if events.empty or not len(times_s):
        conditions.fill("UNASSIGNED")
        event_ids.fill("UNASSIGNED")
        return conditions, event_ids
    events = events.sort_values("start_s").reset_index(drop=True)
    starts = events["start_s"].to_numpy(float)
    stops = events["stop_s"].to_numpy(float)
    # Share label objects across spikes. Index -1 denotes the final sentinel
    # for pre-window times, gaps, non-finite times and the last stop itself.
    labels = np.append(events["condition"].to_numpy(dtype=object), "UNASSIGNED")
    ids = np.append(events["event_id"].to_numpy(dtype=object), "UNASSIGNED")
    block_size = 250_000
    for offset in range(0, len(times_s), block_size):
        block = slice(offset, offset + block_size)
        t = times_s[block]
        index = np.searchsorted(starts, t, side="right") - 1
        index[~(t < stops[index])] = -1
        conditions[block] = labels[index]
        event_ids[block] = ids[index]
    return conditions, event_ids


def check_frame_drop_alignment(
    extra_frames: int,
    sampling_rate_hz: float,
    *,
    max_offset_s: float = 0.005,
) -> dict[str, Any]:
    """Quantify the vendor/stored timeline divergence caused by dropped frames.

    Vendor spikes are timed from wall-clock frame numbers while bad intervals,
    sorting, and LFP live on the stored-sample timeline. Dropped frames shift
    the two apart for the rest of the recording, so masks stop lining up with
    vendor detections: saturated time is counted as good and an equal amount of
    genuinely clean time is subtracted instead.
    """
    offset_s = float(max(0, int(extra_frames))) / float(sampling_rate_hz)
    return {
        "frame_drop_extra_frames": int(extra_frames),
        "frame_drop_offset_s": offset_s,
        "masks_alignable": bool(offset_s <= float(max_offset_s)),
    }


def export_vendor_spikes(
    h5_path: str | Path,
    events: pd.DataFrame,
    channel_qc: pd.DataFrame | None = None,
    bad_intervals: pd.DataFrame | None = None,
    block_size: int = 1_000_000,
    recording_id: str | None = None,
    max_frame_drop_offset_s: float = 0.005,
    allow_unmasked_frame_drops: bool = False,
    pulses: pd.DataFrame | None = None,
    well: str | None = None,
    rec: str | None = None,
    reader_kwargs: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    from .io import extract_well_rec

    if well is None and rec is None and reader_kwargs:
        well, rec = extract_well_rec(reader_kwargs)
    parts = split_recording_paths(h5_path)
    display_name = ";".join(p.name for p in parts)
    info = inspect_maxwell_h5(h5_path, hash_mode="none", well=well, rec=rec)
    if not info.has_vendor_spikes:
        raise ValueError(
            f"{display_name}: recording has no vendor spike dataset "
            "(/data_store/*/spikes). Online detection was not stored for this "
            "file, so there is nothing to export as vendor MUA."
        )
    selected_recording_id = str(recording_id or info.recording_id)
    events = events.copy()
    if "recording_id" in events.columns:
        events = events.loc[
            normalize_id_series(events["recording_id"]) == normalize_id_str(selected_recording_id)
        ].copy()
        if events.empty:
            raise ValueError(f"No event rows for recording {selected_recording_id!r}")
    events["event_id"] = events["event_id"].astype(str)
    events["condition"] = events["condition"].astype(str)
    # The alignment check runs unconditionally per segment: dropped frames shift
    # the vendor frame-number timeline even when no masks are applied, so an
    # unmasked export can silently carry the same drift.
    seg_infos = (
        [info]
        if len(parts) == 1
        else [inspect_maxwell_h5(p, hash_mode="none", well=well, rec=rec) for p in parts]
    )
    cumulative_extra_frames = sum(
        abs(int(si_info.raw_frame_stop_exclusive - si_info.raw_frame_start - si_info.n_frames))
        for si_info in seg_infos
    )
    alignment = check_frame_drop_alignment(
        cumulative_extra_frames,
        info.sampling_rate_hz,
        max_offset_s=max_frame_drop_offset_s,
    )
    mapping = read_mapping(h5_path, well=well, rec=rec).set_index("channel_id")
    effective_bad = bad_intervals
    if pulses is not None and not pulses.empty:
        pulse_bad = pulse_blank_intervals(pulses, selected_recording_id)
        if not pulse_bad.empty:
            if effective_bad is not None and not effective_bad.empty:
                effective_bad = pd.concat([effective_bad, pulse_bad], ignore_index=True)
            else:
                effective_bad = pulse_bad
    prelim_analysis_channels = (
        sorted(channel_qc.loc[channel_qc["is_good"], "channel_id"].astype(str).unique())
        if channel_qc is not None
        else sorted(str(item) for item in mapping.index)
    )
    recording_bad = bad_for_recording(
        effective_bad,
        selected_recording_id,
        channel_ids=tuple(prelim_analysis_channels),
    )
    # Check whether dropped-frame segments carry monotonic frame_nos datasets so
    # wall-clock vendor frameno timestamps can be remapped exactly onto the
    # stored-sample timeline used by bad_intervals.
    remappable_via_frame_nos = True
    for seg_path, seg_info in zip(parts, seg_infos):
        has_drops = (seg_info.raw_frame_stop_exclusive - seg_info.raw_frame_start) != seg_info.n_frames
        if not has_drops:
            continue
        if not seg_info.frame_numbers_monotonic:
            remappable_via_frame_nos = False
            break
        with _open_h5_read(seg_path) as handle:
            if _legacy_maxone(handle):
                # Both clock words were validated across the full /sig during inspection.
                continue
            datastore = _discover_maxwell_datastore(handle, well=well, rec=rec)
            fn_path = f"{datastore}/groups/routed/frame_nos"
            if fn_path not in handle or len(handle[fn_path]) != int(seg_info.n_frames):
                remappable_via_frame_nos = False
                break

    if not alignment["masks_alignable"]:
        if bad_intervals is not None:
            if not remappable_via_frame_nos:
                raise ValueError(
                    f"{display_name}: {alignment['frame_drop_extra_frames']} dropped frames shift the "
                    f"vendor frame-number timeline {alignment['frame_drop_offset_s'] * 1000:.1f} ms "
                    "away from the stored-sample timeline that bad_intervals use, and monotonic "
                    "frame_nos is unavailable so artifact masks cannot be applied to vendor detections. "
                    "Re-run without --bad-intervals to export unmasked MUA, or raise "
                    "max_frame_drop_offset_s if the offset is acceptable."
                )
        elif not allow_unmasked_frame_drops:
            raise ValueError(
                f"{display_name}: {alignment['frame_drop_extra_frames']} dropped frames shift "
                f"vendor spike timestamps {alignment['frame_drop_offset_s'] * 1000:.1f} ms away "
                "from the stored-sample timeline, so exported times, event assignments, and "
                "rates drift by that amount even without masks. Supply bad intervals and "
                "investigate the drops, raise max_frame_drop_offset_s if the offset is "
                "acceptable, or set allow_unmasked_frame_drops=true to export anyway."
            )
    shared_bad = bad_for_recording(effective_bad, selected_recording_id, ())
    common_clean = subtract_bad_intervals(0.0, info.duration_s, recording_bad)
    global_clean = subtract_bad_intervals(0.0, info.duration_s, shared_bad)
    local_masks = {}
    if effective_bad is not None and "channel_id" in effective_bad:
        rows = effective_bad
        if "recording_id" in rows:
            rows = rows.loc[
                normalize_id_series(rows["recording_id"]) == normalize_id_str(selected_recording_id)
            ]
        for ch in normalize_id_series(rows["channel_id"].dropna()).unique():
            if ch:
                local_masks[ch] = bad_for_recording(rows, selected_recording_id, (ch,))
    blocks: list[pd.DataFrame] = []
    outside_raw = 0
    n_spikes_on_dropped_frames = 0
    frame_nos_remapped = False
    time_offset_s = 0.0
    frame_offset = 0
    for seg_path, seg_info in zip(parts, seg_infos):
        if seg_info.has_vendor_spikes:
            with _open_h5_read(seg_path) as handle:
                if _legacy_maxone(handle):
                    dataset = handle["proc0/spikeTimes"]
                    clock = _LegacyFrameClock(handle["sig"])
                else:
                    datastore = _discover_maxwell_datastore(handle, well=well, rec=rec)
                    dataset = handle[f"{datastore}/spikes"]
                    clock = handle[f"{datastore}/groups/routed/frame_nos"]
                # A repeated frame plus a gap may cancel at the endpoints.
                # Use the validated interior clock even when the span agrees.
                runs = _validated_frame_runs(clock)
                for start in range(0, len(dataset), block_size):
                    data = dataset[start : min(start + block_size, len(dataset))]
                    frames = data["frameno"].astype(np.int64)
                    keep = (frames >= seg_info.raw_frame_start) & (frames < seg_info.raw_frame_stop_exclusive)
                    outside_raw += int((~keep).sum())
                    if not np.any(keep):
                        continue
                    frames = frames[keep]
                    channels = data["channel"][keep].astype(int)
                    on_dropped_frame = np.zeros(len(frames), dtype=bool)
                    if len(runs) > 1:
                        frame_nos_remapped = True
                        sample_idx, on_dropped_frame = _stored_sample_indices(runs, seg_info.n_frames, frames)
                        n_spikes_on_dropped_frames += int(np.count_nonzero(on_dropped_frame))
                        rel_frames = frame_offset + sample_idx
                        times_s = time_offset_s + sample_idx.astype(float) / seg_info.sampling_rate_hz
                    else:
                        rel_frames = frame_offset + (frames - seg_info.raw_frame_start)
                        times_s = time_offset_s + (frames - seg_info.raw_frame_start) / seg_info.sampling_rate_hz
                    conditions, event_ids = _assign_conditions(times_s, events)
                    block = pd.DataFrame(
                        {
                            "recording_id": selected_recording_id,
                            "frame_no_absolute": frames,
                            "frame_no_relative": rel_frames,
                            "time_s": times_s,
                            "channel_id": channels,
                            "amplitude_vendor": data["amplitude"][keep].astype(float),
                            "amplitude_unit": "vendor_native_unverified",
                            "condition": conditions,
                            "event_id": event_ids,
                        }
                    )
                    block = block.join(mapping, on="channel_id", how="left")
                    pop_good = mask_times_to_intervals(times_s, common_clean) & (~on_dropped_frame)
                    block["population_time_is_good"] = pop_good
                    time_is_good = mask_times_to_intervals(times_s, global_clean) & (~on_dropped_frame)
                    if local_masks:
                        for ch, idx in block.groupby("channel_id", sort=False).indices.items():
                            ch_norm = normalize_id_str(ch)
                            if ch_norm in local_masks:
                                clean = subtract_bad_intervals(0.0, info.duration_s, local_masks[ch_norm])
                                time_is_good[idx] = mask_times_to_intervals(times_s[idx], clean) & (~on_dropped_frame[idx])
                    block["time_is_good"] = time_is_good
                    blocks.append(block)
        time_offset_s += float(seg_info.duration_s)
        frame_offset += int(seg_info.n_frames)
    spikes = pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame(
        columns=[
            "recording_id",
            "frame_no_absolute",
            "frame_no_relative",
            "time_s",
            "channel_id",
            "amplitude_vendor",
            "amplitude_unit",
            "condition",
            "event_id",
            "electrode_id",
            "x_um",
            "y_um",
            "population_time_is_good",
            "time_is_good",
        ]
    )
    if spikes.empty and outside_raw > 0:
        raise ValueError(f"No vendor spikes fall inside the raw frame range for {display_name}")
    # The vendor stream can contain exact duplicate detections (same relative
    # frame number on the same channel). Left in, they double-count spikes in
    # every downstream rate. Dedup after concatenation so duplicates that
    # straddle a block boundary are caught too; the drop is audited in the
    # summary, never silent.
    n_rows_before_dedup = len(spikes)
    spikes = spikes.drop_duplicates(
        subset=["frame_no_relative", "frame_no_absolute", "channel_id"], keep="first"
    ).reset_index(drop=True)
    n_duplicate_vendor_rows_dropped = n_rows_before_dedup - len(spikes)

    if channel_qc is not None:
        good = channel_qc.assign(channel_id=normalize_id_series(channel_qc["channel_id"])).set_index(
            "channel_id"
        )["is_good"].to_dict()
        # channel_qc ids and H5 spike channel ids are different namespaces when
        # QC was keyed by electrode numbers. .map(...).fillna(False) would then
        # silently mark every spike bad and drive all condition rates to 0 Hz,
        # so an empty intersection must be a loud error, not a quiet zero.
        norm_spike_ch = normalize_id_series(spikes["channel_id"])
        spike_channel_ids = set(norm_spike_ch.unique()) - {""}
        qc_channel_ids = set(good)
        matched_ids = spike_channel_ids & qc_channel_ids
        if spike_channel_ids and not matched_ids:
            raise ValueError(
                f"{display_name}: channel_qc channel_ids share no ids with the H5 vendor "
                f"spike channels (spike channel ids look like "
                f"{sorted(spike_channel_ids)[:5]}, QC channel_ids look like "
                f"{sorted(qc_channel_ids)[:5]}). These are different id namespaces; every "
                "spike would be marked bad and all condition rates would silently become "
                "0 Hz. Provide channel_qc keyed by the same channel ids the vendor spike "
                "stream uses."
            )
        qc_channel_match_fraction = float(len(matched_ids) / len(spike_channel_ids)) if spike_channel_ids else 1.0
        spikes["channel_in_qc"] = norm_spike_ch.isin(qc_channel_ids).astype(bool)
        spikes["channel_is_good"] = norm_spike_ch.map(good).fillna(False).astype(bool)
        analysis_channels = sorted(
            normalize_id_series(channel_qc.loc[channel_qc["is_good"], "channel_id"]).unique()
        )
    else:
        qc_channel_match_fraction = None
        spikes["channel_in_qc"] = pd.NA
        spikes["channel_is_good"] = spikes["channel_id"].isin(mapping.index).astype(bool)
        analysis_channels = sorted(normalize_id_str(item) for item in mapping.index)

    # Event windows come from events.csv and may extend beyond the recorded
    # duration (intended endpoint vs. actual H5 end). Clip each window to
    # [0, duration_s] before it enters any rate denominator — mirroring the
    # filename-parsing path in events.py, which already clips stop_s to the H5
    # duration. An unclipped washout declared [1200, 1800] on a recording that
    # ends at 1500 s would underestimate its rate by 2x, and an event entirely
    # beyond the end would report 0.0 Hz (fake complete suppression) instead of
    # NaN.
    declared_duration: dict[Any, float] = {}
    in_recording_duration: dict[Any, float] = {}
    event_duration: dict[Any, float] = {}
    for row in events.itertuples(index=False):
        declared_start = float(row.start_s)
        declared_stop = float(row.stop_s)
        clipped_start = min(max(declared_start, 0.0), float(info.duration_s))
        clipped_stop = min(max(declared_stop, 0.0), float(info.duration_s))
        declared_duration[row.event_id] = max(0.0, declared_stop - declared_start)
        in_recording_duration[row.event_id] = max(0.0, clipped_stop - clipped_start)
        event_duration[row.event_id] = total_interval_duration(
            subtract_bad_intervals(clipped_start, clipped_stop, shared_bad)
        )
    spikes["included_in_condition_rates"] = (
        spikes["channel_is_good"].astype(bool)
        & spikes["time_is_good"].astype(bool)
        & spikes["event_id"].astype(str).ne("UNASSIGNED")
    )
    rate_source = spikes.loc[spikes["included_in_condition_rates"]]
    observed_rates = (
        rate_source.groupby(["recording_id", "event_id", "condition", "channel_id"], observed=True)
        .size()
        .rename("n_spikes")
        .reset_index()
    )
    observed_rates["channel_id"] = normalize_id_series(observed_rates["channel_id"])
    # Preserve zero-count channel/condition combinations.  Dropping them would
    # condition the MUA mean on activity and bias suppressed conditions upward.
    event_table = events[["event_id", "condition"]].drop_duplicates("event_id")
    rate_index = pd.MultiIndex.from_product(
        [event_table["event_id"], analysis_channels], names=["event_id", "channel_id"]
    ).to_frame(index=False)
    rate_index = rate_index.merge(event_table, on="event_id", how="left", validate="many_to_one")
    rate_index.insert(0, "recording_id", selected_recording_id)
    rates = rate_index.merge(
        observed_rates,
        on=["recording_id", "event_id", "condition", "channel_id"],
        how="left",
        validate="one_to_one",
    )
    rates["n_spikes"] = rates["n_spikes"].fillna(0).astype(int)
    rates["valid_duration_s"] = rates["event_id"].map(event_duration)
    if local_masks:
        norm_rate_ch = normalize_id_series(rates["channel_id"])
        for row in events.itertuples():
            start, stop = max(0.0, row.start_s), min(info.duration_s, row.stop_s)
            durations = {ch: total_interval_duration(subtract_bad_intervals(start, stop, mask))
                         for ch, mask in local_masks.items()}
            local = rates.event_id.eq(row.event_id) & norm_rate_ch.isin(durations)
            rates.loc[local, "valid_duration_s"] = norm_rate_ch.loc[local].map(durations)
    rates["declared_duration_s"] = rates["event_id"].map(declared_duration)
    rates["in_recording_duration_s"] = rates["event_id"].map(in_recording_duration)
    # Events with zero in-recording time carry no evidence: their rate is NaN
    # (valid_duration_s == 0 keeps the divide guard from producing a fake 0.0)
    # and the flag makes the reason explicit.
    rates["event_outside_recording"] = rates["in_recording_duration_s"] <= 0.0
    rates["firing_rate_hz"] = np.divide(
        rates["n_spikes"],
        rates["valid_duration_s"],
        out=np.full(len(rates), np.nan, dtype=float),
        where=rates["valid_duration_s"].to_numpy(float) > 0,
    )

    bin_s = 1.0
    edges = np.arange(0.0, info.duration_s, bin_s)
    edges = np.append(edges, info.duration_s) if len(edges) == 0 or edges[-1] < info.duration_s else edges
    counts, edges = np.histogram(
        spikes.loc[spikes["channel_is_good"] & spikes["population_time_is_good"], "time_s"].to_numpy(),
        bins=edges,
    )
    valid_duration = np.asarray(
        [
            total_interval_duration(subtract_bad_intervals(float(start), float(stop), recording_bad))
            for start, stop in zip(edges[:-1], edges[1:], strict=True)
        ]
    )
    pop_rate_hz = np.divide(
        counts,
        valid_duration,
        out=np.full(len(counts), np.nan, dtype=float),
        where=valid_duration > 0,
    )
    n_active_ch = max(len(analysis_channels), 1)
    network_rate = pd.DataFrame(
        {
            "recording_id": selected_recording_id,
            "start_s": edges[:-1],
            "stop_s": edges[1:],
            "n_spikes": counts,
            "valid_duration_s": valid_duration,
            "population_rate_hz": pop_rate_hz,
            "mean_channel_rate_hz": pop_rate_hz / float(n_active_ch),
        }
    )
    summary = {
        "recording_id": selected_recording_id,
        "n_vendor_spikes_h5": info.vendor_spike_count,
        "n_spikes_inside_raw": n_rows_before_dedup,
        "n_spikes_outside_raw_removed": outside_raw,
        "n_spikes_on_dropped_frames": int(n_spikes_on_dropped_frames),
        "frame_nos_remapped": bool(frame_nos_remapped),
        "n_duplicate_vendor_rows_dropped": int(n_duplicate_vendor_rows_dropped),
        "allow_unmasked_frame_drops": bool(allow_unmasked_frame_drops),
        "n_spikes_in_bad_intervals": int((~spikes["time_is_good"]).sum()),
        "n_analysis_channels": len(analysis_channels),
        "qc_channel_match_fraction": qc_channel_match_fraction,
        "qc_spike_match_fraction": float(spikes.channel_in_qc.mean()) if channel_qc is not None else None,
        "n_unmatched_qc_spikes": int((~spikes.channel_in_qc).sum()) if channel_qc is not None else None,
        "n_spikes_exported": len(spikes),
        "n_spikes_in_condition_rates": len(rate_source),
        "partial_qc_match": qc_channel_match_fraction is not None and qc_channel_match_fraction < 1,
        "condition_rate_exposure": "shared plus affected electrode masks",
        "population_rate_exposure": "common clean time across all analyzed electrodes",
        **alignment,
        "event_windows_clipped_to_recording": True,
        "n_events_outside_recording": int(
            sum(1 for value in in_recording_duration.values() if value <= 0.0)
        ),
        "event_truncated_total_s": float(
            sum(
                max(0.0, declared_duration[event_id] - in_recording_duration[event_id])
                for event_id in declared_duration
            )
        ),
        "zero_count_channel_events_retained": True,
        "population_rate_uses_valid_duration": True,
        "amplitude_warning": "Vendor amplitude units are not assumed until validated against raw waveforms",
        "entity_warning": "Vendor detections are electrode-level MUA, not sorted single units",
    }
    return spikes, rates, network_rate, summary
