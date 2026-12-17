from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .io import load_recording
from .intervals import bad_for_recording, normalize_id_series, normalize_id_str, subtract_bad_intervals


def merge_intervals(
    intervals: pd.DataFrame,
    duration_s: float,
    merge_gap_s: float,
    exempt_spans: list[tuple[float, float]] | None = None,
) -> pd.DataFrame:
    if intervals.empty:
        return pd.DataFrame(
            columns=["bad_interval_id", "start_s", "stop_s", "duration_s", "reason", "source"]
        )
    intervals = intervals.sort_values("start_s").reset_index(drop=True)
    merged: list[dict[str, Any]] = []
    current = intervals.iloc[0].to_dict()
    for row in intervals.iloc[1:].to_dict(orient="records"):
        row_start = float(row["start_s"])
        cur_stop = float(current["stop_s"])
        gap_blocked = False
        if row_start > cur_stop and exempt_spans:
            gap_blocked = any(
                ex_r > cur_stop + 1e-9 and ex_l < row_start - 1e-9
                for ex_l, ex_r in exempt_spans
            )
        if row_start <= cur_stop + merge_gap_s and not gap_blocked:
            current["stop_s"] = max(cur_stop, float(row["stop_s"]))
            current["reason"] = ";".join(
                sorted(
                    set(str(current["reason"]).split(";"))
                    | set(str(row["reason"]).split(";"))
                )
            )
            current["source"] = ";".join(
                sorted(
                    set(str(current["source"]).split(";"))
                    | set(str(row["source"]).split(";"))
                )
            )
        else:
            merged.append(current)
            current = row
    merged.append(current)
    result = pd.DataFrame(merged)
    result["start_s"] = result["start_s"].clip(lower=0.0, upper=duration_s)
    result["stop_s"] = result["stop_s"].clip(lower=0.0, upper=duration_s)
    result = result.loc[result["stop_s"] > result["start_s"]].reset_index(drop=True)
    result.insert(0, "bad_interval_id", [f"bad_interval_{i:06d}" for i in range(1, len(result) + 1)])
    result["duration_s"] = result["stop_s"] - result["start_s"]
    return result


def candidate_requires_hard_mask(reason: str, hard_mask_reasons: set[str]) -> bool:
    """Separate diagnostic synchronous events from intervals safe to blank automatically."""
    tokens = set(str(reason).split(";"))
    if "known_stimulus_pulse" in tokens:
        return False
    if "multi_h5_concat_seam" in tokens:
        return True
    return bool(tokens & hard_mask_reasons)


def _pulse_exemption_spans(
    pulses: pd.DataFrame | None,
    recording_id: str,
    config: dict[str, Any],
) -> list[tuple[float, float]]:
    """Build half-open exemption windows around known electrical/optogenetic pulses."""
    if pulses is None or pulses.empty:
        return []
    rows = pulses
    if "recording_id" in rows.columns:
        rows = rows.loc[rows["recording_id"].astype(str) == str(recording_id)]
    if rows.empty:
        return []
    time_col = "pulse_time_s" if "pulse_time_s" in rows.columns else "time_s"
    if time_col not in rows.columns:
        raise ValueError("pulses table must contain 'pulse_time_s' or 'time_s'")
    pre_s = float(config.get("stim_exempt_before_s", 0.001))
    default_post_s = float(config.get("stim_exempt_after_s", 0.005))
    times = pd.to_numeric(rows[time_col], errors="coerce").to_numpy(float)
    if "blank_before_ms" in rows.columns:
        pre_arr = np.maximum(
            pre_s,
            pd.to_numeric(rows["blank_before_ms"], errors="coerce").fillna(pre_s * 1000.0).to_numpy(float)
            / 1000.0,
        )
    else:
        pre_arr = np.full(len(times), pre_s, dtype=float)
    if "blank_after_ms" in rows.columns:
        post_arr = np.maximum(
            default_post_s,
            pd.to_numeric(rows["blank_after_ms"], errors="coerce").fillna(default_post_s * 1000.0).to_numpy(float)
            / 1000.0,
        )
    else:
        post_arr = np.full(len(times), default_post_s, dtype=float)
    raw_parts = [
        pd.DataFrame(
            {
                "start_s": times - pre_arr,
                "stop_s": times + post_arr,
                "reason": "known_stimulus_pulse",
                "source": "pulses_table",
            }
        )
    ]
    if "pulse_duration_ms" in rows.columns:
        dur_s = pd.to_numeric(rows["pulse_duration_ms"], errors="coerce").fillna(0.0).to_numpy(float) / 1000.0
        has_dur = np.isfinite(dur_s) & (dur_s > 0.0)
        if np.any(has_dur):
            raw_parts.append(
                pd.DataFrame(
                    {
                        "start_s": times[has_dur] + dur_s[has_dur] - pre_s,
                        "stop_s": times[has_dur] + dur_s[has_dur] + post_arr[has_dur],
                        "reason": "known_stimulus_pulse",
                        "source": "pulses_table",
                    }
                )
            )
    raw_spans = pd.concat(raw_parts, ignore_index=True)
    raw_spans = raw_spans.loc[np.isfinite(raw_spans["start_s"]) & np.isfinite(raw_spans["stop_s"])]
    if raw_spans.empty:
        return []
    merged = merge_intervals(raw_spans, duration_s=float(raw_spans["stop_s"].max()) + 1.0, merge_gap_s=0.0)
    return list(zip(merged["start_s"].to_numpy(float), merged["stop_s"].to_numpy(float)))


def _overlaps_any_span(start_s: float, stop_s: float, spans: list[tuple[float, float]]) -> bool:
    if not spans:
        return False
    for left, right in spans:
        if right <= start_s:
            continue
        if left >= stop_s:
            break
        if min(stop_s, right) > max(start_s, left):
            return True
    return False


def _non_engulfed_exempt_spans(
    raw_hard_df: pd.DataFrame,
    spans: list[tuple[float, float]],
    duration_s: float,
) -> list[tuple[float, float]]:
    """Drop pulse exemption spans engulfed on both sides (>10 ms) by continuous hard-mask saturation."""
    if not spans or raw_hard_df.empty:
        return list(spans)
    contig_df = merge_intervals(
        raw_hard_df[["start_s", "stop_s"]].assign(reason="hard", source="raw"),
        duration_s=max(float(duration_s), float(raw_hard_df["stop_s"].max()) + 1.0),
        merge_gap_s=0.0,
    )
    contig = list(zip(contig_df["start_s"].to_numpy(float), contig_df["stop_s"].to_numpy(float)))
    engulf_margin_s = 0.010 + 1e-6
    kept: list[tuple[float, float]] = []
    for ex_l, ex_r in spans:
        has_left = any(cs < ex_l - engulf_margin_s and ce >= ex_l - 1e-6 for cs, ce in contig)
        has_right = any(ce > ex_r + engulf_margin_s and cs <= ex_r + 1e-6 for cs, ce in contig)
        if not (has_left and has_right):
            kept.append((ex_l, ex_r))
    return kept


def build_bad_intervals_from_candidates(
    candidates: pd.DataFrame,
    recording_id: str,
    duration_s: float,
    config: dict[str, Any],
    events: pd.DataFrame | None = None,
    pulses: pd.DataFrame | None = None,
    excluded_channel_ids: set[str] | None = None,
) -> tuple[pd.DataFrame, int]:
    """Apply a versioned hard-mask policy without rescanning voltage samples.

    Known stimulus pulses are exempted from the wide saturation pad/merge rules
    so narrow pre-filter interpolation (`stim_blanking`) can preserve evoked
    post-stimulus spikes (e.g. 2-20 ms latency or >=20 Hz pulse trains).
    Local intervals on already-excluded/demoted channels are omitted so a single
    chronically bad electrode cannot blank healthy channels.
    """
    interval_rows: list[dict[str, Any]] = []
    pad_before = float(config["pad_before_s"])
    pad_after = float(config["pad_after_s"])
    hard_mask_reasons = set(
        config.get("hard_mask_candidate_reasons", ["saturation", "flat_top_clipping"])
    )
    exempt_spans = _pulse_exemption_spans(pulses, recording_id, config)
    excluded_set = {normalize_id_str(ch) for ch in (excluded_channel_ids or set())}

    work = candidates.copy()
    if not work.empty and "channel_id" in work.columns and excluded_set:
        is_excluded_local = work["channel_id"].notna() & normalize_id_series(work["channel_id"]).isin(excluded_set)
        work = work.loc[~is_excluded_local].copy()

    shared_exempt_spans = list(exempt_spans)
    local_exempt_by_ch: dict[str, list[tuple[float, float]]] = {}
    if not work.empty and exempt_spans:
        is_hard_raw = work["reason"].map(
            lambda reason: candidate_requires_hard_mask(str(reason), hard_mask_reasons)
        )
        has_ch_col = "channel_id" in work.columns
        if has_ch_col:
            shared_raw_hard = work.loc[work["channel_id"].isna() & is_hard_raw]
        else:
            shared_raw_hard = work.loc[is_hard_raw]
        shared_exempt_spans = _non_engulfed_exempt_spans(shared_raw_hard, exempt_spans, duration_s)
        if has_ch_col:
            local_raw_hard = work.loc[work["channel_id"].notna() & is_hard_raw].copy()
            if not local_raw_hard.empty:
                local_raw_hard["_norm_ch"] = normalize_id_series(local_raw_hard["channel_id"])
                for norm_ch, grp in local_raw_hard.groupby("_norm_ch"):
                    combined_hard = (
                        pd.concat([shared_raw_hard, grp.drop(columns=["_norm_ch"])], ignore_index=True)
                        if not shared_raw_hard.empty
                        else grp.drop(columns=["_norm_ch"])
                    )
                    local_exempt_by_ch[str(norm_ch)] = _non_engulfed_exempt_spans(
                        combined_hard, exempt_spans, duration_s
                    )

        exempt_df_cache: dict[tuple[tuple[float, float], ...], pd.DataFrame] = {}

        def _row_exempt_spans(ch_val: Any) -> list[tuple[float, float]]:
            if ch_val is None or pd.isna(ch_val):
                return shared_exempt_spans
            return local_exempt_by_ch.get(normalize_id_str(ch_val), shared_exempt_spans)

        keep_rows: list[dict[str, Any]] = []
        for row in work.to_dict(orient="records"):
            s, e = float(row["start_s"]), float(row["stop_s"])
            row_exempt = _row_exempt_spans(row.get("channel_id"))
            if row_exempt and candidate_requires_hard_mask(str(row["reason"]), hard_mask_reasons):
                overlapping_ex = [
                    (ex_l, ex_r)
                    for ex_l, ex_r in row_exempt
                    if (ex_l - 1e-6) < e and (ex_r + 1e-6) > s
                ]
                matched_ex = next(
                    ((ex_l, ex_r) for ex_l, ex_r in overlapping_ex if (ex_l - 1e-6) <= s <= (ex_r + 1e-6)),
                    overlapping_ex[0] if overlapping_ex else None,
                )
                is_quantized_bin = str(row.get("source", "")) == "voltage_scan" and (e - s) <= 0.025
                if matched_ex is not None and (
                    ((matched_ex[0] - 1e-6) <= s and e <= matched_ex[1] + 0.003)
                    or (is_quantized_bin and s >= matched_ex[0] - 0.010 - 1e-6 and e <= matched_ex[1] + 0.003)
                ):
                    # Brief stimulus RC recovery tail (<=3 ms past exemption window) or 10 ms bin
                    # alignment around an exempted pulse is handled by pre-filter stim_blanking.
                    continue
                cache_key = tuple(row_exempt)
                exempt_df = exempt_df_cache.get(cache_key)
                if exempt_df is None:
                    exempt_df = pd.DataFrame(row_exempt, columns=["start_s", "stop_s"])
                    exempt_df_cache[cache_key] = exempt_df
                remnants = subtract_bad_intervals(s, e, exempt_df)
                for rem_s, rem_e in remnants:
                    cloned = dict(row)
                    cloned["start_s"] = rem_s
                    cloned["stop_s"] = rem_e
                    cloned["pulse_clipped_left"] = any(
                        abs(rem_s - ex_r) <= 1e-6 for _, ex_r in overlapping_ex
                    )
                    cloned["pulse_clipped_right"] = any(
                        abs(rem_e - ex_l) <= 1e-6 for ex_l, _ in overlapping_ex
                    )
                    keep_rows.append(cloned)
            else:
                cloned = dict(row)
                cloned["pulse_clipped_left"] = False
                cloned["pulse_clipped_right"] = False
                keep_rows.append(cloned)
        out_cols = list(candidates.columns) + [
            c for c in ("pulse_clipped_left", "pulse_clipped_right") if c not in candidates.columns
        ]
        work = pd.DataFrame(keep_rows, columns=out_cols) if keep_rows else candidates.iloc[0:0].copy()

    hard_candidates = work.loc[
        work["reason"].map(
            lambda reason: candidate_requires_hard_mask(reason, hard_mask_reasons)
        )
    ] if not work.empty else work
    for row in hard_candidates.itertuples(index=False):
        ch_val = getattr(row, "channel_id", None)
        row_exempt = (
            shared_exempt_spans
            if (ch_val is None or pd.isna(ch_val))
            else local_exempt_by_ch.get(normalize_id_str(ch_val), shared_exempt_spans)
        )
        ex_starts = [ex_l for ex_l, _ in row_exempt]
        ex_stops = [ex_r for _, ex_r in row_exempt]
        clipped_left = bool(getattr(row, "pulse_clipped_left", False))
        clipped_right = bool(getattr(row, "pulse_clipped_right", False))
        s_pad = float(row.start_s) if clipped_left else float(row.start_s) - pad_before
        e_pad = float(row.stop_s) if clipped_right else float(row.stop_s) + pad_after
        if not clipped_left and ex_stops:
            prev_ex_r = next((xr for xr in reversed(ex_stops) if xr <= float(row.start_s) + 1e-9), None)
            if prev_ex_r is not None:
                s_pad = max(s_pad, min(float(row.start_s), prev_ex_r + 1e-4))
        if not clipped_right and ex_starts:
            next_ex_l = next((xl for xl in ex_starts if xl >= float(row.stop_s) - 1e-9), None)
            if next_ex_l is not None:
                e_pad = min(e_pad, max(float(row.stop_s), next_ex_l - 1e-4))
        interval_rows.append(
            {
                "recording_id": recording_id,
                "channel_id": ch_val,
                "start_s": s_pad,
                "stop_s": e_pad,
                "reason": row.reason,
                "source": row.source,
            }
        )
    if bool(config.get("include_condition_transitions", True)) and events is not None and not events.empty:
        missing = [
            key
            for key in ("transition_exclude_before_s", "transition_exclude_after_s")
            if key not in config
        ]
        if missing:
            raise ValueError(
                "condition-transition masking is enabled but the buffer is not "
                f"configured: {missing}. Supply the reviewed values (the CLI "
                "injects them from the events config section) or set "
                "include_condition_transitions: false."
            )
        before = float(config["transition_exclude_before_s"])
        after = float(config["transition_exclude_after_s"])
        rec_events = events
        if "recording_id" in rec_events.columns:
            rec_events = rec_events.loc[rec_events["recording_id"].astype(str) == str(recording_id)]
        for boundary in sorted(set(rec_events["start_s"].to_numpy(float)) - {0.0}):
            interval_rows.append(
                {
                    "recording_id": recording_id,
                    "start_s": boundary - before,
                    "stop_s": boundary + after,
                    "reason": "condition_transition",
                    "source": "events_table",
                }
            )
    intervals = pd.DataFrame(interval_rows)
    if intervals.empty:
        intervals = pd.DataFrame(columns=["recording_id", "start_s", "stop_s", "reason", "source"])
    gap = float(config["merge_gap_s"])
    if "channel_id" not in intervals:
        intervals["channel_id"] = None
    shared = merge_intervals(
        intervals.loc[intervals["channel_id"].isna()],
        duration_s,
        gap,
        exempt_spans=shared_exempt_spans,
    )
    parts = [shared] if not shared.empty else []
    local_rows = intervals.loc[intervals["channel_id"].notna()].copy()
    if not local_rows.empty:
        local_rows["_norm_ch"] = normalize_id_series(local_rows["channel_id"])
        for channel, group in local_rows.groupby("_norm_ch"):
            local = merge_intervals(
                group.drop(columns=["_norm_ch"]),
                duration_s,
                gap,
                exempt_spans=local_exempt_by_ch.get(str(channel), shared_exempt_spans),
            )
            keep = [bool(subtract_bad_intervals(r.start_s, r.stop_s, shared))
                    for r in local.itertuples()]
            if any(keep):
                parts.append(local.loc[keep].assign(channel_id=str(channel)))
    merged = pd.concat(parts, ignore_index=True) if parts else shared
    merged = merged.sort_values("start_s").reset_index(drop=True)
    merged["bad_interval_id"] = [f"bad_interval_{i:06d}" for i in range(1, len(merged) + 1)]
    if "recording_id" not in merged.columns:
        merged.insert(1, "recording_id", pd.Series([recording_id] * len(merged), dtype="object"))
    if "channel_id" not in merged.columns:
        merged.insert(2, "channel_id", pd.Series([None] * len(merged), dtype="object"))
    if "duration_s" not in merged.columns:
        merged["duration_s"] = pd.to_numeric(merged["stop_s"], errors="coerce") - pd.to_numeric(merged["start_s"], errors="coerce")
    canonical_cols = [
        "bad_interval_id",
        "recording_id",
        "channel_id",
        "start_s",
        "stop_s",
        "duration_s",
        "reason",
        "source",
    ]
    ordered = [c for c in canonical_cols if c in merged.columns] + [
        c for c in merged.columns if c not in canonical_cols
    ]
    merged = merged[ordered]
    return merged, len(hard_candidates)


def reconcile_channel_qc_with_artifacts(
    channel_qc: pd.DataFrame,
    candidates: pd.DataFrame,
    scan_summary: dict[str, Any],
    config: dict[str, Any],
    events: pd.DataFrame | None = None,
    pulses: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Two-stage closed-loop QC: demote chronically bad electrodes before masking.

    A single unstable electrode that missed sampled QC (`qc_scope='sampled_chunks'`)
    can saturate intermittently across 10-30% of a pharmacology recording. Under
    a naive common-clean-time union, that single electrode blanks 10-30% of all
    ~960 healthy channels. This function demotes channels exceeding configured
    full-recording rail/clipping or noise-drift fractions and rebuilds
    `bad_intervals` without those demoted channels' local spans.
    """
    recording_id = str(scan_summary["recording_id"])
    duration_s = float(scan_summary["scan_duration_s"])
    max_local_bad = float(config.get("max_channel_local_bad_fraction", 0.005))
    max_noise_win_frac = float(config.get("max_channel_noise_window_fraction", 0.25))
    rms_win_s = float(scan_summary.get("rms_scan_window_s") or config.get("scan_chunk_duration_s", 5.0))
    total_rms_windows = max(1, int(np.ceil(duration_s / max(rms_win_s, 1e-6))))
    exempt_spans = _pulse_exemption_spans(pulses, recording_id, config)
    exempt_df = pd.DataFrame(exempt_spans, columns=["start_s", "stop_s"]) if exempt_spans else None

    effective_qc = channel_qc.copy()
    effective_qc["channel_id"] = normalize_id_series(effective_qc["channel_id"])

    local_bad_sec: dict[str, float] = {}
    if not candidates.empty and "channel_id" in candidates.columns:
        local_cands = candidates.loc[
            candidates["channel_id"].notna()
            & candidates["source"].isin({"channel_rail_scan", "channel_flat_top_scan"})
        ]
        for ch, grp in local_cands.groupby(normalize_id_series(local_cands["channel_id"])):
            merged_ch = merge_intervals(
                grp[["start_s", "stop_s", "reason", "source"]],
                duration_s=duration_s,
                merge_gap_s=0.0,
            )
            sec = 0.0
            for row in merged_ch.itertuples(index=False):
                for s, e in subtract_bad_intervals(float(row.start_s), float(row.stop_s), exempt_df):
                    sec += e - s
            local_bad_sec[str(ch)] = sec

    noise_win_counts: dict[str, int] = {}
    if not candidates.empty and "source" in candidates.columns:
        noise_mask = candidates["channel_id"].notna() & (candidates["source"] == "channel_noise_review")
        if "reason" in candidates.columns:
            # Only elevated RMS (contact degradation/noise drift) demotes channels;
            # low_rms can reflect biological pharmacological silencing (e.g. TTX/anesthetics).
            noise_mask = noise_mask & (candidates["reason"].astype(str) == "high_rms")
        noise_cands = candidates.loc[noise_mask]
        if not noise_cands.empty:
            noise_win_counts = (
                normalize_id_series(noise_cands["channel_id"]).value_counts().to_dict()
            )

    if "qc_label" not in effective_qc.columns:
        effective_qc["qc_label"] = pd.Series(["good"] * len(effective_qc), index=effective_qc.index, dtype=object)
    else:
        effective_qc["qc_label"] = (
            effective_qc["qc_label"].where(effective_qc["qc_label"].notna(), "good").astype(object)
        )
    if "exclusion_reason" not in effective_qc.columns:
        effective_qc["exclusion_reason"] = pd.Series([""] * len(effective_qc), index=effective_qc.index, dtype=object)
    else:
        effective_qc["exclusion_reason"] = (
            effective_qc["exclusion_reason"].where(effective_qc["exclusion_reason"].notna(), "").astype(object)
        )

    demoted_ids: list[str] = []
    demote_reasons: dict[str, list[str]] = {}
    local_fracs: list[float] = []
    noise_fracs: list[float] = []
    demoted_flags: list[bool] = []

    for idx, row in effective_qc.iterrows():
        ch = str(row["channel_id"])
        bad_frac = local_bad_sec.get(ch, 0.0) / duration_s if duration_s > 0 else 0.0
        n_frac = noise_win_counts.get(ch, 0) / total_rms_windows if duration_s > 0 else 0.0
        local_fracs.append(bad_frac)
        noise_fracs.append(n_frac)
        reasons: list[str] = []
        if bool(row["is_good"]):
            if bad_frac > max_local_bad:
                reasons.append("chronic_local_saturation")
            if n_frac > max_noise_win_frac:
                reasons.append("chronic_noise_drift")
        if reasons:
            demoted_ids.append(ch)
            demote_reasons[ch] = reasons
            demoted_flags.append(True)
            effective_qc.loc[idx, "is_good"] = False
            raw_lbl = row.get("qc_label", "good")
            prev_label = "" if pd.isna(raw_lbl) else str(raw_lbl).strip()
            new_tokens = ([] if prev_label == "good" or not prev_label else prev_label.split("+")) + reasons
            effective_qc.loc[idx, "qc_label"] = "+".join(dict.fromkeys(new_tokens))
            raw_rsn = row.get("exclusion_reason", "")
            prev_reason = "" if pd.isna(raw_rsn) else str(raw_rsn).strip()
            reason_tokens = ([prev_reason] if prev_reason else []) + reasons
            effective_qc.loc[idx, "exclusion_reason"] = ";".join(dict.fromkeys(reason_tokens))
        else:
            demoted_flags.append(False)

    effective_qc["full_scan_local_bad_fraction"] = local_fracs
    effective_qc["full_scan_noise_window_fraction"] = noise_fracs
    effective_qc["demoted_by_artifact_scan"] = demoted_flags
    effective_qc["qc_scope"] = "two_stage_closed_loop"

    excluded_all = set(effective_qc.loc[~effective_qc["is_good"], "channel_id"].astype(str))
    effective_bad, n_hard = build_bad_intervals_from_candidates(
        candidates,
        recording_id=recording_id,
        duration_s=duration_s,
        config=config,
        events=events,
        pulses=pulses,
        excluded_channel_ids=excluded_all,
    )
    after_union = bad_for_recording(effective_bad, recording_id)
    after_sec = float((after_union["stop_s"] - after_union["start_s"]).sum()) if not after_union.empty else 0.0
    before_frac = float(scan_summary.get("bad_fraction", 0.0))
    after_frac = after_sec / duration_s if duration_s > 0 else 0.0

    report = {
        "recording_id": recording_id,
        "closed_loop_qc_applied": True,
        "max_channel_local_bad_fraction": max_local_bad,
        "max_channel_noise_window_fraction": max_noise_win_frac,
        "n_demoted_channels": len(demoted_ids),
        "demoted_channel_ids": sorted(demoted_ids),
        "effective_good_channel_ids": sorted(
            effective_qc.loc[effective_qc["is_good"], "channel_id"].astype(str).tolist()
        ),
        "demotion_reasons_by_channel": demote_reasons,
        "n_good_channels_before": int(channel_qc["is_good"].sum()),
        "n_good_channels_after": int(effective_qc["is_good"].sum()),
        "bad_fraction_before_demotion": before_frac,
        "bad_fraction_after_demotion": after_frac,
        "saved_common_recording_fraction": max(0.0, before_frac - after_frac),
        "n_effective_hard_mask_candidates": n_hard,
    }
    return effective_qc, effective_bad, report


def _qualify_common_median_bins(candidates: pd.DataFrame, common_median_sd: float) -> int:
    """Flag resolution-limited integer shifts without dropping detections or changing masks.

    Differencing a digitized observation and its digitized baseline can
    accumulate half a count of uncertainty from each. The nominal noise
    scale of the across-channel median can be much smaller than one count.
    """
    if candidates.empty:
        return 0
    limited = (
        candidates["reason"].eq("common_median")
        & candidates["triage_class"].eq("likely_non_biological_artifact")
        & candidates["unfiltered_integer_adc"].eq(True)
        & (candidates["max_common_median_sigma"] * common_median_sd <= np.nextafter(1.0, np.inf))
    )
    candidates.loc[limited, "triage_class"] = "adc_resolution_limited"
    return int(limited.sum())


def _highpass_rms_by_channel(
    traces: np.ndarray, keep: np.ndarray, sos: np.ndarray, filter_fn
) -> np.ndarray:
    """Bound zero-phase filter scratch space without splitting the time axis."""
    n_frames, n_channels = traces.shape
    # The filter and both medians are independent for each channel. Keep
    # working buffers small even on a fully routed array (millions of samples).
    width = max(1, min(64, 512_000 // n_frames))
    result = np.empty(n_channels, dtype=np.float32)
    padlen = min(n_frames - 1, 3 * (2 * len(sos) + 1))
    for start in range(0, n_channels, width):
        columns = slice(start, start + width)
        part = traces[:, columns]
        centered = part - np.median(part[keep], axis=0)
        hp = filter_fn(sos, centered, axis=0, padlen=padlen).astype(np.float32, copy=False)
        clean = hp[keep]
        clean -= np.median(clean, axis=0, keepdims=True)
        np.square(clean, out=clean)
        result[columns] = np.sqrt(np.mean(clean, axis=0, dtype=np.float64))
    return result


def _expand_flat_seeds(step_flat: np.ndarray, flat_seed: np.ndarray) -> np.ndarray:
    """Keep entire constant runs containing a seed, including carried chunk edges."""
    out = np.zeros_like(step_flat, dtype=bool)
    for ch in np.flatnonzero(flat_seed.any(axis=0)):
        edges = np.flatnonzero(np.diff(np.r_[False, step_flat[:, ch], False]))
        # Each seed lies inside a run by construction. Locate only occupied runs,
        # avoiding a Python loop over millions of unseeded ADC plateaus.
        seeds = np.flatnonzero(flat_seed[:, ch] & step_flat[:, ch])
        runs = np.unique(np.searchsorted(edges[1::2], seeds, side="right"))
        # Mark the two boundaries of every occupied run at once, even when
        # quantization produces thousands of adjacent plateaus per channel.
        changes = np.zeros(len(step_flat) + 1, dtype=np.int32)
        changes[edges[2 * runs]] = 1
        changes[edges[2 * runs + 1]] = -1
        out[:, ch] = np.cumsum(changes[:-1], dtype=np.int32) > 0
    return out


def _scan_read_frames(recording, scan_frames):
    """Use an NWB chunk as a read-ahead hint, without changing analysis windows."""
    segments = getattr(recording, "_recording_segments", ())
    if len(segments) == 1:
        data = getattr(segments[0], "electrical_series_data", None)
        chunks = getattr(data, "chunks", None)
        if chunks and chunks[0] > scan_frames:
            # Bound the additional input buffer even for very wide arrays.
            size = int(chunks[0]) * recording.get_num_channels() * np.dtype(data.dtype).itemsize
            if size <= 192 * 1024**2:
                return int(chunks[0])
    return scan_frames


def _scan_windows(source, stop_frame, scan_frames, read_frames, columns=None):
    """Read each storage block once. Join only the windows straddling two blocks."""
    tail = None
    for start in range(0, stop_frame, read_frames):
        block = source.get_traces(
            start_frame=start, end_frame=min(start + read_frames, stop_frame), return_in_uV=False
        )
        if columns is not None:
            block = block[:, columns]
        offset = 0
        if tail is not None:
            offset = min(scan_frames - len(tail), len(block))
            yield start - len(tail), np.concatenate((tail, block[:offset]))
            tail = None
        while offset + scan_frames <= len(block):
            yield start + offset, block[offset : offset + scan_frames]
            offset += scan_frames
        if offset < len(block):
            tail = block[offset:].copy()
        del block
    if tail is not None:
        yield stop_frame - len(tail), tail


def scan_artifacts(
    h5_path: str | Path,
    channel_qc: pd.DataFrame,
    config: dict[str, Any],
    events: pd.DataFrame | None = None,
    max_duration_s: float | None = None,
    recording_id: str | None = None,
    pulses: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Scan the complete time axis for rails, analog flat-tops, drift, and common-mode events."""
    from .io import split_recording_paths

    parts = split_recording_paths(h5_path)
    recording_id = recording_id or parts[0].stem
    adc_min = config.get("adc_min_count")
    adc_max = config.get("adc_max_count")
    saturation_detection_enabled = adc_min is not None and adc_max is not None
    hard_mask_reasons = set(
        config.get("hard_mask_candidate_reasons", ["saturation", "flat_top_clipping"])
    )
    if "saturation" in hard_mask_reasons and not saturation_detection_enabled:
        raise ValueError(
            "hard_mask_candidate_reasons includes 'saturation' but adc_min_count/"
            "adc_max_count are not configured (null), so the saturation detector can "
            "never fire and the hard mask would be silently empty. Either configure "
            "verified ADC limits for this hardware (e.g. adc_min_count: 0, "
            "adc_max_count: 1023) or remove 'saturation' from "
            "hard_mask_candidate_reasons."
        )
    recording = load_recording(
        h5_path,
        reader=str(config.get("reader", "auto")),
        reader_kwargs=config.get("reader_kwargs"),
    )
    fs = float(recording.sampling_frequency)
    duration_s = float(recording.get_total_duration())
    scan_stop_s = min(duration_s, max_duration_s) if max_duration_s is not None else duration_s
    available = {str(channel): channel for channel in recording.channel_ids}
    qc = channel_qc.copy()
    qc["channel_id"] = qc["channel_id"].astype(str)
    good_qc = qc.loc[qc["is_good"] & qc["channel_id"].isin(available)].copy()
    if good_qc.empty:
        raise ValueError("No QC-passing channels available for artifact scanning")
    good_qc = good_qc.sort_values(["x_um", "y_um", "channel_id"]).reset_index(drop=True)
    n_select = min(int(config["channel_count"]), len(good_qc))
    indices = np.linspace(0, len(good_qc) - 1, n_select, dtype=int)
    selected_qc = good_qc.iloc[indices].drop_duplicates("channel_id")
    selected_ids = [available[str(item)] for item in selected_qc["channel_id"]]
    selected = recording.select_channels(selected_ids)
    noise = selected_qc.set_index("channel_id").loc[
        [str(item) for item in selected.channel_ids], "mad_sigma_count"
    ].to_numpy(float)
    finite_noise = noise[np.isfinite(noise) & (noise > 0)]
    fallback_noise = float(np.median(finite_noise)) if len(finite_noise) else 1.0
    noise = np.where(np.isfinite(noise) & (noise > 0), noise, fallback_noise)

    scan_chunk_frames = max(1, int(round(float(config["scan_chunk_duration_s"]) * fs)))
    bin_frames = max(1, int(round(float(config["metric_bin_s"]) * fs)))
    stop_frame = min(recording.get_num_frames(), int(round(scan_stop_s * fs)))
    voltage_sigma = float(config["voltage_threshold_sigma"])
    occupancy_threshold = float(config["channel_occupancy_threshold"])
    common_threshold = float(config["common_median_threshold_sigma"])
    n_common_channels = max(1, len(noise))
    common_median_sd = fallback_noise * np.sqrt(np.pi / 2.0) / np.sqrt(n_common_channels)
    saturation_threshold = float(config["saturation_occupancy_threshold"])
    burst_hf_min = float(config.get("burst_hf_occupancy_min", 0.10))
    exempt_spans = _pulse_exemption_spans(pulses, recording_id, config)
    exempt_frame_spans: list[tuple[int, int]] = sorted(
        (max(0, int(np.floor(s * fs))), min(stop_frame, int(np.ceil(e * fs))))
        for s, e in exempt_spans
        if e > s
    )
    exempt_df = (
        pd.DataFrame(exempt_spans, columns=["start_s", "stop_s"]) if exempt_spans else None
    )
    candidate_rows: list[dict[str, Any]] = []

    all_ids = good_qc["channel_id"].tolist()
    all_noise = good_qc["mad_sigma_count"].to_numpy(float) if "mad_sigma_count" in good_qc else np.full(len(all_ids), fallback_noise)
    all_noise = np.where(np.isfinite(all_noise) & (all_noise > 0), all_noise, fallback_noise)
    all_medians = good_qc["median_count"].to_numpy(float) if "median_count" in good_qc else None

    routed = recording.select_channels([available[ch] for ch in all_ids])
    index = {ch: i for i, ch in enumerate(all_ids)}
    subset = [index[str(ch)] for ch in selected_ids]
    review_ratio = float(config.get("rms_review_ratio", 3.0))
    if not np.isfinite(review_ratio) or review_ratio <= 1:
        raise ValueError("rms_review_ratio must be greater than 1")
    use_hpf_rms = bool("rms_hpf_count" in good_qc and fs >= 1500.0)
    hpf_sos = None
    if use_hpf_rms:
        from scipy.signal import butter

        rms_reference = good_qc["rms_hpf_count"].to_numpy(float)
        hpf_sos = butter(3, 300.0 / (fs / 2.0), btype="highpass", output="sos")
    elif "rms_count" in good_qc:
        rms_reference = good_qc["rms_count"].to_numpy(float)
    else:
        rms_reference = None

    flat_top_min_s_cfg = config.get("flat_top_min_s")
    flat_top_enabled = flat_top_min_s_cfg is not None and float(flat_top_min_s_cfg) > 0
    flat_top_min_frames = max(8, int(np.ceil(float(flat_top_min_s_cfg or 0.0015) * fs)))
    flat_top_amp_sigma = float(config.get("flat_top_amplitude_sigma", 8.0))
    flat_top_max_step = float(config.get("flat_top_max_step_count", 0.0))

    scan_all = saturation_detection_enabled or rms_reference is not None or flat_top_enabled
    rail_frames = np.zeros(len(all_ids), dtype=np.int64)
    flat_top_frames = np.zeros(len(all_ids), dtype=np.int64)
    open_run = np.full(len(all_ids), -1, dtype=np.int64)
    open_flat_run = np.full(len(all_ids), -1, dtype=np.int64)
    prev_last_sample: np.ndarray | None = None
    prev_last_high: np.ndarray | None = None
    voltage_hpf_hz = float(config.get("voltage_scan_hpf_hz", 1.0))
    voltage_hpf_min_frames = max(64, int(round(fs / max(voltage_hpf_hz, 0.25))))
    voltage_hpf_sos = None
    if fs > max(20.0, 2.5 * voltage_hpf_hz) and voltage_hpf_hz > 0:
        from scipy.signal import butter

        voltage_hpf_sos = butter(2, voltage_hpf_hz / (fs / 2.0), btype="highpass", output="sos")

    min_run_s = float(config.get("local_saturation_min_s", 0.005))
    if not np.isfinite(min_run_s) or min_run_s <= 0:
        raise ValueError("local_saturation_min_s must be positive")
    min_run = max(1, int(np.ceil(min_run_s * fs)))

    def _is_fully_exempt(s_sec: float, e_sec: float) -> bool:
        return bool(exempt_spans) and not subtract_bad_intervals(s_sec, e_sec, exempt_df)

    def finish_run(ch: int, end: int) -> None:
        start = int(open_run[ch])
        if end - start >= min_run:
            s_sec, e_sec = start / fs, end / fs
            fully_exempt = _is_fully_exempt(s_sec, e_sec)
            triage = "known_stimulus_pulse" if fully_exempt else "rail_or_clipping"
            reason = "known_stimulus_pulse" if fully_exempt else "saturation"
            candidate_rows.append(
                dict(
                    recording_id=recording_id,
                    channel_id=all_ids[ch],
                    start_s=s_sec,
                    stop_s=e_sec,
                    reason=reason,
                    source="channel_rail_scan",
                    triage_class=triage,
                )
            )
        open_run[ch] = -1

    def finish_flat_run(ch: int, end: int) -> None:
        # open_flat_run stores the first zero-step index ( plateau starts 1 sample earlier )
        start = max(0, int(open_flat_run[ch]) - 1)
        if end - start >= flat_top_min_frames:
            s_sec, e_sec = start / fs, end / fs
            fully_exempt = _is_fully_exempt(s_sec, e_sec)
            triage = "known_stimulus_pulse" if fully_exempt else "rail_or_clipping"
            reason = "known_stimulus_pulse" if fully_exempt else "flat_top_clipping"
            candidate_rows.append(
                dict(
                    recording_id=recording_id,
                    channel_id=all_ids[ch],
                    start_s=s_sec,
                    stop_s=e_sec,
                    reason=reason,
                    source="channel_flat_top_scan",
                    triage_class=triage,
                )
            )
        open_flat_run[ch] = -1

    if scan_all:
        scan_chunk_frames = min(scan_chunk_frames, max(1, 16_000_000 // len(all_ids)))
    voltage_hpf_frames = 0
    read_frames = _scan_read_frames(recording, scan_chunk_frames)
    baseline_near_rail = np.zeros(len(all_ids), dtype=bool)
    scan_source = routed if scan_all else selected
    columns = None
    if read_frames > scan_chunk_frames and scan_source.get_num_channels() * 2 >= recording.get_num_channels():
        # HDF5 fancy indexing on a dense, reordered selection can cost much
        # more than one contiguous read. Preserve QC order in memory.
        by_id = {str(ch): i for i, ch in enumerate(recording.channel_ids)}
        columns = [by_id[str(ch)] for ch in scan_source.channel_ids]
        scan_source = recording
    for chunk_start, raw in _scan_windows(
        scan_source, stop_frame, scan_chunk_frames, read_frames, columns
    ):
        chunk_stop = chunk_start + len(raw)
        if rms_reference is not None and (not use_hpf_rms or len(raw) >= 64):
            keep_rms = np.ones(len(raw), dtype=bool)
            if exempt_frame_spans:
                for pf0, pf1 in exempt_frame_spans:
                    if pf1 <= chunk_start:
                        continue
                    if pf0 >= chunk_stop:
                        break
                    lo = max(0, pf0 - chunk_start)
                    hi = min(len(raw), pf1 - chunk_start)
                    if hi > lo:
                        keep_rms[lo:hi] = False
            n_keep_rms = int(np.count_nonzero(keep_rms))
            min_rms_frames = 64 if use_hpf_rms else 2
            if n_keep_rms >= min_rms_frames:
                if use_hpf_rms and hpf_sos is not None and len(raw) >= 64:
                    from scipy.signal import sosfiltfilt

                    raw_hpf_in = raw.astype(np.float32, copy=not keep_rms.all())
                    if not keep_rms.all():
                        # Linearly bridge known stimulus pulse spans before zero-phase HPF
                        # so pulse artifacts do not ring into neighboring clean frames.
                        bad_edges = np.flatnonzero(np.diff(np.concatenate(([False], ~keep_rms, [False]))))
                        for b0, b1 in zip(bad_edges[0::2], bad_edges[1::2]):
                            n_b = int(b1 - b0)
                            if b0 > 0 and b1 < len(raw_hpf_in):
                                left_v = raw_hpf_in[b0 - 1]
                                right_v = raw_hpf_in[b1]
                                t_frac = (np.arange(1, n_b + 1, dtype=np.float32) / float(n_b + 1))[:, None]
                                raw_hpf_in[b0:b1] = left_v + t_frac * (right_v - left_v)
                            elif b0 > 0:
                                raw_hpf_in[b0:b1] = raw_hpf_in[b0 - 1]
                            elif b1 < len(raw_hpf_in):
                                raw_hpf_in[b0:b1] = raw_hpf_in[b1]
                    rms = _highpass_rms_by_channel(raw_hpf_in, keep_rms, hpf_sos, sosfiltfilt)
                    del raw_hpf_in
                else:
                    rms = np.std(raw[keep_rms], axis=0, dtype=np.float32)
                ratios = np.divide(rms, rms_reference, out=np.full(len(all_ids), np.nan),
                                   where=rms_reference > 0)
                for ch in np.flatnonzero((ratios >= review_ratio) | (ratios <= 1 / review_ratio)):
                    candidate_rows.append(dict(
                        recording_id=recording_id, channel_id=all_ids[ch],
                        start_s=chunk_start / fs, stop_s=chunk_stop / fs,
                        reason="high_rms" if ratios[ch] >= review_ratio else "low_rms",
                        source="channel_noise_review", rms_count=float(rms[ch]), rms_ratio=float(ratios[ch]),
                        triage_class="channel_drift_review",
                    ))
        if saturation_detection_enabled:
            if float(adc_min) >= 0.0 and len(raw) > 0 and float(np.min(raw)) < -1.0:
                raise ValueError(
                    f"Recording {recording_id!r} contains negative trace samples "
                    f"(min={float(np.min(raw)):.2f}) while unsigned ADC rails "
                    f"adc_min_count={adc_min}, adc_max_count={adc_max} are configured. "
                    "Pre-centered or bandpass-filtered float traces cannot be scanned against "
                    "unsigned ADC rails; pass raw uncentered traces or configure matching rails."
                )
            rails = (raw <= adc_min) | (raw >= adc_max)
            rail_frames += np.count_nonzero(rails, axis=0)
            saturation = np.mean(rails, axis=1)
            transitions = np.empty_like(rails)
            transitions[0] = rails[0] != (open_run >= 0)
            transitions[1:] = rails[1:] != rails[:-1]
            for frame, ch in zip(*np.nonzero(transitions)):
                if rails[frame, ch]:
                    open_run[ch] = chunk_start + frame
                else:
                    finish_run(ch, chunk_start + frame)
        else:
            saturation = np.zeros(len(raw), dtype=float)

        if flat_top_enabled and len(raw) > 0:
            raw_f = raw.astype(np.float32, copy=False)
            ch_med = all_medians if all_medians is not None else np.median(raw_f, axis=0)
            fast_win = max(3, int(round(0.050 * fs)))
            if len(raw_f) >= fast_win:
                from scipy.ndimage import uniform_filter1d

                local_base = uniform_filter1d(raw_f, size=fast_win, axis=0, mode="nearest")
                np.subtract(raw_f, local_base, out=local_base)
                local_excursion = np.abs(local_base, out=local_base)
                del local_base
            else:
                local_excursion = np.abs(raw_f - ch_med[None, :])
            # Guard against slow LFP waves / DC drift on ~1 Hz hardware-HPF wideband files:
            # trigger flat_top_clipping on fast local excursion above HPF MAD OR proximity to ADC rails.
            high_excursion = local_excursion >= (flat_top_amp_sigma * all_noise[None, :])
            del local_excursion
            if all_medians is not None and high_excursion.any():
                # A real large pulse also shifts the moving mean on either
                # side of it. Do not grow those shoulders across an idle
                # baseline plateau. Use the independent QC baseline only.
                delta = np.subtract(raw_f, all_medians, dtype=np.float32)
                high_excursion &= ~(np.abs(delta, out=delta) < all_noise)
                del delta
            if saturation_detection_enabled:
                rail_margin = max(16.0, 0.02 * (adc_max - adc_min))
                low, high = adc_min + rail_margin, adc_max - rail_margin
                # Storage width can exceed the ADC resolution. A rail band
                # containing the channel baseline cannot by itself establish
                # clipping. Keep fast excursions and exact digital rail hits.
                baseline_near_rail |= (ch_med <= low) | (ch_med >= high)
                near_rail = ((raw_f <= low) & (ch_med > low)) | ((raw_f >= high) & (ch_med < high))
                high_excursion |= near_rail
                del near_rail
            elif len(raw_f) < fast_win:
                high_excursion = high_excursion | (
                    np.abs(raw_f - ch_med[None, :]) >= (flat_top_amp_sigma * all_noise[None, :])
                )
            diffs_back = np.empty_like(raw_f)
            diffs_back[0] = np.inf
            prev_high = np.zeros(len(all_ids), dtype=bool)
            if prev_last_sample is not None:
                diffs_back[0] = np.abs(raw_f[0] - prev_last_sample)
                prev_high = (
                    prev_last_high
                    if prev_last_high is not None
                    else (np.abs(prev_last_sample - ch_med) >= (flat_top_amp_sigma * all_noise))
                )
            if len(raw_f) > 1:
                np.subtract(raw_f[1:], raw_f[:-1], out=diffs_back[1:])
                np.abs(diffs_back[1:], out=diffs_back[1:])
            prev_sample_high = np.empty_like(high_excursion)
            prev_sample_high[0] = prev_high
            if len(raw_f) > 1:
                prev_sample_high[1:] = high_excursion[:-1]
            # Require contiguous zero-derivative steps seeded by high excursion (or continuing
            # an open flat-top run from the previous chunk) and latch across the full flat plateau
            # so long (>50 ms) analog clipping plateaus are not self-canceled by the local boxcar.
            step_flat = diffs_back <= flat_top_max_step
            del diffs_back
            flat_seed = high_excursion & prev_sample_high & step_flat
            if len(raw_f) > 0:
                continuing = (open_flat_run >= 0) & step_flat[0]
                if np.any(continuing):
                    flat_seed[0, continuing] = True
            flat_mask = _expand_flat_seeds(step_flat, flat_seed)
            if saturation_detection_enabled:
                # Avoid double-reporting samples already pinned at the digital ADC rails.
                flat_mask &= ~((raw <= adc_min) | (raw >= adc_max))
            flat_top_frames += np.count_nonzero(flat_mask, axis=0)
            f_trans = np.empty_like(flat_mask)
            f_trans[0] = flat_mask[0] != (open_flat_run >= 0)
            f_trans[1:] = flat_mask[1:] != flat_mask[:-1]
            for frame, ch in zip(*np.nonzero(f_trans)):
                if flat_mask[frame, ch]:
                    open_flat_run[ch] = chunk_start + frame
                else:
                    finish_flat_run(ch, chunk_start + frame)
            prev_last_sample = raw_f[-1].copy()
            prev_last_high = high_excursion[-1].copy()
            del raw_f, flat_mask, f_trans, flat_seed, step_flat, prev_sample_high, high_excursion

        traces = raw[:, subset] if scan_all else raw
        traces_f = traces.astype(np.float32, copy=False)
        voltage_hpf_applied = voltage_hpf_sos is not None and len(traces_f) >= voltage_hpf_min_frames
        if voltage_hpf_applied:
            voltage_hpf_frames += len(traces_f)
            from scipy.signal import sosfiltfilt

            tr_centered = traces_f - np.median(traces_f, axis=0, keepdims=True)
            padlen = min(len(tr_centered) - 1, 3 * (2 * len(voltage_hpf_sos) + 1))
            hp_traces = sosfiltfilt(voltage_hpf_sos, tr_centered, axis=0, padlen=padlen).astype(
                np.float32, copy=False
            )
            centered = hp_traces - np.median(hp_traces, axis=0, keepdims=True)
        else:
            centered = traces_f - np.median(traces_f, axis=0, keepdims=True)
        common_trace = np.median(centered, axis=1, keepdims=True)
        occupancy = np.mean(np.abs(centered) >= voltage_sigma * noise[None, :], axis=1)
        common = np.abs(common_trace[:, 0]) / max(common_median_sd, np.finfo(float).eps)
        if len(traces_f) > 1:
            # Subtract instantaneous common mode first: a non-biological reference/perfusion
            # jolt moves channels together (residual ~ noise), whereas a biological network
            # burst carries spatially independent, asynchronous fast action potentials.
            cmr_residual = centered - common_trace
            fast_dv = np.abs(np.diff(cmr_residual, axis=0, prepend=cmr_residual[:1]))
            hf_active = fast_dv >= (4.5 * np.sqrt(2.0) * noise[None, :])
        else:
            hf_active = np.zeros_like(traces_f, dtype=bool)
        chunk_exempt_mask: np.ndarray | None = None
        if exempt_spans:
            chunk_exempt_mask = np.zeros(len(traces), dtype=bool)
            chunk_t0 = chunk_start / fs
            chunk_t1 = chunk_stop / fs
            for ex_s, ex_e in exempt_spans:
                if ex_e <= chunk_t0:
                    continue
                if ex_s >= chunk_t1:
                    break
                i0 = max(0, int(np.floor(ex_s * fs)) - chunk_start)
                i1 = min(len(traces), int(np.ceil(ex_e * fs)) - chunk_start)
                if i1 > i0:
                    chunk_exempt_mask[i0:i1] = True
        for local_start in range(0, len(traces), bin_frames):
            local_stop = min(len(traces), local_start + bin_frames)
            max_occupancy = float(np.max(occupancy[local_start:local_stop]))
            max_common = float(np.max(common[local_start:local_stop]))
            max_saturation = float(np.max(saturation[local_start:local_stop]))
            reasons: list[str] = []
            if max_occupancy >= occupancy_threshold:
                reasons.append("cross_channel_voltage")
            if max_common >= common_threshold:
                reasons.append("common_median")
            if max_saturation >= saturation_threshold:
                reasons.append("saturation")
            if reasons:
                absolute_start = (chunk_start + local_start) / fs
                absolute_stop = (chunk_start + local_stop) / fs
                hf_occ = float(np.mean(np.any(hf_active[local_start:local_stop], axis=0)))
                overlaps_pulse = _overlaps_any_span(absolute_start, absolute_stop, exempt_spans)
                has_non_exempt_sat = False
                if overlaps_pulse and "saturation" in reasons and chunk_exempt_mask is not None:
                    non_exempt = ~chunk_exempt_mask[local_start:local_stop]
                    if np.any(non_exempt):
                        has_non_exempt_sat = bool(
                            np.any(saturation[local_start:local_stop][non_exempt] >= saturation_threshold)
                        )
                if overlaps_pulse and not has_non_exempt_sat:
                    triage = "known_stimulus_pulse"
                    reason_str = "known_stimulus_pulse"
                elif "saturation" in reasons:
                    triage = "rail_or_clipping"
                    reason_str = ";".join(reasons)
                elif hf_occ >= burst_hf_min:
                    triage = "likely_biological_burst"
                    reason_str = ";".join(reasons)
                else:
                    triage = "likely_non_biological_artifact"
                    reason_str = ";".join(reasons)
                candidate_rows.append(
                    {
                        "recording_id": recording_id,
                        "start_s": absolute_start,
                        "stop_s": absolute_stop,
                        "reason": reason_str,
                        "source": "voltage_scan",
                        "max_channel_occupancy": max_occupancy,
                        "max_common_median_sigma": max_common,
                        "unfiltered_integer_adc": not voltage_hpf_applied and raw.dtype.kind in "iu",
                        "max_saturation_occupancy": max_saturation,
                        "hf_spike_occupancy": hf_occ,
                        "triage_class": triage,
                    }
                )

    for ch in np.flatnonzero(open_run >= 0):
        finish_run(ch, stop_frame)
    for ch in np.flatnonzero(open_flat_run >= 0):
        finish_flat_run(ch, stop_frame)

    candidate_columns = [
        "channel_id",
        "recording_id",
        "start_s",
        "stop_s",
        "reason",
        "source",
        "rms_count",
        "rms_ratio",
        "max_channel_occupancy",
        "max_common_median_sigma",
        "unfiltered_integer_adc",
        "max_saturation_occupancy",
        "hf_spike_occupancy",
        "triage_class",
    ]
    if len(parts) > 1:
        seam_margin_s = float(config.get("multi_h5_seam_margin_s", 0.030))
        if seam_margin_s > 0.0:
            seam_t = 0.0
            for seg_path in parts[:-1]:
                try:
                    seg_rec = load_recording(
                        seg_path,
                        reader=str(config.get("reader", "auto")),
                        reader_kwargs=config.get("reader_kwargs"),
                    )
                    seam_t += float(seg_rec.get_total_duration())
                except Exception:
                    break
                if 0.0 < seam_t < scan_stop_s:
                    candidate_rows.append(
                        dict(
                            recording_id=recording_id,
                            channel_id=None,
                            start_s=max(0.0, seam_t - seam_margin_s),
                            stop_s=min(scan_stop_s, seam_t + seam_margin_s),
                            reason="multi_h5_concat_seam",
                            source="multi_h5_concat_seam",
                            triage_class="multi_h5_seam",
                        )
                    )
            hard_mask_reasons = hard_mask_reasons | {"multi_h5_concat_seam"}
            config = {**config, "hard_mask_candidate_reasons": sorted(hard_mask_reasons)}

    candidates = pd.DataFrame(candidate_rows, columns=candidate_columns)
    n_limited = _qualify_common_median_bins(candidates, common_median_sd)
    merged, n_hard_candidate_bins = build_bad_intervals_from_candidates(
        candidates,
        recording_id=recording_id,
        duration_s=scan_stop_s,
        config=config,
        events=events,
        pulses=pulses,
    )
    shared_time_mask = bad_for_recording(merged, recording_id)
    masked_seconds = float((shared_time_mask.stop_s - shared_time_mask.start_s).sum())
    shared_only = bad_for_recording(merged, recording_id, channel_ids=())
    shared_seconds = float((shared_only.stop_s - shared_only.start_s).sum())
    summary: dict[str, Any] = {
        "recording_id": recording_id,
        "shared_bad_duration_s": shared_seconds,
        "shared_bad_fraction": shared_seconds / scan_stop_s if scan_stop_s else 0.0,
        "additional_local_bad_duration_s": masked_seconds - shared_seconds,
        "additional_local_bad_fraction": (masked_seconds - shared_seconds) / scan_stop_s if scan_stop_s else 0.0,
        "rms_scan_window_s": scan_chunk_frames / fs,
        "scan_read_frames": read_frames,
        "scan_dense_read": columns is not None,
        "n_baselines_near_adc_rail": int(baseline_near_rail.sum()),
        "common_median_sd_count": float(common_median_sd),
        "n_adc_resolution_limited_bins": n_limited,
        "voltage_scan_hpf_hz": voltage_hpf_hz,
        "voltage_scan_hpf_applied_s": voltage_hpf_frames / fs,
        "qc_reference_window_s": float(good_qc.qc_reference_window_s.iloc[0]) if "qc_reference_window_s" in good_qc else None,
        "scan_duration_s": scan_stop_s,
        "recording_duration_s": float(duration_s),
        "full_recording_scanned": bool(np.isclose(scan_stop_s, duration_s)),
        "n_scan_channels": int(selected.get_num_channels()),
        "n_rms_scan_channels": len(all_ids) if rms_reference is not None else 0,
        "n_channel_noise_review_windows": int((candidates["source"] == "channel_noise_review").sum()),
        "rms_review_ratio": review_ratio,
        "n_saturation_scan_channels": len(all_ids) if saturation_detection_enabled else 0,
        "local_saturation_min_s": min_run_s,
        "flat_top_detection_enabled": bool(flat_top_enabled),
        "rail_duration_s_by_channel": dict(zip(all_ids, rail_frames / fs)) if saturation_detection_enabled else {},
        "flat_top_duration_s_by_channel": dict(zip(all_ids, flat_top_frames / fs)) if flat_top_enabled else {},
        "n_stimulus_exempt_candidates": int((candidates["triage_class"] == "known_stimulus_pulse").sum()),
        "n_likely_biological_burst_bins": int((candidates["triage_class"] == "likely_biological_burst").sum()),
        "n_likely_non_biological_artifact_bins": int((candidates["triage_class"] == "likely_non_biological_artifact").sum()),
        "mask_scope": "null channel_id = all channels; channel_id = local; joint analyses use the union of retained channels",
        "n_candidate_bins": len(candidates),
        "n_hard_mask_candidate_bins": n_hard_candidate_bins,
        "hard_mask_candidate_reasons": sorted(hard_mask_reasons),
        "saturation_detection_enabled": bool(saturation_detection_enabled),
        "candidate_policy": (
            "cross-channel/common-mode events are diagnostic candidates; only configured hard "
            "reasons plus condition transitions enter bad_intervals (known stimulus pulses are exempted)"
        ),
        "n_bad_intervals": len(merged),
        "bad_duration_s": masked_seconds,
        "bad_fraction": masked_seconds / scan_stop_s if scan_stop_s else 0.0,
    }
    if bool(config.get("closed_loop_channel_demotion", False)):
        effective_qc, merged, demotion_report = reconcile_channel_qc_with_artifacts(
            channel_qc=qc,
            candidates=candidates,
            scan_summary=summary,
            config=config,
            events=events,
            pulses=pulses,
        )
        demotion_report = {
            **demotion_report,
            "effective_good_channel_ids": sorted(
                effective_qc.loc[effective_qc["is_good"], "channel_id"].astype(str).tolist()
            ),
        }
        shared_time_mask = bad_for_recording(merged, recording_id)
        masked_seconds = float((shared_time_mask.stop_s - shared_time_mask.start_s).sum())
        shared_only = bad_for_recording(merged, recording_id, channel_ids=())
        shared_seconds = float((shared_only.stop_s - shared_only.start_s).sum())
        summary.update(
            {
                "shared_bad_duration_s": shared_seconds,
                "shared_bad_fraction": shared_seconds / scan_stop_s if scan_stop_s else 0.0,
                "additional_local_bad_duration_s": masked_seconds - shared_seconds,
                "additional_local_bad_fraction": (masked_seconds - shared_seconds) / scan_stop_s if scan_stop_s else 0.0,
                "n_bad_intervals": len(merged),
                "bad_duration_s": masked_seconds,
                "bad_fraction": masked_seconds / scan_stop_s if scan_stop_s else 0.0,
                "n_effective_good_channels": int(effective_qc["is_good"].sum()),
                "closed_loop_demotion": demotion_report,
            }
        )
    return merged, candidates, summary
