from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .io import load_recording, recording_channel_table


def robust_z(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if not np.any(np.isfinite(values)):
        return np.full_like(values, np.nan, dtype=float)
    center = np.nanmedian(values)
    scale = 1.4826 * np.nanmedian(np.abs(values - center))
    if not np.isfinite(scale) or scale == 0:
        return np.where(np.isfinite(values), 0.0, np.nan)
    return (values - center) / scale


def choose_qc_chunks(
    duration_s: float,
    chunk_duration_s: float,
    n_uniform: int,
    events: pd.DataFrame | None = None,
    include_condition_midpoints: bool = True,
) -> np.ndarray:
    if duration_s <= chunk_duration_s:
        return np.array([0.0])
    margin = chunk_duration_s / 2
    starts = np.linspace(margin, duration_s - margin, max(1, n_uniform)) - margin
    if include_condition_midpoints and events is not None and not events.empty:
        midpoint_starts = (
            (events["start_s"].to_numpy(float) + events["stop_s"].to_numpy(float)) / 2 - margin
        )
        starts = np.concatenate([starts, midpoint_starts])
    starts = np.clip(starts, 0, duration_s - chunk_duration_s)
    return np.unique(np.round(starts, 6))


def _bridge_masked_spans(traces_f: np.ndarray, keep_mask: np.ndarray) -> np.ndarray:
    """Linearly bridge excluded pulse spans in-place on a float32 copy so HPF sees no splice jump."""
    if bool(np.all(keep_mask)):
        return traces_f
    out = traces_f.astype(np.float32, copy=True)
    n = len(out)
    bad = ~keep_mask
    # Find contiguous False runs in keep_mask
    padded = np.concatenate(([False], bad, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    stops = np.flatnonzero(diff == -1)
    for lo, hi in zip(starts, stops, strict=True):
        has_left = lo > 0
        has_right = hi < n
        if has_left and has_right:
            v_l = out[lo - 1]
            v_r = out[hi]
            alpha = (np.arange(1, hi - lo + 1, dtype=np.float32) / float(hi - lo + 1))[:, None]
            out[lo:hi] = (1.0 - alpha) * v_l[None, :] + alpha * v_r[None, :]
        elif has_left:
            out[lo:hi] = out[lo - 1]
        elif has_right:
            out[lo:hi] = out[hi]
    return out


def _channel_metrics(
    traces: np.ndarray,
    adc_min: float | None,
    adc_max: float | None,
    fs: float | None = None,
    keep_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    # float32 is sufficient at 10-bit ADC resolution and avoids large temporary
    # arrays for 700-1000 channel recordings.
    traces_f = traces.astype(np.float32, copy=False)
    if keep_mask is not None and len(keep_mask) == len(traces) and not bool(np.all(keep_mask)):
        km = np.asarray(keep_mask, dtype=bool)
        clean_f = traces_f[km]
        clean_raw = traces[km]
        median = np.median(clean_f, axis=0)
        bridged = _bridge_masked_spans(traces_f, km)
        centered_full = bridged - median
        centered = clean_f - median
        pair_mask = km[:-1] & km[1:]
        if np.any(pair_mask):
            flat_fraction = np.mean((traces[1:] == traces[:-1])[pair_mask], axis=0)
        else:
            flat_fraction = np.zeros(traces.shape[1], dtype=float)
    else:
        km = None
        clean_f = traces_f
        clean_raw = traces
        median = np.median(traces_f, axis=0)
        centered_full = traces_f - median
        centered = centered_full
        flat_fraction = np.mean(np.diff(traces, axis=0) == 0, axis=0)
    if fs is not None and float(fs) >= 1500.0 and len(centered_full) >= 64:
        from scipy.signal import butter, sosfiltfilt

        sos = butter(3, 300.0 / (float(fs) / 2.0), btype="highpass", output="sos")
        padlen = min(len(centered_full) - 1, 3 * (2 * len(sos) + 1))
        hp_full = sosfiltfilt(sos, centered_full, axis=0, padlen=padlen).astype(np.float32, copy=False)
        hp = hp_full[km] if km is not None else hp_full
        hp_med = np.median(hp, axis=0, keepdims=True)
        mad_sigma = 1.4826 * np.median(np.abs(hp - hp_med), axis=0)
        rms_hpf = np.sqrt(np.mean((hp - hp_med) ** 2, axis=0))
    else:
        mad_sigma = 1.4826 * np.median(np.abs(centered), axis=0)
        rms_hpf = np.sqrt(np.mean(centered**2, axis=0))
    rms = np.sqrt(np.mean(centered**2, axis=0))
    # Full quantile sorting is memory-hungry. A deterministic temporal
    # subsample is adequate for first-pass distribution diagnostics.
    quantile_source = clean_f[::10] if len(clean_f) >= 10 else clean_f
    p01, p99 = np.quantile(quantile_source, [0.01, 0.99], axis=0)
    if adc_min is None or adc_max is None:
        saturation_fraction = np.zeros(traces.shape[1], dtype=float)
    else:
        saturation_fraction = np.mean((clean_raw <= adc_min) | (clean_raw >= adc_max), axis=0)
    return {
        "median_count": median,
        "mad_sigma_count": mad_sigma,
        "rms_count": rms,
        "rms_hpf_count": rms_hpf,
        "p01_count": p01,
        "p99_count": p99,
        "flat_fraction": flat_fraction,
        "saturation_fraction": saturation_fraction,
    }


def compute_sampled_qc(
    h5_path: str | Path,
    qc_config: dict[str, Any],
    events: pd.DataFrame | None = None,
    recording_id: str | None = None,
    pulses: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute channel QC from auditable, distributed chunks of a large recording.

    This is the fast first-pass QC. A separate full-recording artifact scan is
    required before production sorting. Known stimulus pulses (when supplied)
    are excluded from sampled chunk frames so periodic stimulation never causes
    all electrodes to fail `saturation_fraction_max`.
    """
    from .io import split_recording_paths

    parts = split_recording_paths(h5_path)
    recording_id = recording_id or parts[0].stem
    rec_events = events
    if rec_events is not None and not rec_events.empty and "recording_id" in rec_events.columns:
        sub_ev = rec_events.loc[rec_events["recording_id"].astype(str) == str(recording_id)]
        rec_events = sub_ev if not sub_ev.empty else None
    recording = load_recording(
        h5_path,
        reader=str(qc_config.get("reader", "auto")),
        reader_kwargs=qc_config.get("reader_kwargs"),
    )
    fs = float(recording.sampling_frequency)
    n_total_frames = int(recording.get_num_frames())
    if n_total_frames <= 0:
        raise ValueError(f"Recording {recording_id!r} has 0 frames; cannot compute sampled QC")
    duration_s = recording.get_total_duration()
    chunk_s = float(qc_config["chunk_duration_s"])
    starts = choose_qc_chunks(
        duration_s=duration_s,
        chunk_duration_s=chunk_s,
        n_uniform=int(qc_config["n_uniform_chunks"]),
        events=rec_events,
        include_condition_midpoints=bool(qc_config.get("include_condition_midpoints", True)),
    )
    pulse_frame_spans: list[tuple[int, int]] = []
    if pulses is not None and not pulses.empty:
        sub_p = pulses
        if "recording_id" in sub_p.columns:
            sub_p = sub_p.loc[sub_p["recording_id"].astype(str) == str(recording_id)]
        t_col = "pulse_time_s" if "pulse_time_s" in sub_p.columns else ("time_s" if "time_s" in sub_p.columns else None)
        if t_col is not None and not sub_p.empty:
            for row_p in sub_p.to_dict(orient="records"):
                tp = float(row_p[t_col])
                if not np.isfinite(tp):
                    continue
                b_pre_s = max(0.001, float(row_p.get("blank_before_ms", 1.0) or 1.0) / 1000.0)
                b_post_s = max(0.008, float(row_p.get("blank_after_ms", 5.0) or 5.0) / 1000.0)
                pf0 = max(0, int(np.floor((tp - b_pre_s) * fs)))
                pf1 = min(n_total_frames, int(np.ceil((tp + b_post_s) * fs)))
                if pf1 > pf0:
                    pulse_frame_spans.append((pf0, pf1))
                p_dur_ms = float(row_p.get("pulse_duration_ms", 0.0) or 0.0)
                if np.isfinite(p_dur_ms) and p_dur_ms > 0.0:
                    t_off = tp + p_dur_ms / 1000.0
                    of0 = max(0, int(np.floor((t_off - b_pre_s) * fs)))
                    of1 = min(n_total_frames, int(np.ceil((t_off + b_post_s) * fs)))
                    if of1 > of0:
                        pulse_frame_spans.append((of0, of1))
            pulse_frame_spans.sort()
    adc_min = qc_config.get("adc_min_count")
    adc_max = qc_config.get("adc_max_count")
    adc_min = float(adc_min) if adc_min is not None else None
    adc_max = float(adc_max) if adc_max is not None else None
    chunk_frames = max(2, int(round(chunk_s * fs)))
    metric_chunks: dict[str, list[np.ndarray]] = {}
    chunk_rows: list[dict[str, Any]] = []
    skipped_pulse_chunks: list[tuple[int, int, int, np.ndarray]] = []

    for chunk_index, start_s in enumerate(starts):
        start_frame = int(round(start_s * fs))
        stop_frame = min(n_total_frames, start_frame + chunk_frames)
        if stop_frame <= start_frame:
            continue
        traces = recording.get_traces(
            start_frame=start_frame,
            end_frame=stop_frame,
            return_in_uV=False,
        )
        keep_mask: np.ndarray | None = None
        if pulse_frame_spans:
            km = np.ones(len(traces), dtype=bool)
            for pf0, pf1 in pulse_frame_spans:
                if pf1 <= start_frame:
                    continue
                if pf0 >= stop_frame:
                    break
                lo = max(0, pf0 - start_frame)
                hi = min(len(traces), pf1 - start_frame)
                if hi > lo:
                    km[lo:hi] = False
            if int(np.count_nonzero(km)) >= 64:
                keep_mask = km
            else:
                skipped_pulse_chunks.append((chunk_index, start_frame, stop_frame, traces))
                continue
        metrics = _channel_metrics(
            traces, adc_min=adc_min, adc_max=adc_max, fs=fs, keep_mask=keep_mask
        )
        for name, values in metrics.items():
            metric_chunks.setdefault(name, []).append(values)
        eval_traces = traces[keep_mask] if keep_mask is not None else traces
        common_median = np.median(eval_traces.astype(np.float64), axis=1)
        common_median -= np.median(common_median)
        chunk_rows.append(
            {
                "recording_id": recording_id,
                "chunk_index": chunk_index,
                "start_s": start_frame / fs,
                "stop_s": stop_frame / fs,
                "n_frames": stop_frame - start_frame,
                "common_median_rms_count": float(np.sqrt(np.mean(common_median**2))),
                "channel_median_rms_count": float(np.median(metrics["rms_count"])),
                "channel_p95_rms_count": float(np.quantile(metrics["rms_count"], 0.95)),
                "median_saturation_fraction": float(np.median(metrics["saturation_fraction"])),
                "max_saturation_fraction": float(np.max(metrics["saturation_fraction"])),
            }
        )

    if not metric_chunks and skipped_pulse_chunks:
        for chunk_index, start_frame, stop_frame, traces in skipped_pulse_chunks:
            metrics = _channel_metrics(
                traces, adc_min=adc_min, adc_max=adc_max, fs=fs, keep_mask=None
            )
            for name, values in metrics.items():
                metric_chunks.setdefault(name, []).append(values)
            common_median = np.median(traces.astype(np.float64), axis=1)
            common_median -= np.median(common_median)
            chunk_rows.append(
                {
                    "recording_id": recording_id,
                    "chunk_index": chunk_index,
                    "start_s": start_frame / fs,
                    "stop_s": stop_frame / fs,
                    "n_frames": stop_frame - start_frame,
                    "common_median_rms_count": float(np.sqrt(np.mean(common_median**2))),
                    "channel_median_rms_count": float(np.median(metrics["rms_count"])),
                    "channel_p95_rms_count": float(np.quantile(metrics["rms_count"], 0.95)),
                    "median_saturation_fraction": float(np.median(metrics["saturation_fraction"])),
                    "max_saturation_fraction": float(np.max(metrics["saturation_fraction"])),
                }
            )

    aggregate = {
        name: np.median(np.stack(chunks, axis=0), axis=0) for name, chunks in metric_chunks.items()
    }
    channel_ids = np.asarray([str(item) for item in recording.channel_ids], dtype=object)

    log_rms_z = robust_z(np.log1p(aggregate["rms_hpf_count"]))
    background = aggregate["mad_sigma_count"]
    peers = ((background > 0) & (aggregate["flat_fraction"] <= qc_config["flat_fraction_max"])
             & (aggregate["saturation_fraction"] <= qc_config["saturation_fraction_max"]))
    reference = float(np.median(background[peers])) if peers.any() else np.nan
    ratio = background / reference
    noisy_z = log_rms_z > float(qc_config["noisy_log_rms_robust_z"])
    noisy = ((noisy_z & (ratio >= qc_config.get("noisy_mad_ratio_support", 1.5)))
             | (ratio >= qc_config.get("noisy_mad_ratio_max", 4.0)))
    is_flat = aggregate["flat_fraction"] > float(qc_config["flat_fraction_max"])
    dead = (log_rms_z < float(qc_config["dead_log_rms_robust_z"])) | (
        ~is_flat
        & np.isfinite(ratio)
        & (ratio <= qc_config.get("dead_mad_ratio_min", 0.25))
    )
    labels: list[str] = []
    reasons: list[str] = []
    for index in range(len(channel_ids)):
        current: list[str] = []
        if noisy[index]:
            current.append("noisy")
        if dead[index]:
            current.append("dead")
        if aggregate["flat_fraction"][index] > float(qc_config["flat_fraction_max"]):
            current.append("flat")
        if aggregate["saturation_fraction"][index] > float(qc_config["saturation_fraction_max"]):
            current.append("saturated")
        labels.append("good" if not current else "+".join(current))
        reasons.append("" if not current else ";".join(current))

    channel_qc = pd.DataFrame(
        {
            "recording_id": recording_id,
            "channel_id": channel_ids,
            **aggregate,
            "log_rms_robust_z": log_rms_z,
            "background_mad_ratio": ratio,
            "noise_review": (noisy_z | (ratio >= 2)) & ~noisy,
            "qc_label": labels,
            "is_good": np.array(labels) == "good",
            "exclusion_reason": reasons,
            "qc_scope": "sampled_chunks",
            "qc_reference_window_s": min(chunk_frames, recording.get_num_frames()) / fs,
        }
    )
    mapping = recording_channel_table(recording)
    channel_qc = channel_qc.merge(mapping, on="channel_id", how="left", validate="one_to_one")

    sampled_seconds_total = float(
        sum(row["stop_s"] - row["start_s"] for row in chunk_rows)
    )
    coverage = 0.0
    coverage_stop = 0.0
    for row in sorted(chunk_rows, key=lambda item: item["start_s"]):
        coverage += max(0.0, float(row["stop_s"]) - max(float(row["start_s"]), coverage_stop))
        coverage_stop = max(coverage_stop, float(row["stop_s"]))
    summary = {
        "recording_id": recording_id,
        "sampling_rate_hz": fs,
        "duration_s": duration_s,
        "n_channels": int(recording.get_num_channels()),
        "n_sampled_chunks": int(len(starts)),
        "qc_scope": "sampled_chunks",
        "sampled_duration_s": coverage,
        "sampled_fraction": coverage / duration_s if duration_s > 0 else 0.0,
        "n_noise_review_channels": int(channel_qc["noise_review"].sum()),
        "sampled_chunk_seconds_total": sampled_seconds_total,
        "n_good_channels": int(channel_qc["is_good"].sum()),
        "n_excluded_channels": int((~channel_qc["is_good"]).sum()),
        "geometry_available": bool(channel_qc["geometry_available"].all()),
        "scope_warning": "Sampled QC only; run full artifact scan before production sorting",
        "saturation_detection_enabled": adc_min is not None and adc_max is not None,
    }
    return channel_qc, pd.DataFrame(chunk_rows), summary
