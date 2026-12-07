from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .io import load_recording, recording_channel_table


def robust_z(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    center = np.nanmedian(values)
    scale = 1.4826 * np.nanmedian(np.abs(values - center))
    if not np.isfinite(scale) or scale == 0:
        return np.zeros_like(values)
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


def _channel_metrics(
    traces: np.ndarray, adc_min: float | None, adc_max: float | None
) -> dict[str, np.ndarray]:
    # float32 is sufficient at 10-bit ADC resolution and avoids large temporary
    # arrays for 700-1000 channel recordings.
    traces_f = traces.astype(np.float32, copy=False)
    median = np.median(traces_f, axis=0)
    centered = traces_f - median
    mad_sigma = 1.4826 * np.median(np.abs(centered), axis=0)
    rms = np.sqrt(np.mean(centered**2, axis=0))
    # Full quantile sorting is memory-hungry. A deterministic temporal
    # subsample is adequate for first-pass distribution diagnostics.
    quantile_source = traces_f[::10]
    p01, p99 = np.quantile(quantile_source, [0.01, 0.99], axis=0)
    flat_fraction = np.mean(np.diff(traces, axis=0) == 0, axis=0)
    if adc_min is None or adc_max is None:
        saturation_fraction = np.zeros(traces.shape[1], dtype=float)
    else:
        saturation_fraction = np.mean((traces <= adc_min) | (traces >= adc_max), axis=0)
    return {
        "median_count": median,
        "mad_sigma_count": mad_sigma,
        "rms_count": rms,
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
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute channel QC from auditable, distributed chunks of a large recording.

    This is the fast first-pass QC. A separate full-recording artifact scan is
    required before production sorting.
    """
    h5_path = Path(h5_path)
    recording_id = recording_id or h5_path.stem
    recording = load_recording(
        h5_path,
        reader=str(qc_config.get("reader", "auto")),
        reader_kwargs=qc_config.get("reader_kwargs"),
    )
    fs = float(recording.sampling_frequency)
    duration_s = recording.get_total_duration()
    chunk_s = float(qc_config["chunk_duration_s"])
    starts = choose_qc_chunks(
        duration_s=duration_s,
        chunk_duration_s=chunk_s,
        n_uniform=int(qc_config["n_uniform_chunks"]),
        events=events,
        include_condition_midpoints=bool(qc_config.get("include_condition_midpoints", True)),
    )
    adc_min = qc_config.get("adc_min_count")
    adc_max = qc_config.get("adc_max_count")
    adc_min = float(adc_min) if adc_min is not None else None
    adc_max = float(adc_max) if adc_max is not None else None
    chunk_frames = max(2, int(round(chunk_s * fs)))
    metric_chunks: dict[str, list[np.ndarray]] = {}
    chunk_rows: list[dict[str, Any]] = []

    for chunk_index, start_s in enumerate(starts):
        start_frame = int(round(start_s * fs))
        stop_frame = min(recording.get_num_frames(), start_frame + chunk_frames)
        traces = recording.get_traces(
            start_frame=start_frame,
            end_frame=stop_frame,
            return_in_uV=False,
        )
        metrics = _channel_metrics(traces, adc_min=adc_min, adc_max=adc_max)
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

    log_rms_z = robust_z(np.log1p(aggregate["rms_count"]))
    background = aggregate["mad_sigma_count"]
    peers = ((background > 0) & (aggregate["flat_fraction"] <= qc_config["flat_fraction_max"])
             & (aggregate["saturation_fraction"] <= qc_config["saturation_fraction_max"]))
    reference = float(np.median(background[peers])) if peers.any() else np.nan
    ratio = background / reference
    noisy_z = log_rms_z > float(qc_config["noisy_log_rms_robust_z"])
    noisy = ((noisy_z & (ratio >= qc_config.get("noisy_mad_ratio_support", 1.5)))
             | (ratio >= qc_config.get("noisy_mad_ratio_max", 4.0)))
    dead = ((log_rms_z < float(qc_config["dead_log_rms_robust_z"]))
            | ((background > 0) & (ratio <= qc_config.get("dead_mad_ratio_min", 0.25))))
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
        "sampled_fraction": coverage / duration_s,
        "n_noise_review_channels": int(channel_qc["noise_review"].sum()),
        "sampled_chunk_seconds_total": sampled_seconds_total,
        "n_good_channels": int(channel_qc["is_good"].sum()),
        "n_excluded_channels": int((~channel_qc["is_good"]).sum()),
        "geometry_available": bool(channel_qc["geometry_available"].all()),
        "scope_warning": "Sampled QC only; run full artifact scan before production sorting",
        "saturation_detection_enabled": adc_min is not None and adc_max is not None,
    }
    return channel_qc, pd.DataFrame(chunk_rows), summary
