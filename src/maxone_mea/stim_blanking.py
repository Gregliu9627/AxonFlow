"""Stimulus pulse resolution, pre-filter artifact interpolation, and opto Becquerel audit.

Supports all three experimental pulse-timing sources simultaneously:
1. MaxOne ``.raw.h5`` internal event/stimulation datasets (``/data_store/data0000/events``);
2. Lab-notebook regular pulse-train specifications (``start_s``, ``frequency_hz``, ``n_pulses`` / ``stop_s``);
3. External TTL / CSV / Parquet pulse timestamp tables (``pulse_time_s`` / ``time_s``).

Pre-filter narrow interpolation blanking (default ``[-0.2 ms, +1.5 ms]``) bridges
saturated electrical stimulation pulses BEFORE zero-phase AP bandpass filtering,
preventing backward/forward IIR filter ringing from corrupting monosynaptic and
polysynaptic evoked spikes in the ``2-50 ms`` post-stimulus window.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from .contracts import read_table
from .io import DATASTORE, inspect_maxwell_h5


PULSE_COLUMNS = (
    "recording_id",
    "pulse_id",
    "train_id",
    "stim_type",
    "pulse_time_s",
    "blank_before_ms",
    "blank_after_ms",
    "source",
)


def extract_maxwell_h5_pulses(
    h5_path: str | Path,
    recording_id: str | None = None,
    *,
    default_stim_type: str = "electrical",
    default_blank_before_ms: float = 0.2,
    default_blank_after_ms: float = 1.5,
) -> pd.DataFrame:
    """Extract hardware stimulation / TTL event timestamps stored inside a MaxOne H5."""
    path = Path(h5_path).resolve()
    info = inspect_maxwell_h5(path, hash_mode="none")
    rec_id = str(recording_id or info.recording_id)
    with h5py.File(path, "r") as handle:
        events_path = f"{DATASTORE}/events"
        if events_path not in handle:
            return pd.DataFrame(columns=PULSE_COLUMNS)
        ds = handle[events_path]
        if len(ds) == 0:
            return pd.DataFrame(columns=PULSE_COLUMNS)
        data = ds[:]

    names = set(data.dtype.names or ())
    frame_field = "frameno" if "frameno" in names else ("frame" if "frame" in names else None)
    if frame_field is None:
        return pd.DataFrame(columns=PULSE_COLUMNS)

    frames = np.asarray(data[frame_field], dtype=np.int64)
    keep = (frames >= info.raw_frame_start) & (frames < info.raw_frame_stop_exclusive)
    frames = frames[keep]
    if len(frames) == 0:
        return pd.DataFrame(columns=PULSE_COLUMNS)

    times_s = (frames - info.raw_frame_start) / float(info.sampling_rate_hz)
    times_s = np.sort(np.unique(np.round(times_s, 6)))
    return pd.DataFrame(
        {
            "recording_id": rec_id,
            "pulse_id": [f"h5_pulse_{i:06d}" for i in range(1, len(times_s) + 1)],
            "train_id": "h5_events",
            "stim_type": str(default_stim_type),
            "pulse_time_s": times_s,
            "blank_before_ms": float(default_blank_before_ms),
            "blank_after_ms": float(default_blank_after_ms),
            "source": "maxwell_h5_events",
        },
        columns=PULSE_COLUMNS,
    )


def expand_pulse_train_specs(
    train_specs: pd.DataFrame,
    *,
    default_blank_before_ms: float = 0.2,
    default_blank_after_ms: float = 1.5,
) -> pd.DataFrame:
    """Expand regular pulse-train specifications into individual pulse timestamps.

    Accepted columns per row:
    - ``recording_id`` (required)
    - ``start_s`` (required, >= 0)
    - Either (``frequency_hz`` > 0 and (``n_pulses`` >= 1 or ``stop_s`` > ``start_s``))
      or ``n_pulses == 1`` for a single pulse.
    - Optional ``train_id``, ``stim_type`` ('electrical' | 'optogenetic'),
      ``blank_before_ms``, ``blank_after_ms``.
    """
    if train_specs is None or train_specs.empty:
        return pd.DataFrame(columns=PULSE_COLUMNS)
    missing = {"recording_id", "start_s"} - set(train_specs.columns)
    if missing:
        raise ValueError(f"train_specs is missing required columns: {sorted(missing)}")

    rows: list[dict[str, Any]] = []
    for idx, spec in enumerate(train_specs.to_dict(orient="records"), start=1):
        rec_id = str(spec["recording_id"]).strip()
        train_id = str(spec.get("train_id") or f"train_{idx:03d}")
        stim_type = str(spec.get("stim_type") or "electrical").strip().lower()
        start_s = float(spec["start_s"])
        if not np.isfinite(start_s) or start_s < 0:
            raise ValueError(f"Invalid start_s={start_s} in train {train_id!r}")
        before_ms = float(
            spec["blank_before_ms"]
            if spec.get("blank_before_ms") is not None and pd.notna(spec.get("blank_before_ms"))
            else default_blank_before_ms
        )
        after_ms = float(
            spec["blank_after_ms"]
            if spec.get("blank_after_ms") is not None and pd.notna(spec.get("blank_after_ms"))
            else (0.5 if stim_type == "optogenetic" else default_blank_after_ms)
        )
        n_pulses_raw = spec.get("n_pulses")
        freq_raw = spec.get("frequency_hz")
        stop_raw = spec.get("stop_s")

        n_pulses = int(n_pulses_raw) if n_pulses_raw is not None and pd.notna(n_pulses_raw) else None
        freq_hz = float(freq_raw) if freq_raw is not None and pd.notna(freq_raw) else None
        stop_s = float(stop_raw) if stop_raw is not None and pd.notna(stop_raw) else None

        if n_pulses == 1 and (freq_hz is None or freq_hz <= 0):
            pulse_times = np.array([start_s], dtype=float)
        elif freq_hz is not None and freq_hz > 0:
            dt = 1.0 / freq_hz
            if n_pulses is not None:
                if n_pulses < 1:
                    raise ValueError(f"n_pulses must be >= 1 in train {train_id!r}")
                pulse_times = start_s + np.arange(n_pulses, dtype=float) * dt
            elif stop_s is not None and stop_s > start_s:
                # Half-open [start_s, stop_s)
                n_est = int(np.floor((stop_s - start_s - 1e-12) / dt)) + 1
                pulse_times = start_s + np.arange(max(0, n_est), dtype=float) * dt
            else:
                raise ValueError(
                    f"Train {train_id!r} with frequency_hz={freq_hz} requires either n_pulses or stop_s > start_s"
                )
        else:
            raise ValueError(
                f"Train {train_id!r} must provide either n_pulses=1 or positive frequency_hz with n_pulses/stop_s"
            )

        for p_i, t_s in enumerate(pulse_times, start=1):
            rows.append(
                {
                    "recording_id": rec_id,
                    "pulse_id": f"{train_id}_p{p_i:05d}",
                    "train_id": train_id,
                    "stim_type": stim_type,
                    "pulse_time_s": float(t_s),
                    "blank_before_ms": before_ms,
                    "blank_after_ms": after_ms,
                    "source": "train_spec",
                }
            )
    return pd.DataFrame(rows, columns=PULSE_COLUMNS)


def resolve_stimulus_pulses(
    *,
    recording_id: str,
    duration_s: float | None = None,
    h5_path: str | Path | None = None,
    pulses_table: pd.DataFrame | str | Path | None = None,
    train_specs: pd.DataFrame | str | Path | None = None,
    auto_read_h5_events: bool = True,
    dedup_tolerance_s: float = 0.0001,
    default_blank_before_ms: float = 0.2,
    default_blank_after_ms: float = 1.5,
) -> pd.DataFrame:
    """Unify H5 events, external TTL/CSV tables, and lab-sheet train specs into one pulse table."""
    rec_id = str(recording_id)
    parts: list[pd.DataFrame] = []

    if auto_read_h5_events and h5_path is not None:
        path = Path(h5_path)
        if path.is_file() and path.suffix.lower() in {".h5", ".hdf5"}:
            try:
                h5_pulses = extract_maxwell_h5_pulses(
                    path,
                    recording_id=rec_id,
                    default_blank_before_ms=default_blank_before_ms,
                    default_blank_after_ms=default_blank_after_ms,
                )
                if not h5_pulses.empty:
                    parts.append(h5_pulses)
            except ValueError:
                pass

    if train_specs is not None:
        spec_df = read_table(train_specs) if isinstance(train_specs, (str, Path)) else train_specs.copy()
        if "recording_id" in spec_df.columns:
            spec_df = spec_df.loc[spec_df["recording_id"].astype(str) == rec_id]
        if not spec_df.empty:
            parts.append(
                expand_pulse_train_specs(
                    spec_df,
                    default_blank_before_ms=default_blank_before_ms,
                    default_blank_after_ms=default_blank_after_ms,
                )
            )

    if pulses_table is not None:
        ext = read_table(pulses_table) if isinstance(pulses_table, (str, Path)) else pulses_table.copy()
        if not ext.empty:
            if "recording_id" in ext.columns:
                ext = ext.loc[ext["recording_id"].astype(str) == rec_id].copy()
            else:
                ext = ext.assign(recording_id=rec_id)
        if not ext.empty:
            # Allow hybrid tables where rows carry frequency_hz/n_pulses instead of pulse_time_s
            has_time = ("pulse_time_s" in ext.columns and ext["pulse_time_s"].notna().any()) or (
                "time_s" in ext.columns and ext["time_s"].notna().any()
            )
            if not has_time and "start_s" in ext.columns:
                parts.append(
                    expand_pulse_train_specs(
                        ext,
                        default_blank_before_ms=default_blank_before_ms,
                        default_blank_after_ms=default_blank_after_ms,
                    )
                )
            else:
                t_col = "pulse_time_s" if "pulse_time_s" in ext.columns else "time_s"
                if t_col not in ext.columns:
                    raise ValueError("External pulses table must contain 'pulse_time_s', 'time_s', or train spec 'start_s'")
                norm = pd.DataFrame(
                    {
                        "recording_id": rec_id,
                        "pulse_id": (
                            ext["pulse_id"].astype(str).tolist()
                            if "pulse_id" in ext.columns
                            else [f"ext_pulse_{i:06d}" for i in range(1, len(ext) + 1)]
                        ),
                        "train_id": ext["train_id"].astype(str).tolist() if "train_id" in ext.columns else "external_ttl",
                        "stim_type": ext["stim_type"].astype(str).str.lower().tolist() if "stim_type" in ext.columns else "electrical",
                        "pulse_time_s": pd.to_numeric(ext[t_col], errors="coerce").to_numpy(float),
                        "blank_before_ms": (
                            pd.to_numeric(ext["blank_before_ms"], errors="coerce").fillna(default_blank_before_ms).to_numpy(float)
                            if "blank_before_ms" in ext.columns
                            else float(default_blank_before_ms)
                        ),
                        "blank_after_ms": (
                            pd.to_numeric(ext["blank_after_ms"], errors="coerce").fillna(default_blank_after_ms).to_numpy(float)
                            if "blank_after_ms" in ext.columns
                            else float(default_blank_after_ms)
                        ),
                        "source": ext["source"].astype(str).tolist() if "source" in ext.columns else "external_table",
                    },
                    columns=PULSE_COLUMNS,
                )
                parts.append(norm)

    if not parts:
        return pd.DataFrame(columns=PULSE_COLUMNS)

    combined = pd.concat(parts, ignore_index=True)
    if combined["pulse_time_s"].isna().any() or (combined["pulse_time_s"] < 0).any():
        raise ValueError("Stimulus pulse timestamps must be finite and non-negative")
    if duration_s is not None:
        combined = combined.loc[combined["pulse_time_s"] < float(duration_s)].copy()
    combined = combined.sort_values("pulse_time_s").reset_index(drop=True)

    # Deduplicate sub-tolerance duplicate timestamps (prefer explicit external/spec over raw H5)
    if len(combined) > 1 and dedup_tolerance_s > 0:
        keep_indices = [0]
        last_t = float(combined.loc[0, "pulse_time_s"])
        for i in range(1, len(combined)):
            t_cur = float(combined.loc[i, "pulse_time_s"])
            if t_cur - last_t > dedup_tolerance_s:
                keep_indices.append(i)
                last_t = t_cur
            elif combined.loc[keep_indices[-1], "source"] == "maxwell_h5_events" and combined.loc[i, "source"] != "maxwell_h5_events":
                keep_indices[-1] = i
                last_t = t_cur
        combined = combined.iloc[keep_indices].reset_index(drop=True)

    return combined


def pulse_blanking_frame_periods(
    pulses: pd.DataFrame | None,
    recording_id: str,
    fs: float,
    n_frames: int,
    config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Convert resolved pulses into merged frame periods `[start_frame, stop_frame)`."""
    if pulses is None or pulses.empty:
        return np.empty((0, 2), dtype=np.int64)
    cfg = dict(config or {})
    rows = pulses
    if "recording_id" in rows.columns:
        rows = rows.loc[rows["recording_id"].astype(str) == str(recording_id)]
    if rows.empty:
        return np.empty((0, 2), dtype=np.int64)

    t_col = "pulse_time_s" if "pulse_time_s" in rows.columns else "time_s"
    times = pd.to_numeric(rows[t_col], errors="coerce").to_numpy(float)
    def_before = float(cfg.get("stim_blank_before_ms", 0.2))
    def_after = float(cfg.get("stim_blank_after_ms", 1.5))
    before_ms = (
        pd.to_numeric(rows["blank_before_ms"], errors="coerce").fillna(def_before).to_numpy(float)
        if "blank_before_ms" in rows.columns
        else np.full(len(times), def_before, dtype=float)
    )
    after_ms = (
        pd.to_numeric(rows["blank_after_ms"], errors="coerce").fillna(def_after).to_numpy(float)
        if "blank_after_ms" in rows.columns
        else np.full(len(times), def_after, dtype=float)
    )
    starts = np.clip(np.floor((times - before_ms / 1000.0) * fs).astype(np.int64), 0, n_frames)
    stops = np.clip(np.ceil((times + after_ms / 1000.0) * fs).astype(np.int64), 0, n_frames)
    valid = stops > starts
    if not np.any(valid):
        return np.empty((0, 2), dtype=np.int64)
    periods = np.column_stack([starts[valid], stops[valid]])
    periods = periods[np.argsort(periods[:, 0])]
    merged: list[list[int]] = [[int(periods[0, 0]), int(periods[0, 1])]]
    for s, e in periods[1:]:
        if int(s) <= merged[-1][1] + 2:
            merged[-1][1] = max(merged[-1][1], int(e))
        else:
            merged.append([int(s), int(e)])
    return np.asarray(merged, dtype=np.int64)


def apply_stimulus_pulse_blanking(
    traces: np.ndarray,
    chunk_start_frame: int,
    pulse_periods: np.ndarray,
    *,
    anchor_samples: int = 3,
) -> np.ndarray:
    """Bridge narrow stimulus artifact windows by smooth pre-filter ramp interpolation.

    Eliminates multi-hundred-count stimulation transients BEFORE zero-phase IIR
    band-pass filtering so no filter ringing leaks into the >=2 ms evoked window.
    """
    n_samples, _ = traces.shape
    if n_samples == 0 or len(pulse_periods) == 0:
        return traces
    chunk_end = chunk_start_frame + n_samples
    first = int(np.searchsorted(pulse_periods[:, 1], chunk_start_frame, side="right"))
    last = int(np.searchsorted(pulse_periods[:, 0], chunk_end, side="left"))
    if first >= last:
        return traces

    orig_dtype = traces.dtype
    is_int = np.issubdtype(orig_dtype, np.integer)
    work = traces.astype(np.float32, copy=True)
    k_anchor = max(1, int(anchor_samples))

    for idx in range(first, last):
        s_abs, e_abs = int(pulse_periods[idx, 0]), int(pulse_periods[idx, 1])
        span_len = e_abs - s_abs
        if span_len <= 0:
            continue
        loc_s = s_abs - chunk_start_frame
        loc_e = e_abs - chunk_start_frame

        # Estimate clean left and right anchor voltages inside available chunk bounds
        left_end = max(0, loc_s)
        left_start = max(0, left_end - k_anchor)
        right_start = min(n_samples, loc_e)
        right_end = min(n_samples, right_start + k_anchor)

        has_left = left_end > left_start and loc_s >= 0
        has_right = right_end > right_start and loc_e <= n_samples

        if has_left and has_right:
            v_left = np.median(work[left_start:left_end], axis=0)
            v_right = np.median(work[right_start:right_end], axis=0)
        elif has_left:
            v_left = np.median(work[left_start:left_end], axis=0)
            v_right = v_left
        elif has_right:
            v_right = np.median(work[right_start:right_end], axis=0)
            v_left = v_right
        else:
            v_left = np.zeros(work.shape[1], dtype=np.float32)
            v_right = v_left

        write_l = max(0, loc_s)
        write_r = min(n_samples, loc_e)
        if write_r > write_l:
            # Smooth raised-cosine (Hermite-equivalent zero-end-slope) bridge across [s_abs, e_abs)
            alpha = (np.arange(write_l + chunk_start_frame, write_r + chunk_start_frame, dtype=np.float32) - s_abs + 0.5) / float(span_len)
            smooth_t = 0.5 * (1.0 - np.cos(np.pi * alpha))[:, None]
            work[write_l:write_r] = (1.0 - smooth_t) * v_left[None, :] + smooth_t * v_right[None, :]

    if is_int:
        info = np.iinfo(orig_dtype)
        return np.clip(np.rint(work), info.min, info.max).astype(orig_dtype)
    return work.astype(orig_dtype, copy=False)


from spikeinterface.preprocessing.basepreprocessor import (
    BasePreprocessor,
    BasePreprocessorSegment,
)


class StimulusBlankingSegment(BasePreprocessorSegment):
    """Chunk-padded SpikeInterface segment for pre-filter stimulus pulse interpolation."""

    def __init__(
        self,
        parent_recording_segment,
        pulse_periods: np.ndarray,
        margin: int,
    ) -> None:
        super().__init__(parent_recording_segment)
        self._pulse_periods = pulse_periods
        self._margin = int(margin)

    def get_traces(self, start_frame, end_frame, channel_indices):
        n_total = int(self.get_num_samples())
        start = 0 if start_frame is None else int(start_frame)
        end = n_total if end_frame is None else int(end_frame)
        pad_start = max(0, start - self._margin)
        pad_end = min(n_total, end + self._margin)
        padded = self.parent_recording_segment.get_traces(pad_start, pad_end, channel_indices)
        blanked = apply_stimulus_pulse_blanking(
            padded,
            chunk_start_frame=pad_start,
            pulse_periods=self._pulse_periods,
        )
        return blanked[start - pad_start : end - pad_start]


class StimulusBlankingRecording(BasePreprocessor):
    """Top-level multiprocessing-serializable SpikeInterface preprocessor for pulse blanking."""

    name = "stimulus_pulse_blanking"

    def __init__(
        self,
        recording,
        pulse_periods: list[list[int]] | np.ndarray = (),
    ) -> None:
        super().__init__(recording)
        periods_arr = (
            np.asarray(pulse_periods, dtype=np.int64).reshape(-1, 2)
            if len(pulse_periods)
            else np.empty((0, 2), dtype=np.int64)
        )
        max_span = int(np.max(periods_arr[:, 1] - periods_arr[:, 0])) if len(periods_arr) else 0
        margin = max_span + 8
        for parent_segment in recording._recording_segments:
            self.add_recording_segment(
                StimulusBlankingSegment(parent_segment, pulse_periods=periods_arr, margin=margin)
            )
        self._kwargs = {
            "recording": recording,
            "pulse_periods": periods_arr.tolist(),
        }


def wrap_stimulus_blanking_recording(
    recording,
    pulses: pd.DataFrame,
    recording_id: str,
    config: dict[str, Any] | None = None,
):
    """Attach a chunk-padded lazy SpikeInterface preprocessor for pre-filter pulse blanking."""
    fs = float(recording.sampling_frequency)
    n_frames = int(recording.get_num_frames())
    periods = pulse_blanking_frame_periods(pulses, recording_id, fs, n_frames, config)
    if len(periods) == 0:
        return recording
    return StimulusBlankingRecording(recording, pulse_periods=periods)


def audit_optogenetic_becquerel_artifact(
    recording,
    pulses: pd.DataFrame,
    recording_id: str,
    *,
    pre_window_ms: tuple[float, float] = (-3.0, -0.5),
    onset_window_ms: tuple[float, float] = (0.1, 2.0),
    step_sigma_threshold: float = 6.0,
) -> pd.DataFrame:
    """Screen channels for zero-lag photoelectric (Becquerel) steps locked to optical onset."""
    opto = pulses.loc[pulses["stim_type"].astype(str).str.lower() == "optogenetic"] if not pulses.empty and "stim_type" in pulses.columns else pd.DataFrame()
    if "recording_id" in opto.columns:
        opto = opto.loc[opto["recording_id"].astype(str) == str(recording_id)]
    channel_ids = [str(ch) for ch in recording.channel_ids]
    if opto.empty:
        return pd.DataFrame(
            columns=["recording_id", "channel_id", "n_pulses_tested", "median_onset_step", "step_z_sigma", "becquerel_suspect"]
        )

    fs = float(recording.sampling_frequency)
    n_frames = int(recording.get_num_frames())
    times = opto["pulse_time_s"].to_numpy(float)[:200]
    steps: list[np.ndarray] = []
    pre_mads: list[np.ndarray] = []

    for t_s in times:
        f_pre0 = int(round((t_s + pre_window_ms[0] / 1000.0) * fs))
        f_pre1 = int(round((t_s + pre_window_ms[1] / 1000.0) * fs))
        f_on0 = int(round((t_s + onset_window_ms[0] / 1000.0) * fs))
        f_on1 = int(round((t_s + onset_window_ms[1] / 1000.0) * fs))
        if f_pre0 < 0 or f_on1 > n_frames or f_pre1 <= f_pre0 or f_on1 <= f_on0:
            continue
        seg = np.asarray(recording.get_traces(start_frame=f_pre0, end_frame=f_on1, return_in_uV=False), dtype=np.float32)
        pre = seg[: f_pre1 - f_pre0]
        on = seg[f_on0 - f_pre0 :]
        pre_med = np.median(pre, axis=0)
        steps.append(np.median(on, axis=0) - pre_med)
        pre_mads.append(1.4826 * np.median(np.abs(pre - pre_med[None, :]), axis=0))

    if not steps:
        return pd.DataFrame(
            columns=["recording_id", "channel_id", "n_pulses_tested", "median_onset_step", "step_z_sigma", "becquerel_suspect"]
        )

    med_step = np.median(np.stack(steps, axis=0), axis=0)
    noise = np.median(np.stack(pre_mads, axis=0), axis=0)
    noise = np.where(noise > 0, noise, 1.0)
    step_z = np.abs(med_step) / noise
    return pd.DataFrame(
        {
            "recording_id": str(recording_id),
            "channel_id": channel_ids,
            "n_pulses_tested": len(steps),
            "median_onset_step": med_step,
            "step_z_sigma": step_z,
            "becquerel_suspect": step_z >= float(step_sigma_threshold),
        }
    )
