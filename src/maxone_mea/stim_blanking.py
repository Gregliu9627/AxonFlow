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

import numpy as np
import pandas as pd

from .contracts import read_table
from .io import _discover_maxwell_datastore, _open_h5_read, _scalar, split_recording_paths


PULSE_COLUMNS = (
    "recording_id",
    "pulse_id",
    "train_id",
    "stim_type",
    "pulse_time_s",
    "pulse_duration_ms",
    "blank_before_ms",
    "blank_after_ms",
    "source",
)


def _read_h5_frame_header(
    handle: Any,
    *,
    well: str | None = None,
    rec: str | None = None,
) -> tuple[str, int, float, float, int, int]:
    """Read O(1) datastore & frame-endpoint header without scanning all frame_nos chunks."""
    datastore = _discover_maxwell_datastore(handle, well=well, rec=rec)
    raw_path = f"{datastore}/groups/routed/raw"
    fn_path = f"{datastore}/groups/routed/frame_nos"
    samp_path = f"{datastore}/settings/sampling"
    missing = [p for p in (raw_path, fn_path, samp_path) if p not in handle]
    if missing:
        raise ValueError(f"Not a supported routed MaxOne recording; missing: {missing}")
    raw = handle[raw_path]
    frame_nos = handle[fn_path]
    if raw.ndim != 2 or not raw.shape[1] or frame_nos.shape != (raw.shape[1],):
        raise ValueError(f"frame_nos length must match raw frames: {frame_nos.shape} vs {raw.shape}")
    n_frames = int(raw.shape[1])
    sampling = float(_scalar(handle[samp_path]))
    if not np.isfinite(sampling) or sampling <= 0:
        raise ValueError(f"Invalid sampling rate in {datastore}: {sampling}")
    frame_start = int(frame_nos[0])
    frame_stop = int(frame_nos[-1]) + 1
    frame_span_extra = frame_stop - frame_start - n_frames
    allowed_span_extra = max(1, int(np.ceil(n_frames * 1e-4)))
    if frame_span_extra < 0 or frame_span_extra > allowed_span_extra:
        raise ValueError(
            "frame_nos span does not match raw frame count within the allowed "
            f"0.01% drop tolerance: extra={frame_span_extra}, "
            f"allowed={allowed_span_extra}"
        )
    return datastore, n_frames, sampling, float(n_frames) / sampling, frame_start, frame_stop


def extract_maxwell_h5_pulses(
    h5_path: str | Path,
    recording_id: str | None = None,
    *,
    default_stim_type: str = "electrical",
    default_blank_before_ms: float = 0.2,
    default_blank_after_ms: float = 1.5,
    well: str | None = None,
    rec: str | None = None,
    reader_kwargs: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Extract hardware stimulation / TTL event timestamps stored inside MaxOne/MaxTwo H5(s)."""
    from .io import extract_well_rec

    if well is None and rec is None and reader_kwargs:
        well, rec = extract_well_rec(reader_kwargs)
    parts = split_recording_paths(h5_path)
    rec_id = str(recording_id or parts[0].stem)
    all_times: list[np.ndarray] = []
    time_offset_s = 0.0
    for seg_path in parts:
        if recording_id is None and time_offset_s == 0.0:
            rec_id = str(seg_path.stem)
        with _open_h5_read(seg_path) as handle:
            datastore, n_frames, sampling, seg_dur_s, frame_start, frame_stop = _read_h5_frame_header(
                handle,
                well=well,
                rec=rec,
            )
            events_path = f"{datastore}/events"
            if events_path not in handle:
                time_offset_s += seg_dur_s
                continue
            ds = handle[events_path]
            if len(ds) == 0:
                time_offset_s += seg_dur_s
                continue
            data = ds[:]
            names = set(data.dtype.names or ())
            frame_field = "frameno" if "frameno" in names else ("frame" if "frame" in names else None)
            if frame_field is None:
                time_offset_s += seg_dur_s
                continue

            # Exclude obvious non-stimulus assay text notes/comments when MaxLab stores
            # message/eventtype annotations alongside hardware triggers.
            keep_type = np.ones(len(data), dtype=bool)
            if "message" in names:
                msgs = [
                    (v.decode("utf-8", errors="ignore") if isinstance(v, (bytes, np.bytes_)) else str(v)).strip().lower()
                    for v in data["message"]
                ]
                _STIM_ALLOW = ("stim", "pulse", "ttl", "opto", "laser", "led", "light", "trig")
                _NOTE_BLOCK = ("note", "comment", "phase", "wash", "baseline", "drug", "annotation")
                keep_type &= np.array(
                    [
                        not (
                            m
                            and any(tok in m for tok in _NOTE_BLOCK)
                            and not any(tok in m for tok in _STIM_ALLOW)
                        )
                        for m in msgs
                    ],
                    dtype=bool,
                )
            if "eventtype" in names:
                ev_types = data["eventtype"]
                if ev_types.dtype.kind in {"S", "U", "O"}:
                    et_strs = [
                        (v.decode("utf-8", errors="ignore") if isinstance(v, (bytes, np.bytes_)) else str(v)).strip().lower()
                        for v in ev_types
                    ]
                    keep_type &= np.array(
                        [s not in {"note", "comment", "marker", "user_note", "assay_note", "phase"} for s in et_strs],
                        dtype=bool,
                    )

            frames = np.asarray(data[frame_field], dtype=np.int64)
            keep = keep_type & (frames >= frame_start) & (frames < frame_stop)
            frames = frames[keep]
            has_frame_drops = (frame_stop - frame_start) != n_frames
            frame_nos_path = f"{datastore}/groups/routed/frame_nos"
            frame_nos = None
            if has_frame_drops and len(frames) > 0 and frame_nos_path in handle:
                frame_nos = np.asarray(handle[frame_nos_path][:], dtype=np.int64)
                if len(frame_nos) > 1 and not bool(np.all(np.diff(frame_nos) >= 0)):
                    raise ValueError(
                        "frame_nos is not monotonically non-decreasing: cannot align H5 events "
                        f"in {seg_path.name}"
                    )

        if len(frames) > 0:
            if frame_nos is not None and len(frame_nos) > 0:
                sample_idx = np.clip(np.searchsorted(frame_nos, frames, side="left"), 0, len(frame_nos) - 1)
                seg_times = time_offset_s + sample_idx.astype(float) / sampling
            else:
                seg_times = time_offset_s + (frames - frame_start) / sampling
            all_times.append(seg_times)
        time_offset_s += seg_dur_s

    if not all_times:
        return pd.DataFrame(columns=PULSE_COLUMNS)

    times_s = np.sort(np.unique(np.round(np.concatenate(all_times), 6)))
    return pd.DataFrame(
        {
            "recording_id": rec_id,
            "pulse_id": [f"h5_pulse_{i:06d}" for i in range(1, len(times_s) + 1)],
            "train_id": "h5_events",
            "stim_type": str(default_stim_type),
            "pulse_time_s": times_s,
            "pulse_duration_ms": np.zeros(len(times_s), dtype=float),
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
        raw_tid = spec.get("train_id")
        train_id = (
            str(raw_tid).strip()
            if raw_tid is not None and pd.notna(raw_tid) and str(raw_tid).strip()
            else f"train_{idx:03d}"
        )
        raw_st = spec.get("stim_type")
        stim_type = (
            str(raw_st).strip().lower()
            if raw_st is not None and pd.notna(raw_st) and str(raw_st).strip()
            else "electrical"
        )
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
        dur_raw = spec.get("pulse_duration_ms")
        pulse_dur_ms = (
            float(dur_raw)
            if dur_raw is not None and pd.notna(dur_raw) and np.isfinite(float(dur_raw)) and float(dur_raw) > 0
            else 0.0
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
                    "pulse_duration_ms": float(pulse_dur_ms),
                    "blank_before_ms": before_ms,
                    "blank_after_ms": after_ms,
                    "source": "train_spec",
                }
            )
    return pd.DataFrame(rows, columns=PULSE_COLUMNS)


def _remap_wall_clock_times_to_stored(
    times_s: np.ndarray,
    h5_path: str | Path,
    *,
    well: str | None = None,
    rec: str | None = None,
) -> tuple[np.ndarray, bool]:
    """Remap wall-clock pulse times onto stored-sample seconds when H5 segments dropped frames."""
    if len(times_s) == 0:
        return times_s, False
    parts = split_recording_paths(h5_path)
    if not parts or not all(p.is_file() and p.suffix.lower() in {".h5", ".hdf5"} for p in parts):
        return times_s, False
    seg_headers: list[tuple[str, int, float, float, int, int]] = []
    for p in parts:
        with _open_h5_read(p) as handle:
            seg_headers.append(_read_h5_frame_header(handle, well=well, rec=rec))
    any_drops = any((stop - start) != n_fr for _, n_fr, _, _, start, stop in seg_headers)
    if not any_drops:
        return times_s, False
    out = np.asarray(times_s, dtype=float).copy()
    wall_offset_s = 0.0
    stored_offset_s = 0.0
    remapped = False
    for seg_path, (datastore, n_frames, sampling, seg_dur_s, frame_start, frame_stop) in zip(parts, seg_headers):
        wall_dur_s = float(frame_stop - frame_start) / sampling
        in_seg = (times_s >= wall_offset_s) & (times_s < wall_offset_s + wall_dur_s)
        if np.any(in_seg):
            has_drops = (frame_stop - frame_start) != n_frames
            if has_drops:
                with _open_h5_read(seg_path) as handle:
                    fn_path = f"{datastore}/groups/routed/frame_nos"
                    if fn_path in handle and len(handle[fn_path]) == n_frames:
                        frame_nos = np.asarray(handle[fn_path][:], dtype=np.int64)
                        if len(frame_nos) <= 1 or bool(np.all(np.diff(frame_nos) >= 0)):
                            target_frames = frame_start + np.rint(
                                (times_s[in_seg] - wall_offset_s) * sampling
                            ).astype(np.int64)
                            sample_idx = np.clip(
                                np.searchsorted(frame_nos, target_frames, side="left"),
                                0,
                                len(frame_nos) - 1,
                            )
                            out[in_seg] = stored_offset_s + sample_idx.astype(float) / sampling
                            remapped = True
            else:
                out[in_seg] = stored_offset_s + (times_s[in_seg] - wall_offset_s)
                if not np.isclose(stored_offset_s, wall_offset_s, rtol=0.0, atol=1e-12):
                    remapped = True
        wall_offset_s += wall_dur_s
        stored_offset_s += seg_dur_s
    return out, remapped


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
    pulse_timeline: str = "wall_clock",
    well: str | None = None,
    rec: str | None = None,
    reader_kwargs: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Unify H5 events, external TTL/CSV tables, and lab-sheet train specs into one pulse table."""
    from .io import extract_well_rec

    rk_well, rk_rec = extract_well_rec(reader_kwargs)
    eff_well = well if well is not None else rk_well
    eff_rec = rec if rec is not None else rk_rec
    rec_id = str(recording_id)
    parts: list[pd.DataFrame] = []

    if auto_read_h5_events and h5_path is not None:
        h5_segments = split_recording_paths(h5_path)
        if h5_segments and all(p.is_file() and p.suffix.lower() in {".h5", ".hdf5"} for p in h5_segments):
            try:
                h5_pulses = extract_maxwell_h5_pulses(
                    h5_path,
                    recording_id=rec_id,
                    default_blank_before_ms=default_blank_before_ms,
                    default_blank_after_ms=default_blank_after_ms,
                    well=eff_well,
                    rec=eff_rec,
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
                        "train_id": (
                            ext["train_id"].fillna("external_ttl").astype(str).tolist()
                            if "train_id" in ext.columns
                            else "external_ttl"
                        ),
                        "stim_type": (
                            ext["stim_type"].fillna("electrical").astype(str).str.lower().tolist()
                            if "stim_type" in ext.columns
                            else "electrical"
                        ),
                        "pulse_time_s": pd.to_numeric(ext[t_col], errors="coerce").to_numpy(float),
                        "pulse_duration_ms": (
                            pd.to_numeric(ext["pulse_duration_ms"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(float)
                            if "pulse_duration_ms" in ext.columns
                            else np.zeros(len(ext), dtype=float)
                        ),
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
    pt_arr = pd.to_numeric(combined["pulse_time_s"], errors="coerce").to_numpy(float)
    if (~np.isfinite(pt_arr)).any() or (pt_arr < 0).any():
        raise ValueError("Stimulus pulse timestamps must be finite and non-negative")
    if pulse_timeline == "wall_clock" and h5_path is not None:
        ext_mask = combined["source"].astype(str) != "maxwell_h5_events"
        if bool(ext_mask.any()):
            try:
                remapped_t, did_remap = _remap_wall_clock_times_to_stored(
                    combined.loc[ext_mask, "pulse_time_s"].to_numpy(float),
                    h5_path,
                    well=eff_well,
                    rec=eff_rec,
                )
                if did_remap:
                    combined.loc[ext_mask, "pulse_time_s"] = remapped_t
            except Exception:
                pass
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
    dur_ms = (
        pd.to_numeric(rows["pulse_duration_ms"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(float)
        if "pulse_duration_ms" in rows.columns
        else np.zeros(len(times), dtype=float)
    )
    finite_p = np.isfinite(times) & (times >= 0.0) & np.isfinite(before_ms) & np.isfinite(after_ms)
    if not np.any(finite_p):
        return np.empty((0, 2), dtype=np.int64)
    times = times[finite_p]
    before_ms = np.maximum(0.0, before_ms[finite_p])
    after_ms = np.maximum(0.0, after_ms[finite_p])
    dur_ms = np.where(np.isfinite(dur_ms[finite_p]) & (dur_ms[finite_p] > 0.0), dur_ms[finite_p], 0.0)
    starts_list = [np.clip(np.floor((times - before_ms / 1000.0) * fs).astype(np.int64), 0, n_frames)]
    stops_list = [np.clip(np.ceil((times + after_ms / 1000.0) * fs).astype(np.int64), 0, n_frames)]
    has_dur = np.isfinite(dur_ms) & (dur_ms > 0.0)
    if np.any(has_dur):
        off_times = times[has_dur] + dur_ms[has_dur] / 1000.0
        starts_list.append(
            np.clip(np.floor((off_times - before_ms[has_dur] / 1000.0) * fs).astype(np.int64), 0, n_frames)
        )
        stops_list.append(
            np.clip(np.ceil((off_times + after_ms[has_dur] / 1000.0) * fs).astype(np.int64), 0, n_frames)
        )
    starts = np.concatenate(starts_list)
    stops = np.concatenate(stops_list)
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
    adc_min: float | None = None,
    adc_max: float | None = None,
    max_right_scan_samples: int = 100,
) -> np.ndarray:
    """Bridge narrow stimulus artifact windows by smooth pre-filter ramp interpolation.

    Eliminates multi-hundred-count stimulation transients BEFORE zero-phase IIR
    band-pass filtering so no filter ringing leaks into the >=2 ms evoked window.
    When the nominal right anchor is still pinned to an ADC rail (extended
    recovery tail), scans outward up to ``max_right_scan_samples`` (5 ms at
    20 kHz) to find an off-rail recovery sample or falls back to ``v_left``.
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
    scan_cap = max(0, int(max_right_scan_samples))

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

        pinned_end_by_ch: dict[int, int] = {}
        if has_left and has_right:
            v_left = np.median(work[left_start:left_end], axis=0)
            v_right = np.median(work[right_start:right_end], axis=0)
            if scan_cap > 0:
                use_adc_rails = (
                    adc_min is not None
                    and adc_max is not None
                    and float(adc_max) > float(adc_min)
                    and (
                        bool(np.issubdtype(orig_dtype, np.unsignedinteger))
                        or float(np.median(v_left))
                        > float(adc_min) + 0.05 * (float(adc_max) - float(adc_min))
                    )
                    and bool(
                        np.all(
                            (v_left >= float(adc_min) - 1.0)
                            & (v_left <= float(adc_max) + 1.0)
                        )
                    )
                )
                # Always detect analog pre-amp flat-top clipping below digital rails too
                right_win = work[right_start:right_end]
                span_l = max(0, loc_s)
                span_r = min(n_samples, loc_e)
                local_left_span = work[max(0, left_end - max(k_anchor, 32)) : left_end]
                if len(local_left_span) >= 3:
                    local_mad = 1.4826 * np.median(
                        np.abs(local_left_span - np.median(local_left_span, axis=0, keepdims=True)),
                        axis=0,
                    )
                else:
                    local_mad = np.zeros(work.shape[1], dtype=np.float32)
                if span_r > span_l and len(right_win) >= 2:
                    span_min = np.min(work[span_l:span_r], axis=0)
                    span_max = np.max(work[span_l:span_r], axis=0)
                    right_flat = np.ptp(right_win, axis=0) <= np.where(is_int, 0.0, 1e-4)
                    at_span_extreme = np.isclose(v_right, span_max) | np.isclose(v_right, span_min)
                    exc_floor = (
                        np.full(work.shape[1], 50.0, dtype=np.float32)
                        if is_int
                        else np.maximum(10.0, 6.0 * local_mad)
                    )
                    analog_flat_pinned = right_flat & at_span_extreme & (np.abs(v_right - v_left) > exc_floor)
                else:
                    analog_flat_pinned = np.zeros(work.shape[1], dtype=bool)
                if use_adc_rails:
                    rail_pinned = (v_right <= float(adc_min)) | (v_right >= float(adc_max))
                    pinned = rail_pinned | analog_flat_pinned
                else:
                    pinned = analog_flat_pinned
                if np.any(pinned):
                    next_loc_s = (
                        int(pulse_periods[idx + 1, 0]) - int(chunk_start_frame)
                        if (idx + 1) < len(pulse_periods)
                        else n_samples
                    )
                    scan_limit = min(n_samples, right_start + scan_cap, max(right_start, next_loc_s))
                    for ch in np.flatnonzero(pinned):
                        pinned_val = float(v_right[ch])
                        base_val = float(v_left[ch])
                        excursion = abs(pinned_val - base_val)
                        ch_mad = float(local_mad[ch]) if np.isfinite(local_mad[ch]) else 0.0
                        if is_int:
                            settle_tol = max(25.0, 0.15 * excursion)
                            slope_val_tol = max(40.0, 0.25 * excursion)
                            step_tol = 5.0
                        else:
                            settle_tol = max(3.0 * ch_mad, 0.15 * excursion, 1.0)
                            slope_val_tol = max(5.0 * ch_mad, 0.25 * excursion, 2.0)
                            step_tol = max(1.5 * ch_mad, 0.05 * excursion, 0.5)
                        found = False
                        first_off_pos: int | None = None
                        for pos in range(right_start, scan_limit):
                            val = float(work[pos, ch])
                            if use_adc_rails and (pinned_val <= float(adc_min) or pinned_val >= float(adc_max)):
                                off_rail = val > float(adc_min) and val < float(adc_max)
                            else:
                                off_rail = not np.isclose(val, pinned_val)
                            if not off_rail:
                                continue
                            if first_off_pos is None:
                                first_off_pos = int(pos)
                            dev = abs(val - base_val)
                            next_val = float(work[min(scan_limit - 1, pos + 1), ch])
                            settled = (dev <= settle_tol) or (
                                dev <= slope_val_tol and abs(next_val - val) <= step_tol
                            )
                            if settled:
                                end_p = min(scan_limit, pos + k_anchor)
                                v_right[ch] = float(np.median(work[pos:end_p, ch]))
                                pinned_end_by_ch[int(ch)] = int(pos)
                                found = True
                                break
                        if not found:
                            if first_off_pos is not None:
                                tail_start = max(first_off_pos, scan_limit - k_anchor)
                                v_right[ch] = float(np.median(work[tail_start:scan_limit, ch]))
                                pinned_end_by_ch[int(ch)] = int(tail_start)
                            else:
                                v_right[ch] = v_left[ch]
                                pinned_end_by_ch[int(ch)] = int(scan_limit)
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
        if pinned_end_by_ch:
            # Extend each rail-pinned channel's smooth bridge through its off-rail recovery
            # sample so no unblanked rail plateau leaks into the subsequent IIR filter.
            for ch, ext_end in pinned_end_by_ch.items():
                ch_r = min(n_samples, max(write_r, int(ext_end)))
                ext_span = max(1, (chunk_start_frame + ch_r) - s_abs)
                if ch_r > write_l:
                    alpha_ch = (
                        np.arange(write_l + chunk_start_frame, ch_r + chunk_start_frame, dtype=np.float32)
                        - s_abs
                        + 0.5
                    ) / float(ext_span)
                    smooth_ch = 0.5 * (1.0 - np.cos(np.pi * alpha_ch))
                    work[write_l:ch_r, ch] = (1.0 - smooth_ch) * v_left[ch] + smooth_ch * v_right[ch]

    if is_int:
        info = np.iinfo(orig_dtype)
        return np.clip(np.rint(work), info.min, info.max).astype(orig_dtype)
    return work.astype(orig_dtype, copy=False)


try:
    from spikeinterface.preprocessing.basepreprocessor import (
        BasePreprocessor,
        BasePreprocessorSegment,
    )
    _HAS_SPIKEINTERFACE = True
except ImportError:
    BasePreprocessor = object  # type: ignore[misc,assignment]
    BasePreprocessorSegment = object  # type: ignore[misc,assignment]
    _HAS_SPIKEINTERFACE = False


class StimulusBlankingSegment(BasePreprocessorSegment):
    """Chunk-padded SpikeInterface segment for pre-filter stimulus pulse interpolation."""

    def __init__(
        self,
        parent_recording_segment,
        pulse_periods: np.ndarray,
        margin: int,
        *,
        adc_min: float | None = None,
        adc_max: float | None = None,
        anchor_samples: int = 5,
        max_right_scan_samples: int = 100,
    ) -> None:
        super().__init__(parent_recording_segment)
        self._pulse_periods = pulse_periods
        self._margin = int(margin)
        self._adc_min = float(adc_min) if adc_min is not None else None
        self._adc_max = float(adc_max) if adc_max is not None else None
        self._anchor_samples = int(anchor_samples)
        self._max_right_scan_samples = int(max_right_scan_samples)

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
            anchor_samples=self._anchor_samples,
            adc_min=self._adc_min,
            adc_max=self._adc_max,
            max_right_scan_samples=self._max_right_scan_samples,
        )
        return blanked[start - pad_start : end - pad_start]


class StimulusBlankingRecording(BasePreprocessor):
    """Top-level multiprocessing-serializable SpikeInterface preprocessor for pulse blanking."""

    name = "stimulus_pulse_blanking"

    def __init__(
        self,
        recording,
        pulse_periods: list[list[int]] | np.ndarray = (),
        adc_min: float | None = None,
        adc_max: float | None = None,
        anchor_samples: int = 5,
        max_right_scan_samples: int = 100,
    ) -> None:
        if not _HAS_SPIKEINTERFACE:
            raise ImportError(
                "spikeinterface is required to construct StimulusBlankingRecording"
            )
        super().__init__(recording)
        periods_arr = (
            np.asarray(pulse_periods, dtype=np.int64).reshape(-1, 2)
            if len(pulse_periods)
            else np.empty((0, 2), dtype=np.int64)
        )
        anchor_k = max(1, int(anchor_samples))
        scan_k = max(0, int(max_right_scan_samples))
        adc_min_f = float(adc_min) if adc_min is not None else None
        adc_max_f = float(adc_max) if adc_max is not None else None
        max_span = int(np.max(periods_arr[:, 1] - periods_arr[:, 0])) if len(periods_arr) else 0
        margin = max_span + anchor_k + scan_k + 8
        for parent_segment in recording._recording_segments:
            self.add_recording_segment(
                StimulusBlankingSegment(
                    parent_segment,
                    pulse_periods=periods_arr,
                    margin=margin,
                    adc_min=adc_min_f,
                    adc_max=adc_max_f,
                    anchor_samples=anchor_k,
                    max_right_scan_samples=scan_k,
                )
            )
        self._kwargs = {
            "recording": recording,
            "pulse_periods": periods_arr.tolist(),
            "adc_min": adc_min_f,
            "adc_max": adc_max_f,
            "anchor_samples": anchor_k,
            "max_right_scan_samples": scan_k,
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
    cfg = dict(config or {})
    art_cfg = cfg.get("artifacts", {}) if isinstance(cfg.get("artifacts"), dict) else {}
    adc_min = cfg.get("adc_min_count", cfg.get("adc_min", art_cfg.get("adc_min_count")))
    adc_max = cfg.get("adc_max_count", cfg.get("adc_max", art_cfg.get("adc_max_count")))
    anchor_samples = int(cfg.get("stim_blank_anchor_samples", cfg.get("anchor_samples", 5)))
    max_right_scan_samples = int(
        cfg.get("stim_blank_max_right_scan_samples", cfg.get("max_right_scan_samples", 100))
    )
    return StimulusBlankingRecording(
        recording,
        pulse_periods=periods,
        adc_min=adc_min,
        adc_max=adc_max,
        anchor_samples=anchor_samples,
        max_right_scan_samples=max_right_scan_samples,
    )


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
            columns=["recording_id", "channel_id", "n_pulses_tested", "median_onset_step", "median_offset_step", "step_z_sigma", "becquerel_suspect"]
        )

    fs = float(recording.sampling_frequency)
    n_frames = int(recording.get_num_frames())
    opto_head = opto.iloc[:200]
    times = opto_head["pulse_time_s"].to_numpy(float)
    durs_ms = (
        pd.to_numeric(opto_head["pulse_duration_ms"], errors="coerce").fillna(0.0).to_numpy(float)
        if "pulse_duration_ms" in opto_head.columns
        else np.zeros(len(times), dtype=float)
    )
    steps: list[np.ndarray] = []
    offset_steps: list[np.ndarray] = []
    pre_mads: list[np.ndarray] = []

    for t_s, dur_ms in zip(times, durs_ms, strict=True):
        eff_on_stop_ms = float(onset_window_ms[1])
        if np.isfinite(dur_ms) and dur_ms > 0.0:
            clipped_stop_ms = min(eff_on_stop_ms, float(dur_ms) - 0.05)
            if clipped_stop_ms > float(onset_window_ms[0]):
                eff_on_stop_ms = clipped_stop_ms
        f_pre0 = int(round((t_s + pre_window_ms[0] / 1000.0) * fs))
        f_pre1 = int(round((t_s + pre_window_ms[1] / 1000.0) * fs))
        f_on0 = int(round((t_s + onset_window_ms[0] / 1000.0) * fs))
        f_on1 = int(round((t_s + eff_on_stop_ms / 1000.0) * fs))
        if f_pre0 < 0 or f_on1 > n_frames or f_pre1 <= f_pre0 or f_on1 <= f_on0:
            continue
        seg = np.asarray(recording.get_traces(start_frame=f_pre0, end_frame=f_on1, return_in_uV=False), dtype=np.float32)
        pre = seg[: f_pre1 - f_pre0]
        on = seg[f_on0 - f_pre0 :]
        pre_med = np.median(pre, axis=0)
        steps.append(np.median(on, axis=0) - pre_med)
        pre_mads.append(1.4826 * np.median(np.abs(pre - pre_med[None, :]), axis=0))
        if np.isfinite(dur_ms) and dur_ms > 0.0:
            t_off = t_s + dur_ms / 1000.0
            eff_off_pre0_s = max(t_off + pre_window_ms[0] / 1000.0, t_s + 0.0001)
            eff_off_pre1_s = min(t_off + pre_window_ms[1] / 1000.0, t_off - 0.00005)
            if eff_off_pre1_s <= eff_off_pre0_s:
                eff_off_pre1_s = t_off - 0.00005
            fo_pre0 = int(round(eff_off_pre0_s * fs))
            fo_pre1 = int(round(eff_off_pre1_s * fs))
            fo_on0 = int(round((t_off + onset_window_ms[0] / 1000.0) * fs))
            fo_on1 = int(round((t_off + onset_window_ms[1] / 1000.0) * fs))
            if fo_pre0 >= 0 and fo_on1 <= n_frames and fo_pre1 > fo_pre0 and fo_on1 > fo_on0:
                seg_o = np.asarray(
                    recording.get_traces(start_frame=fo_pre0, end_frame=fo_on1, return_in_uV=False),
                    dtype=np.float32,
                )
                pre_o = seg_o[: fo_pre1 - fo_pre0]
                post_o = seg_o[fo_on0 - fo_pre0 :]
                offset_steps.append(np.median(post_o, axis=0) - np.median(pre_o, axis=0))

    if not steps:
        return pd.DataFrame(
            columns=["recording_id", "channel_id", "n_pulses_tested", "median_onset_step", "median_offset_step", "step_z_sigma", "becquerel_suspect"]
        )

    med_step = np.median(np.stack(steps, axis=0), axis=0)
    med_off_step = (
        np.median(np.stack(offset_steps, axis=0), axis=0)
        if offset_steps
        else np.full_like(med_step, np.nan)
    )
    noise = np.median(np.stack(pre_mads, axis=0), axis=0)
    noise = np.where(noise > 0, noise, 1.0)
    onset_z = np.abs(med_step) / noise
    offset_z = np.where(np.isfinite(med_off_step), np.abs(med_off_step) / noise, 0.0)
    step_z = np.maximum(onset_z, offset_z)
    return pd.DataFrame(
        {
            "recording_id": str(recording_id),
            "channel_id": channel_ids,
            "n_pulses_tested": len(steps),
            "median_onset_step": med_step,
            "median_offset_step": med_off_step,
            "step_z_sigma": step_z,
            "becquerel_suspect": step_z >= float(step_sigma_threshold),
        }
    )
