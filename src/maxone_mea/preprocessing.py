from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .intervals import bad_for_recording
from .io import load_recording


def apply_ap_signal_processing(recording, config: dict[str, Any]):
    """Apply the reproducible zero-phase AP band-pass and common reference chain."""
    import spikeinterface.preprocessing as spre

    freq_min = float(config["freq_min_hz"])
    freq_max = float(config["freq_max_hz"])
    if freq_max >= recording.sampling_frequency / 2:
        raise ValueError("AP upper cutoff must be below Nyquist")
    filter_mode = str(config.get("filter_direction", "forward-backward"))
    recording = spre.bandpass_filter(
        recording,
        freq_min=freq_min,
        freq_max=freq_max,
        dtype="float32",
        direction=filter_mode,
    )
    operator = config.get("common_reference")
    if operator:
        scope = str(config.get("common_reference_scope", "global"))
        if scope == "local":
            local_radius = tuple(config.get("common_reference_local_radius_um", (50.0, 200.0)))
            recording = spre.common_reference(
                recording,
                operator=str(operator),
                reference="local",
                local_radius=local_radius,
            )
        else:
            recording = spre.common_reference(
                recording,
                operator=str(operator),
                reference=scope,
            )
    return recording


def _clip_intervals_to_frames(
    intervals: pd.DataFrame,
    fs: float,
    n_frames: int,
) -> np.ndarray:
    if intervals is None or intervals.empty:
        return np.empty((0, 2), dtype=np.int64)
    periods = np.column_stack(
        [
            np.floor(intervals["start_s"].to_numpy(float) * fs),
            np.ceil(intervals["stop_s"].to_numpy(float) * fs),
        ]
    ).astype(np.int64)
    periods[:, 0] = np.clip(periods[:, 0], 0, n_frames)
    periods[:, 1] = np.clip(periods[:, 1], 0, n_frames)
    return periods[periods[:, 1] > periods[:, 0]]


def silence_period_frames(
    bad_intervals: pd.DataFrame,
    recording_id: str,
    fs: float,
    n_frames: int,
    channel_ids: tuple[str, ...] | None = None,
) -> np.ndarray:
    """Convert this recording's bad intervals into clipped frame periods.

    Passing ``channel_ids=()`` selects shared (array-wide) masks only; passing a
    tuple of retained channel IDs restricts local masks to retained channels so
    excluded/demoted electrodes never blank healthy channels.
    """
    if bad_intervals is not None and not bad_intervals.empty and "recording_id" in bad_intervals.columns:
        rec_rows = bad_intervals.loc[bad_intervals["recording_id"].astype(str) == str(recording_id)]
        if rec_rows.empty:
            available = sorted({str(item) for item in bad_intervals["recording_id"]})
            raise ValueError(
                f"bad_intervals has no rows for recording {recording_id!r} "
                f"(recordings present: {available}); pass the per-recording table "
                "or the correct --recording-id"
            )
    selected = bad_for_recording(bad_intervals, recording_id, channel_ids=channel_ids)
    return _clip_intervals_to_frames(selected, fs, n_frames)


def resolve_channel_blanking_periods(
    bad_intervals: pd.DataFrame | None,
    recording_id: str,
    retained_channel_ids: list[str],
    fs: float,
    n_frames: int,
    *,
    local_mask_scope: str = "per_channel",
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Split bad intervals into shared array-wide periods and per-column local periods."""
    if bad_intervals is None or bad_intervals.empty:
        return np.empty((0, 2), dtype=np.int64), {}
    if "recording_id" in bad_intervals.columns:
        rec_rows = bad_intervals.loc[bad_intervals["recording_id"].astype(str) == str(recording_id)]
        if rec_rows.empty:
            available = sorted({str(item) for item in bad_intervals["recording_id"]})
            raise ValueError(
                f"bad_intervals has no rows for recording {recording_id!r} "
                f"(recordings present: {available}); pass the per-recording table "
                "or the correct --recording-id"
            )
    else:
        rec_rows = bad_intervals

    if local_mask_scope == "all_channels":
        shared = silence_period_frames(
            rec_rows, recording_id, fs, n_frames, channel_ids=tuple(retained_channel_ids)
        )
        return shared, {}
    if local_mask_scope != "per_channel":
        raise ValueError(f"Unsupported local_mask_scope: {local_mask_scope!r}")

    shared = silence_period_frames(rec_rows, recording_id, fs, n_frames, channel_ids=())
    local_by_col: dict[int, np.ndarray] = {}
    if "channel_id" in rec_rows.columns:
        col_map = {str(ch): idx for idx, ch in enumerate(retained_channel_ids)}
        local_rows = rec_rows.loc[rec_rows["channel_id"].notna()]
        for ch, grp in local_rows.groupby(local_rows["channel_id"].astype(str)):
            if str(ch) not in col_map:
                # Demoted / QC-excluded channel: never propagate onto healthy channels.
                continue
            merged_ch = bad_for_recording(grp, recording_id, channel_ids=(str(ch),))
            periods = _clip_intervals_to_frames(merged_ch, fs, n_frames)
            if len(periods):
                local_by_col[col_map[str(ch)]] = periods
    return shared, local_by_col


def _apply_1d_tapered_periods(
    weights: np.ndarray,
    chunk_start: int,
    chunk_end: int,
    periods: np.ndarray,
    taper_frames: int,
) -> bool:
    """Multiply 1D weight vector by 0 inside periods and raised half-cosine ramps outside."""
    if len(periods) == 0:
        return False
    # Fast binary search for overlapping [start - taper, stop + taper)
    first = int(np.searchsorted(periods[:, 1] + taper_frames, chunk_start, side="right"))
    last = int(np.searchsorted(periods[:, 0] - taper_frames, chunk_end, side="left"))
    if first >= last:
        return False
    touched = False
    for idx in range(first, last):
        s, e = int(periods[idx, 0]), int(periods[idx, 1])
        # Exact zero core [s, e)
        core_l = max(0, s - chunk_start)
        core_r = min(chunk_end - chunk_start, e - chunk_start)
        if core_r > core_l:
            weights[core_l:core_r] = 0.0
            touched = True
        if taper_frames > 0:
            # Left ramp [s - taper_frames, s): 1 -> 0
            ramp_l_start = s - taper_frames
            rl = max(chunk_start, max(0, ramp_l_start))
            rr = min(chunk_end, s)
            if rr > rl:
                pos = np.arange(rl, rr, dtype=np.float64) - ramp_l_start
                # pos in [0, taper_frames - 1] -> smooth cosine from ~1 down to >0
                w = 0.5 * (1.0 + np.cos(np.pi * (pos + 1.0) / (taper_frames + 1.0)))
                weights[rl - chunk_start : rr - chunk_start] = np.minimum(
                    weights[rl - chunk_start : rr - chunk_start], w
                )
                touched = True
            # Right ramp [e, e + taper_frames): 0 -> 1
            ramp_r_end = e + taper_frames
            rl2 = max(chunk_start, e)
            rr2 = min(chunk_end, ramp_r_end)
            if rr2 > rl2:
                pos2 = np.arange(rl2, rr2, dtype=np.float64) - e
                w2 = 0.5 * (1.0 - np.cos(np.pi * (pos2 + 1.0) / (taper_frames + 1.0)))
                weights[rl2 - chunk_start : rr2 - chunk_start] = np.minimum(
                    weights[rl2 - chunk_start : rr2 - chunk_start], w2
                )
                touched = True
    return touched


def apply_cosine_tapered_blanking(
    traces: np.ndarray,
    chunk_start_frame: int,
    shared_periods: np.ndarray,
    local_periods_by_col: dict[int, np.ndarray] | None = None,
    *,
    taper_frames: int = 0,
) -> np.ndarray:
    """Zero masked intervals with smooth outer cosine ramps and channel-local isolation.

    The interior ``[start, stop)`` of every masked period is guaranteed to be
    identically ``0``, while ``taper_frames`` outside each boundary smoothly
    attenuate step discontinuities before band-pass / high-pass filtering.
    """
    n_samples, n_channels = traces.shape
    if n_samples == 0:
        return traces
    chunk_end = chunk_start_frame + n_samples
    orig_dtype = traces.dtype
    is_int = np.issubdtype(orig_dtype, np.integer)

    shared_w = np.ones(n_samples, dtype=np.float64)
    shared_touched = _apply_1d_tapered_periods(
        shared_w, chunk_start_frame, chunk_end, shared_periods, int(max(0, taper_frames))
    )

    local_touched_cols: list[tuple[int, np.ndarray]] = []
    if local_periods_by_col:
        for col, periods in local_periods_by_col.items():
            if 0 <= col < n_channels and len(periods):
                col_w = np.ones(n_samples, dtype=np.float64)
                if _apply_1d_tapered_periods(
                    col_w, chunk_start_frame, chunk_end, periods, int(max(0, taper_frames))
                ):
                    local_touched_cols.append((col, col_w))

    if not shared_touched and not local_touched_cols:
        return traces

    work = traces.astype(np.float32, copy=True)
    if shared_touched:
        work *= shared_w[:, None].astype(np.float32)
    for col, col_w in local_touched_cols:
        work[:, col] *= col_w.astype(np.float32)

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


class TaperedBlankingSegment(BasePreprocessorSegment):
    """Chunk-safe SpikeInterface segment applying cosine-tapered blanking."""

    def __init__(
        self,
        parent_recording_segment,
        shared_periods: np.ndarray,
        local_periods_by_col: dict[int, np.ndarray],
        taper_frames: int,
        num_channels: int,
    ) -> None:
        super().__init__(parent_recording_segment)
        self._shared_periods = shared_periods
        self._local_periods_by_col = local_periods_by_col
        self._taper_frames = int(taper_frames)
        self._num_channels = int(num_channels)

    def get_traces(self, start_frame, end_frame, channel_indices):
        start = 0 if start_frame is None else int(start_frame)
        end = self.get_num_samples() if end_frame is None else int(end_frame)
        raw = self.parent_recording_segment.get_traces(start, end, channel_indices)
        if channel_indices is None or (
            isinstance(channel_indices, slice) and channel_indices == slice(None)
        ):
            mapped_local = self._local_periods_by_col
        else:
            idx_arr = np.arange(self._num_channels)[channel_indices]
            mapped_local = {
                new_pos: self._local_periods_by_col[int(orig_col)]
                for new_pos, orig_col in enumerate(idx_arr)
                if int(orig_col) in self._local_periods_by_col
            }
        return apply_cosine_tapered_blanking(
            raw,
            chunk_start_frame=start,
            shared_periods=self._shared_periods,
            local_periods_by_col=mapped_local,
            taper_frames=self._taper_frames,
        )


class TaperedBlankingRecording(BasePreprocessor):
    """Top-level multiprocessing-serializable SpikeInterface preprocessor for tapered blanking."""

    name = "cosine_tapered_blanking"

    def __init__(
        self,
        recording,
        shared_periods: list[list[int]] | np.ndarray = (),
        local_periods_by_col: dict[str | int, list[list[int]] | np.ndarray] | None = None,
        taper_ms: float = 0.0,
    ) -> None:
        if not _HAS_SPIKEINTERFACE:
            raise ImportError(
                "spikeinterface is required to construct TaperedBlankingRecording"
            )
        super().__init__(recording)
        fs = float(recording.sampling_frequency)
        taper_frames = max(0, int(round(float(taper_ms) * fs / 1000.0)))
        shared_arr = (
            np.asarray(shared_periods, dtype=np.int64).reshape(-1, 2)
            if len(shared_periods)
            else np.empty((0, 2), dtype=np.int64)
        )
        local_map: dict[int, np.ndarray] = {}
        for k, v in (local_periods_by_col or {}).items():
            if len(v):
                local_map[int(k)] = np.asarray(v, dtype=np.int64).reshape(-1, 2)
        n_ch = int(recording.get_num_channels())
        for parent_segment in recording._recording_segments:
            self.add_recording_segment(
                TaperedBlankingSegment(
                    parent_segment,
                    shared_periods=shared_arr,
                    local_periods_by_col=local_map,
                    taper_frames=taper_frames,
                    num_channels=n_ch,
                )
            )
        self._kwargs = {
            "recording": recording,
            "shared_periods": shared_arr.tolist(),
            "local_periods_by_col": {str(int(k)): v.tolist() for k, v in local_map.items()},
            "taper_ms": float(taper_ms),
        }


def wrap_tapered_blanking_recording(
    recording,
    shared_periods: np.ndarray,
    local_periods_by_col: dict[int, np.ndarray] | None = None,
    *,
    taper_ms: float = 0.0,
):
    """Attach a lazy chunk-safe SpikeInterface preprocessor for cosine-tapered blanking."""
    return TaperedBlankingRecording(
        recording,
        shared_periods=shared_periods,
        local_periods_by_col=local_periods_by_col,
        taper_ms=taper_ms,
    )


def build_ap_recording(
    h5_path: str | Path,
    config: dict[str, Any],
    channel_qc: pd.DataFrame | None = None,
    bad_intervals: pd.DataFrame | None = None,
    duration_s: float | None = None,
    max_channels: int | None = None,
    apply_signal_processing: bool = True,
    recording_id: str | None = None,
    pulses: pd.DataFrame | None = None,
):
    """Build a lazy AP preprocessing chain for sorting and waveform extraction.

    Order of operations avoids step/saturation filter ringing and channel cross-talk:
    1. Channel selection (demoted/bad channels removed first).
    2. Unsigned-to-signed conversion and DC median centering.
    3. Optional narrow stimulus-pulse interpolation blanking (`pulses`), before filtering.
    4. Pre-filter cosine-tapered blanking (shared masks across array, local masks per channel).
    5. Zero-phase AP band-pass + common median reference when `apply_signal_processing=True`,
       followed by exact shared-mask zero restoration so masked frames never carry CMR leakage.
    """
    import spikeinterface.preprocessing as spre
    from .io import split_recording_paths

    parts = split_recording_paths(h5_path)
    rec_id = recording_id or parts[0].stem
    recording = load_recording(
        h5_path,
        reader=str(config.get("reader", "auto")),
        reader_kwargs=config.get("reader_kwargs"),
    )
    if bool(config.get("require_channel_geometry", True)):
        try:
            locations = np.asarray(recording.get_channel_locations(), dtype=float)
        except Exception as exc:
            raise ValueError(
                "The recording has no channel geometry; attach a Probe before spike sorting"
            ) from exc
        if locations.ndim != 2 or len(locations) != recording.get_num_channels() or not np.isfinite(locations).all():
            raise ValueError(
                "Channel geometry is missing or non-finite; attach a valid Probe before sorting"
            )
    if duration_s is not None:
        stop = min(recording.get_num_frames(), int(round(duration_s * recording.sampling_frequency)))
        recording = recording.frame_slice(start_frame=0, end_frame=stop)

    if channel_qc is not None:
        good_ids = channel_qc.loc[channel_qc["is_good"], "channel_id"].astype(str).tolist()
        available = {str(item): item for item in recording.channel_ids}
        selected = [available[item] for item in good_ids if item in available]
        if not selected:
            raise ValueError("No QC-passing channels match the recording channel IDs")
        recording = recording.select_channels(selected)

    if max_channels is not None and recording.get_num_channels() > max_channels:
        recording = recording.select_channels(recording.channel_ids[:max_channels])

    # Apply stimulus pulse blanking in native raw ADC count domain BEFORE
    # unsigned_to_signed (-32768 shift) and DC median centering so rail recovery
    # thresholds [adc_min_count, adc_max_count] match raw traces accurately.
    if pulses is not None and not pulses.empty:
        from .stim_blanking import wrap_stimulus_blanking_recording

        recording = wrap_stimulus_blanking_recording(
            recording,
            pulses=pulses,
            recording_id=rec_id,
            config=config,
        )

    if np.issubdtype(np.dtype(recording.dtype), np.unsignedinteger):
        recording = spre.unsigned_to_signed(recording)
    if bool(config.get("center_before_native_sorter", True)):
        recording = spre.center(
            recording,
            mode="median",
            dtype="float32" if apply_signal_processing else str(config.get("native_sorter_dtype", "int16")),
            seed=int(config.get("centering_seed", 20260715)),
        )

    retained_ids = [str(ch) for ch in recording.channel_ids]
    fs = float(recording.sampling_frequency)
    n_frames = int(recording.get_num_frames())
    silence_enabled = bool(config.get("silence_artifacts", True)) and bad_intervals is not None and not bad_intervals.empty
    taper_ms = float(config.get("silence_taper_ms", 3.0))
    local_scope = str(config.get("local_mask_scope", "per_channel"))

    shared_periods = np.empty((0, 2), dtype=np.int64)
    local_periods: dict[int, np.ndarray] = {}
    if silence_enabled:
        shared_periods, local_periods = resolve_channel_blanking_periods(
            bad_intervals,
            rec_id,
            retained_ids,
            fs,
            n_frames,
            local_mask_scope=local_scope,
        )
        if len(shared_periods) or local_periods:
            recording = wrap_tapered_blanking_recording(
                recording,
                shared_periods=shared_periods,
                local_periods_by_col=local_periods,
                taper_ms=taper_ms,
            )

    if apply_signal_processing:
        recording = apply_ap_signal_processing(recording, config)
        if silence_enabled and (len(shared_periods) or local_periods):
            # Re-pin exact zero inside core masked intervals after filter/CMR while
            # keeping the pre-filter taper benefit (no ringing in flanking clean frames).
            recording = wrap_tapered_blanking_recording(
                recording,
                shared_periods=shared_periods,
                local_periods_by_col=local_periods,
                taper_ms=0.0,
            )
    return recording
