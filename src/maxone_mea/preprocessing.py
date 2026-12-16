from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .intervals import bad_for_recording, normalize_id_series, normalize_id_str
from .io import load_recording


def validate_ap_band(sampling_rate_hz: float, config: dict[str, Any]) -> tuple[float, float]:
    """Check the requested waveform band against the acquisition clock without retuning it."""
    freq_min = float(config["freq_min_hz"])
    freq_max = float(config["freq_max_hz"])
    fs = float(sampling_rate_hz)
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"Expected a finite positive sampling rate, got {fs} Hz")
    if not 0 < freq_min < freq_max < fs / 2:
        raise ValueError(
            f"Invalid AP band {freq_min:g}–{freq_max:g} Hz at {fs:g} Hz sampling. "
            f"Set 0 < preprocessing.freq_min_hz < preprocessing.freq_max_hz < {fs / 2:g} Hz "
            "(Nyquist) in the pipeline YAML before sorting. No automatic cutoff adjustment."
        )
    return freq_min, freq_max


def apply_ap_signal_processing(recording, config: dict[str, Any]):
    """Apply the reproducible zero-phase AP band-pass and common reference chain."""
    import spikeinterface.preprocessing as spre

    freq_min, freq_max = validate_ap_band(recording.sampling_frequency, config)
    filter_mode = str(config.get("filter_direction", "forward-backward"))
    filter_margin_ms = float(config.get("filter_margin_ms", 30.0))
    recording = spre.bandpass_filter(
        recording,
        freq_min=freq_min,
        freq_max=freq_max,
        dtype="float32",
        direction=filter_mode,
        margin_ms=filter_margin_ms,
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
        col_map = {normalize_id_str(ch): idx for idx, ch in enumerate(retained_channel_ids)}
        local_rows = rec_rows.loc[rec_rows["channel_id"].notna()]
        for ch, _grp in local_rows.groupby(normalize_id_series(local_rows["channel_id"])):
            if not ch or ch not in col_map:
                # Demoted / QC-excluded channel: never propagate onto healthy channels.
                continue
            # Build unified (shared U channel-local) mask so overlapping/abutting shared
            # and local masks share clean outer anchors and remain chunk-invariant.
            merged_ch = bad_for_recording(rec_rows, recording_id, channel_ids=(ch,))
            periods = _clip_intervals_to_frames(merged_ch, fs, n_frames)
            if len(periods):
                local_by_col[col_map[ch]] = periods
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


def _coalesce_bridge_periods(periods: np.ndarray, taper_frames: int) -> np.ndarray:
    """Coalesce adjacent masked periods whose gap is smaller than the anchor+taper span.

    Ensures bridge endpoints never sample voltage from inside a neighboring artifact
    and keeps chunk overlap checks invariant across arbitrary chunk boundaries.
    """
    if len(periods) <= 1:
        return periods
    anc = max(1, min(int(taper_frames), 32))
    min_clean_gap = 2 * int(taper_frames) + anc
    if min_clean_gap <= 0:
        return periods
    merged_p: list[list[int]] = [[int(periods[0, 0]), int(periods[0, 1])]]
    for idx_p in range(1, len(periods)):
        s_p, e_p = int(periods[idx_p, 0]), int(periods[idx_p, 1])
        if s_p - merged_p[-1][1] < min_clean_gap:
            if e_p > merged_p[-1][1]:
                merged_p[-1][1] = e_p
        else:
            merged_p.append([s_p, e_p])
    return np.asarray(merged_p, dtype=np.int64)


def _build_local_bridge_baseline(
    work: np.ndarray,
    chunk_start: int,
    periods: np.ndarray,
    taper_frames: int,
    *,
    anchor_fetcher=None,
    total_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel smooth linear anchor bridges across masked periods.

    Returns ``(baseline, weight)`` where ``weight`` is 0 inside ``[s, e)``,
    half-cosine tapered over ``taper_frames`` outside each boundary, and 1
    elsewhere. Blending ``work = weight * work + (1 - weight) * baseline``
    eliminates DC / slow-LFP step impulses on native unfiltered traces.
    """
    n_samples = work.shape[0]
    chunk_end = chunk_start + n_samples
    n_total = chunk_end if total_samples is None else int(total_samples)
    anc = max(1, min(int(taper_frames), 32))
    eff_periods = _coalesce_bridge_periods(periods, taper_frames)

    weights = np.ones(n_samples, dtype=np.float64)
    touched = _apply_1d_tapered_periods(
        weights, chunk_start, chunk_end, eff_periods, taper_frames
    )
    if not touched:
        return np.zeros_like(work, dtype=np.float32), weights
    baseline = np.zeros_like(work, dtype=np.float32)
    first = int(np.searchsorted(eff_periods[:, 1] + taper_frames, chunk_start, side="right"))
    last = int(np.searchsorted(eff_periods[:, 0] - taper_frames, chunk_end, side="left"))

    def _fetch_anchor_median(a_start: int, a_end: int):
        a_l = max(0, int(a_start))
        a_r = min(n_total, int(a_end))
        if a_r <= a_l:
            return None
        if a_l >= chunk_start and a_r <= chunk_end:
            seg = work[a_l - chunk_start : a_r - chunk_start]
            return np.median(seg, axis=0)
        if anchor_fetcher is not None:
            seg = np.asarray(anchor_fetcher(a_l, a_r), dtype=np.float32)
            if seg.shape[0] > 0:
                return np.median(seg, axis=0)
        # In-chunk fallback when no external parent segment fetcher is supplied
        in_l = max(chunk_start, a_l)
        in_r = min(chunk_end, a_r)
        if in_r > in_l:
            return np.median(work[in_l - chunk_start : in_r - chunk_start], axis=0)
        return None

    for idx in range(first, last):
        s, e = int(eff_periods[idx, 0]), int(eff_periods[idx, 1])
        win_l = max(chunk_start, s - taper_frames)
        win_r = min(chunk_end, e + taper_frames)
        if win_r <= win_l:
            continue
        # Left clean anchor immediately before the left taper ramp (chunk-invariant!)
        v_left = _fetch_anchor_median(s - taper_frames - anc, s - taper_frames)
        # Right clean anchor immediately after the right taper ramp (chunk-invariant!)
        v_right = _fetch_anchor_median(e + taper_frames, e + taper_frames + anc)
        if v_left is None and v_right is None:
            v_left = np.zeros(work.shape[1:], dtype=np.float32)
            v_right = v_left
        elif v_left is None:
            v_left = v_right
        elif v_right is None:
            v_right = v_left
        frames = np.arange(win_l, win_r, dtype=np.float64)
        span = max(float(e - s), 1.0)
        alpha = np.clip((frames - float(s)) / span, 0.0, 1.0).astype(np.float32)
        if work.ndim == 2:
            bridge = (1.0 - alpha[:, None]) * v_left[None, :] + alpha[:, None] * v_right[None, :]
        else:
            bridge = (1.0 - alpha) * float(v_left) + alpha * float(v_right)
        baseline[win_l - chunk_start : win_r - chunk_start] = bridge.astype(np.float32)
    return baseline, weights


def _union_frame_periods(shared_periods: np.ndarray, local_periods: np.ndarray) -> np.ndarray:
    """Return sorted, merged union of shared and channel-local frame intervals (idempotent)."""
    has_shared = len(shared_periods) > 0
    has_local = len(local_periods) > 0
    if not has_shared and not has_local:
        return np.empty((0, 2), dtype=np.int64)
    if not has_shared:
        combined = np.asarray(local_periods, dtype=np.int64)
    elif not has_local:
        combined = np.asarray(shared_periods, dtype=np.int64)
    else:
        combined = np.vstack(
            [np.asarray(shared_periods, dtype=np.int64), np.asarray(local_periods, dtype=np.int64)]
        )
    if len(combined) <= 1:
        return combined
    order = np.argsort(combined[:, 0], kind="mergesort")
    combined = combined[order]
    merged: list[list[int]] = [[int(combined[0, 0]), int(combined[0, 1])]]
    for idx in range(1, len(combined)):
        s_p, e_p = int(combined[idx, 0]), int(combined[idx, 1])
        if s_p <= merged[-1][1]:
            if e_p > merged[-1][1]:
                merged[-1][1] = e_p
        else:
            merged.append([s_p, e_p])
    return np.asarray(merged, dtype=np.int64)


def apply_cosine_tapered_blanking(
    traces: np.ndarray,
    chunk_start_frame: int,
    shared_periods: np.ndarray,
    local_periods_by_col: dict[int, np.ndarray] | None = None,
    *,
    taper_frames: int = 0,
    bridge_mode: str = "zero",
    anchor_fetcher=None,
    total_samples: int | None = None,
) -> np.ndarray:
    """Zero or locally bridge masked intervals with smooth outer cosine ramps.

    In ``bridge_mode='zero'`` (default), the interior ``[start, stop)`` of
    every masked period is identically ``0``, while ``taper_frames`` outside
    each boundary smoothly attenuate step discontinuities before band-pass
    filtering. In ``bridge_mode='local_bridge'`` (used when ``taper_frames > 0``
    on raw/unfiltered traces for native sorters like Kilosort4), masked periods
    linearly bridge local clean left/right anchor medians so slow DC/LFP
    offsets do not create high-pass step impulses.
    """
    n_samples, n_channels = traces.shape
    if n_samples == 0:
        return traces
    if bridge_mode not in {"zero", "local_bridge"}:
        raise ValueError(f"Unsupported bridge_mode: {bridge_mode!r}")
    chunk_end = chunk_start_frame + n_samples
    orig_dtype = traces.dtype
    is_int = np.issubdtype(orig_dtype, np.integer)
    eff_taper = int(max(0, taper_frames))
    use_bridge = bridge_mode == "local_bridge" and eff_taper > 0
    eff_shared = (
        _coalesce_bridge_periods(shared_periods, eff_taper)
        if use_bridge and len(shared_periods)
        else shared_periods
    )

    shared_w = np.ones(n_samples, dtype=np.float64)
    shared_touched = _apply_1d_tapered_periods(
        shared_w, chunk_start_frame, chunk_end, eff_shared, eff_taper
    )

    local_touched_cols: list[tuple[int, np.ndarray, np.ndarray]] = []
    local_col_set: set[int] = set()
    if local_periods_by_col:
        for col, periods in local_periods_by_col.items():
            if 0 <= col < n_channels and len(periods):
                local_col_set.add(col)
                combined_local = _union_frame_periods(shared_periods, periods)
                eff_local = _coalesce_bridge_periods(combined_local, eff_taper) if use_bridge else combined_local
                col_w = np.ones(n_samples, dtype=np.float64)
                if _apply_1d_tapered_periods(
                    col_w, chunk_start_frame, chunk_end, eff_local, eff_taper
                ):
                    local_touched_cols.append((col, col_w, eff_local))

    if not shared_touched and not local_touched_cols:
        return traces

    orig_work = traces.astype(np.float32, copy=True)
    work = orig_work.copy()
    if shared_touched:
        shared_only_cols = [c for c in range(n_channels) if c not in local_col_set]
        if shared_only_cols:
            if use_bridge:
                shared_fetcher = (
                    (lambda a, b, _cols=shared_only_cols: anchor_fetcher(a, b)[:, _cols])
                    if anchor_fetcher is not None
                    else None
                )
                shared_base, shared_w_b = _build_local_bridge_baseline(
                    orig_work[:, shared_only_cols],
                    chunk_start_frame,
                    eff_shared,
                    eff_taper,
                    anchor_fetcher=shared_fetcher,
                    total_samples=total_samples,
                )
                w32 = shared_w_b[:, None].astype(np.float32)
                work[:, shared_only_cols] = (
                    w32 * orig_work[:, shared_only_cols] + (1.0 - w32) * shared_base
                )
            else:
                work[:, shared_only_cols] *= shared_w[:, None].astype(np.float32)
    for col, col_w, periods in local_touched_cols:
        if use_bridge:
            col_fetcher = (
                (lambda a, b, _c=col: anchor_fetcher(a, b)[:, _c])
                if anchor_fetcher is not None
                else None
            )
            col_base, col_w_b = _build_local_bridge_baseline(
                orig_work[:, col],
                chunk_start_frame,
                periods,
                eff_taper,
                anchor_fetcher=col_fetcher,
                total_samples=total_samples,
            )
            w32 = col_w_b.astype(np.float32)
            work[:, col] = w32 * orig_work[:, col] + (1.0 - w32) * col_base
        else:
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
        bridge_mode: str = "zero",
    ) -> None:
        super().__init__(parent_recording_segment)
        self._taper_frames = int(taper_frames)
        self._num_channels = int(num_channels)
        self._bridge_mode = str(bridge_mode)
        unioned_local = {
            col: _union_frame_periods(shared_periods, periods)
            for col, periods in local_periods_by_col.items()
            if len(periods) > 0
        }
        if self._bridge_mode == "local_bridge" and self._taper_frames > 0:
            self._shared_periods = _coalesce_bridge_periods(shared_periods, self._taper_frames)
            self._local_periods_by_col = {
                col: _coalesce_bridge_periods(periods, self._taper_frames)
                for col, periods in unioned_local.items()
            }
        else:
            self._shared_periods = shared_periods
            self._local_periods_by_col = unioned_local

    def _has_overlap(self, start: int, end: int, mapped_local: dict[int, np.ndarray]) -> bool:
        tf = self._taper_frames
        if len(self._shared_periods):
            first = int(np.searchsorted(self._shared_periods[:, 1] + tf, start, side="right"))
            last = int(np.searchsorted(self._shared_periods[:, 0] - tf, end, side="left"))
            if first < last:
                return True
        for periods in mapped_local.values():
            if len(periods):
                first = int(np.searchsorted(periods[:, 1] + tf, start, side="right"))
                last = int(np.searchsorted(periods[:, 0] - tf, end, side="left"))
                if first < last:
                    return True
        return False

    def get_traces(self, start_frame, end_frame, channel_indices):
        n_total = int(self.get_num_samples())
        start = 0 if start_frame is None else int(start_frame)
        end = n_total if end_frame is None else int(end_frame)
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
        raw = self.parent_recording_segment.get_traces(start, end, channel_indices)
        fetcher = None
        if (
            self._bridge_mode == "local_bridge"
            and self._taper_frames > 0
            and self._has_overlap(start, end, mapped_local)
        ):
            def fetcher(a: int, b: int) -> np.ndarray:
                return self.parent_recording_segment.get_traces(a, b, channel_indices)

        return apply_cosine_tapered_blanking(
            raw,
            chunk_start_frame=start,
            shared_periods=self._shared_periods,
            local_periods_by_col=mapped_local,
            taper_frames=self._taper_frames,
            bridge_mode=self._bridge_mode,
            anchor_fetcher=fetcher,
            total_samples=n_total,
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
        bridge_mode: str = "zero",
    ) -> None:
        if not _HAS_SPIKEINTERFACE:
            raise ImportError(
                "spikeinterface is required to construct TaperedBlankingRecording"
            )
        if bridge_mode not in {"zero", "local_bridge"}:
            raise ValueError(f"Unsupported bridge_mode: {bridge_mode!r}")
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
                    bridge_mode=bridge_mode,
                )
            )
        self._kwargs = {
            "recording": recording,
            "shared_periods": shared_arr.tolist(),
            "local_periods_by_col": {str(int(k)): v.tolist() for k, v in local_map.items()},
            "taper_ms": float(taper_ms),
            "bridge_mode": str(bridge_mode),
        }


def wrap_tapered_blanking_recording(
    recording,
    shared_periods: np.ndarray,
    local_periods_by_col: dict[int, np.ndarray] | None = None,
    *,
    taper_ms: float = 0.0,
    bridge_mode: str = "zero",
):
    """Attach a lazy chunk-safe SpikeInterface preprocessor for cosine-tapered blanking."""
    return TaperedBlankingRecording(
        recording,
        shared_periods=shared_periods,
        local_periods_by_col=local_periods_by_col,
        taper_ms=taper_ms,
        bridge_mode=bridge_mode,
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
    if apply_signal_processing:
        validate_ap_band(recording.sampling_frequency, config)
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

    silence_enabled = bool(config.get("silence_artifacts", True)) and bad_intervals is not None and not bad_intervals.empty
    taper_ms = float(config.get("silence_taper_ms", 3.0))
    local_scope = str(config.get("local_mask_scope", "per_channel"))
    raw_bridge_cfg = config.get("native_silence_bridge_mode")
    if raw_bridge_cfg is None:
        sm = str(config.get("silence_mode", "")).strip().lower()
        resolved_native_bridge = "zero" if sm in {"zero", "zeros"} else "local_bridge"
    else:
        resolved_native_bridge = (
            "zero" if str(raw_bridge_cfg).strip().lower() in {"zero", "zeros"} else str(raw_bridge_cfg)
        )
    pre_bridge_mode = (
        resolved_native_bridge
        if (not apply_signal_processing and taper_ms > 0.0)
        else "zero"
    )

    was_unsigned = bool(np.issubdtype(np.dtype(recording.dtype), np.unsignedinteger))
    if was_unsigned:
        recording = spre.unsigned_to_signed(recording)
    need_center = bool(config.get("center_before_native_sorter", True)) or (
        was_unsigned and (apply_signal_processing or (silence_enabled and pre_bridge_mode == "zero"))
    )
    if need_center:
        recording = spre.center(
            recording,
            mode="median",
            dtype="float32" if apply_signal_processing else str(config.get("native_sorter_dtype", "int16")),
            seed=int(config.get("centering_seed", 20260715)),
        )

    retained_ids = [str(ch) for ch in recording.channel_ids]
    fs = float(recording.sampling_frequency)
    n_frames = int(recording.get_num_frames())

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
                bridge_mode=pre_bridge_mode,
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
