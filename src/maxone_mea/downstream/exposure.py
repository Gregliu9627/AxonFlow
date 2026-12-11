"""Primitive 1 (`ExposureClock`): mask- and stimulus-blank-aware valid-time measurement.

Enforces three hard scientific invariants for EVERY downstream window (phases,
sliding PK/PD bins, evoked windows, or custom epochs):

1. Every rate denominator automatically subtracts ``bad_intervals`` AND narrow
   ``stim_pulses`` blanking windows, clipped strictly to ``[0, total_duration_s]``.
2. Unobservable windows (``valid_duration_s == 0``) emit ``NaN`` rates, never a
   fake ``0.0 Hz`` "complete suppression".
3. Every ``entity x window`` cell in the Cartesian grid is emitted explicitly,
   retaining ``0.0 Hz`` rows for silent units/channels so population medians/means
   and active fractions are never biased upward by "active-only" filtering.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from ..features import _isi_features
from ..intervals import (
    bad_for_recording,
    normalize_id_series,
    normalize_id_str,
    pulse_blank_intervals,
    subtract_bad_intervals,
    total_interval_duration,
)


def _pulse_blank_dataframe(
    pulses: pd.DataFrame | None,
    recording_id: str,
    default_before_ms: float = 0.2,
    default_after_ms: float = 1.5,
) -> pd.DataFrame:
    return pulse_blank_intervals(
        pulses,
        recording_id,
        default_before_ms=default_before_ms,
        default_after_ms=default_after_ms,
    )


class ExposureClock:
    """Authoritative valid-exposure clock for one recording."""

    def __init__(
        self,
        recording_id: str,
        total_duration_s: float,
        *,
        bad_intervals: pd.DataFrame | None = None,
        pulses: pd.DataFrame | None = None,
        retained_channel_ids: tuple[str, ...] | None = None,
        stim_blank_before_ms: float = 0.2,
        stim_blank_after_ms: float = 1.5,
    ) -> None:
        if not np.isfinite(total_duration_s) or total_duration_s <= 0:
            raise ValueError(f"total_duration_s must be positive and finite; got {total_duration_s!r}")
        self.recording_id = str(recording_id)
        self.total_duration_s = float(total_duration_s)
        self._raw_bad_intervals = bad_intervals

        parts: list[pd.DataFrame] = []
        macro_parts: list[pd.DataFrame] = []
        rec_bad = bad_for_recording(bad_intervals, self.recording_id, channel_ids=retained_channel_ids)
        if not rec_bad.empty:
            rec_bad_tagged = rec_bad.assign(recording_id=self.recording_id)
            parts.append(rec_bad_tagged)
            macro_parts.append(rec_bad_tagged)
        pulse_bad = _pulse_blank_dataframe(
            pulses, self.recording_id, stim_blank_before_ms, stim_blank_after_ms
        )
        merged_pulse_bad = (
            bad_for_recording(pulse_bad, self.recording_id)
            if not pulse_bad.empty
            else pd.DataFrame(columns=["start_s", "stop_s"])
        )
        self._merged_pulse_bad_tagged = (
            merged_pulse_bad.assign(recording_id=self.recording_id)
            if not merged_pulse_bad.empty
            else pd.DataFrame(columns=["recording_id", "start_s", "stop_s"])
        )
        self._wide_pulses_tagged = (
            merged_pulse_bad.loc[
                (merged_pulse_bad["stop_s"] - merged_pulse_bad["start_s"]) > 0.025
            ].assign(recording_id=self.recording_id)
            if not merged_pulse_bad.empty
            else pd.DataFrame(columns=["recording_id", "start_s", "stop_s"])
        )
        if not self._merged_pulse_bad_tagged.empty:
            parts.append(self._merged_pulse_bad_tagged)
            # Only macro blanks (>25 ms after merging overlapping tetanus blanks) break
            # ISI continuity; narrow <=1.7 ms pulse blanks subtract from valid_duration_s
            # and spike times without censoring ISIs >48 ms during >=20 Hz pulse trains.
            if not self._wide_pulses_tagged.empty:
                macro_parts.append(self._wide_pulses_tagged)

        combined = pd.concat(parts, ignore_index=True) if parts else None
        macro_combined = pd.concat(macro_parts, ignore_index=True) if macro_parts else None
        self.excluded_intervals: pd.DataFrame = bad_for_recording(combined, self.recording_id)
        self.macro_bad_intervals: pd.DataFrame = bad_for_recording(macro_combined, self.recording_id)
        self._channel_mask_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
        local_bad_chs: set[str] = set()
        if (
            bad_intervals is not None
            and not bad_intervals.empty
            and "channel_id" in bad_intervals.columns
        ):
            rec_rows = bad_intervals
            if "recording_id" in rec_rows.columns:
                rec_rows = rec_rows.loc[
                    normalize_id_series(rec_rows["recording_id"]) == normalize_id_str(self.recording_id)
                ]
            ch_non_na = rec_rows["channel_id"].dropna()
            if not ch_non_na.empty:
                local_bad_chs = {c for c in normalize_id_series(ch_non_na).unique() if c}
        self._local_bad_channels: frozenset[str] = frozenset(local_bad_chs)
        # Precompute shared (channel_id=None) recording-level bad tables once so channels
        # without per-channel local masks never pay per-channel subtract_bad_intervals overhead.
        if not self._local_bad_channels:
            self._shared_bad_tables: tuple[pd.DataFrame, pd.DataFrame] = (
                self.excluded_intervals,
                self.macro_bad_intervals,
            )
        else:
            shared_only = bad_for_recording(bad_intervals, self.recording_id, channel_ids=())
            s_full_parts: list[pd.DataFrame] = []
            s_macro_parts: list[pd.DataFrame] = []
            if not shared_only.empty:
                s_tag = shared_only.assign(recording_id=self.recording_id)
                s_full_parts.append(s_tag)
                s_macro_parts.append(s_tag)
            if not self._merged_pulse_bad_tagged.empty:
                s_full_parts.append(self._merged_pulse_bad_tagged)
            if not self._wide_pulses_tagged.empty:
                s_macro_parts.append(self._wide_pulses_tagged)
            self._shared_bad_tables = (
                bad_for_recording(pd.concat(s_full_parts, ignore_index=True), self.recording_id)
                if s_full_parts
                else pd.DataFrame(columns=["start_s", "stop_s"]),
                bad_for_recording(pd.concat(s_macro_parts, ignore_index=True), self.recording_id)
                if s_macro_parts
                else pd.DataFrame(columns=["start_s", "stop_s"]),
            )

    def _channel_bad_tables(self, channel_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        ch_key = normalize_id_str(channel_id)
        if ch_key not in self._local_bad_channels:
            return self._shared_bad_tables
        if ch_key in self._channel_mask_cache:
            return self._channel_mask_cache[ch_key]
        ch_base = bad_for_recording(
            self._raw_bad_intervals, self.recording_id, channel_ids=(ch_key,)
        )
        full_parts: list[pd.DataFrame] = []
        macro_parts: list[pd.DataFrame] = []
        if not ch_base.empty:
            tagged = ch_base.assign(recording_id=self.recording_id)
            full_parts.append(tagged)
            macro_parts.append(tagged)
        if not self._merged_pulse_bad_tagged.empty:
            full_parts.append(self._merged_pulse_bad_tagged)
        if not self._wide_pulses_tagged.empty:
            macro_parts.append(self._wide_pulses_tagged)
        full_bad = (
            bad_for_recording(pd.concat(full_parts, ignore_index=True), self.recording_id)
            if full_parts
            else pd.DataFrame(columns=["start_s", "stop_s"])
        )
        macro_bad = (
            bad_for_recording(pd.concat(macro_parts, ignore_index=True), self.recording_id)
            if macro_parts
            else pd.DataFrame(columns=["start_s", "stop_s"])
        )
        self._channel_mask_cache[ch_key] = (full_bad, macro_bad)
        return full_bad, macro_bad

    def clean_spans(self, start_s: float, stop_s: float) -> list[tuple[float, float]]:
        """Return half-open observable intervals inside `[start_s, stop_s)` clipped to the recording."""
        raw_s, raw_e = float(start_s), float(stop_s)
        if not (np.isfinite(raw_s) and np.isfinite(raw_e)):
            return []
        s = float(np.clip(raw_s, 0.0, self.total_duration_s))
        e = float(np.clip(raw_e, 0.0, self.total_duration_s))
        if e <= s:
            return []
        return subtract_bad_intervals(s, e, self.excluded_intervals)

    def clean_spans_for_channel(
        self, start_s: float, stop_s: float, channel_id: str | None = None
    ) -> list[tuple[float, float]]:
        """Return half-open observable intervals inside `[start_s, stop_s)` for a specific channel."""
        if channel_id is None or not str(channel_id).strip():
            return self.clean_spans(start_s, stop_s)
        raw_s, raw_e = float(start_s), float(stop_s)
        if not (np.isfinite(raw_s) and np.isfinite(raw_e)):
            return []
        s = float(np.clip(raw_s, 0.0, self.total_duration_s))
        e = float(np.clip(raw_e, 0.0, self.total_duration_s))
        if e <= s:
            return []
        full_bad, _ = self._channel_bad_tables(str(channel_id).strip())
        return subtract_bad_intervals(s, e, full_bad)

    def isi_clean_spans(self, start_s: float, stop_s: float) -> list[tuple[float, float]]:
        """Return macro-artifact-free intervals for ISI partitioning without sub-25 ms pulse censoring."""
        raw_s, raw_e = float(start_s), float(stop_s)
        if not (np.isfinite(raw_s) and np.isfinite(raw_e)):
            return []
        s = float(np.clip(raw_s, 0.0, self.total_duration_s))
        e = float(np.clip(raw_e, 0.0, self.total_duration_s))
        if e <= s:
            return []
        return subtract_bad_intervals(s, e, self.macro_bad_intervals)

    def valid_duration(self, start_s: float, stop_s: float) -> float:
        """Exact observable seconds inside `[start_s, stop_s)`."""
        return total_interval_duration(self.clean_spans(start_s, stop_s))

    def build_sliding_windows(
        self,
        start_s: float,
        stop_s: float,
        window_s: float,
        *,
        step_s: float | None = None,
        min_valid_fraction: float = 0.5,
        phase: str = "custom",
        role: str = "custom",
        prefix: str = "win",
        anchor: str = "start",
    ) -> pd.DataFrame:
        """Tile `[start_s, stop_s)` into mask-audited analysis windows.

        Parameters
        ----------
        anchor:
            - ``"start"`` (default): tile forward from ``start_s``; any remainder `< window_s`
              sits at the trailing end of the interval.
            - ``"end"``: tile backward from ``stop_s`` (e.g., aligning pre-drug baseline windows
              to drug onset); any remainder `< window_s` sits at the leading edge of the interval.
        """
        if not (np.isfinite(start_s) and np.isfinite(stop_s)):
            raise ValueError(f"start_s and stop_s must be finite, got start_s={start_s!r}, stop_s={stop_s!r}")
        if not (np.isfinite(window_s) and window_s > 0):
            raise ValueError("window_s must be finite and positive")
        step = float(window_s if step_s is None else step_s)
        if not (np.isfinite(step) and step > 0):
            raise ValueError("step_s must be finite and positive")
        if not (np.isfinite(min_valid_fraction) and 0 < min_valid_fraction <= 1.0):
            raise ValueError("min_valid_fraction must be finite and lie in (0, 1]")
        if anchor not in {"start", "end"}:
            raise ValueError(f"anchor must be 'start' or 'end', got {anchor!r}")

        s0 = float(max(0.0, start_s))
        e0 = float(min(self.total_duration_s, stop_s))
        if e0 <= s0:
            return pd.DataFrame(
                {
                    "recording_id": pd.Series(dtype="object"),
                    "window_id": pd.Series(dtype="object"),
                    "phase": pd.Series(dtype="object"),
                    "role": pd.Series(dtype="object"),
                    "start_s": pd.Series(dtype="float64"),
                    "stop_s": pd.Series(dtype="float64"),
                    "center_s": pd.Series(dtype="float64"),
                    "declared_duration_s": pd.Series(dtype="float64"),
                    "is_partial_window": pd.Series(dtype="bool"),
                    "valid_duration_s": pd.Series(dtype="float64"),
                    "valid_fraction": pd.Series(dtype="float64"),
                    "min_valid_fraction": pd.Series(dtype="float64"),
                    "min_valid_duration_s": pd.Series(dtype="float64"),
                    "estimable": pd.Series(dtype="bool"),
                }
            )

        spans: list[tuple[float, float]] = []
        if anchor == "start":
            cursor = s0
            while cursor < e0 - 1e-9:
                w_end = min(e0, cursor + float(window_s))
                spans.append((cursor, w_end))
                if w_end >= e0 - 1e-9:
                    break
                cursor += step
        else:
            spans_rev: list[tuple[float, float]] = []
            right = e0
            while right > s0 + 1e-9:
                left = max(s0, right - float(window_s))
                spans_rev.append((left, right))
                if left <= s0 + 1e-9:
                    break
                right -= step
            spans = list(reversed(spans_rev))

        min_val_dur = float(min_valid_fraction) * float(window_s)
        rows: list[dict[str, Any]] = []
        for idx, (w_start, w_end) in enumerate(spans, start=1):
            decl = w_end - w_start
            in_rec = max(0.0, min(self.total_duration_s, w_end) - max(0.0, w_start))
            val = self.valid_duration(w_start, w_end)
            frac = val / decl if decl > 0 else 0.0
            rows.append(
                {
                    "recording_id": self.recording_id,
                    "window_id": f"{prefix}_{idx:04d}",
                    "phase": str(phase),
                    "role": str(role),
                    "start_s": w_start,
                    "stop_s": w_end,
                    "center_s": 0.5 * (w_start + w_end),
                    "declared_duration_s": decl,
                    "is_partial_window": bool(decl < float(window_s) - 1e-6),
                    "valid_duration_s": val,
                    "valid_fraction": frac,
                    "min_valid_fraction": float(min_valid_fraction),
                    "min_valid_duration_s": min_val_dur,
                    "estimable": bool(in_rec > 0 and val > 0 and val >= min_val_dur - 1e-9),
                }
            )
        if not rows:
            return pd.DataFrame(
                {
                    "recording_id": pd.Series(dtype="object"),
                    "window_id": pd.Series(dtype="object"),
                    "phase": pd.Series(dtype="object"),
                    "role": pd.Series(dtype="object"),
                    "start_s": pd.Series(dtype="float64"),
                    "stop_s": pd.Series(dtype="float64"),
                    "center_s": pd.Series(dtype="float64"),
                    "declared_duration_s": pd.Series(dtype="float64"),
                    "is_partial_window": pd.Series(dtype="bool"),
                    "valid_duration_s": pd.Series(dtype="float64"),
                    "valid_fraction": pd.Series(dtype="float64"),
                    "min_valid_fraction": pd.Series(dtype="float64"),
                    "min_valid_duration_s": pd.Series(dtype="float64"),
                    "estimable": pd.Series(dtype="bool"),
                }
            )
        return pd.DataFrame(rows)

    def measure_spike_trains(
        self,
        entity_spikes: Mapping[str, np.ndarray],
        windows: pd.DataFrame,
        *,
        entity_column: str = "unit_id",
        window_id_column: str = "event_id",
        burst_isi_s: float = 0.1,
        min_spikes_for_isi: int = 5,
        min_burst_spikes: int = 3,
        entity_channels: Mapping[str, str] | None = None,
        burst_isi_median_factor: float | None = None,
    ) -> pd.DataFrame:
        """Compute mask-exact rates and gap-safe ISI/burst metrics on a complete entity x window grid."""
        if windows is None or windows.empty:
            raise ValueError("windows table must not be empty")
        for req in ("start_s", "stop_s"):
            if req not in windows.columns:
                raise ValueError(f"windows table missing required column {req!r}")
        min_burst_k = max(2, int(min_burst_spikes))
        min_burst_isis = min_burst_k - 1

        win_df = windows.copy()
        if "recording_id" in win_df.columns:
            win_df = win_df.loc[win_df["recording_id"].astype(str) == self.recording_id].copy()
        if win_df.empty:
            raise ValueError(f"windows table has no rows for recording_id={self.recording_id!r}")
        if window_id_column not in win_df.columns:
            if "window_id" in win_df.columns:
                window_id_column = "window_id"
            else:
                win_df[window_id_column] = [f"win_{i:04d}" for i in range(1, len(win_df) + 1)]

        entities = [str(k) for k in entity_spikes.keys()]
        if len(set(entities)) != len(entities):
            raise ValueError(f"Duplicate {entity_column} keys in entity_spikes")

        rows: list[dict[str, Any]] = []
        # Precompute default recording-level clean spans (for exposure/spike filtering)
        # and macro spans (for ISI partitioning), plus per-channel cached spans when
        # entity_channels maps units onto their home electrode.
        w_records = win_df.to_dict(orient="records")
        for w_row in w_records:
            decl_s = float(w_row["start_s"])
            decl_e = float(w_row["stop_s"])
            if not (np.isfinite(decl_s) and np.isfinite(decl_e) and decl_e > decl_s):
                raise ValueError(f"Invalid window interval [{decl_s}, {decl_e}) in {w_row.get(window_id_column)!r}")

        _specs_cache: dict[
            str | None,
            list[tuple[dict[str, Any], list[tuple[float, float]], list[tuple[float, float]], float, float]],
        ] = {}

        def _window_specs_for(
            ch_key: str | None,
        ) -> list[tuple[dict[str, Any], list[tuple[float, float]], list[tuple[float, float]], float, float]]:
            if ch_key in _specs_cache:
                return _specs_cache[ch_key]
            specs: list[
                tuple[dict[str, Any], list[tuple[float, float]], list[tuple[float, float]], float, float]
            ] = []
            if ch_key is not None:
                ch_full_bad, ch_macro_bad = self._channel_bad_tables(ch_key)
                for w_row in w_records:
                    decl_s = float(w_row["start_s"])
                    decl_e = float(w_row["stop_s"])
                    cs = float(np.clip(decl_s, 0.0, self.total_duration_s))
                    ce = float(np.clip(decl_e, 0.0, self.total_duration_s))
                    spans = subtract_bad_intervals(cs, ce, ch_full_bad) if ce > cs else []
                    isi_spans = subtract_bad_intervals(cs, ce, ch_macro_bad) if ce > cs else []
                    val_dur = total_interval_duration(spans)
                    in_rec_s = max(0.0, ce - cs)
                    specs.append((w_row, spans, isi_spans, val_dur, in_rec_s))
            else:
                for w_row in w_records:
                    decl_s = float(w_row["start_s"])
                    decl_e = float(w_row["stop_s"])
                    spans = self.clean_spans(decl_s, decl_e)
                    isi_spans = self.isi_clean_spans(decl_s, decl_e)
                    val_dur = total_interval_duration(spans)
                    in_rec_s = max(0.0, min(self.total_duration_s, decl_e) - max(0.0, decl_s))
                    specs.append((w_row, spans, isi_spans, val_dur, in_rec_s))
            _specs_cache[ch_key] = specs
            return specs

        norm_entity_channels: dict[str, str] = {}
        if entity_channels is not None:
            for k, raw_ch in entity_channels.items():
                if raw_ch is None or pd.isna(raw_ch):
                    continue
                if isinstance(raw_ch, (float, np.floating)) and np.isfinite(float(raw_ch)) and float(raw_ch).is_integer():
                    ch_txt = str(int(float(raw_ch)))
                else:
                    ch_txt = str(raw_ch).strip()
                    if ch_txt.endswith(".0") and ch_txt[:-2].lstrip("-").isdigit():
                        ch_txt = ch_txt[:-2]
                if ch_txt and ch_txt.lower() not in {"nan", "none"}:
                    norm_entity_channels[str(k)] = ch_txt

        for raw_entity_id, raw_spike_times in entity_spikes.items():
            entity_id = str(raw_entity_id)
            ch_key: str | None = norm_entity_channels.get(entity_id)
            spec_key: str | None = (
                ch_key
                if (ch_key is not None and ch_key in self._local_bad_channels)
                else ("__shared_ch__" if ch_key is not None else None)
            )
            window_specs = _window_specs_for(spec_key)
            raw_arr = np.asarray(raw_spike_times, dtype=float)
            all_times = np.sort(raw_arr[np.isfinite(raw_arr)]) if raw_arr.size else np.empty(0, dtype=float)
            for w_row, spans, isi_spans, val_dur, in_rec_s in window_specs:
                if ch_key is not None and "min_valid_duration_s" in w_row:
                    min_vd = float(w_row["min_valid_duration_s"])
                    estimable = (in_rec_s > 0.0) and (val_dur > 0.0) and (val_dur >= min_vd - 1e-9)
                elif ch_key is not None and "min_valid_fraction" in w_row:
                    min_vf = float(w_row["min_valid_fraction"])
                    estimable = (in_rec_s > 0.0) and (val_dur > 0.0) and ((val_dur / in_rec_s) >= min_vf - 1e-9)
                elif ch_key is not None and "valid_fraction" in w_row:
                    estimable = (in_rec_s > 0.0) and (val_dur > 0.0) and ((val_dur / in_rec_s) >= 0.25)
                else:
                    estimable = bool(w_row.get("estimable", True)) and (val_dur > 0.0)
                if spans and len(all_times):
                    if len(spans) == 1:
                        s0, e0 = spans[0]
                        i0 = int(np.searchsorted(all_times, s0, side="left"))
                        i1 = int(np.searchsorted(all_times, e0, side="left"))
                        kept_times = all_times[i0:i1]
                    else:
                        span_parts = [
                            all_times[
                                int(np.searchsorted(all_times, s0, side="left")) : int(
                                    np.searchsorted(all_times, e0, side="left")
                                )
                            ]
                            for s0, e0 in spans
                        ]
                        non_empty_parts = [p for p in span_parts if len(p)]
                        kept_times = (
                            np.concatenate(non_empty_parts)
                            if non_empty_parts
                            else np.empty(0, dtype=float)
                        )
                    if not len(kept_times):
                        by_isi_span = []
                    elif len(isi_spans) == 1 and len(spans) == 1 and isi_spans[0] == spans[0]:
                        by_isi_span = [kept_times]
                    else:
                        by_isi_span = [
                            kept_times[
                                int(np.searchsorted(kept_times, s, side="left")) : int(
                                    np.searchsorted(kept_times, e, side="left")
                                )
                            ]
                            for s, e in isi_spans
                        ]
                else:
                    kept_times = np.empty(0, dtype=float)
                    by_isi_span = []

                isi_stats = (
                    _isi_features(
                        by_isi_span,
                        burst_isi_s=float(burst_isi_s),
                        min_spikes=int(min_spikes_for_isi),
                        burst_isi_median_factor=burst_isi_median_factor,
                    )
                    if estimable
                    else {"isi_median_s": np.nan, "isi_cv": np.nan, "cv2": np.nan, "burst_isi_fraction": np.nan}
                )
                eff_burst_isi_s = float(burst_isi_s)
                med_isi_v = isi_stats.get("isi_median_s", np.nan)
                if (
                    burst_isi_median_factor is not None
                    and np.isfinite(med_isi_v)
                    and float(med_isi_v) > 0
                ):
                    eff_burst_isi_s = min(eff_burst_isi_s, float(burst_isi_median_factor) * float(med_isi_v))
                # Count discrete burst episodes (>= min_burst_spikes consecutive spikes with ISI <= eff_burst_isi_s)
                n_bursts = 0
                if estimable:
                    for seg in by_isi_span:
                        if len(seg) >= min_burst_k:
                            short = np.diff(seg) <= eff_burst_isi_s
                            run_len = 0
                            for is_short in short:
                                if is_short:
                                    run_len += 1
                                    if run_len == min_burst_isis:
                                        n_bursts += 1
                                else:
                                    run_len = 0

                record: dict[str, Any] = {
                    "recording_id": self.recording_id,
                    entity_column: entity_id,
                    window_id_column: str(w_row[window_id_column]),
                }
                for passthrough in ("condition", "phase", "role"):
                    if passthrough in w_row:
                        record[passthrough] = w_row[passthrough]
                record.update(
                    {
                        "start_s": float(np.clip(float(w_row["start_s"]), 0.0, self.total_duration_s)),
                        "stop_s": float(np.clip(float(w_row["stop_s"]), 0.0, self.total_duration_s)),
                        "declared_duration_s": float(w_row["stop_s"]) - float(w_row["start_s"]),
                        "in_recording_duration_s": in_rec_s,
                        "valid_duration_s": val_dur,
                        "excluded_duration_s": max(0.0, in_rec_s - val_dur),
                        "n_valid_intervals": len(spans),
                        "n_spikes": int(len(kept_times)),
                        "firing_rate_hz": (len(kept_times) / val_dur) if estimable else np.nan,
                        "burst_rate_per_min": (n_bursts * 60.0 / val_dur) if estimable else np.nan,
                        **isi_stats,
                    }
                )
                rows.append(record)

        passthrough_cols = [c for c in ("condition", "phase", "role") if c in windows.columns]
        canonical_cols = [
            "recording_id",
            entity_column,
            window_id_column,
            *passthrough_cols,
            "start_s",
            "stop_s",
            "declared_duration_s",
            "in_recording_duration_s",
            "valid_duration_s",
            "excluded_duration_s",
            "n_valid_intervals",
            "n_spikes",
            "firing_rate_hz",
            "burst_rate_per_min",
            "isi_median_s",
            "isi_cv",
            "cv2",
            "burst_isi_fraction",
        ]
        if rows:
            result = pd.DataFrame(rows, columns=canonical_cols)
        else:
            int_cols = {"n_valid_intervals", "n_spikes"}
            str_cols = {"recording_id", entity_column, window_id_column, *passthrough_cols}
            result = pd.DataFrame(
                {
                    col: pd.Series(
                        dtype="object" if col in str_cols else ("int64" if col in int_cols else "float64")
                    )
                    for col in canonical_cols
                }
            )
        expected_rows = len(entities) * len(win_df)
        if len(result) != expected_rows:
            raise RuntimeError(
                f"Internal ExposureClock grid invariant failed: expected {expected_rows} rows, got {len(result)}"
            )
        return result
