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
    mask_times_to_intervals,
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

    def _channel_bad_tables(self, channel_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        ch_key = str(channel_id)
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
        s = float(np.clip(float(start_s), 0.0, self.total_duration_s))
        e = float(np.clip(float(stop_s), 0.0, self.total_duration_s))
        if e <= s:
            return []
        return subtract_bad_intervals(s, e, self.excluded_intervals)

    def clean_spans_for_channel(
        self, start_s: float, stop_s: float, channel_id: str | None = None
    ) -> list[tuple[float, float]]:
        """Return half-open observable intervals inside `[start_s, stop_s)` for a specific channel."""
        if channel_id is None or not str(channel_id).strip():
            return self.clean_spans(start_s, stop_s)
        s = float(np.clip(float(start_s), 0.0, self.total_duration_s))
        e = float(np.clip(float(stop_s), 0.0, self.total_duration_s))
        if e <= s:
            return []
        full_bad, _ = self._channel_bad_tables(str(channel_id).strip())
        return subtract_bad_intervals(s, e, full_bad)

    def isi_clean_spans(self, start_s: float, stop_s: float) -> list[tuple[float, float]]:
        """Return macro-artifact-free intervals for ISI partitioning without sub-25 ms pulse censoring."""
        s = float(np.clip(float(start_s), 0.0, self.total_duration_s))
        e = float(np.clip(float(stop_s), 0.0, self.total_duration_s))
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
        if window_s <= 0:
            raise ValueError("window_s must be positive")
        step = float(window_s if step_s is None else step_s)
        if step <= 0:
            raise ValueError("step_s must be positive")
        if not 0 < min_valid_fraction <= 1.0:
            raise ValueError("min_valid_fraction must lie in (0, 1]")
        if anchor not in {"start", "end"}:
            raise ValueError(f"anchor must be 'start' or 'end', got {anchor!r}")

        s0 = float(max(0.0, start_s))
        e0 = float(min(self.total_duration_s, stop_s))
        if e0 <= s0:
            return pd.DataFrame(
                columns=[
                    "recording_id",
                    "window_id",
                    "phase",
                    "role",
                    "start_s",
                    "stop_s",
                    "center_s",
                    "declared_duration_s",
                    "is_partial_window",
                    "valid_duration_s",
                    "valid_fraction",
                    "estimable",
                ]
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

        rows: list[dict[str, Any]] = []
        for idx, (w_start, w_end) in enumerate(spans, start=1):
            decl = w_end - w_start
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
                    "estimable": bool(val > 0 and (val / float(window_s)) >= min_valid_fraction),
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
            window_specs = _window_specs_for(ch_key)
            all_times = np.sort(np.asarray(raw_spike_times, dtype=float))
            for w_row, spans, isi_spans, val_dur, in_rec_s in window_specs:
                estimable = bool(w_row.get("estimable", True)) and (val_dur > 0.0)
                if spans and len(all_times):
                    keep = mask_times_to_intervals(all_times, spans)
                    kept_times = all_times[keep]
                    by_isi_span = [
                        kept_times[(kept_times >= s) & (kept_times < e)]
                        for s, e in isi_spans
                    ]
                else:
                    kept_times = np.empty(0, dtype=float)
                    by_isi_span = []

                isi_stats = (
                    _isi_features(by_isi_span, burst_isi_s=float(burst_isi_s), min_spikes=int(min_spikes_for_isi))
                    if estimable
                    else {"isi_median_s": np.nan, "isi_cv": np.nan, "cv2": np.nan, "burst_isi_fraction": np.nan}
                )
                # Count discrete burst episodes (>= min_burst_spikes consecutive spikes with ISI <= burst_isi_s)
                n_bursts = 0
                if estimable:
                    for seg in by_isi_span:
                        if len(seg) >= min_burst_k:
                            short = np.diff(seg) <= float(burst_isi_s)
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
        result = pd.DataFrame(rows, columns=canonical_cols) if rows else pd.DataFrame(columns=canonical_cols)
        expected_rows = len(entities) * len(windows)
        if len(result) != expected_rows:
            raise RuntimeError(
                f"Internal ExposureClock grid invariant failed: expected {expected_rows} rows, got {len(result)}"
            )
        return result
