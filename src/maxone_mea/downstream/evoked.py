"""Primitives 3 & 4: `EvokedResponseExtractor` (pulse-locked) and `ChallengeKineticsExtractor` (high-K+ / agonist).

Designed specifically for "Blocker / Inhibitor + Challenge" pharmacology designs:
- Electrical or optogenetic pulse trains across Baseline -> Blocker -> Washout;
- Depolarizing High-K+ / 4-AP / agonist challenges with transient recruitment and
  physiological depolarization block.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..intervals import (
    bad_for_recording,
    mask_times_to_intervals,
    pulse_blank_intervals,
    subtract_bad_intervals,
    total_interval_duration,
)
from .exposure import ExposureClock


class EvokedResponseExtractor:
    """Mask- and blanking-aware peri-stimulus response extractor across protocol phases."""

    def __init__(
        self,
        recording_id: str,
        total_duration_s: float,
        *,
        bad_intervals: pd.DataFrame | None = None,
        pre_window_ms: tuple[float, float] = (-25.0, -2.0),
        response_window_ms: tuple[float, float] = (2.0, 50.0),
        direct_window_ms: tuple[float, float] = (2.0, 8.0),
        synaptic_window_ms: tuple[float, float] = (8.0, 50.0),
        psth_range_ms: tuple[float, float] = (-20.0, 60.0),
        psth_bin_ms: float = 1.0,
        max_ppr_isi_s: float = 0.5,
    ) -> None:
        if pre_window_ms[1] >= 0 or pre_window_ms[1] <= pre_window_ms[0]:
            raise ValueError(f"pre_window_ms must lie strictly before 0 ms; got {pre_window_ms}")
        if response_window_ms[0] <= 0 or response_window_ms[1] <= response_window_ms[0]:
            raise ValueError(f"response_window_ms must be positive and ordered; got {response_window_ms}")
        if psth_bin_ms <= 0:
            raise ValueError("psth_bin_ms must be positive")

        self.recording_id = str(recording_id)
        self.total_duration_s = float(total_duration_s)
        self.shared_bad = bad_for_recording(bad_intervals, self.recording_id, channel_ids=())
        self.pre_window_ms = (float(pre_window_ms[0]), float(pre_window_ms[1]))
        self.response_window_ms = (float(response_window_ms[0]), float(response_window_ms[1]))
        self.direct_window_ms = (float(direct_window_ms[0]), float(direct_window_ms[1]))
        self.synaptic_window_ms = (float(synaptic_window_ms[0]), float(synaptic_window_ms[1]))
        self.psth_range_ms = (float(psth_range_ms[0]), float(psth_range_ms[1]))
        self.psth_bin_ms = float(psth_bin_ms)
        self.max_ppr_isi_s = float(max_ppr_isi_s)

    def _is_pulse_clean(self, t_s: float, span_pre_s: float, span_post_s: float) -> bool:
        w0 = t_s + span_pre_s
        w1 = t_s + span_post_s
        if w0 < 0.0 or w1 > self.total_duration_s:
            return False
        clean = subtract_bad_intervals(w0, w1, self.shared_bad)
        return abs(total_interval_duration(clean) - (w1 - w0)) <= 1e-6

    def extract(
        self,
        entity_spikes: Mapping[str, np.ndarray],
        pulses: pd.DataFrame,
        events: pd.DataFrame,
        *,
        entity_column: str = "unit_id",
        recruited_net_prob_min: float = 0.15,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Return `(psth_df, entity_metrics_df, phase_summary_df)`."""
        if pulses is None or pulses.empty:
            raise ValueError("pulses table is empty; cannot extract pulse-locked evoked responses")
        rec_pulses = pulses.copy()
        if "recording_id" in rec_pulses.columns:
            rec_pulses = rec_pulses.loc[rec_pulses["recording_id"].astype(str) == self.recording_id].copy()
        if rec_pulses.empty:
            raise ValueError(f"No pulses found for recording_id={self.recording_id!r}")

        rec_events = events.copy()
        if "recording_id" in rec_events.columns:
            rec_events = rec_events.loc[rec_events["recording_id"].astype(str) == self.recording_id].copy()
        if rec_events.empty:
            raise ValueError(f"No event rows found for recording_id={self.recording_id!r}")
        if "phase" not in rec_events.columns:
            rec_events["phase"] = rec_events["condition"]
        rec_events = rec_events.sort_values("start_s").reset_index(drop=True)

        t_col = "pulse_time_s" if "pulse_time_s" in rec_pulses.columns else "time_s"
        rec_pulses = rec_pulses.sort_values(t_col).reset_index(drop=True)
        max_pre_blank_ms = (
            float(pd.to_numeric(rec_pulses["blank_before_ms"], errors="coerce").max())
            if "blank_before_ms" in rec_pulses.columns and rec_pulses["blank_before_ms"].notna().any()
            else 0.2
        )
        max_blank_ms = (
            float(pd.to_numeric(rec_pulses["blank_after_ms"], errors="coerce").max())
            if "blank_after_ms" in rec_pulses.columns and rec_pulses["blank_after_ms"].notna().any()
            else 1.5
        )
        # Assign pulses to events and compute original pulse rank within each train BEFORE
        # artifact filtering (so PPR always compares true P2 / P1). Window bounds and
        # min_ipi_ms are computed PER EVENT so a high-frequency conditioning phase never
        # truncates 1 Hz baseline/blocker test-pulse windows in other phases.
        pulse_times = pd.to_numeric(rec_pulses[t_col], errors="coerce").to_numpy(float)
        ev_starts = rec_events["start_s"].to_numpy(float)
        ev_stops = rec_events["stop_s"].to_numpy(float)
        ev_idx = np.searchsorted(ev_starts, pulse_times, side="right") - 1
        in_ev = (ev_idx >= 0) & (ev_idx < len(rec_events))
        in_ev &= pulse_times < ev_stops[np.clip(ev_idx, 0, len(rec_events) - 1)]

        rec_pulses["_event_idx"] = np.where(in_ev, ev_idx, -1)
        if "train_id" in rec_pulses.columns:
            raw_train = rec_pulses["train_id"].where(rec_pulses["train_id"].notna(), "default").astype(str).str.strip()
            raw_train = raw_train.where(raw_train.ne("") & raw_train.str.lower().ne("nan"), "default")
        else:
            raw_train = pd.Series("default", index=rec_pulses.index, dtype=object)
        # Segment generic or multi-trial pulse buckets into individual trains whenever
        # consecutive pulses are separated by > max_ppr_isi_s so H5 hardware pulse lists
        # (all sharing train_id="h5_events") evaluate every paired-pulse trial and never
        # pair isolated single pulses (e.g. 0.1 Hz) across multi-second gaps.
        seg_train_keys = np.empty(len(rec_pulses), dtype=object)
        for (_, tr_key), grp_idx in rec_pulses.groupby([rec_pulses["_event_idx"], raw_train], sort=False).groups.items():
            pos_arr = np.asarray(list(grp_idx), dtype=int)
            t_arr = pulse_times[pos_arr]
            sub_idx = 0
            seg_train_keys[pos_arr[0]] = f"{tr_key}__seg{sub_idx}"
            for k_i in range(1, len(pos_arr)):
                if (
                    np.isfinite(t_arr[k_i])
                    and np.isfinite(t_arr[k_i - 1])
                    and (t_arr[k_i] - t_arr[k_i - 1]) > self.max_ppr_isi_s + 1e-9
                ):
                    sub_idx += 1
                seg_train_keys[pos_arr[k_i]] = f"{tr_key}__seg{sub_idx}"
        rec_pulses["_train_key"] = seg_train_keys
        rec_pulses["_train_pulse_rank"] = rec_pulses.groupby(
            ["_event_idx", "_train_key"], sort=False
        ).cumcount()

        psth_edges_ms = np.arange(
            self.psth_range_ms[0], self.psth_range_ms[1] + 0.5 * self.psth_bin_ms, self.psth_bin_ms
        )
        psth_centers_ms = 0.5 * (psth_edges_ms[:-1] + psth_edges_ms[1:])
        bin_s = self.psth_bin_ms / 1000.0

        entities = [str(k) for k in entity_spikes.keys()]
        sorted_trains = {str(k): np.sort(np.asarray(v, dtype=float)) for k, v in entity_spikes.items()}

        psth_cols = [
            "recording_id",
            "event_id",
            "phase",
            entity_column,
            "bin_center_ms",
            "in_stimulus_blank",
            "rate_hz",
            "net_rate_hz",
        ]
        metric_cols = [
            "recording_id",
            "event_id",
            "phase",
            "condition",
            entity_column,
            "n_scheduled_pulses",
            "n_clean_pulses",
            "response_probability",
            "net_response_probability",
            "pre_pulse_rate_hz",
            "evoked_rate_hz",
            "net_evoked_rate_hz",
            "direct_net_rate_hz",
            "synaptic_net_rate_hz",
            "peak_psth_hz",
            "first_spike_latency_median_ms",
            "first_spike_jitter_iqr_ms",
            "paired_pulse_ratio",
        ]
        summary_cols = [
            "recording_id",
            "event_id",
            "phase",
            "condition",
            "n_entities",
            "n_scheduled_pulses",
            "n_clean_pulses",
            "recruited_entity_fraction",
            "mean_net_evoked_rate_hz",
            "median_response_probability",
            "mean_direct_net_rate_hz",
            "mean_synaptic_net_rate_hz",
            "median_first_spike_latency_ms",
            "median_first_spike_jitter_iqr_ms",
        ]
        psth_rows: list[dict[str, Any]] = []
        metric_rows: list[dict[str, Any]] = []
        summary_rows: list[dict[str, Any]] = []

        all_sorted_pulse_times = np.sort(pulse_times[np.isfinite(pulse_times)])
        all_pulse_blanks = bad_for_recording(
            pulse_blank_intervals(
                rec_pulses,
                self.recording_id,
                default_before_ms=max_pre_blank_ms,
                default_after_ms=max_blank_ms,
            ),
            self.recording_id,
        )
        non_blank_recording_spans = subtract_bad_intervals(
            0.0, self.total_duration_s, all_pulse_blanks
        )
        blank_starts_s = all_pulse_blanks["start_s"].to_numpy(float) if not all_pulse_blanks.empty else np.empty(0, dtype=float)
        blank_stops_s = all_pulse_blanks["stop_s"].to_numpy(float) if not all_pulse_blanks.empty else np.empty(0, dtype=float)

        for e_pos, ev_row in enumerate(rec_events.to_dict(orient="records")):
            ev_pulses = rec_pulses.loc[rec_pulses["_event_idx"] == e_pos].copy()
            if ev_pulses.empty:
                # Phase had no scheduled stimulation pulses at all
                continue

            # Compute per-event minimum inter-pulse interval so response windows do not
            # bleed into adjacent blanked pulses without cross-phase truncation.
            ev_ipi_candidates: list[float] = []
            for _, t_grp in ev_pulses.groupby("_train_key", sort=False):
                tt = np.sort(pd.to_numeric(t_grp[t_col], errors="coerce").dropna().to_numpy(float))
                if len(tt) >= 2:
                    diffs_ms = np.diff(tt) * 1000.0
                    pos_diffs = diffs_ms[diffs_ms > 0]
                    if len(pos_diffs):
                        ev_ipi_candidates.append(float(np.min(pos_diffs)))
            if not ev_ipi_candidates:
                tt_all = np.sort(pd.to_numeric(ev_pulses[t_col], errors="coerce").dropna().to_numpy(float))
                if len(tt_all) >= 2:
                    diffs_ms = np.diff(tt_all) * 1000.0
                    pos_diffs = diffs_ms[diffs_ms > 0]
                    if len(pos_diffs):
                        ev_ipi_candidates.append(float(np.min(pos_diffs)))
            min_ipi_ms = min(ev_ipi_candidates) if ev_ipi_candidates else float("inf")

            eff_resp_start_ms = max(self.response_window_ms[0], max_blank_ms + 0.1)
            max_post_ms = (min_ipi_ms - max_pre_blank_ms - 0.1) if np.isfinite(min_ipi_ms) else float("inf")
            eff_resp_stop_ms = min(self.response_window_ms[1], max_post_ms)
            resp_observable = eff_resp_stop_ms > eff_resp_start_ms
            eff_dir_start_ms = max(self.direct_window_ms[0], eff_resp_start_ms)
            eff_dir_stop_ms = min(self.direct_window_ms[1], eff_resp_stop_ms)
            dir_observable = eff_dir_stop_ms > eff_dir_start_ms
            eff_syn_start_ms = max(self.synaptic_window_ms[0], eff_dir_stop_ms if dir_observable else eff_resp_start_ms)
            eff_syn_stop_ms = min(self.synaptic_window_ms[1], eff_resp_stop_ms)
            syn_observable = eff_syn_stop_ms > eff_syn_start_ms

            eff_pre_end_ms = min(self.pre_window_ms[1], -(max_pre_blank_ms + 0.1))
            eff_pre_start_ms = self.pre_window_ms[0]
            if eff_pre_start_ms >= eff_pre_end_ms:
                eff_pre_start_ms = eff_pre_end_ms - 1.0

            pre_span_s = min(eff_pre_start_ms, self.psth_range_ms[0]) / 1000.0
            post_span_s = max(eff_resp_stop_ms if resp_observable else eff_resp_start_ms, self.psth_range_ms[1]) / 1000.0
            pre_dur_s = (eff_pre_end_ms - eff_pre_start_ms) / 1000.0
            resp_dur_s = (eff_resp_stop_ms - eff_resp_start_ms) / 1000.0 if resp_observable else 0.0
            dir_dur_s = (eff_dir_stop_ms - eff_dir_start_ms) / 1000.0 if dir_observable else 0.0
            syn_dur_s = (eff_syn_stop_ms - eff_syn_start_ms) / 1000.0 if syn_observable else 0.0

            ev_p_times = pd.to_numeric(ev_pulses[t_col], errors="coerce").to_numpy(float)
            ev_clean_flags = np.array(
                [self._is_pulse_clean(float(tp), pre_span_s, post_span_s) for tp in ev_p_times],
                dtype=bool,
            )
            clean_p = ev_pulses.loc[ev_clean_flags]
            n_total_p = len(ev_pulses)
            n_clean_p = len(clean_p)
            c_times = pd.to_numeric(clean_p[t_col], errors="coerce").to_numpy(float)
            c_trains = clean_p["_train_key"].to_numpy()
            c_ranks = clean_p["_train_pulse_rank"].to_numpy(int)

            # Identify pulses whose pre-pulse baseline window is free from any preceding
            # pulse's evoked response window (prevents >=20 Hz intra-train contamination).
            min_clear_before_s = (abs(eff_pre_start_ms) + float(self.response_window_ms[1])) / 1000.0
            pre_eligible_mask = np.ones(n_clean_p, dtype=bool)
            for p_i, tp in enumerate(c_times):
                prev_pos = int(np.searchsorted(all_sorted_pulse_times, tp, side="left")) - 1
                if prev_pos >= 0 and (tp - float(all_sorted_pulse_times[prev_pos])) < min_clear_before_s - 1e-9:
                    pre_eligible_mask[p_i] = False
            if n_clean_p > 0 and not np.any(pre_eligible_mask):
                # Fallback if all pulses are densely packed: clip the first pulse's pre-window
                # strictly after the preceding pulse's evoked response window; if <5 ms remains,
                # leave pre-pulse baseline unobservable (NaN) rather than sampling evoked spikes.
                prev_pos0 = int(np.searchsorted(all_sorted_pulse_times, c_times[0], side="left")) - 1
                if prev_pos0 >= 0:
                    prev_gap_ms = (float(c_times[0]) - float(all_sorted_pulse_times[prev_pos0])) * 1000.0
                    eff_pre_start_ms_first = max(
                        eff_pre_start_ms,
                        -(prev_gap_ms - float(self.response_window_ms[1])),
                    )
                else:
                    eff_pre_start_ms_first = eff_pre_start_ms
                if (eff_pre_end_ms - eff_pre_start_ms_first) >= 5.0:
                    eff_pre_start_ms = eff_pre_start_ms_first
                    pre_dur_s = (eff_pre_end_ms - eff_pre_start_ms) / 1000.0
                    pre_eligible_mask[0] = True
            n_pre_pulses = int(np.count_nonzero(pre_eligible_mask))

            # Compute per-PSTH-bin observable pulse counts accounting for BOTH the trigger
            # pulse blank at t=0 and any neighboring pulse blank falling inside psth_range_ms
            # (critical for >=20 Hz trains whose next pulse enters the +50 ms PSTH tail).
            bin_valid_pulses = np.full(len(psth_centers_ms), n_clean_p, dtype=int)
            if n_clean_p > 0 and len(blank_starts_s) > 0:
                bin_lo_s = psth_edges_ms[:-1] / 1000.0
                bin_hi_s = psth_edges_ms[1:] / 1000.0
                for tp in c_times:
                    abs_lo = tp + bin_lo_s
                    abs_hi = tp + bin_hi_s
                    # Find blank intervals overlapping [tp + psth_range_ms[0]/1000, tp + psth_range_ms[1]/1000]
                    j0 = int(np.searchsorted(blank_stops_s, abs_lo[0], side="right"))
                    j1 = int(np.searchsorted(blank_starts_s, abs_hi[-1], side="left"))
                    if j1 > j0:
                        overlapped = np.zeros(len(psth_centers_ms), dtype=bool)
                        for b_s, b_e in zip(blank_starts_s[j0:j1], blank_stops_s[j0:j1], strict=True):
                            overlapped |= (abs_hi > b_s + 1e-9) & (abs_lo < b_e - 1e-9)
                        bin_valid_pulses[overlapped] -= 1

            phase_entity_rows: list[dict[str, Any]] = []
            for ent_id in entities:
                raw_spikes = sorted_trains[ent_id]
                # Strip spikes falling inside ANY pulse blank window so neighbor-pulse
                # residual artifacts in high-frequency trains cannot contaminate PSTH bins.
                spikes = (
                    raw_spikes[mask_times_to_intervals(raw_spikes, non_blank_recording_spans)]
                    if len(raw_spikes)
                    else raw_spikes
                )
                if n_clean_p == 0:
                    row_na = {
                        "recording_id": self.recording_id,
                        "event_id": str(ev_row["event_id"]),
                        "phase": str(ev_row["phase"]),
                        "condition": str(ev_row["condition"]),
                        entity_column: ent_id,
                        "n_scheduled_pulses": n_total_p,
                        "n_clean_pulses": 0,
                        "response_probability": np.nan,
                        "net_response_probability": np.nan,
                        "pre_pulse_rate_hz": np.nan,
                        "evoked_rate_hz": np.nan,
                        "net_evoked_rate_hz": np.nan,
                        "direct_net_rate_hz": np.nan,
                        "synaptic_net_rate_hz": np.nan,
                        "peak_psth_hz": np.nan,
                        "first_spike_latency_median_ms": np.nan,
                        "first_spike_jitter_iqr_ms": np.nan,
                        "paired_pulse_ratio": np.nan,
                    }
                    metric_rows.append(row_na)
                    phase_entity_rows.append(row_na)
                    continue

                rel_ms_all: list[np.ndarray] = []
                n_pre_total = 0
                n_resp_total = 0
                n_dir_total = 0
                n_syn_total = 0
                n_responded = 0
                first_lats_ms: list[float] = []
                pulse_evoked_counts = np.zeros(n_clean_p, dtype=int)

                for p_i, tp in enumerate(c_times):
                    i0 = int(np.searchsorted(spikes, tp + pre_span_s, side="left"))
                    i1 = int(np.searchsorted(spikes, tp + post_span_s, side="right"))
                    rel_ms = (spikes[i0:i1] - tp) * 1000.0
                    rel_ms_all.append(rel_ms)

                    if pre_eligible_mask[p_i]:
                        n_pre = int(np.count_nonzero((rel_ms >= eff_pre_start_ms) & (rel_ms < eff_pre_end_ms)))
                        n_pre_total += n_pre
                    if resp_observable:
                        resp_spikes = rel_ms[(rel_ms >= eff_resp_start_ms) & (rel_ms < eff_resp_stop_ms)]
                        n_resp = len(resp_spikes)
                    else:
                        resp_spikes = np.empty(0, dtype=float)
                        n_resp = 0
                    n_dir = (
                        int(np.count_nonzero((rel_ms >= eff_dir_start_ms) & (rel_ms < eff_dir_stop_ms)))
                        if dir_observable
                        else 0
                    )
                    n_syn = (
                        int(np.count_nonzero((rel_ms >= eff_syn_start_ms) & (rel_ms < eff_syn_stop_ms)))
                        if syn_observable
                        else 0
                    )

                    n_resp_total += n_resp
                    n_dir_total += n_dir
                    n_syn_total += n_syn
                    pulse_evoked_counts[p_i] = n_resp
                    if n_resp > 0:
                        n_responded += 1
                        first_lats_ms.append(float(resp_spikes[0]))

                pooled_rel = np.concatenate(rel_ms_all) if rel_ms_all else np.empty(0, dtype=float)
                hist_counts, _ = np.histogram(pooled_rel, bins=psth_edges_ms)
                psth_hz = np.divide(
                    hist_counts.astype(float),
                    bin_valid_pulses.astype(float) * bin_s,
                    out=np.full(len(hist_counts), np.nan, dtype=float),
                    where=bin_valid_pulses > 0,
                )
                # Mark trigger-pulse blank core AND any bin blanked on all/majority of neighbor pulses as NaN
                in_blank = (
                    ((psth_centers_ms > -max_pre_blank_ms) & (psth_centers_ms < eff_resp_start_ms))
                    | (bin_valid_pulses <= 0)
                    | (bin_valid_pulses < max(1, int(np.ceil(0.5 * n_clean_p))))
                )
                psth_hz_clean = np.where(in_blank, np.nan, psth_hz)

                pre_rate = n_pre_total / (n_pre_pulses * pre_dur_s) if n_pre_pulses > 0 and pre_dur_s > 0 else np.nan
                evoked_rate = n_resp_total / (n_clean_p * resp_dur_s) if resp_observable else np.nan
                dir_rate = n_dir_total / (n_clean_p * dir_dur_s) if dir_observable else np.nan
                syn_rate = n_syn_total / (n_clean_p * syn_dur_s) if syn_observable else np.nan
                resp_prob = (n_responded / n_clean_p) if resp_observable else np.nan
                spont_prob = (
                    (1.0 - float(np.exp(-pre_rate * resp_dur_s)))
                    if (resp_observable and np.isfinite(pre_rate))
                    else np.nan
                )
                net_prob = (resp_prob - spont_prob) if (np.isfinite(resp_prob) and np.isfinite(spont_prob)) else np.nan

                for b_center, raw_hz, cln_hz in zip(psth_centers_ms, psth_hz, psth_hz_clean):
                    psth_rows.append(
                        {
                            "recording_id": self.recording_id,
                            "event_id": str(ev_row["event_id"]),
                            "phase": str(ev_row["phase"]),
                            entity_column: ent_id,
                            "bin_center_ms": float(b_center),
                            "in_stimulus_blank": bool(np.isnan(cln_hz)),
                            "rate_hz": float(cln_hz),
                            "net_rate_hz": float(cln_hz - pre_rate) if np.isfinite(cln_hz) else np.nan,
                        }
                    )

                # Paired-pulse ratio (exact P2 / P1 using pre-filter train ranks within max_ppr_isi_s)
                p1_list, p2_list = [], []
                for _, grp_idx in pd.Series(range(n_clean_p)).groupby(c_trains, sort=False):
                    idxs = grp_idx.to_numpy(int)
                    rank_to_idx = {int(c_ranks[i]): int(i) for i in idxs}
                    if 0 in rank_to_idx and 1 in rank_to_idx:
                        i0_p, i1_p = rank_to_idx[0], rank_to_idx[1]
                        dt_ppr = float(c_times[i1_p] - c_times[i0_p])
                        if 0.0 < dt_ppr <= self.max_ppr_isi_s + 1e-9:
                            p1_list.append(pulse_evoked_counts[i0_p])
                            p2_list.append(pulse_evoked_counts[i1_p])
                if p1_list and np.sum(p1_list) > 0:
                    ppr = float(np.mean(p2_list) / np.mean(p1_list))
                else:
                    ppr = float("nan")

                in_resp_psth = (psth_centers_ms >= eff_resp_start_ms) & (psth_centers_ms <= eff_resp_stop_ms)
                resp_psth_vals = psth_hz_clean[in_resp_psth] if resp_observable else np.empty(0, dtype=float)
                peak_psth_val = (
                    float(np.nanmax(resp_psth_vals))
                    if (resp_observable and len(resp_psth_vals) > 0 and np.isfinite(resp_psth_vals).any())
                    else np.nan
                )

                lat_med = float(np.median(first_lats_ms)) if first_lats_ms else float("nan")
                lat_iqr = (
                    float(np.subtract(*np.percentile(first_lats_ms, [75.0, 25.0])))
                    if len(first_lats_ms) >= 3
                    else float("nan")
                )
                ent_rec = {
                    "recording_id": self.recording_id,
                    "event_id": str(ev_row["event_id"]),
                    "phase": str(ev_row["phase"]),
                    "condition": str(ev_row["condition"]),
                    entity_column: ent_id,
                    "n_scheduled_pulses": n_total_p,
                    "n_clean_pulses": n_clean_p,
                    "response_probability": resp_prob,
                    "net_response_probability": net_prob,
                    "pre_pulse_rate_hz": pre_rate,
                    "evoked_rate_hz": evoked_rate,
                    "net_evoked_rate_hz": evoked_rate - pre_rate,
                    "direct_net_rate_hz": dir_rate - pre_rate,
                    "synaptic_net_rate_hz": syn_rate - pre_rate,
                    "peak_psth_hz": peak_psth_val,
                    "first_spike_latency_median_ms": lat_med,
                    "first_spike_jitter_iqr_ms": lat_iqr,
                    "paired_pulse_ratio": ppr,
                }
                metric_rows.append(ent_rec)
                phase_entity_rows.append(ent_rec)

            ph_df = pd.DataFrame(phase_entity_rows, columns=metric_cols)
            has_ent = n_clean_p > 0 and len(ph_df) > 0
            valid_net_prob = (
                pd.to_numeric(ph_df["net_response_probability"], errors="coerce").dropna()
                if has_ent
                else pd.Series(dtype=float)
            )
            recruited_frac = (
                float((valid_net_prob >= float(recruited_net_prob_min)).mean())
                if len(valid_net_prob) > 0
                else np.nan
            )
            summary_rows.append(
                {
                    "recording_id": self.recording_id,
                    "event_id": str(ev_row["event_id"]),
                    "phase": str(ev_row["phase"]),
                    "condition": str(ev_row["condition"]),
                    "n_entities": len(ph_df),
                    "n_scheduled_pulses": n_total_p,
                    "n_clean_pulses": n_clean_p,
                    "recruited_entity_fraction": recruited_frac,
                    "mean_net_evoked_rate_hz": float(ph_df["net_evoked_rate_hz"].mean()) if (has_ent and ph_df["net_evoked_rate_hz"].notna().any()) else np.nan,
                    "median_response_probability": float(ph_df["response_probability"].median()) if (has_ent and ph_df["response_probability"].notna().any()) else np.nan,
                    "mean_direct_net_rate_hz": float(ph_df["direct_net_rate_hz"].mean()) if (has_ent and ph_df["direct_net_rate_hz"].notna().any()) else np.nan,
                    "mean_synaptic_net_rate_hz": float(ph_df["synaptic_net_rate_hz"].mean()) if (has_ent and ph_df["synaptic_net_rate_hz"].notna().any()) else np.nan,
                    "median_first_spike_latency_ms": float(ph_df["first_spike_latency_median_ms"].median()) if (has_ent and ph_df["first_spike_latency_median_ms"].notna().any()) else np.nan,
                    "median_first_spike_jitter_iqr_ms": float(ph_df["first_spike_jitter_iqr_ms"].median()) if (has_ent and ph_df["first_spike_jitter_iqr_ms"].notna().any()) else np.nan,
                }
            )

        return (
            pd.DataFrame(psth_rows, columns=psth_cols),
            pd.DataFrame(metric_rows, columns=metric_cols),
            pd.DataFrame(summary_rows, columns=summary_cols),
        )


class ChallengeKineticsExtractor:
    """Transient kinetics extractor for depolarizing challenges (High K+, 4-AP, agonists)."""

    def __init__(
        self,
        clock: ExposureClock,
        *,
        bin_s: float = 10.0,
        min_valid_bin_fraction: float = 0.4,
        min_recruitment_delta_hz: float = 1.0,
        depolarization_block_drop_ratio: float = 0.20,
    ) -> None:
        self.clock = clock
        self.bin_s = float(bin_s)
        self.min_valid_bin_fraction = float(min_valid_bin_fraction)
        self.min_recruitment_delta_hz = float(min_recruitment_delta_hz)
        self.depolarization_block_drop_ratio = float(depolarization_block_drop_ratio)

    def extract(
        self,
        entity_spikes: Mapping[str, np.ndarray],
        events: pd.DataFrame,
        *,
        challenge_event_ids: Sequence[str] | None = None,
        entity_column: str = "unit_id",
        entity_channels: Mapping[str, str] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Return `(challenge_timecourse_df, entity_kinetics_df, recording_kinetics_summary_df)`."""
        rec_ev = events.loc[events["recording_id"].astype(str) == self.clock.recording_id].sort_values("start_s").copy()
        if rec_ev.empty:
            raise ValueError(f"No events for recording {self.clock.recording_id!r}")
        if "phase" not in rec_ev.columns:
            rec_ev["phase"] = rec_ev["condition"]

        if challenge_event_ids is not None:
            wanted = {str(x) for x in challenge_event_ids}
            chal_rows = rec_ev.loc[rec_ev["event_id"].astype(str).isin(wanted)].copy()
        else:
            role_s = rec_ev["role"].astype(str).str.lower() if "role" in rec_ev.columns else pd.Series("", index=rec_ev.index)
            ph_s = rec_ev["phase"].astype(str).str.lower()
            cond_s = rec_ev["condition"].astype(str).str.lower()
            chal_rows = rec_ev.loc[
                role_s.isin({"challenge_depolarizing", "challenge", "viability_positive_control"})
                | ph_s.str.startswith(("challenge_", "high_k", "kcl"))
                | cond_s.str.contains("kcl|high_k|4-ap|4ap", regex=True)
            ].copy()

        if chal_rows.empty:
            raise ValueError(
                f"No depolarizing/chemical challenge events found for {self.clock.recording_id!r}; "
                "mark role='challenge_depolarizing' or pass challenge_event_ids explicitly."
            )

        tc_parts: list[pd.DataFrame] = []
        ent_rows: list[dict[str, Any]] = []
        sum_rows: list[dict[str, Any]] = []

        for chal in chal_rows.to_dict(orient="records"):
            c_start = float(chal["start_s"])
            c_stop = float(chal["stop_s"])
            c_ev_id = str(chal["event_id"])
            c_phase = str(chal["phase"])
            c_cond = str(chal["condition"])

            # Immediately preceding phase serves as pre-challenge reference (e.g. Blocker or Vehicle)
            prior = rec_ev.loc[rec_ev["stop_s"] <= c_start + 1e-6]
            if not prior.empty:
                pre_row = prior.iloc[-1]
                pre_win = pd.DataFrame([dict(pre_row)])
                pre_meas = self.clock.measure_spike_trains(
                    entity_spikes,
                    pre_win,
                    entity_column=entity_column,
                    entity_channels=entity_channels,
                ).set_index(entity_column)
            else:
                pre_meas = pd.DataFrame()

            bins = self.clock.build_sliding_windows(
                c_start,
                c_stop,
                window_s=self.bin_s,
                step_s=self.bin_s,
                min_valid_fraction=self.min_valid_bin_fraction,
                phase=c_phase,
                role="challenge_depolarizing",
                prefix=f"{c_ev_id}_bin",
            )
            measured_bins = self.clock.measure_spike_trains(
                entity_spikes,
                bins,
                entity_column=entity_column,
                window_id_column="window_id",
                entity_channels=entity_channels,
            )
            measured_bins = measured_bins.merge(
                bins[["window_id", "center_s", "estimable"]], on="window_id", how="left"
            )
            measured_bins["challenge_event_id"] = c_ev_id
            measured_bins["time_from_challenge_onset_s"] = measured_bins["center_s"] - c_start
            tc_parts.append(measured_bins)

            chal_ent_records: list[dict[str, Any]] = []
            for ent_id, grp in measured_bins.sort_values("start_s").groupby(entity_column, sort=False, observed=True):
                if not prior.empty:
                    if not pre_meas.empty and str(ent_id) in pre_meas.index:
                        raw_pre = pre_meas.loc[str(ent_id), "firing_rate_hz"]
                        pre_rate = float(raw_pre) if pd.notna(raw_pre) else float("nan")
                    else:
                        pre_rate = float("nan")
                else:
                    pre_rate = 0.0
                est = grp.loc[grp["estimable"] & grp["firing_rate_hz"].notna()]
                if est.empty:
                    rec_d = {
                        "recording_id": self.clock.recording_id,
                        "challenge_event_id": c_ev_id,
                        "phase": c_phase,
                        "condition": c_cond,
                        entity_column: str(ent_id),
                        "pre_challenge_rate_hz": pre_rate,
                        "peak_rate_hz": np.nan,
                        "net_peak_rate_hz": np.nan,
                        "fold_peak_over_pre": np.nan,
                        "onset_latency_s": np.nan,
                        "time_to_peak_s": np.nan,
                        "net_auc_spikes": np.nan,
                        "recruited": np.nan,
                        "depolarization_block_detected": np.nan,
                        "depolarization_block_onset_s": np.nan,
                    }
                    ent_rows.append(rec_d)
                    chal_ent_records.append(rec_d)
                    continue

                rates = est["firing_rate_hz"].to_numpy(float)
                rel_times = (est["center_s"].to_numpy(float) - c_start)
                val_durs = est["valid_duration_s"].to_numpy(float)

                pk_pos = int(np.argmax(rates))
                pk_rate = float(rates[pk_pos])
                t_peak = float(rel_times[pk_pos])
                if np.isfinite(pre_rate):
                    net_pk = pk_rate - pre_rate
                    fold_pk = (pk_rate + 0.05) / (pre_rate + 0.05)
                    recruited: bool | float = bool(net_pk >= self.min_recruitment_delta_hz)
                    half_thr = pre_rate + max(self.min_recruitment_delta_hz, 0.5 * net_pk)
                    above = np.flatnonzero(rates >= half_thr)
                    onset_s = float(rel_times[int(above[0])]) if recruited and len(above) else float("nan")
                    # Mask-weighted net positive AUC (excess spikes evoked above pre-challenge rate)
                    net_auc = float(np.sum(np.maximum(0.0, rates - pre_rate) * val_durs))
                    # Depolarization block: unit was recruited to a strong peak, then underwent
                    # a SUSTAINED post-peak collapse (either >=2 consecutive bins <= block_thresh
                    # or collapse at the final estimable bin) without rebounding above 50% of peak.
                    post_peak_rates = rates[pk_pos + 1 :]
                    post_peak_times = rel_times[pk_pos + 1 :]
                    block_thresh = max(0.1, self.depolarization_block_drop_ratio * pk_rate)
                    dep_idx: int | None = None
                    if recruited and pk_rate >= 2.0 and len(post_peak_rates) >= 1:
                        low_mask = post_peak_rates <= block_thresh
                        for k_i in np.flatnonzero(low_mask):
                            k_int = int(k_i)
                            is_sustained = (
                                (k_int + 1 < len(post_peak_rates) and bool(low_mask[k_int + 1]))
                                or (k_int == len(post_peak_rates) - 1)
                            )
                            no_rebound = float(np.max(post_peak_rates[k_int:])) <= 0.5 * pk_rate
                            if is_sustained and no_rebound:
                                dep_idx = k_int
                                break
                    dep_block: bool | float = bool(dep_idx is not None)
                    dep_onset_s = float(post_peak_times[dep_idx]) if dep_idx is not None else float("nan")
                else:
                    # Pre-challenge baseline was completely masked; keep net/fold/recruitment/block honestly NaN
                    net_pk = float("nan")
                    fold_pk = float("nan")
                    recruited = float("nan")
                    onset_s = float("nan")
                    net_auc = float("nan")
                    dep_block = float("nan")
                    dep_onset_s = float("nan")

                rec_d = {
                    "recording_id": self.clock.recording_id,
                    "challenge_event_id": c_ev_id,
                    "phase": c_phase,
                    "condition": c_cond,
                    entity_column: str(ent_id),
                    "pre_challenge_rate_hz": pre_rate,
                    "peak_rate_hz": pk_rate,
                    "net_peak_rate_hz": net_pk,
                    "fold_peak_over_pre": fold_pk,
                    "onset_latency_s": onset_s,
                    "time_to_peak_s": t_peak,
                    "net_auc_spikes": net_auc,
                    "recruited": recruited,
                    "depolarization_block_detected": dep_block,
                    "depolarization_block_onset_s": dep_onset_s,
                }
                ent_rows.append(rec_d)
                chal_ent_records.append(rec_d)

            ent_cols = [
                "recording_id",
                "challenge_event_id",
                "phase",
                "condition",
                entity_column,
                "pre_challenge_rate_hz",
                "peak_rate_hz",
                "net_peak_rate_hz",
                "fold_peak_over_pre",
                "onset_latency_s",
                "time_to_peak_s",
                "net_auc_spikes",
                "recruited",
                "depolarization_block_detected",
                "depolarization_block_onset_s",
            ]
            ce_df = pd.DataFrame(chal_ent_records, columns=ent_cols)
            has_ce = len(ce_df) > 0
            rec_num = (
                pd.to_numeric(ce_df["recruited"].map(lambda v: float(v) if pd.notna(v) else np.nan), errors="coerce").dropna()
                if has_ce
                else pd.Series(dtype=float)
            )
            dep_num = (
                pd.to_numeric(ce_df["depolarization_block_detected"].map(lambda v: float(v) if pd.notna(v) else np.nan), errors="coerce").dropna()
                if has_ce
                else pd.Series(dtype=float)
            )
            rec_true = (
                ce_df["recruited"].map(lambda v: bool(v) if pd.notna(v) else False)
                if has_ce
                else pd.Series(dtype=bool)
            )
            sum_rows.append(
                {
                    "recording_id": self.clock.recording_id,
                    "challenge_event_id": c_ev_id,
                    "phase": c_phase,
                    "condition": c_cond,
                    "n_entities": len(ce_df),
                    "recruited_entity_fraction": float(rec_num.mean()) if len(rec_num) > 0 else np.nan,
                    "depolarization_block_entity_fraction": float(dep_num.mean()) if len(dep_num) > 0 else np.nan,
                    "mean_peak_rate_hz": float(ce_df["peak_rate_hz"].mean()) if (has_ce and ce_df["peak_rate_hz"].notna().any()) else np.nan,
                    "median_net_peak_rate_hz": float(ce_df["net_peak_rate_hz"].median()) if (has_ce and ce_df["net_peak_rate_hz"].notna().any()) else np.nan,
                    "mean_net_auc_spikes": float(ce_df["net_auc_spikes"].mean()) if (has_ce and ce_df["net_auc_spikes"].notna().any()) else np.nan,
                    "median_onset_latency_s": float(ce_df.loc[rec_true, "onset_latency_s"].median())
                    if (has_ce and rec_true.any() and ce_df.loc[rec_true, "onset_latency_s"].notna().any())
                    else np.nan,
                }
            )

        ent_schema = [
            "recording_id",
            "challenge_event_id",
            "phase",
            "condition",
            entity_column,
            "pre_challenge_rate_hz",
            "peak_rate_hz",
            "net_peak_rate_hz",
            "fold_peak_over_pre",
            "onset_latency_s",
            "time_to_peak_s",
            "net_auc_spikes",
            "recruited",
            "depolarization_block_detected",
            "depolarization_block_onset_s",
        ]
        sum_schema = [
            "recording_id",
            "challenge_event_id",
            "phase",
            "condition",
            "n_entities",
            "recruited_entity_fraction",
            "depolarization_block_entity_fraction",
            "mean_peak_rate_hz",
            "median_net_peak_rate_hz",
            "mean_net_auc_spikes",
            "median_onset_latency_s",
        ]
        return (
            pd.concat(tc_parts, ignore_index=True) if tc_parts else pd.DataFrame(),
            pd.DataFrame(ent_rows, columns=ent_schema),
            pd.DataFrame(sum_rows, columns=sum_schema),
        )
