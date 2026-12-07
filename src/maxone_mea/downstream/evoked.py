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

from ..intervals import bad_for_recording, subtract_bad_intervals, total_interval_duration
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
    ) -> None:
        if pre_window_ms[1] >= 0 or pre_window_ms[1] <= pre_window_ms[0]:
            raise ValueError(f"pre_window_ms must lie strictly before 0 ms; got {pre_window_ms}")
        if response_window_ms[0] <= 0 or response_window_ms[1] <= response_window_ms[0]:
            raise ValueError(f"response_window_ms must be positive and ordered; got {response_window_ms}")
        if psth_bin_ms <= 0:
            raise ValueError("psth_bin_ms must be positive")

        self.recording_id = str(recording_id)
        self.total_duration_s = float(total_duration_s)
        self.shared_bad = bad_for_recording(bad_intervals, self.recording_id)
        self.pre_window_ms = (float(pre_window_ms[0]), float(pre_window_ms[1]))
        self.response_window_ms = (float(response_window_ms[0]), float(response_window_ms[1]))
        self.direct_window_ms = (float(direct_window_ms[0]), float(direct_window_ms[1]))
        self.synaptic_window_ms = (float(synaptic_window_ms[0]), float(synaptic_window_ms[1]))
        self.psth_range_ms = (float(psth_range_ms[0]), float(psth_range_ms[1]))
        self.psth_bin_ms = float(psth_bin_ms)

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
        max_blank_ms = (
            float(pd.to_numeric(rec_pulses["blank_after_ms"], errors="coerce").max())
            if "blank_after_ms" in rec_pulses.columns and rec_pulses["blank_after_ms"].notna().any()
            else 1.5
        )
        # Never allow the response window to overlap the blanked stimulus dead-zone!
        eff_resp_start_ms = max(self.response_window_ms[0], max_blank_ms + 0.1)
        eff_resp_stop_ms = max(eff_resp_start_ms + 1.0, self.response_window_ms[1])
        eff_dir_start_ms = max(self.direct_window_ms[0], eff_resp_start_ms)
        eff_dir_stop_ms = max(eff_dir_start_ms + 0.5, self.direct_window_ms[1])
        eff_syn_start_ms = max(self.synaptic_window_ms[0], eff_dir_stop_ms)
        eff_syn_stop_ms = max(eff_syn_start_ms + 1.0, self.synaptic_window_ms[1])

        pre_span_s = min(self.pre_window_ms[0], self.psth_range_ms[0]) / 1000.0
        post_span_s = max(eff_resp_stop_ms, self.psth_range_ms[1]) / 1000.0

        # Assign pulses to events and filter masked pulses
        pulse_times = pd.to_numeric(rec_pulses[t_col], errors="coerce").to_numpy(float)
        train_ids = (
            rec_pulses["train_id"].astype(str).to_numpy()
            if "train_id" in rec_pulses.columns
            else np.array(["default_train"] * len(rec_pulses), dtype=object)
        )
        ev_starts = rec_events["start_s"].to_numpy(float)
        ev_stops = rec_events["stop_s"].to_numpy(float)
        ev_idx = np.searchsorted(ev_starts, pulse_times, side="right") - 1
        in_ev = (ev_idx >= 0) & (ev_idx < len(rec_events))
        in_ev &= pulse_times < ev_stops[np.clip(ev_idx, 0, len(rec_events) - 1)]

        clean_flags = np.array(
            [bool(in_ev[i]) and self._is_pulse_clean(float(pulse_times[i]), pre_span_s, post_span_s) for i in range(len(pulse_times))],
            dtype=bool,
        )
        rec_pulses["_event_idx"] = np.where(in_ev, ev_idx, -1)
        rec_pulses["_is_clean"] = clean_flags

        psth_edges_ms = np.arange(
            self.psth_range_ms[0], self.psth_range_ms[1] + 0.5 * self.psth_bin_ms, self.psth_bin_ms
        )
        psth_centers_ms = 0.5 * (psth_edges_ms[:-1] + psth_edges_ms[1:])
        bin_s = self.psth_bin_ms / 1000.0
        pre_dur_s = (self.pre_window_ms[1] - self.pre_window_ms[0]) / 1000.0
        resp_dur_s = (eff_resp_stop_ms - eff_resp_start_ms) / 1000.0
        dir_dur_s = (eff_dir_stop_ms - eff_dir_start_ms) / 1000.0
        syn_dur_s = (eff_syn_stop_ms - eff_syn_start_ms) / 1000.0

        entities = [str(k) for k in entity_spikes.keys()]
        sorted_trains = {str(k): np.sort(np.asarray(v, dtype=float)) for k, v in entity_spikes.items()}

        psth_rows: list[dict[str, Any]] = []
        metric_rows: list[dict[str, Any]] = []
        summary_rows: list[dict[str, Any]] = []

        for e_pos, ev_row in enumerate(rec_events.to_dict(orient="records")):
            ev_pulses = rec_pulses.loc[rec_pulses["_event_idx"] == e_pos]
            if ev_pulses.empty:
                # Phase had no scheduled stimulation pulses at all
                continue
            clean_p = ev_pulses.loc[ev_pulses["_is_clean"]]
            n_total_p = len(ev_pulses)
            n_clean_p = len(clean_p)
            c_times = pd.to_numeric(clean_p[t_col], errors="coerce").to_numpy(float)
            c_trains = (
                clean_p["train_id"].astype(str).to_numpy()
                if "train_id" in clean_p.columns
                else np.array(["default"] * n_clean_p, dtype=object)
            )

            phase_entity_rows: list[dict[str, Any]] = []
            for ent_id in entities:
                spikes = sorted_trains[ent_id]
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

                    n_pre = int(np.count_nonzero((rel_ms >= self.pre_window_ms[0]) & (rel_ms < self.pre_window_ms[1])))
                    resp_spikes = rel_ms[(rel_ms >= eff_resp_start_ms) & (rel_ms < eff_resp_stop_ms)]
                    n_resp = len(resp_spikes)
                    n_dir = int(np.count_nonzero((rel_ms >= eff_dir_start_ms) & (rel_ms < eff_dir_stop_ms)))
                    n_syn = int(np.count_nonzero((rel_ms >= eff_syn_start_ms) & (rel_ms < eff_syn_stop_ms)))

                    n_pre_total += n_pre
                    n_resp_total += n_resp
                    n_dir_total += n_dir
                    n_syn_total += n_syn
                    pulse_evoked_counts[p_i] = n_resp
                    if n_resp > 0:
                        n_responded += 1
                        first_lats_ms.append(float(resp_spikes[0]))

                pooled_rel = np.concatenate(rel_ms_all) if rel_ms_all else np.empty(0, dtype=float)
                hist_counts, _ = np.histogram(pooled_rel, bins=psth_edges_ms)
                psth_hz = hist_counts.astype(float) / (n_clean_p * bin_s)
                # Zero out blanked stimulus core bins in PSTH explicitly as NaN
                in_blank = (psth_centers_ms > -0.2) & (psth_centers_ms < eff_resp_start_ms)
                psth_hz_clean = np.where(in_blank, np.nan, psth_hz)

                pre_rate = n_pre_total / (n_clean_p * pre_dur_s)
                evoked_rate = n_resp_total / (n_clean_p * resp_dur_s)
                dir_rate = n_dir_total / (n_clean_p * dir_dur_s)
                syn_rate = n_syn_total / (n_clean_p * syn_dur_s)
                resp_prob = n_responded / n_clean_p
                spont_prob = 1.0 - float(np.exp(-pre_rate * resp_dur_s))
                net_prob = resp_prob - spont_prob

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

                # Paired-pulse ratio (P2 / P1) across trains with >= 2 clean pulses
                p1_list, p2_list = [], []
                for _, grp_idx in pd.Series(range(n_clean_p)).groupby(c_trains, sort=False):
                    idxs = grp_idx.to_numpy(int)
                    if len(idxs) >= 2:
                        p1_list.append(pulse_evoked_counts[idxs[0]])
                        p2_list.append(pulse_evoked_counts[idxs[1]])
                if p1_list and np.sum(p1_list) > 0:
                    ppr = float(np.mean(p2_list) / np.mean(p1_list))
                else:
                    ppr = float("nan")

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
                    "peak_psth_hz": float(np.nanmax(psth_hz_clean)) if np.isfinite(psth_hz_clean).any() else np.nan,
                    "first_spike_latency_median_ms": lat_med,
                    "first_spike_jitter_iqr_ms": lat_iqr,
                    "paired_pulse_ratio": ppr,
                }
                metric_rows.append(ent_rec)
                phase_entity_rows.append(ent_rec)

            ph_df = pd.DataFrame(phase_entity_rows)
            recruited = ph_df["net_response_probability"] >= float(recruited_net_prob_min)
            summary_rows.append(
                {
                    "recording_id": self.recording_id,
                    "event_id": str(ev_row["event_id"]),
                    "phase": str(ev_row["phase"]),
                    "condition": str(ev_row["condition"]),
                    "n_entities": len(ph_df),
                    "n_scheduled_pulses": n_total_p,
                    "n_clean_pulses": n_clean_p,
                    "recruited_entity_fraction": float(recruited.mean()) if n_clean_p > 0 and len(ph_df) else np.nan,
                    "mean_net_evoked_rate_hz": float(ph_df["net_evoked_rate_hz"].mean()) if n_clean_p > 0 else np.nan,
                    "median_response_probability": float(ph_df["response_probability"].median()) if n_clean_p > 0 else np.nan,
                    "mean_direct_net_rate_hz": float(ph_df["direct_net_rate_hz"].mean()) if n_clean_p > 0 else np.nan,
                    "mean_synaptic_net_rate_hz": float(ph_df["synaptic_net_rate_hz"].mean()) if n_clean_p > 0 else np.nan,
                    "median_first_spike_latency_ms": float(ph_df["first_spike_latency_median_ms"].median()) if n_clean_p > 0 else np.nan,
                    "median_first_spike_jitter_iqr_ms": float(ph_df["first_spike_jitter_iqr_ms"].median()) if n_clean_p > 0 else np.nan,
                }
            )

        return pd.DataFrame(psth_rows), pd.DataFrame(metric_rows), pd.DataFrame(summary_rows)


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
                    entity_spikes, pre_win, entity_column=entity_column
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
            )
            measured_bins = measured_bins.merge(
                bins[["window_id", "center_s", "estimable"]], on="window_id", how="left"
            )
            measured_bins["challenge_event_id"] = c_ev_id
            measured_bins["time_from_challenge_onset_s"] = measured_bins["center_s"] - c_start
            tc_parts.append(measured_bins)

            chal_ent_records: list[dict[str, Any]] = []
            for ent_id, grp in measured_bins.sort_values("start_s").groupby(entity_column, sort=False, observed=True):
                pre_rate = (
                    float(pre_meas.loc[str(ent_id), "firing_rate_hz"])
                    if not pre_meas.empty and str(ent_id) in pre_meas.index and pd.notna(pre_meas.loc[str(ent_id), "firing_rate_hz"])
                    else 0.0
                )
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
                        "recruited": False,
                        "depolarization_block_detected": False,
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
                net_pk = pk_rate - pre_rate
                t_peak = float(rel_times[pk_pos])
                recruited = bool(net_pk >= self.min_recruitment_delta_hz)

                half_thr = pre_rate + max(self.min_recruitment_delta_hz, 0.5 * net_pk)
                above = np.flatnonzero(rates >= half_thr)
                onset_s = float(rel_times[int(above[0])]) if recruited and len(above) else float("nan")

                # Mask-weighted net positive AUC (excess spikes evoked above pre-challenge rate)
                net_auc = float(np.sum(np.maximum(0.0, rates - pre_rate) * val_durs))

                # Depolarization block: unit was recruited to a strong peak, then collapsed below 20% of peak later in challenge
                post_peak_rates = rates[pk_pos + 1 :]
                post_peak_times = rel_times[pk_pos + 1 :]
                block_thresh = max(0.1, self.depolarization_block_drop_ratio * pk_rate)
                collapsed = np.flatnonzero(post_peak_rates <= block_thresh)
                dep_block = bool(recruited and pk_rate >= 2.0 and len(collapsed) >= 1)
                dep_onset_s = float(post_peak_times[int(collapsed[0])]) if dep_block else float("nan")

                rec_d = {
                    "recording_id": self.clock.recording_id,
                    "challenge_event_id": c_ev_id,
                    "phase": c_phase,
                    "condition": c_cond,
                    entity_column: str(ent_id),
                    "pre_challenge_rate_hz": pre_rate,
                    "peak_rate_hz": pk_rate,
                    "net_peak_rate_hz": net_pk,
                    "fold_peak_over_pre": (pk_rate + 0.05) / (pre_rate + 0.05),
                    "onset_latency_s": onset_s,
                    "time_to_peak_s": t_peak,
                    "net_auc_spikes": net_auc,
                    "recruited": recruited,
                    "depolarization_block_detected": dep_block,
                    "depolarization_block_onset_s": dep_onset_s,
                }
                ent_rows.append(rec_d)
                chal_ent_records.append(rec_d)

            ce_df = pd.DataFrame(chal_ent_records)
            sum_rows.append(
                {
                    "recording_id": self.clock.recording_id,
                    "challenge_event_id": c_ev_id,
                    "phase": c_phase,
                    "condition": c_cond,
                    "n_entities": len(ce_df),
                    "recruited_entity_fraction": float(ce_df["recruited"].mean()) if len(ce_df) else np.nan,
                    "depolarization_block_entity_fraction": float(ce_df["depolarization_block_detected"].mean()) if len(ce_df) else np.nan,
                    "mean_peak_rate_hz": float(ce_df["peak_rate_hz"].mean()),
                    "median_net_peak_rate_hz": float(ce_df["net_peak_rate_hz"].median()),
                    "mean_net_auc_spikes": float(ce_df["net_auc_spikes"].mean()),
                    "median_onset_latency_s": float(ce_df.loc[ce_df["recruited"], "onset_latency_s"].median())
                    if ce_df["recruited"].any()
                    else np.nan,
                }
            )

        return (
            pd.concat(tc_parts, ignore_index=True) if tc_parts else pd.DataFrame(),
            pd.DataFrame(ent_rows),
            pd.DataFrame(sum_rows),
        )
