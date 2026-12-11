"""Primitive 2 (`BaselineAnchor`): baseline isolation, stationarity gate, rundown detrending, and viability check.

Enforces zero treatment/challenge leakage into baseline normalization and separates
slow ex-vivo slice rundown from true pharmacological effects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .exposure import ExposureClock


_FORBIDDEN_BASELINE_ROLES = frozenset(
    {
        "drug",
        "treatment",
        "pretreatment_blocker",
        "blocker",
        "challenge",
        "challenge_depolarizing",
        "evoked_challenge",
        "evoked_train",
        "washout",
        "recovery",
        "intervention",
        "viability_positive_control",
    }
)
_FORBIDDEN_BASELINE_EXACT = _FORBIDDEN_BASELINE_ROLES | {"kcl"}
_FORBIDDEN_BASELINE_PREFIXES = (
    "drug_",
    "treatment_",
    "washout_",
    "recovery_",
    "challenge_",
    "blocker_",
    "high_k",
    "kcl_",
)


def _assert_not_contaminated_baseline_row(row: Mapping[str, Any]) -> None:
    role = str(row.get("role") or "").strip().lower()
    phase = str(row.get("phase") or "").strip().lower()
    cond = str(row.get("condition") or "").strip().lower()
    ev_id = str(row.get("event_id") or "").strip()

    if role in _FORBIDDEN_BASELINE_ROLES:
        raise ValueError(
            f"Baseline leakage violation: event {ev_id!r} carries non-baseline role={role!r} "
            "and must never be used to fit baseline parameters."
        )
    for label_name, val in (("phase", phase), ("condition", cond)):
        if val in _FORBIDDEN_BASELINE_EXACT or any(val.startswith(pref) for pref in _FORBIDDEN_BASELINE_PREFIXES):
            raise ValueError(
                f"Baseline leakage violation: event {ev_id!r} has {label_name}={val!r} "
                "(treatment/challenge/washout token) and is prohibited from BaselineAnchor."
            )


@dataclass(frozen=True)
class BaselineAnchor:
    """Verified pre-intervention baseline window set per recording."""

    baseline_events: pd.DataFrame

    def __post_init__(self) -> None:
        if self.baseline_events is None or self.baseline_events.empty:
            raise ValueError("BaselineAnchor requires a non-empty baseline_events DataFrame")
        for _, row in self.baseline_events.iterrows():
            _assert_not_contaminated_baseline_row(row)

    @classmethod
    def from_events(
        cls,
        events: pd.DataFrame,
        *,
        recording_id: str | None = None,
        explicit_event_ids: Sequence[str] | None = None,
        explicit_baseline_phases: Sequence[str] | None = None,
    ) -> "BaselineAnchor":
        if events is None or events.empty:
            raise ValueError("events table is empty; cannot construct BaselineAnchor")
        ev = events.copy()
        if recording_id is not None and "recording_id" in ev.columns:
            ev = ev.loc[ev["recording_id"].astype(str) == str(recording_id)].copy()
        if ev.empty:
            raise ValueError(f"No event rows found for recording_id={recording_id!r}")
        if "recording_id" not in ev.columns:
            ev["recording_id"] = str(recording_id or "recording")
        if "phase" not in ev.columns:
            ev["phase"] = ev["condition"]

        def _manip_and_settle_masks(df_sub: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
            r_l = df_sub["role"].astype(str).str.strip().str.lower() if "role" in df_sub.columns else pd.Series("", index=df_sub.index)
            p_l = df_sub["phase"].astype(str).str.strip().str.lower()
            c_l = df_sub["condition"].astype(str).str.strip().str.lower() if "condition" in df_sub.columns else pd.Series("", index=df_sub.index)
            manip = (
                r_l.isin(_FORBIDDEN_BASELINE_ROLES)
                | p_l.isin(_FORBIDDEN_BASELINE_EXACT)
                | c_l.isin(_FORBIDDEN_BASELINE_EXACT)
                | p_l.str.startswith(_FORBIDDEN_BASELINE_PREFIXES)
                | c_l.str.startswith(_FORBIDDEN_BASELINE_PREFIXES)
            )
            settle = (
                r_l.isin({"settle", "equilibration", "pre_baseline_settle"})
                | p_l.str.startswith(("settle", "pre_baseline_settle", "equilibration"))
            )
            return manip, settle

        selected_parts: list[pd.DataFrame] = []
        for rec_id, grp in ev.sort_values("start_s").groupby("recording_id", sort=False, observed=True):
            auto_selected = False
            is_manip_all, is_settle_all = _manip_and_settle_masks(grp)
            earliest_manip_s = (
                float(pd.to_numeric(grp.loc[is_manip_all, "start_s"], errors="coerce").min())
                if is_manip_all.any()
                else float("nan")
            )
            if explicit_event_ids is not None:
                wanted = {str(x) for x in explicit_event_ids}
                cand = grp.loc[grp["event_id"].astype(str).isin(wanted)].copy()
            elif explicit_baseline_phases is not None:
                wanted_p = {str(x) for x in explicit_baseline_phases}
                phase_hit = grp["phase"].astype(str).isin(wanted_p)
                if phase_hit.any():
                    cand = grp.loc[phase_hit].copy()
                elif "condition" in grp.columns:
                    # When matching by shared medium condition (e.g. "ACSF"/"VEH"), isolate
                    # pre-manipulation baseline rows and exclude washout/drug and settling epochs.
                    cond_hit = grp["condition"].astype(str).isin(wanted_p) & ~is_manip_all
                    if np.isfinite(earliest_manip_s):
                        cond_hit = cond_hit & (pd.to_numeric(grp["start_s"], errors="coerce") < earliest_manip_s - 1e-9)
                    non_settle_hit = cond_hit & ~is_settle_all
                    cand = grp.loc[non_settle_hit if non_settle_hit.any() else cond_hit].copy()
                else:
                    cand = grp.iloc[0:0].copy()
            elif "role" in grp.columns and (grp["role"].astype(str).str.lower() == "baseline").any():
                auto_selected = True
                cand = grp.loc[grp["role"].astype(str).str.lower() == "baseline"].copy()
            else:
                auto_selected = True
                pref_match = grp.loc[grp["phase"].astype(str).str.lower().str.startswith("baseline")]
                if not pref_match.empty:
                    cand = pref_match.copy()
                else:
                    non_settle = grp.loc[~is_settle_all]
                    cand = non_settle.iloc[:1].copy() if not non_settle.empty else grp.iloc[:1].copy()

            if auto_selected and not cand.empty and np.isfinite(earliest_manip_s):
                cand = cand.loc[pd.to_numeric(cand["start_s"], errors="coerce") < earliest_manip_s - 1e-9].copy()

            if cand.empty:
                raise ValueError(f"No pre-manipulation baseline event resolved for recording {rec_id!r}")
            for row in cand.to_dict(orient="records"):
                _assert_not_contaminated_baseline_row(row)
            selected_parts.append(cand)

        resolved = pd.concat(selected_parts, ignore_index=True)
        return cls(baseline_events=resolved)

    def event_ids_for(self, recording_id: str) -> set[str]:
        rows = self.baseline_events.loc[
            self.baseline_events["recording_id"].astype(str) == str(recording_id)
        ]
        if rows.empty:
            raise KeyError(f"Recording {recording_id!r} has no anchor in BaselineAnchor")
        return set(rows["event_id"].astype(str))

    def bounds_for(self, recording_id: str) -> tuple[float, float]:
        rows = self.baseline_events.loc[
            self.baseline_events["recording_id"].astype(str) == str(recording_id)
        ]
        if rows.empty:
            raise KeyError(f"Recording {recording_id!r} has no anchor in BaselineAnchor")
        return float(rows["start_s"].min()), float(rows["stop_s"].max())

    def audit_stationarity(
        self,
        clock: ExposureClock,
        entity_spikes: Mapping[str, np.ndarray],
        *,
        rate_floor_hz: float = 0.05,
        max_half_split_abs_log2fc: float = 0.585,
        min_valid_s_per_half: float = 10.0,
        entity_channels: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Split pre-drug baseline into two equal-clean-time halves to catch pre-existing slice crash/ramp."""
        base_rows = self.baseline_events.loc[
            self.baseline_events["recording_id"].astype(str) == str(clock.recording_id)
        ].sort_values("start_s")
        if base_rows.empty:
            raise KeyError(f"Recording {clock.recording_id!r} has no anchor in BaselineAnchor")

        clean_spans: list[tuple[float, float]] = []
        for row in base_rows.itertuples(index=False):
            s_i = max(0.0, min(float(clock.total_duration_s), float(row.start_s)))
            e_i = max(s_i, min(float(clock.total_duration_s), float(row.stop_s)))
            if e_i > s_i:
                clean_spans.extend(clock.clean_spans(s_i, e_i))
        # Sort and merge baseline clean spans so overlapping baseline rows are never double-counted
        merged_spans: list[tuple[float, float]] = []
        for s_i, e_i in sorted(clean_spans):
            if e_i <= s_i:
                continue
            if merged_spans and s_i <= merged_spans[-1][1]:
                merged_spans[-1] = (merged_spans[-1][0], max(merged_spans[-1][1], e_i))
            else:
                merged_spans.append((s_i, e_i))

        total_clean_s = float(sum(e - s for s, e in merged_spans))
        target_half = 0.5 * total_clean_s
        half1_spans: list[tuple[float, float]] = []
        half2_spans: list[tuple[float, float]] = []
        accum = 0.0
        for s_i, e_i in merged_spans:
            dur_i = e_i - s_i
            if accum + dur_i <= target_half + 1e-12:
                half1_spans.append((s_i, e_i))
                accum += dur_i
            elif accum < target_half - 1e-12:
                split_t = s_i + (target_half - accum)
                if split_t > s_i:
                    half1_spans.append((s_i, split_t))
                if e_i > split_t:
                    half2_spans.append((split_t, e_i))
                accum = target_half
            else:
                half2_spans.append((s_i, e_i))

        dur1 = float(sum(e - s for s, e in half1_spans))
        dur2 = float(sum(e - s for s, e in half2_spans))
        if len(entity_spikes) == 0:
            return {
                "recording_id": clock.recording_id,
                "stationarity_status": "NO_CURATED_ENTITIES",
                "half1_valid_s": dur1,
                "half2_valid_s": dur2,
                "population_mean_log2fc_half2_vs_half1": float("nan"),
                "median_unit_log2fc_half2_vs_half1": float("nan"),
            }
        if dur1 < min_valid_s_per_half or dur2 < min_valid_s_per_half:
            return {
                "recording_id": clock.recording_id,
                "stationarity_status": "INSUFFICIENT_BASELINE_EXPOSURE",
                "half1_valid_s": dur1,
                "half2_valid_s": dur2,
                "population_mean_log2fc_half2_vs_half1": float("nan"),
                "median_unit_log2fc_half2_vs_half1": float("nan"),
            }

        half_win_rows: list[dict[str, Any]] = []
        for idx_s, (s_i, e_i) in enumerate(half1_spans, start=1):
            half_win_rows.append(
                {
                    "recording_id": clock.recording_id,
                    "event_id": f"baseline_half1_{idx_s}",
                    "phase": "baseline_half1",
                    "start_s": s_i,
                    "stop_s": e_i,
                }
            )
        for idx_s, (s_i, e_i) in enumerate(half2_spans, start=1):
            half_win_rows.append(
                {
                    "recording_id": clock.recording_id,
                    "event_id": f"baseline_half2_{idx_s}",
                    "phase": "baseline_half2",
                    "start_s": s_i,
                    "stop_s": e_i,
                }
            )
        halves = pd.DataFrame(half_win_rows)
        measured = clock.measure_spike_trains(
            entity_spikes,
            halves,
            entity_channels=entity_channels,
        )
        pooled = (
            measured.groupby(["unit_id", "phase"], observed=True)[["n_spikes", "valid_duration_s"]]
            .sum()
            .reset_index()
        )
        pooled["firing_rate_hz"] = np.where(
            pooled["valid_duration_s"] > 0.0,
            pooled["n_spikes"] / pooled["valid_duration_s"],
            np.nan,
        )
        h1 = pooled.loc[pooled["phase"] == "baseline_half1"].set_index("unit_id")
        h2 = pooled.loc[pooled["phase"] == "baseline_half2"].set_index("unit_id")
        common_units = h1.index.intersection(h2.index)
        r1 = h1.loc[common_units, "firing_rate_hz"].to_numpy(float)
        r2 = h2.loc[common_units, "firing_rate_hz"].to_numpy(float)
        valid_pair = np.isfinite(r1) & np.isfinite(r2)
        if not np.any(valid_pair):
            return {
                "recording_id": clock.recording_id,
                "stationarity_status": "INSUFFICIENT_BASELINE_EXPOSURE",
                "half1_valid_s": dur1,
                "half2_valid_s": dur2,
                "half1_mean_rate_hz": float("nan"),
                "half2_mean_rate_hz": float("nan"),
                "population_mean_log2fc_half2_vs_half1": float("nan"),
                "median_unit_log2fc_half2_vs_half1": float("nan"),
            }
        r1_v = r1[valid_pair]
        r2_v = r2[valid_pair]
        pop_fc = float(np.log2((float(np.mean(r2_v)) + rate_floor_hz) / (float(np.mean(r1_v)) + rate_floor_hz)))
        unit_fcs = np.log2((r2_v + rate_floor_hz) / (r1_v + rate_floor_hz))
        med_fc = float(np.median(unit_fcs)) if len(unit_fcs) else float("nan")

        if pop_fc <= -abs(max_half_split_abs_log2fc):
            status = "UNSTABLE_BASELINE_RUNDOWN"
        elif pop_fc >= abs(max_half_split_abs_log2fc):
            status = "UNSTABLE_BASELINE_RAMPUP"
        else:
            status = "STABLE"

        return {
            "recording_id": clock.recording_id,
            "stationarity_status": status,
            "half1_valid_s": dur1,
            "half2_valid_s": dur2,
            "half1_mean_rate_hz": float(np.mean(r1_v)),
            "half2_mean_rate_hz": float(np.mean(r2_v)),
            "population_mean_log2fc_half2_vs_half1": pop_fc,
            "median_unit_log2fc_half2_vs_half1": med_fc,
        }

    def _resolve_baseline_mask(self, work: pd.DataFrame, window_id_column: str) -> pd.Series:
        """Identify verified baseline rows by event_id, parent_event_id, or contained time bounds."""
        base_keys = set(
            zip(
                self.baseline_events["recording_id"].astype(str),
                self.baseline_events["event_id"].astype(str),
            )
        )
        is_base = pd.Series(
            [
                (str(r), str(e)) in base_keys
                for r, e in zip(work["recording_id"], work[window_id_column])
            ],
            index=work.index,
            dtype=bool,
        )
        if "parent_event_id" in work.columns:
            parent_match = pd.Series(
                [
                    (str(r), str(pe)) in base_keys
                    for r, pe in zip(work["recording_id"], work["parent_event_id"])
                ],
                index=work.index,
                dtype=bool,
            )
            is_base = is_base | parent_match
        if {"start_s", "stop_s"} <= set(work.columns):
            known_recs = set(self.baseline_events["recording_id"].astype(str))
            start_num = pd.to_numeric(work["start_s"], errors="coerce").to_numpy(float)
            stop_num = pd.to_numeric(work["stop_s"], errors="coerce").to_numpy(float)
            rec_arr = work["recording_id"].astype(str).to_numpy()
            is_base_arr = is_base.to_numpy(dtype=bool, copy=True)
            for rec_id in dict.fromkeys(rec_arr):
                if rec_id not in known_recs:
                    continue
                rec_pos = np.flatnonzero(rec_arr == rec_id)
                if np.any(is_base_arr[rec_pos]):
                    continue
                b0, b1 = self.bounds_for(rec_id)
                in_bounds = (start_num[rec_pos] >= b0 - 1e-6) & (stop_num[rec_pos] <= b1 + 1e-6)
                for r_pos in rec_pos[in_bounds]:
                    row_dict = work.iloc[int(r_pos)].to_dict()
                    try:
                        _assert_not_contaminated_baseline_row(row_dict)
                    except ValueError:
                        continue
                    is_base_arr[int(r_pos)] = True
            is_base = pd.Series(is_base_arr, index=work.index, dtype=bool)
        return is_base

    def normalize_features(
        self,
        feature_table: pd.DataFrame,
        *,
        value_columns: Sequence[str] = ("firing_rate_hz",),
        entity_column: str = "unit_id",
        window_id_column: str = "event_id",
        rate_floor: float = 0.05,
    ) -> pd.DataFrame:
        """Append explicit baseline-referenced and within-entity scaled estimands without mixing them."""
        if feature_table is None:
            return pd.DataFrame()
        if feature_table.empty:
            return feature_table.copy()
        work = feature_table.reset_index(drop=True).copy()
        for req in ("recording_id", entity_column, window_id_column):
            if req not in work.columns:
                raise ValueError(f"feature_table missing required column {req!r}")

        is_base = self._resolve_baseline_mask(work, window_id_column)
        if not is_base.any():
            raise ValueError(
                "feature_table contains none of the verified baseline event_ids from BaselineAnchor; "
                "refusing to normalize against non-baseline rows."
            )

        base_rows = work.loc[is_base].copy()
        weights = (
            pd.to_numeric(base_rows["valid_duration_s"], errors="coerce").fillna(1.0).clip(lower=0.0)
            if "valid_duration_s" in base_rows.columns
            else pd.Series(1.0, index=base_rows.index)
        )
        base_rows["_w"] = weights

        for col in value_columns:
            if col not in work.columns:
                raise ValueError(f"Requested value column {col!r} is absent from feature_table")
            base_sub = base_rows.assign(_val=pd.to_numeric(base_rows[col], errors="coerce"))

            def _weighted_base(grp: pd.DataFrame) -> float:
                valid = grp["_val"].notna() & (grp["_w"] > 0)
                if not valid.any():
                    return float("nan")
                return float(np.average(grp.loc[valid, "_val"], weights=grp.loc[valid, "_w"]))

            ref_col = f"{col}_baseline"
            if ref_col in work.columns:
                work = work.drop(columns=[ref_col])
            grp_keys = (
                ["recording_id"]
                if entity_column == "recording_id"
                else ["recording_id", entity_column]
            )
            ref_map = (
                base_sub.groupby(grp_keys, observed=True)
                .apply(_weighted_base, include_groups=False)
                .rename(ref_col)
            )
            work = work.merge(ref_map, on=grp_keys, how="left")
            vals = pd.to_numeric(work[col], errors="coerce")
            ref_vals = pd.to_numeric(work[ref_col], errors="coerce")
            work[f"{col}_delta_vs_baseline"] = vals - ref_vals
            if (vals.dropna() >= 0).all() and (ref_vals.dropna() >= 0).all():
                work[f"{col}_log2fc_vs_baseline"] = np.log2(
                    (vals + float(rate_floor)) / (ref_vals + float(rate_floor))
                )
            # Fit scaling denominator strictly on verified baseline rows (zero post-drug leakage)
            base_max_col = f"__base_max_{col}"
            base_max_map = (
                base_sub.groupby(grp_keys, observed=True)["_val"]
                .max()
                .rename(base_max_col)
            )
            work = work.merge(base_max_map, on=grp_keys, how="left")
            vals = pd.to_numeric(work[col], errors="coerce")
            base_max_vals = pd.to_numeric(work[base_max_col], errors="coerce")
            denom = np.maximum(base_max_vals.fillna(0.0), float(rate_floor))
            work[f"{col}_within_entity_scaled"] = np.where(
                base_max_vals.notna() & (denom > 0), vals / denom, np.nan
            )
            work = work.drop(columns=[base_max_col])
        return work


def detrend_rundown(
    window_table: pd.DataFrame,
    anchor: BaselineAnchor,
    *,
    value_column: str = "firing_rate_hz",
    entity_columns: Sequence[str] = ("recording_id", "unit_id"),
    method: str = "baseline_washout_linear",
    washout_event_ids: Sequence[str] | None = None,
    vehicle_reference_table: pd.DataFrame | None = None,
    recordings_metadata: pd.DataFrame | None = None,
    stage_column: str | None = None,
    time_key_column: str | None = None,
    time_tolerance_s: float = 1e-3,
    rate_floor: float = 0.05,
) -> pd.DataFrame:
    """Separate slow physiological rundown from net drug effects.

    Methods:
    - ``baseline_washout_linear``: Interpolates the slow drift line between each
      entity's verified baseline anchor and its late washout/recovery anchor.
    - ``baseline_washout_loglinear``: Exponential rundown interpolation in log space.
    - ``vehicle_cohort_curve``: Subtracts the time-matched median delta/log2FC
      trajectory of a concurrent Vehicle control cohort.
    """
    if window_table is None:
        return pd.DataFrame()
    if window_table.empty:
        return window_table.copy()
    orig_index = window_table.index
    work = window_table.reset_index(drop=True).copy()
    if "center_s" not in work.columns:
        if {"start_s", "stop_s"} <= set(work.columns):
            work["center_s"] = 0.5 * (pd.to_numeric(work["start_s"]) + pd.to_numeric(work["stop_s"]))
        else:
            raise ValueError("window_table requires 'center_s' or ('start_s', 'stop_s') for temporal detrending")

    win_col = "event_id" if "event_id" in work.columns else "window_id"

    if method in {"baseline_washout_linear", "baseline_washout_loglinear"}:
        if washout_event_ids is not None:
            wash_set = {str(x) for x in washout_event_ids}
            is_wash = work[win_col].astype(str).isin(wash_set)
        else:
            role_s = work["role"].astype(str).str.lower() if "role" in work.columns else pd.Series("", index=work.index)
            phase_s = work["phase"].astype(str).str.lower() if "phase" in work.columns else pd.Series("", index=work.index)
            is_wash = role_s.isin({"washout", "recovery"}) | phase_s.str.startswith(("washout", "recovery"))
        if not is_wash.any():
            raise ValueError(
                f"detrend_rundown(method={method!r}) requires washout/recovery windows in window_table"
            )

        is_base = anchor._resolve_baseline_mask(work, win_col)
        if not is_base.any():
            raise ValueError(
                f"detrend_rundown(method={method!r}) found no verified baseline windows matching "
                "BaselineAnchor (checked event_id, parent_event_id, and [start_s, stop_s] bounds)."
            )
        expected_s = pd.Series(np.nan, index=work.index, dtype=float)
        group_cols = [c for c in entity_columns if c in work.columns]
        for _, grp in work.groupby(group_cols, sort=False, observed=True):
            b_sub = grp.loc[is_base.loc[grp.index]]
            w_sub = grp.loc[is_wash.loc[grp.index]].sort_values("center_s")
            # Anchor on the late half of washout if multiple washout bins exist
            if len(w_sub) >= 2:
                w_sub = w_sub.iloc[len(w_sub) // 2 :]
            if b_sub.empty or w_sub.empty:
                continue
            def _joint_dur_weighted_anchor(sub_df: pd.DataFrame) -> tuple[float, float]:
                t_arr = pd.to_numeric(sub_df["center_s"], errors="coerce").to_numpy(float)
                v_arr = pd.to_numeric(sub_df[value_column], errors="coerce").to_numpy(float)
                if "valid_duration_s" in sub_df.columns:
                    w = pd.to_numeric(sub_df["valid_duration_s"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(float)
                else:
                    w = np.ones(len(v_arr), dtype=float)
                ok = np.isfinite(t_arr) & np.isfinite(v_arr) & (w > 0)
                if not np.any(ok):
                    ok_tv = np.isfinite(t_arr) & np.isfinite(v_arr)
                    if not np.any(ok_tv):
                        return float("nan"), float("nan")
                    return float(np.mean(t_arr[ok_tv])), float(np.mean(v_arr[ok_tv]))
                return float(np.average(t_arr[ok], weights=w[ok])), float(np.average(v_arr[ok], weights=w[ok]))

            t0, y0 = _joint_dur_weighted_anchor(b_sub)
            t1, y1 = _joint_dur_weighted_anchor(w_sub)
            t_vec = grp["center_s"].to_numpy(float)
            if not (np.isfinite(y0) and np.isfinite(y1)) or t1 <= t0:
                continue
            # Clamp extrapolation outside [baseline_start, washout_stop] so post-washout
            # challenge/viability epochs cannot extrapolate rundown into zero-clipped log2FC spikes.
            t_bound_lo = (
                float(pd.to_numeric(b_sub["start_s"], errors="coerce").min())
                if "start_s" in b_sub.columns and pd.to_numeric(b_sub["start_s"], errors="coerce").notna().any()
                else t0
            )
            t_bound_hi = (
                float(pd.to_numeric(w_sub["stop_s"], errors="coerce").max())
                if "stop_s" in w_sub.columns and pd.to_numeric(w_sub["stop_s"], errors="coerce").notna().any()
                else t1
            )
            t_eval = np.clip(t_vec, min(t0, t_bound_lo), max(t1, t_bound_hi))
            if method == "baseline_washout_linear":
                slope = (y1 - y0) / (t1 - t0)
                y_hat = np.maximum(0.0, y0 + slope * (t_eval - t0))
            else:
                if y0 < 0 or y1 < 0:
                    continue
                ly0 = np.log(y0 + float(rate_floor))
                ly1 = np.log(y1 + float(rate_floor))
                l_slope = (ly1 - ly0) / (t1 - t0)
                y_hat = np.maximum(0.0, np.exp(ly0 + l_slope * (t_eval - t0)) - float(rate_floor))
            expected_s.loc[grp.index] = y_hat

        expected = expected_s.to_numpy(float)
        vals = pd.to_numeric(work[value_column], errors="coerce").to_numpy(float)
        work[f"{value_column}_expected_rundown"] = expected
        work[f"{value_column}_detrended_delta"] = vals - expected
        nonneg = np.isfinite(vals) & np.isfinite(expected) & (vals >= 0.0) & (expected >= 0.0)
        detrended_fc = np.full(len(work), np.nan, dtype=float)
        detrended_fc[nonneg] = np.log2(
            (vals[nonneg] + float(rate_floor)) / (expected[nonneg] + float(rate_floor))
        )
        work[f"{value_column}_detrended_log2fc"] = detrended_fc
        work["rundown_detrend_method"] = method
        work.index = orig_index
        return work

    if method == "vehicle_cohort_curve":
        if vehicle_reference_table is None or vehicle_reference_table.empty:
            raise ValueError("vehicle_cohort_curve detrending requires a non-empty vehicle_reference_table")
        fc_col = f"{value_column}_log2fc_vs_baseline"
        if fc_col in work.columns and f"{value_column}_baseline" in work.columns:
            norm_work = work.copy()
        else:
            eff_ent_cols = [c for c in entity_columns if c in work.columns]
            eff_ent = eff_ent_cols[-1] if eff_ent_cols else "recording_id"
            norm_work = anchor.normalize_features(
                work,
                value_columns=(value_column,),
                entity_column=eff_ent,
                window_id_column=win_col,
                rate_floor=rate_floor,
            )
        if fc_col not in vehicle_reference_table.columns:
            raise ValueError(f"vehicle_reference_table must carry {fc_col!r} (normalize vehicle cohort with BaselineAnchor first)")

        if time_key_column is not None:
            if time_key_column not in norm_work.columns or time_key_column not in vehicle_reference_table.columns:
                raise ValueError(
                    f"time_key_column={time_key_column!r} must exist in both window_table and vehicle_reference_table"
                )
            time_key = time_key_column
        else:
            time_key = next(
                (
                    c
                    for c in ("epoch_bin_key", "epoch_bin_index", "time_bin_index", win_col)
                    if c in norm_work.columns and c in vehicle_reference_table.columns
                ),
                win_col,
            )

        if stage_column is not None:
            if stage_column not in norm_work.columns or stage_column not in vehicle_reference_table.columns:
                raise ValueError(
                    f"stage_column={stage_column!r} must exist in both window_table and vehicle_reference_table"
                )
            stage_col: str | None = stage_column
        else:
            stage_col = next(
                (
                    c
                    for c in ("pkpd_epoch", "semantic_stage", "role", "phase")
                    if c != time_key and c in norm_work.columns and c in vehicle_reference_table.columns
                ),
                None,
            )

        match_keys = [stage_col, time_key] if (stage_col and stage_col != time_key) else [time_key]
        veh_ref = vehicle_reference_table.reset_index(drop=True)
        veh_vals = pd.to_numeric(veh_ref[fc_col], errors="coerce")
        veh_finite = veh_ref.loc[veh_vals.notna()].copy()
        veh_finite[fc_col] = veh_vals.loc[veh_vals.notna()]

        has_rel_bounds = {"epoch_rel_start_s", "epoch_rel_stop_s"} <= set(norm_work.columns) and {
            "epoch_rel_start_s",
            "epoch_rel_stop_s",
        } <= set(vehicle_reference_table.columns)
        has_offset_dur = {"epoch_time_offset_s", "declared_duration_s"} <= set(norm_work.columns) and {
            "epoch_time_offset_s",
            "declared_duration_s",
        } <= set(vehicle_reference_table.columns)

        # Collapse entity-level Vehicle rows to recording-level medians (and subject-level means when
        # subject metadata is available) so a slice with 200 units cannot outweigh a slice with 10 units.
        veh_agg_source = veh_finite
        if not veh_finite.empty and "recording_id" in veh_finite.columns:
            rec_agg: dict[str, tuple[str, str]] = {fc_col: (fc_col, "median")}
            if has_rel_bounds:
                veh_finite["epoch_rel_start_s"] = pd.to_numeric(veh_finite["epoch_rel_start_s"], errors="coerce")
                veh_finite["epoch_rel_stop_s"] = pd.to_numeric(veh_finite["epoch_rel_stop_s"], errors="coerce")
                rec_agg["epoch_rel_start_s"] = ("epoch_rel_start_s", "median")
                rec_agg["epoch_rel_stop_s"] = ("epoch_rel_stop_s", "median")
            elif has_offset_dur:
                veh_finite["epoch_time_offset_s"] = pd.to_numeric(veh_finite["epoch_time_offset_s"], errors="coerce")
                veh_finite["declared_duration_s"] = pd.to_numeric(veh_finite["declared_duration_s"], errors="coerce")
                rec_agg["epoch_time_offset_s"] = ("epoch_time_offset_s", "median")
                rec_agg["declared_duration_s"] = ("declared_duration_s", "median")
            if "experimental_unit_id" in veh_finite.columns:
                rec_agg["experimental_unit_id"] = ("experimental_unit_id", "first")
            if "subject_id" in veh_finite.columns:
                rec_agg["subject_id"] = ("subject_id", "first")
            veh_rec = (
                veh_finite.groupby(["recording_id", *match_keys], observed=True)
                .agg(**rec_agg)
                .reset_index()
            )
            if recordings_metadata is not None and not recordings_metadata.empty and "recording_id" in recordings_metadata.columns:
                meta_cols = [c for c in ("experimental_unit_id", "subject_id") if c in recordings_metadata.columns and c not in veh_rec.columns]
                if meta_cols:
                    s_map = (
                        recordings_metadata[["recording_id", *meta_cols]]
                        .assign(recording_id=lambda d: d["recording_id"].astype(str))
                        .drop_duplicates("recording_id")
                    )
                    veh_rec["recording_id"] = veh_rec["recording_id"].astype(str)
                    veh_rec = veh_rec.merge(s_map, on="recording_id", how="left")
            if "experimental_unit_id" in veh_rec.columns and veh_rec["experimental_unit_id"].notna().all():
                eu_agg: dict[str, tuple[str, str]] = {fc_col: (fc_col, "mean")}
                if has_rel_bounds:
                    eu_agg["epoch_rel_start_s"] = ("epoch_rel_start_s", "median")
                    eu_agg["epoch_rel_stop_s"] = ("epoch_rel_stop_s", "median")
                elif has_offset_dur:
                    eu_agg["epoch_time_offset_s"] = ("epoch_time_offset_s", "median")
                    eu_agg["declared_duration_s"] = ("declared_duration_s", "median")
                if "subject_id" in veh_rec.columns:
                    eu_agg["subject_id"] = ("subject_id", "first")
                veh_rec = (
                    veh_rec.groupby(["experimental_unit_id", *match_keys], observed=True)
                    .agg(**eu_agg)
                    .reset_index()
                )
            if "subject_id" in veh_rec.columns and veh_rec["subject_id"].notna().all():
                subj_agg: dict[str, tuple[str, str]] = {fc_col: (fc_col, "mean")}
                if has_rel_bounds:
                    subj_agg["epoch_rel_start_s"] = ("epoch_rel_start_s", "median")
                    subj_agg["epoch_rel_stop_s"] = ("epoch_rel_stop_s", "median")
                elif has_offset_dur:
                    subj_agg["epoch_time_offset_s"] = ("epoch_time_offset_s", "median")
                    subj_agg["declared_duration_s"] = ("declared_duration_s", "median")
                veh_agg_source = (
                    veh_rec.groupby(["subject_id", *match_keys], observed=True)
                    .agg(**subj_agg)
                    .reset_index()
                )
            else:
                veh_agg_source = veh_rec

        agg_spec: dict[str, tuple[str, str]] = {
            "_vehicle_median_log2fc": (fc_col, "median"),
            "_vehicle_n_obs": (fc_col, "count"),
        }
        if has_rel_bounds:
            veh_agg_source["epoch_rel_start_s"] = pd.to_numeric(veh_agg_source["epoch_rel_start_s"], errors="coerce")
            veh_agg_source["epoch_rel_stop_s"] = pd.to_numeric(veh_agg_source["epoch_rel_stop_s"], errors="coerce")
            agg_spec["_veh_rel_start_min"] = ("epoch_rel_start_s", "min")
            agg_spec["_veh_rel_start_max"] = ("epoch_rel_start_s", "max")
            agg_spec["_veh_rel_stop_min"] = ("epoch_rel_stop_s", "min")
            agg_spec["_veh_rel_stop_max"] = ("epoch_rel_stop_s", "max")
            agg_spec["_veh_rel_start_med"] = ("epoch_rel_start_s", "median")
            agg_spec["_veh_rel_stop_med"] = ("epoch_rel_stop_s", "median")
        elif has_offset_dur:
            veh_agg_source["epoch_time_offset_s"] = pd.to_numeric(veh_agg_source["epoch_time_offset_s"], errors="coerce")
            veh_agg_source["declared_duration_s"] = pd.to_numeric(veh_agg_source["declared_duration_s"], errors="coerce")
            agg_spec["_veh_offset_med"] = ("epoch_time_offset_s", "median")
            agg_spec["_veh_dur_med"] = ("declared_duration_s", "median")

        if veh_agg_source.empty:
            empty_cols: dict[str, pd.Series] = {}
            for k in match_keys:
                empty_cols[k] = pd.Series(dtype=norm_work[k].dtype if k in norm_work.columns else "object")
            for k in agg_spec:
                empty_cols[k] = pd.Series(dtype="float64")
            veh_stats = pd.DataFrame(empty_cols)
        else:
            veh_stats = veh_agg_source.groupby(match_keys, observed=True).agg(**agg_spec).reset_index()

        norm_work = norm_work.merge(veh_stats, on=match_keys, how="left")
        src_vals = (
            pd.to_numeric(norm_work[fc_col], errors="coerce")
            if fc_col in norm_work.columns
            else pd.Series(np.nan, index=norm_work.index, dtype=float)
        )
        veh_med = pd.to_numeric(norm_work["_vehicle_median_log2fc"], errors="coerce")
        tol = float(time_tolerance_s)

        span_mismatch = pd.Series(False, index=norm_work.index)
        if has_rel_bounds:
            rs = pd.to_numeric(norm_work["epoch_rel_start_s"], errors="coerce")
            re = pd.to_numeric(norm_work["epoch_rel_stop_s"], errors="coerce")
            v_rs = pd.to_numeric(norm_work["_veh_rel_start_med"], errors="coerce")
            v_re = pd.to_numeric(norm_work["_veh_rel_stop_med"], errors="coerce")
            v_spread_ok = (
                (pd.to_numeric(norm_work["_veh_rel_start_max"], errors="coerce") - pd.to_numeric(norm_work["_veh_rel_start_min"], errors="coerce")).abs() <= tol
            ) & (
                (pd.to_numeric(norm_work["_veh_rel_stop_max"], errors="coerce") - pd.to_numeric(norm_work["_veh_rel_stop_min"], errors="coerce")).abs() <= tol
            )
            span_mismatch = veh_med.notna() & (
                (~v_spread_ok) | ((rs - v_rs).abs() > tol) | ((re - v_re).abs() > tol) | rs.isna() | re.isna()
            )
        elif has_offset_dur:
            off = pd.to_numeric(norm_work["epoch_time_offset_s"], errors="coerce")
            dur = pd.to_numeric(norm_work["declared_duration_s"], errors="coerce")
            v_off = pd.to_numeric(norm_work["_veh_offset_med"], errors="coerce")
            v_dur = pd.to_numeric(norm_work["_veh_dur_med"], errors="coerce")
            span_mismatch = veh_med.notna() & (
                ((off - v_off).abs() > tol) | ((dur - v_dur).abs() > tol) | off.isna() | dur.isna()
            )

        effective_veh_med = veh_med.where(~span_mismatch, np.nan)
        norm_work[f"{value_column}_vehicle_adjusted_log2fc"] = src_vals - effective_veh_med
        norm_work["vehicle_match_n_obs"] = np.where(
            span_mismatch | effective_veh_med.isna(),
            0,
            pd.to_numeric(norm_work["_vehicle_n_obs"], errors="coerce").fillna(0).astype(int),
        )
        norm_work["vehicle_match_status"] = np.where(
            src_vals.isna(),
            "unmatched_source_nan",
            np.where(
                span_mismatch,
                "unmatched_window_span_mismatch",
                np.where(
                    effective_veh_med.notna(),
                    "matched",
                    "unmatched_no_vehicle_window_in_stage",
                ),
            ),
        )
        drop_tmp = [c for c in agg_spec.keys() if c in norm_work.columns]
        norm_work = norm_work.drop(columns=drop_tmp)
        norm_work["rundown_detrend_method"] = method
        norm_work.index = orig_index
        return norm_work

    raise ValueError(f"Unsupported rundown detrend method: {method!r}")


def verify_terminal_viability(
    feature_table: pd.DataFrame,
    events: pd.DataFrame,
    *,
    recording_id: str,
    entity_column: str = "unit_id",
    min_active_rate_hz: float = 1.0,
    min_recruited_fraction: float = 0.20,
    min_population_fold_over_pre: float = 1.5,
    clock: ExposureClock | None = None,
    entity_spikes: Mapping[str, np.ndarray] | None = None,
    bin_s: float = 10.0,
    entity_channels: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Evaluate terminal High-K+ / depolarizing positive control to confirm slice survival & coupling.

    When ``clock`` and ``entity_spikes`` are provided, each viability event is
    tiled into ``bin_s`` windows (default 10 s) so ``max_by_ent`` measures the
    transient High-K+ peak firing surge BEFORE physiological depolarization
    block silences the remaining phase.
    """
    ev = events.loc[events["recording_id"].astype(str) == str(recording_id)].sort_values("start_s")
    role_s = ev["role"].astype(str).str.lower() if "role" in ev.columns else pd.Series("", index=ev.index)
    phase_s = ev["phase"].astype(str).str.lower() if "phase" in ev.columns else ev["condition"].astype(str).str.lower()
    viab_rows = ev.loc[
        (role_s == "viability_positive_control")
        | phase_s.str.startswith("viability_")
    ]
    if viab_rows.empty:
        return {
            "recording_id": str(recording_id),
            "viability_control_present": False,
            "viability_status": "NOT_TESTED",
        }

    viab_ids = set(viab_rows["event_id"].astype(str))
    if entity_spikes is not None and len(entity_spikes) == 0:
        return {
            "recording_id": str(recording_id),
            "viability_control_present": True,
            "viability_status": "NO_CURATED_ENTITIES",
            "viability_measurement_mode": "none",
            "recruited_entity_fraction": float("nan"),
            "viability_mean_peak_rate_hz": float("nan"),
            "pre_viability_mean_rate_hz": float("nan"),
            "fold_over_pre": float("nan"),
        }
    if feature_table.empty or "recording_id" not in feature_table.columns:
        return {
            "recording_id": str(recording_id),
            "viability_control_present": True,
            "viability_status": "NO_CURATED_ENTITIES",
            "viability_measurement_mode": "none",
            "recruited_entity_fraction": float("nan"),
            "viability_mean_peak_rate_hz": float("nan"),
            "pre_viability_mean_rate_hz": float("nan"),
            "fold_over_pre": float("nan"),
        }
    rec_feat = feature_table.loc[feature_table["recording_id"].astype(str) == str(recording_id)]
    if rec_feat.empty:
        return {
            "recording_id": str(recording_id),
            "viability_control_present": True,
            "viability_status": "NO_CURATED_ENTITIES",
            "viability_measurement_mode": "none",
            "recruited_entity_fraction": float("nan"),
            "viability_mean_peak_rate_hz": float("nan"),
            "pre_viability_mean_rate_hz": float("nan"),
            "fold_over_pre": float("nan"),
        }
    pre_rows = ev.loc[ev["stop_s"] <= float(viab_rows["start_s"].min()) + 1e-6]
    pre_id = str(pre_rows.iloc[-1]["event_id"]) if not pre_rows.empty else None
    pre_sub = rec_feat.loc[rec_feat["event_id"].astype(str) == pre_id] if pre_id else pd.DataFrame()

    peak_window_mode = "phase_average_fallback"
    v_sub = rec_feat.loc[rec_feat["event_id"].astype(str).isin(viab_ids)]
    pre_peak_by_ent: pd.Series | None = None
    if clock is not None and entity_spikes is not None and len(entity_spikes) > 0 and float(bin_s) > 0:
        win_parts: list[pd.DataFrame] = []
        for idx, row in enumerate(viab_rows.itertuples(index=False), start=1):
            w_df = clock.build_sliding_windows(
                float(row.start_s),
                float(row.stop_s),
                window_s=float(bin_s),
                min_valid_fraction=0.25,
                phase=str(getattr(row, "phase", getattr(row, "condition", "viability"))),
                role="viability_positive_control",
                prefix=f"viab_{idx}",
            )
            if not w_df.empty:
                win_parts.append(w_df)
        if win_parts:
            all_wins = pd.concat(win_parts, ignore_index=True)
            v_sub = clock.measure_spike_trains(
                entity_spikes,
                all_wins,
                entity_column=entity_column,
                window_id_column="window_id",
                entity_channels=entity_channels,
            )
            peak_window_mode = f"sliding_{float(bin_s):g}s_peak"
            # Match the sliding-window timescale (and estimable bin count) on the immediately
            # preceding phase so stationary Poisson noise does not pass via extreme-value inflation.
            if not pre_rows.empty:
                pre_ev_row = pre_rows.iloc[-1]
                pre_stop_s = float(pre_ev_row["stop_s"])
                n_est_wins = max(1, int(all_wins["estimable"].sum())) if "estimable" in all_wins.columns else len(all_wins)
                viab_span_s = max(float(bin_s), float(n_est_wins) * float(bin_s))
                pre_start_s = max(float(pre_ev_row["start_s"]), pre_stop_s - viab_span_s)
                pre_wins = clock.build_sliding_windows(
                    pre_start_s,
                    pre_stop_s,
                    window_s=float(bin_s),
                    min_valid_fraction=0.25,
                    phase=str(pre_ev_row.get("phase", pre_ev_row.get("condition", "pre_viability"))),
                    role=str(pre_ev_row.get("role", "pre_viability")),
                    prefix="pre_viab",
                )
                if not pre_wins.empty:
                    pre_win_meas = clock.measure_spike_trains(
                        entity_spikes,
                        pre_wins,
                        entity_column=entity_column,
                        window_id_column="window_id",
                        entity_channels=entity_channels,
                    )
                    pre_peak_by_ent = (
                        pre_win_meas.groupby(entity_column, observed=True)["firing_rate_hz"].max().dropna()
                    )

    max_by_ent = (
        v_sub.groupby(entity_column, observed=True)["firing_rate_hz"].max().dropna()
        if not v_sub.empty and entity_column in v_sub.columns and "firing_rate_hz" in v_sub.columns
        else pd.Series(dtype=float)
    )
    if len(max_by_ent) == 0:
        return {
            "recording_id": str(recording_id),
            "viability_control_present": True,
            "viability_status": "INSUFFICIENT_VIABILITY_EXPOSURE",
            "viability_measurement_mode": peak_window_mode,
            "recruited_entity_fraction": float("nan"),
            "viability_mean_peak_rate_hz": float("nan"),
            "pre_viability_mean_rate_hz": (
                float(pre_peak_by_ent.mean())
                if pre_peak_by_ent is not None and len(pre_peak_by_ent) > 0
                else (float(pre_sub["firing_rate_hz"].mean()) if not pre_sub.empty else float("nan"))
            ),
            "fold_over_pre": float("nan"),
        }
    recruited_frac = float((max_by_ent >= float(min_active_rate_hz)).mean())
    viab_mean = float(max_by_ent.mean())
    if pre_peak_by_ent is not None and len(pre_peak_by_ent) > 0:
        pre_mean = float(pre_peak_by_ent.mean())
    else:
        pre_mean = float(pre_sub["firing_rate_hz"].mean()) if not pre_sub.empty else 0.0
    fold = (viab_mean + 0.05) / (pre_mean + 0.05)

    passed = (recruited_frac >= float(min_recruited_fraction)) and (
        viab_mean >= float(min_active_rate_hz) or fold >= float(min_population_fold_over_pre)
    )
    return {
        "recording_id": str(recording_id),
        "viability_control_present": True,
        "viability_status": "VIABLE_COUPLED" if passed else "COMPROMISED_OR_DECOUPLED",
        "viability_measurement_mode": peak_window_mode,
        "recruited_entity_fraction": recruited_frac,
        "viability_mean_peak_rate_hz": viab_mean,
        "pre_viability_mean_rate_hz": pre_mean,
        "fold_over_pre": float(fold),
    }
