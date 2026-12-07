"""Four built-in standard downstream recipes powered exclusively by `CanonicalMEABundle` & guardrailed primitives.

Supported recipe names:
1. ``washin-washout``: Classic Baseline -> Drug -> Washout (+ optional rundown detrending & terminal viability).
2. ``dose-response``: Cumulative multi-dose concentration curves anchored on pre-drug baseline.
3. ``blocker-challenge``: Inhibitor/Blocker + Electrical/Optogenetic Pulses OR Depolarizing High-K+ challenge.
4. ``cohort-compare``: Multi-group baseline comparison + optional Time-Matched Vehicle DiD & Drug Rescue scoring.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any
import uuid

import numpy as np
import pandas as pd
from scipy import stats

from ..downstream import (
    BaselineAnchor,
    CanonicalMEABundle,
    ChallengeKineticsExtractor,
    EvokedResponseExtractor,
    ExposureClock,
    SubjectInferenceEngine,
    bundle_lock_path,
    detrend_rundown,
    load_canonical_bundle,
    verify_terminal_viability,
)
from ..paths import run_manifest_path
from ..provenance import write_run_manifest

AVAILABLE_RECIPES = (
    "washin-washout",
    "dose-response",
    "blocker-challenge",
    "cohort-compare",
)


def _write_pair(out_dir: Path, stem: str, df: pd.DataFrame) -> None:
    df.to_parquet(out_dir / f"{stem}.parquet", index=False)
    df.to_csv(out_dir / f"{stem}.csv", index=False)


def _save_trajectory_svg(
    out_dir: Path,
    stem: str,
    subject_df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    title: str,
    y_label: str,
    group_col: str = "group",
) -> list[str]:
    """Render clean publication SVG + PNG trajectories (headless matplotlib or pure-SVG fallback)."""
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    if subject_df is None or subject_df.empty or y_col not in subject_df.columns:
        return saved

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = list(dict.fromkeys(subject_df[x_col].astype(str)))
        x_map = {lab: idx for idx, lab in enumerate(labels)}

        fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=200)
        palette = ["#1d4ed8", "#dc2626", "#059669", "#d97706", "#7c3aed"]
        groups = list(dict.fromkeys(subject_df[group_col].astype(str))) if group_col in subject_df.columns else ["all"]

        for g_idx, g_name in enumerate(groups):
            color = palette[g_idx % len(palette)]
            sub = subject_df.loc[subject_df[group_col].astype(str) == g_name] if group_col in subject_df.columns else subject_df
            for _, u_grp in sub.groupby("inference_unit_id", sort=False):
                xs = [x_map[str(v)] for v in u_grp[x_col]]
                ys = pd.to_numeric(u_grp[y_col], errors="coerce").to_numpy(float)
                ax.plot(xs, ys, marker="o", alpha=0.30, linewidth=1.1, color=color)

            meds, q25s, q75s, gx = [], [], [], []
            for lab in labels:
                vals = pd.to_numeric(sub.loc[sub[x_col].astype(str) == lab, y_col], errors="coerce").dropna().to_numpy(float)
                if len(vals):
                    gx.append(x_map[lab])
                    meds.append(float(np.median(vals)))
                    q25s.append(float(np.percentile(vals, 25)))
                    q75s.append(float(np.percentile(vals, 75)))
            if gx:
                ax.plot(gx, meds, marker="s", linewidth=2.4, color=color, label=f"{g_name} (median ± IQR)")
                ax.fill_between(gx, q25s, q75s, color=color, alpha=0.14)

        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel(y_label)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if len(groups) >= 1:
            ax.legend(frameon=False, fontsize=8.5)
        fig.tight_layout()
        for ext in ("svg", "png"):
            target = fig_dir / f"{stem}.{ext}"
            fig.savefig(target)
            saved.append(str(target))
        plt.close(fig)
        return saved
    except Exception:
        # Minimal pure-SVG fallback if matplotlib is unavailable
        svg_path = fig_dir / f"{stem}.svg"
        svg_path.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="600" height="120">'
            f'<rect width="100%" height="100%" fill="#f8fafc"/>'
            f'<text x="20" y="55" font-family="sans-serif" font-size="14" fill="#0f172a">{title}</text>'
            f'<text x="20" y="85" font-family="sans-serif" font-size="12" fill="#475569">Source data written beside figures/</text>'
            f"</svg>\n",
            encoding="utf-8",
        )
        return [str(svg_path)]


def _measure_all_recordings(
    bundle: CanonicalMEABundle,
    *,
    quality_tiers: tuple[str, ...] = ("SUA_strict", "SUA_lenient"),
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    """Measure phase-level SUA features across every recording via ExposureClock."""
    unit_tables: list[pd.DataFrame] = []
    stationarity_rows: list[dict[str, Any]] = []
    viability_rows: list[dict[str, Any]] = []

    anchor = BaselineAnchor.from_events(bundle.events)
    for rec_id in bundle.recording_ids:
        dur_s = bundle.recording_duration_s(rec_id)
        bad = bundle.bad_intervals(rec_id)
        pulses = bundle.pulses(rec_id)
        trains = bundle.unit_spike_trains(rec_id, quality_tiers=quality_tiers)
        clock = ExposureClock(rec_id, dur_s, bad_intervals=bad, pulses=pulses)
        rec_ev = bundle.events.loc[bundle.events["recording_id"].astype(str) == rec_id].sort_values("start_s")
        measured = clock.measure_spike_trains(trains, rec_ev)
        unit_tables.append(measured)
        stationarity_rows.append(anchor.audit_stationarity(clock, trains))
        viability_rows.append(verify_terminal_viability(measured, rec_ev, recording_id=rec_id))

    pooled = pd.concat(unit_tables, ignore_index=True) if unit_tables else pd.DataFrame()
    if not pooled.empty:
        pooled = anchor.normalize_features(
            pooled, value_columns=("firing_rate_hz", "burst_rate_per_min")
        )
    return pooled, stationarity_rows, viability_rows


# --------------------------------------------------------------------------- #
# Recipe 1: washin-washout
# --------------------------------------------------------------------------- #
def _run_washin_washout(
    bundle: CanonicalMEABundle,
    out_dir: Path,
    *,
    detrend: bool = True,
    minimum_n_for_test: int = 6,
) -> dict[str, Any]:
    unit_df, stat_rows, viab_rows = _measure_all_recordings(bundle)
    anchor = BaselineAnchor.from_events(bundle.events)

    detrend_applied = False
    if detrend and not unit_df.empty:
        role_s = unit_df["role"].astype(str).str.lower() if "role" in unit_df.columns else pd.Series("", index=unit_df.index)
        ph_s = unit_df["phase"].astype(str).str.lower()
        if (role_s.isin({"washout", "recovery"}) | ph_s.str.startswith(("washout", "recovery"))).any():
            unit_df = detrend_rundown(unit_df, anchor, method="baseline_washout_linear")
            detrend_applied = True

    engine = SubjectInferenceEngine(bundle.recordings, minimum_n_for_test=minimum_n_for_test)
    subj_df = engine.aggregate_to_inference_units(unit_df, label_column="phase")

    phases_ordered = list(dict.fromkeys(bundle.events.sort_values("start_s")["phase"].astype(str)))
    contrasts: list[tuple[str, str]] = []
    if len(phases_ordered) >= 2:
        base_p = phases_ordered[0]
        for other_p in phases_ordered[1:]:
            contrasts.append((base_p, other_p))
        if len(phases_ordered) >= 3:
            contrasts.append((phases_ordered[1], phases_ordered[2]))

    stats_df = engine.paired_contrasts(subj_df, contrasts) if contrasts else pd.DataFrame()
    stat_audit_df = pd.DataFrame(stat_rows)
    viab_df = pd.DataFrame(viab_rows)

    _write_pair(out_dir, "unit_phase_features", unit_df)
    _write_pair(out_dir, "subject_phase_summary", subj_df)
    _write_pair(out_dir, "paired_contrast_statistics", stats_df)
    _write_pair(out_dir, "baseline_stationarity_audit", stat_audit_df)
    _write_pair(out_dir, "terminal_viability_audit", viab_df)

    plot_col = "firing_rate_hz_detrended_log2fc" if detrend_applied and "firing_rate_hz_detrended_log2fc" in subj_df.columns else "firing_rate_hz_log2fc_vs_baseline"
    figs = _save_trajectory_svg(
        out_dir,
        "washin_washout_summary",
        subj_df,
        x_col="analysis_label",
        y_col=plot_col,
        title="Wash-in / Washout Subject Trajectories",
        y_label="Detrended log2FC vs Baseline" if detrend_applied else "log2FC vs Baseline (descriptive if n < 6)",
    )
    return {
        "recipe": "washin-washout",
        "inference_unit_type": engine.inference_unit_type,
        "n_inference_units": int(subj_df["inference_unit_id"].nunique()),
        "rundown_detrend_applied": detrend_applied,
        "n_contrasts": len(stats_df),
        "figures": figs,
    }


# --------------------------------------------------------------------------- #
# Recipe 2: dose-response
# --------------------------------------------------------------------------- #
def _run_dose_response(
    bundle: CanonicalMEABundle,
    out_dir: Path,
    *,
    minimum_n_for_test: int = 6,
) -> dict[str, Any]:
    unit_df, stat_rows, _ = _measure_all_recordings(bundle)
    # Attach concentration_nM from events
    conc_map = bundle.events[["recording_id", "event_id", "concentration_nM"]].drop_duplicates()
    if "concentration_nM" in conc_map.columns:
        unit_df = unit_df.merge(conc_map, on=["recording_id", "event_id"], how="left")
    else:
        unit_df["concentration_nM"] = np.nan

    engine = SubjectInferenceEngine(bundle.recordings, minimum_n_for_test=minimum_n_for_test)
    subj_df = engine.aggregate_to_inference_units(unit_df, label_column="phase")

    phases_ordered = list(dict.fromkeys(bundle.events.sort_values("start_s")["phase"].astype(str)))
    contrasts = [(phases_ordered[0], p) for p in phases_ordered[1:]] if len(phases_ordered) >= 2 else []
    stats_df = engine.paired_contrasts(subj_df, contrasts) if contrasts else pd.DataFrame()

    # Per-subject Spearman monotonic dose trend on log2FC
    trend_rows: list[dict[str, Any]] = []
    phase_order_idx = {p: i for i, p in enumerate(phases_ordered)}
    for uid, grp in subj_df.groupby("inference_unit_id", sort=False):
        ordered = grp.assign(_ord=grp["analysis_label"].map(phase_order_idx)).sort_values("_ord")
        x_dose = (
            ordered["concentration_nM"].to_numpy(float)
            if "concentration_nM" in ordered.columns and ordered["concentration_nM"].notna().sum() >= 3
            else ordered["_ord"].to_numpy(float)
        )
        y_resp = pd.to_numeric(ordered["firing_rate_hz_log2fc_vs_baseline"], errors="coerce").to_numpy(float)
        valid = np.isfinite(x_dose) & np.isfinite(y_resp)
        rho = float(stats.spearmanr(x_dose[valid], y_resp[valid]).statistic) if np.count_nonzero(valid) >= 3 else float("nan")
        trend_rows.append(
            {
                "inference_unit_id": str(uid),
                "group": str(ordered["group"].iloc[0]),
                "n_dose_levels": int(np.count_nonzero(valid)),
                "spearman_dose_rho": rho,
            }
        )
    trend_df = pd.DataFrame(trend_rows)

    _write_pair(out_dir, "unit_dose_features", unit_df)
    _write_pair(out_dir, "subject_dose_summary", subj_df)
    _write_pair(out_dir, "dose_vs_baseline_statistics", stats_df)
    _write_pair(out_dir, "subject_monotonic_trend", trend_df)
    _write_pair(out_dir, "baseline_stationarity_audit", pd.DataFrame(stat_rows))

    figs = _save_trajectory_svg(
        out_dir,
        "dose_response_curve",
        subj_df,
        x_col="analysis_label",
        y_col="firing_rate_hz_log2fc_vs_baseline",
        title="Cumulative Dose-Response Curve",
        y_label="Firing Rate log2FC vs Baseline",
    )
    return {
        "recipe": "dose-response",
        "inference_unit_type": engine.inference_unit_type,
        "n_inference_units": int(subj_df["inference_unit_id"].nunique()),
        "median_spearman_rho": float(trend_df["spearman_dose_rho"].median()) if not trend_df.empty else None,
        "figures": figs,
    }


# --------------------------------------------------------------------------- #
# Recipe 3: blocker-challenge (Pulse Evoked OR Chemical High-K+ Challenge)
# --------------------------------------------------------------------------- #
def _run_blocker_challenge(
    bundle: CanonicalMEABundle,
    out_dir: Path,
    *,
    submode: str = "auto",
    minimum_n_for_test: int = 6,
) -> dict[str, Any]:
    has_pulses = any(not bundle.pulses(rid).empty for rid in bundle.recording_ids)
    mode = submode.strip().lower()
    if mode == "auto":
        mode = "pulse_evoked" if has_pulses else "chemical_challenge"

    engine = SubjectInferenceEngine(bundle.recordings, minimum_n_for_test=minimum_n_for_test)

    if mode == "pulse_evoked":
        psth_all, ent_all, sum_all = [], [], []
        for rid in bundle.recording_ids:
            pulses = bundle.pulses(rid)
            if pulses.empty:
                continue
            ext = EvokedResponseExtractor(
                rid,
                bundle.recording_duration_s(rid),
                bad_intervals=bundle.bad_intervals(rid),
            )
            psth, u_met, ph_sum = ext.extract(
                bundle.unit_spike_trains(rid),
                pulses,
                bundle.events,
            )
            psth_all.append(psth)
            ent_all.append(u_met)
            sum_all.append(ph_sum)

        if not ent_all:
            raise ValueError("blocker-challenge (pulse_evoked) found no stimulus pulses in the bundle")

        psth_df = pd.concat(psth_all, ignore_index=True)
        ent_df = pd.concat(ent_all, ignore_index=True)
        rec_sum_df = pd.concat(sum_all, ignore_index=True)
        subj_df = engine.aggregate_to_inference_units(rec_sum_df, label_column="phase")

        phases_ordered = list(dict.fromkeys(rec_sum_df["phase"].astype(str)))
        contrasts = [(phases_ordered[0], p) for p in phases_ordered[1:]] if len(phases_ordered) >= 2 else []
        stats_df = engine.paired_contrasts(subj_df, contrasts) if contrasts else pd.DataFrame()

        _write_pair(out_dir, "evoked_psth", psth_df)
        _write_pair(out_dir, "evoked_unit_metrics", ent_df)
        _write_pair(out_dir, "evoked_subject_summary", subj_df)
        _write_pair(out_dir, "evoked_blocker_contrasts", stats_df)

        figs = _save_trajectory_svg(
            out_dir,
            "blocker_evoked_summary",
            subj_df,
            x_col="analysis_label",
            y_col="mean_net_evoked_rate_hz",
            title="Pulse-Evoked Response Across Blocker Phases",
            y_label="Mean Net Evoked Rate (Hz)",
        )
        return {
            "recipe": "blocker-challenge",
            "challenge_submode": "pulse_evoked",
            "inference_unit_type": engine.inference_unit_type,
            "n_inference_units": int(subj_df["inference_unit_id"].nunique()),
            "figures": figs,
        }

    # Sub-mode: chemical_challenge (e.g. Pretreatment Blocker + High K+ / 4-AP)
    tc_all, kin_ent_all, kin_rec_all = [], [], []
    for rid in bundle.recording_ids:
        clock = ExposureClock(
            rid,
            bundle.recording_duration_s(rid),
            bad_intervals=bundle.bad_intervals(rid),
            pulses=bundle.pulses(rid),
        )
        k_ext = ChallengeKineticsExtractor(clock, bin_s=10.0)
        tc, ek, rk = k_ext.extract(bundle.unit_spike_trains(rid), bundle.events)
        tc_all.append(tc)
        kin_ent_all.append(ek)
        kin_rec_all.append(rk)

    tc_df = pd.concat(tc_all, ignore_index=True)
    kin_ent_df = pd.concat(kin_ent_all, ignore_index=True)
    kin_rec_df = pd.concat(kin_rec_all, ignore_index=True)
    subj_df = engine.aggregate_to_inference_units(kin_rec_df, label_column="phase")

    _write_pair(out_dir, "challenge_timecourse", tc_df)
    _write_pair(out_dir, "challenge_unit_kinetics", kin_ent_df)
    _write_pair(out_dir, "challenge_subject_kinetics", subj_df)

    figs = _save_trajectory_svg(
        out_dir,
        "blocker_challenge_kinetics",
        subj_df,
        x_col="analysis_label",
        y_col="mean_net_auc_spikes",
        title="Depolarizing Challenge Kinetics (Net Evoked Spikes AUC)",
        y_label="Mean Net Challenge AUC (spikes)",
    )
    return {
        "recipe": "blocker-challenge",
        "challenge_submode": "chemical_challenge",
        "inference_unit_type": engine.inference_unit_type,
        "n_inference_units": int(subj_df["inference_unit_id"].nunique()),
        "figures": figs,
    }


# --------------------------------------------------------------------------- #
# Recipe 4: cohort-compare
# --------------------------------------------------------------------------- #
def _run_cohort_compare(
    bundle: CanonicalMEABundle,
    out_dir: Path,
    *,
    vehicle_arm: str = "Vehicle",
    treatment_arm: str | None = None,
    healthy_group: str | None = None,
    disease_group: str | None = None,
    minimum_n_for_test: int = 6,
) -> dict[str, Any]:
    unit_df, stat_rows, _ = _measure_all_recordings(bundle)
    engine = SubjectInferenceEngine(bundle.recordings, minimum_n_for_test=minimum_n_for_test)
    subj_df = engine.aggregate_to_inference_units(unit_df, label_column="phase")

    # Build semantic protocol stages per recording so groups with distinct baseline display names
    # (e.g. `baseline_Sham` vs `baseline_SNI`) or arm-specific drug names (`drug_Vehicle` vs `drug_Ketamine`)
    # align cleanly on their verified protocol roles.
    anchor = BaselineAnchor.from_events(bundle.events)
    base_keys = set(
        zip(
            anchor.baseline_events["recording_id"].astype(str),
            anchor.baseline_events["event_id"].astype(str),
        )
    )
    stage_rows: list[dict[str, str]] = []
    for rec_id, r_ev in bundle.events.sort_values("start_s").groupby("recording_id", sort=False):
        trt_slot = 0
        wash_slot = 0
        for ev_row in r_ev.to_dict(orient="records"):
            ev_id = str(ev_row["event_id"])
            role = str(ev_row.get("role") or "").strip().lower()
            phase = str(ev_row.get("phase") or ev_row.get("condition") or "")
            low_p = phase.lower()
            if (str(rec_id), ev_id) in base_keys or role == "baseline":
                sem = "baseline"
            elif role in {"washout", "recovery"} or low_p.startswith(("washout", "recovery")):
                wash_slot += 1
                sem = "washout" if wash_slot == 1 else f"washout_{wash_slot}"
            elif role == "viability_positive_control" or low_p.startswith("viability"):
                sem = "viability"
            else:
                trt_slot += 1
                sem = "post_treatment" if trt_slot == 1 else f"post_treatment_{trt_slot}"
            stage_rows.append(
                {"recording_id": str(rec_id), "event_id": ev_id, "semantic_stage": sem}
            )
    stage_map_df = pd.DataFrame(stage_rows)
    staged_units = unit_df.merge(stage_map_df, on=["recording_id", "event_id"], how="left")
    stage_subj_df = engine.aggregate_to_inference_units(
        staged_units,
        label_column="semantic_stage",
        passthrough_recording_cols=("treatment_arm",),
    )

    _write_pair(out_dir, "cohort_unit_features", unit_df)
    _write_pair(out_dir, "cohort_subject_summary", subj_df)
    _write_pair(out_dir, "subject_semantic_stage_summary", stage_subj_df)
    _write_pair(out_dir, "baseline_stationarity_audit", pd.DataFrame(stat_rows))

    # Between-group baseline Mann-Whitney comparisons anchored by verified baseline role across ALL groups
    base_sub = stage_subj_df.loc[stage_subj_df["analysis_label"] == "baseline"]
    groups = sorted(base_sub["group"].astype(str).unique())
    if healthy_group is not None and str(healthy_group) not in groups:
        raise ValueError(
            f"Requested healthy_group={healthy_group!r} not found in cohort baseline; available groups: {groups}"
        )
    if disease_group is not None and str(disease_group) not in groups:
        raise ValueError(
            f"Requested disease_group={disease_group!r} not found in cohort baseline; available groups: {groups}"
        )

    between_rows: list[dict[str, Any]] = []
    if len(groups) >= 2:
        g_ref = str(healthy_group) if healthy_group in groups else groups[0]
        for g_comp in [g for g in groups if g != g_ref]:
            for ep in ("firing_rate_hz", "burst_rate_per_min", "isi_cv", "cv2", "active_entity_fraction"):
                if ep not in base_sub.columns:
                    continue
                x = pd.to_numeric(base_sub.loc[base_sub["group"] == g_ref, ep], errors="coerce").dropna().to_numpy(float)
                y = pd.to_numeric(base_sub.loc[base_sub["group"] == g_comp, ep], errors="coerce").dropna().to_numpy(float)
                if len(x) >= minimum_n_for_test and len(y) >= minimum_n_for_test:
                    pval = float(stats.mannwhitneyu(y, x, alternative="two-sided").pvalue)
                    t_status = "tested_mannwhitney_independent"
                else:
                    pval = np.nan
                    t_status = f"descriptive_underpowered_n<{minimum_n_for_test}"
                between_rows.append(
                    {
                        "phase": "baseline",
                        "reference_group": g_ref,
                        "comparison_group": g_comp,
                        "endpoint": ep,
                        "n_reference_subjects": len(x),
                        "n_comparison_subjects": len(y),
                        "reference_median": float(np.median(x)) if len(x) else np.nan,
                        "comparison_median": float(np.median(y)) if len(y) else np.nan,
                        "median_difference": float(np.median(y) - np.median(x)) if (len(x) and len(y)) else np.nan,
                        "p_value": pval,
                        "test_status": t_status,
                    }
                )
    between_df = pd.DataFrame(between_rows)
    if not between_df.empty:
        from ..group import _bh_adjust

        between_df["fdr_q_value"] = _bh_adjust(between_df["p_value"])
        _write_pair(out_dir, "between_group_baseline_statistics", between_df)

    # Optional Time-Matched Vehicle DiD scoped strictly within each group
    did_executed = False
    did_arm_pair_counts: list[dict[str, Any]] = []
    if "treatment_arm" in bundle.recordings.columns:
        all_arms = sorted(stage_subj_df["treatment_arm"].astype(str).unique()) if "treatment_arm" in stage_subj_df.columns else []
        if treatment_arm is not None and str(treatment_arm) not in all_arms:
            raise ValueError(
                f"Requested treatment_arm={treatment_arm!r} not found in cohort; available treatment arms: {all_arms}"
            )
        post_stages = [
            s
            for s in dict.fromkeys(stage_map_df["semantic_stage"])
            if s.startswith("post_treatment")
        ]
        target_groups = (
            [str(disease_group)]
            if disease_group is not None
            else ([g for g in groups if g != str(healthy_group)] if healthy_group else groups)
        )
        did_parts: list[pd.DataFrame] = []
        matched_explicit_arm = False
        for grp_name in target_groups:
            grp_sub = stage_subj_df.loc[stage_subj_df["group"].astype(str) == str(grp_name)].copy()
            if grp_sub.empty or "treatment_arm" not in grp_sub.columns:
                continue
            arms_in_grp = sorted(grp_sub["treatment_arm"].astype(str).unique())
            if str(vehicle_arm) not in arms_in_grp:
                continue
            if treatment_arm is not None:
                if str(treatment_arm) not in arms_in_grp:
                    continue
                trt_candidates = [str(treatment_arm)]
                matched_explicit_arm = True
            else:
                trt_candidates = [a for a in arms_in_grp if a != str(vehicle_arm)]
            for post_stage in post_stages:
                if not {"baseline", post_stage} <= set(grp_sub["analysis_label"].astype(str)):
                    continue
                for t_arm in trt_candidates:
                    did_tbl = engine.difference_in_differences(
                        grp_sub,
                        pre_label="baseline",
                        post_label=post_stage,
                        vehicle_arm=vehicle_arm,
                        treatment_arm=t_arm,
                        endpoints=("firing_rate_hz", "burst_rate_per_min", "active_entity_fraction"),
                    )
                    did_tbl.insert(0, "group", str(grp_name))
                    did_parts.append(did_tbl)
                    first_row = did_tbl.iloc[0]
                    did_arm_pair_counts.append(
                        {
                            "group": str(grp_name),
                            "post_label": post_stage,
                            "vehicle_arm": str(vehicle_arm),
                            "treatment_arm": str(t_arm),
                            "n_vehicle_subjects": int(first_row["n_vehicle_subjects"]),
                            "n_treatment_subjects": int(first_row["n_treatment_subjects"]),
                            "test_status": str(first_row["test_status"]),
                        }
                    )
        if treatment_arm is not None and not matched_explicit_arm:
            raise ValueError(
                f"Requested treatment_arm={treatment_arm!r} has no paired {vehicle_arm!r} control in target group(s) "
                f"{target_groups}; available treatment arms: {all_arms}"
            )
        if did_parts:
            did_all = pd.concat(did_parts, ignore_index=True)
            _write_pair(out_dir, "vehicle_did_statistics", did_all)
            did_executed = bool(
                ((did_all["n_vehicle_subjects"] > 0) & (did_all["n_treatment_subjects"] > 0)).any()
            )

    figs = _save_trajectory_svg(
        out_dir,
        "cohort_comparison_summary",
        subj_df,
        x_col="analysis_label",
        y_col="firing_rate_hz",
        title="Cohort Subject-Level Firing Rate Summary",
        y_label="Subject Median Firing Rate (Hz)",
    )
    return {
        "recipe": "cohort-compare",
        "inference_unit_type": engine.inference_unit_type,
        "n_inference_units": int(subj_df["inference_unit_id"].nunique()),
        "groups": groups,
        "vehicle_did_executed": did_executed,
        "vehicle_did_arms": did_arm_pair_counts,
        "figures": figs,
    }


def _commit_staged_directory(stage_dir: Path, out: Path) -> None:
    """Atomically replace `out` with completed `stage_dir`, preserving/restoring `out` on any failure."""
    if not out.exists():
        shutil.move(str(stage_dir), str(out))
        return

    backup_dir = out.parent / f".{out.name}.backup_{uuid.uuid4().hex[:10]}"
    # Step 1: Move existing valid directory aside (never delete before the new commit succeeds!).
    # If this fails (e.g. I/O error on first move), `out` remains 100% untouched.
    shutil.move(str(out), str(backup_dir))
    try:
        # Step 2: Move complete staged directory into place.
        shutil.move(str(stage_dir), str(out))
    except BaseException as commit_exc:
        # Roll back: remove any partial `out` and restore `backup_dir` -> `out` via os.rename
        # so rollback succeeds even if `shutil.move` is fault-injected.
        if out.exists() and backup_dir.exists():
            shutil.rmtree(out, ignore_errors=True)
        if backup_dir.exists():
            try:
                os.rename(backup_dir, out)
            except OSError:
                try:
                    shutil.move(str(backup_dir), str(out))
                except Exception as rb_exc:
                    raise RuntimeError(
                        f"Failed to commit recipe output to {out} ({commit_exc}); automatic rollback "
                        f"also failed ({rb_exc}). Previous intact results remain preserved at {backup_dir}."
                    ) from commit_exc
        raise
    # Step 3: Commit succeeded (`out` now holds the complete new recipe directory); delete backup.
    shutil.rmtree(backup_dir, ignore_errors=True)


def run_standard_recipe(
    derivatives: str | Path,
    recipe_name: str,
    *,
    output_dir: str | Path | None = None,
    detrend: bool = True,
    submode: str = "auto",
    vehicle_arm: str = "Vehicle",
    treatment_arm: str | None = None,
    healthy_group: str | None = None,
    disease_group: str | None = None,
    minimum_n_for_test: int = 6,
) -> dict[str, Any]:
    """Execute one of the 4 standard recipes against a hash-verified `CanonicalMEABundle`."""
    key = str(recipe_name).strip().lower()
    if key not in AVAILABLE_RECIPES:
        raise ValueError(f"Unknown recipe {recipe_name!r}; choose from {AVAILABLE_RECIPES}")

    bundle = load_canonical_bundle(derivatives, verify_hashes=True)
    out = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else (bundle.derivatives / "recipes" / key)
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    # Build the ENTIRE new recipe directory (tables, figures, summary, run_manifest) inside a
    # sibling staging directory first, then swap it atomically into `out` with automatic rollback
    # so neither validation failures nor mid-commit I/O errors can ever destroy existing results.
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{out.name}.staging_", dir=str(out.parent)))
    try:
        if key == "washin-washout":
            summary = _run_washin_washout(bundle, stage_dir, detrend=detrend, minimum_n_for_test=minimum_n_for_test)
        elif key == "dose-response":
            summary = _run_dose_response(bundle, stage_dir, minimum_n_for_test=minimum_n_for_test)
        elif key == "blocker-challenge":
            summary = _run_blocker_challenge(bundle, stage_dir, submode=submode, minimum_n_for_test=minimum_n_for_test)
        elif key == "cohort-compare":
            summary = _run_cohort_compare(
                bundle,
                stage_dir,
                vehicle_arm=vehicle_arm,
                treatment_arm=treatment_arm,
                healthy_group=healthy_group,
                disease_group=disease_group,
                minimum_n_for_test=minimum_n_for_test,
            )
        else:
            raise AssertionError(key)

        stage_prefix = str(stage_dir)
        out_prefix = str(out)
        if isinstance(summary.get("figures"), list):
            summary["figures"] = [
                str(p).replace(stage_prefix, out_prefix) for p in summary["figures"]
            ]
        summary["output_dir"] = out_prefix
        (stage_dir / "recipe_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        write_run_manifest(
            run_manifest_path(stage_dir),
            command=f"recipe:{key}",
            inputs=[bundle_lock_path(bundle.derivatives)],
            config={
                "recipe": key,
                "detrend": detrend,
                "submode": submode,
                "vehicle_arm": vehicle_arm,
                "minimum_n_for_test": minimum_n_for_test,
            },
            extra=summary,
        )
        _commit_staged_directory(stage_dir, out)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
    return summary
