"""Four built-in standard downstream recipes powered exclusively by `CanonicalMEABundle` & guardrailed primitives.

Supported recipe names:
1. ``washin-washout``: Classic Baseline -> Drug -> Washout (+ optional rundown detrending & terminal viability).
2. ``dose-response``: Cumulative multi-dose concentration curves anchored on pre-drug baseline.
3. ``blocker-challenge``: Inhibitor/Blocker + Electrical/Optogenetic Pulses OR Depolarizing High-K+ challenge.
4. ``cohort-compare``: Multi-group baseline comparison + optional Time-Matched Vehicle DiD & Drug Rescue scoring.
"""

from __future__ import annotations

from collections.abc import Sequence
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
    if len(df.columns) == 0:
        return
    df.to_parquet(out_dir / f"{stem}.parquet", index=False)
    df.to_csv(out_dir / f"{stem}.csv", index=False)


_EMPTY_CONTRAST_COLS = [
    "reference",
    "comparison",
    "endpoint",
    "n_pairs",
    "median_delta",
    "p_value",
    "fdr_q_value",
    "test_status",
]
_EMPTY_TREND_COLS = ["inference_unit_id", "group", "spearman_dose_rho", "n_dose_levels"]
_EMPTY_STATIONARITY_COLS = ["recording_id", "n_subwindows", "stationary", "cv_subwindow_rate"]
_EMPTY_VIABILITY_COLS = ["recording_id", "viability_event_id", "viability_passed"]


def _validate_safe_recipe_output_dir(raw_output_dir: Path, derivatives_dir: Path) -> Path:
    """Reject symlinks, files, filesystem roots, HOME/CWD/TMPDIR ancestors, or canonical derivatives trees."""
    raw = Path(raw_output_dir).expanduser()
    if raw.is_symlink():
        raise ValueError(f"Refusing to write recipe outputs to symlink path: {raw}")
    if raw.exists() and not raw.is_dir():
        raise ValueError(f"Refusing to overwrite non-directory file with recipe output directory: {raw}")
    out = raw.resolve()
    deriv = Path(derivatives_dir).expanduser().resolve()
    home = Path.home().resolve()
    cwd = Path.cwd().resolve()
    tmp_root = Path(tempfile.gettempdir()).resolve()
    reserved_deriv_dirs = {
        deriv / name for name in ("metadata", "recordings", "group", "validation", "recipes", "custom_analysis")
    }
    if (
        out == out.parent
        or out == deriv
        or deriv.is_relative_to(out)
        or home.is_relative_to(out)
        or cwd.is_relative_to(out)
        or tmp_root.is_relative_to(out)
        or out in reserved_deriv_dirs
        or out.is_relative_to(deriv / "recordings")
        or out.is_relative_to(deriv / "metadata")
        or out.is_relative_to(deriv / "group")
        or out.is_relative_to(deriv / "validation")
    ):
        raise ValueError(
            f"Refusing to write recipe outputs into unsafe directory {out} "
            f"(must be a dedicated output subdirectory, not derivatives/, a canonical subtree, "
            f"or a project/home/cwd/tmp ancestor)."
        )
    return out


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats and numpy scalars to strict RFC 8259 JSON values."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        return fval if np.isfinite(fval) else None
    return obj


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
    x_order: Sequence[str] | None = None,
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

        observed_labels = list(dict.fromkeys(subject_df[x_col].astype(str)))
        if x_order is not None:
            ordered_pref = [str(lab) for lab in x_order]
            labels = [lab for lab in ordered_pref if lab in observed_labels] + [
                lab for lab in observed_labels if lab not in ordered_pref
            ]
        else:
            labels = observed_labels
        x_map = {lab: idx for idx, lab in enumerate(labels)}

        fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=200)
        palette = ["#1d4ed8", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2", "#be185d"]
        has_group = group_col in subject_df.columns
        has_multi_arm = (
            "treatment_arm" in subject_df.columns
            and subject_df["treatment_arm"].astype(str).nunique() > 1
        )
        plot_df = subject_df.copy()
        if has_group and has_multi_arm:
            plot_df["_plot_stratum"] = (
                plot_df[group_col].astype(str) + " / " + plot_df["treatment_arm"].astype(str)
            )
            stratum_col = "_plot_stratum"
        elif has_multi_arm:
            stratum_col = "treatment_arm"
        elif has_group:
            stratum_col = group_col
        else:
            plot_df["_plot_stratum"] = "all"
            stratum_col = "_plot_stratum"

        groups = list(dict.fromkeys(plot_df[stratum_col].astype(str)))

        for g_idx, g_name in enumerate(groups):
            color = palette[g_idx % len(palette)]
            sub = plot_df.loc[plot_df[stratum_col].astype(str) == g_name]
            for _, u_grp in sub.groupby("inference_unit_id", sort=False):
                order_x = np.array([x_map[str(v)] for v in u_grp[x_col]], dtype=int)
                ys_raw = pd.to_numeric(u_grp[y_col], errors="coerce").to_numpy(float)
                sort_idx = np.argsort(order_x, kind="mergesort")
                ax.plot(order_x[sort_idx], ys_raw[sort_idx], marker="o", alpha=0.30, linewidth=1.1, color=color)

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
        import html as _html

        # Minimal pure-SVG fallback if matplotlib is unavailable
        svg_path = fig_dir / f"{stem}.svg"
        safe_title = _html.escape(str(title))
        svg_path.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="600" height="120">'
            f'<rect width="100%" height="100%" fill="#f8fafc"/>'
            f'<text x="20" y="55" font-family="sans-serif" font-size="14" fill="#0f172a">{safe_title}</text>'
            f'<text x="20" y="85" font-family="sans-serif" font-size="12" fill="#475569">Source data written beside figures/</text>'
            f"</svg>\n",
            encoding="utf-8",
        )
        return [str(svg_path)]


def _is_settle_phase_or_role(role_val: str, phase_val: str) -> bool:
    r = str(role_val or "").strip().lower()
    p = str(phase_val or "").strip().lower()
    return r in {"settle", "equilibration", "pre_baseline_settle"} or p.startswith(
        ("settle", "pre_baseline_settle", "equilibration")
    )


def _events_with_phase(events: pd.DataFrame) -> pd.DataFrame:
    """Return events with a guaranteed non-missing `phase` column (falling back to `condition`)."""
    out = events.copy()
    if "phase" not in out.columns:
        out["phase"] = out["condition"].astype(str)
    else:
        missing_ph = out["phase"].isna() | (out["phase"].astype(str).str.strip() == "")
        if bool(missing_ph.any()) and "condition" in out.columns:
            out.loc[missing_ph, "phase"] = out.loc[missing_ph, "condition"].astype(str)
    return out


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
        qc = bundle.channel_qc(rec_id)
        good_ch = (
            tuple(qc.loc[qc["is_good"], "channel_id"].astype(str))
            if "is_good" in qc.columns
            else None
        )
        trains = bundle.unit_spike_trains(rec_id, quality_tiers=quality_tiers)
        clock = ExposureClock(
            rec_id,
            dur_s,
            bad_intervals=bad,
            pulses=pulses,
            retained_channel_ids=good_ch,
        )
        ev_all = _events_with_phase(bundle.events)
        rec_ev = ev_all.loc[ev_all["recording_id"].astype(str) == rec_id].sort_values("start_s")
        unit_ch_map = bundle.unit_channel_map(rec_id)
        measured = clock.measure_spike_trains(
            trains, rec_ev, entity_channels=unit_ch_map or None
        )
        unit_tables.append(measured)
        stationarity_rows.append(
            anchor.audit_stationarity(clock, trains, entity_channels=unit_ch_map or None)
        )
        viability_rows.append(
            verify_terminal_viability(
                measured,
                rec_ev,
                recording_id=rec_id,
                clock=clock,
                entity_spikes=trains,
                entity_channels=unit_ch_map or None,
            )
        )

    pooled = pd.concat(unit_tables, ignore_index=True) if unit_tables else pd.DataFrame()
    if not pooled.empty:
        pooled = anchor.normalize_features(
            pooled, value_columns=("firing_rate_hz", "burst_rate_per_min")
        )
    return pooled, stationarity_rows, viability_rows


def _classify_endpoint_tier(endpoint: str) -> str:
    ep = str(endpoint)
    if ep.endswith(
        (
            "_log2fc_vs_baseline",
            "_delta_vs_baseline",
            "_ratio_vs_baseline",
            "_detrended_log2fc",
            "_detrended_delta",
            "_within_entity_scaled",
        )
    ):
        return "secondary_transform"
    return "primary"


def _bh_adjust_by_tier(df: pd.DataFrame, *, viability_mask: pd.Series | None = None) -> pd.DataFrame:
    from ..group import _bh_adjust

    out = df.copy()
    if out.empty or "p_value" not in out.columns:
        return out
    out["endpoint_tier"] = [
        _classify_endpoint_tier(ep) for ep in out["endpoint"].astype(str)
    ]
    out["fdr_q_value"] = np.nan
    viab_flags = (
        viability_mask.to_numpy(bool)
        if viability_mask is not None
        else np.zeros(len(out), dtype=bool)
    )
    for is_viab in (False, True):
        for tier in ("primary", "secondary_transform"):
            sel = (viab_flags == is_viab) & (out["endpoint_tier"].to_numpy(str) == tier)
            if np.any(sel):
                out.loc[sel, "fdr_q_value"] = _bh_adjust(out.loc[sel, "p_value"])
    return out


# --------------------------------------------------------------------------- #
# Recipe 1: washin-washout
# --------------------------------------------------------------------------- #
def _run_washin_washout(
    bundle: CanonicalMEABundle,
    out_dir: Path,
    *,
    detrend: bool = False,
    vehicle_arm: str = "Vehicle",
    minimum_n_for_test: int = 6,
) -> dict[str, Any]:
    ev_with_phase = _events_with_phase(bundle.events)
    unit_df, stat_rows, viab_rows = _measure_all_recordings(bundle)
    anchor = BaselineAnchor.from_events(ev_with_phase)

    detrend_applied = False
    if detrend and not unit_df.empty:
        role_s = unit_df["role"].astype(str).str.lower() if "role" in unit_df.columns else pd.Series("", index=unit_df.index)
        ph_s = unit_df["phase"].astype(str).str.lower()
        if (role_s.isin({"washout", "recovery"}) | ph_s.str.startswith(("washout", "recovery"))).any():
            unit_df = detrend_rundown(unit_df, anchor, method="baseline_washout_linear")
            detrend_applied = True

    engine = SubjectInferenceEngine(bundle.recordings, minimum_n_for_test=minimum_n_for_test)
    if unit_df.empty:
        subj_df = pd.DataFrame(columns=["inference_unit_id", "inference_unit_type", "group", "analysis_label", "firing_rate_hz"])
        stats_df = pd.DataFrame(columns=_EMPTY_CONTRAST_COLS)
        stat_audit_df = pd.DataFrame(stat_rows) if stat_rows else pd.DataFrame(columns=_EMPTY_STATIONARITY_COLS)
        viab_df = pd.DataFrame(viab_rows) if viab_rows else pd.DataFrame(columns=_EMPTY_VIABILITY_COLS)
        _write_pair(out_dir, "unit_phase_features", unit_df)
        _write_pair(out_dir, "subject_phase_summary", subj_df)
        _write_pair(out_dir, "paired_contrast_statistics", stats_df)
        _write_pair(out_dir, "baseline_stationarity_audit", stat_audit_df)
        _write_pair(out_dir, "terminal_viability_audit", viab_df)
        return {
            "recipe": "washin-washout",
            "inference_unit_type": engine.inference_unit_type,
            "n_inference_units": 0,
            "rundown_detrend_applied": False,
            "stratified_by": [],
            "vehicle_did_executed": False,
            "n_contrasts": 0,
            "figures": [],
        }

    # Align via role-verified semantic stages when arms use arm-specific phase names (e.g. drug_Vehicle vs drug_Ketamine)
    base_keys = set(
        zip(
            anchor.baseline_events["recording_id"].astype(str),
            anchor.baseline_events["event_id"].astype(str),
        )
    )
    ev_sorted = ev_with_phase.sort_values("start_s")
    per_rec_phases = [
        tuple(grp["phase"].astype(str).tolist())
        for _, grp in ev_sorted.groupby("recording_id", sort=False)
    ]
    use_semantic_stages = len(set(per_rec_phases)) > 1
    if use_semantic_stages:
        sem_labels: list[str] = []
        for r in unit_df.itertuples(index=False):
            role_v = str(getattr(r, "role", "") or "").strip().lower()
            ph_l = str(getattr(r, "phase", "") or "").strip().lower()
            if (str(r.recording_id), str(r.event_id)) in base_keys:
                sem_labels.append("baseline")
            elif _is_settle_phase_or_role(role_v, ph_l):
                sem_labels.append("settle")
            elif role_v in {"washout", "recovery"} or ph_l.startswith(("washout", "recovery")):
                sem_labels.append("washout")
            elif role_v in {"viability_positive_control", "challenge_depolarizing"} or ph_l.startswith(("viability", "high_k", "high-k", "kcl")):
                sem_labels.append("viability_positive_control")
            else:
                sem_labels.append("drug")
        unit_df = unit_df.copy()
        unit_df["semantic_stage"] = sem_labels
        agg_label_col = "semantic_stage"
        phases_ordered = [
            s for s in ("settle", "baseline", "drug", "washout", "viability_positive_control")
            if s in set(sem_labels)
        ]
    else:
        agg_label_col = "phase"
        phases_ordered = list(dict.fromkeys(ev_sorted["phase"].astype(str)))

    subj_df = engine.aggregate_to_inference_units(unit_df, label_column=agg_label_col)

    if use_semantic_stages:
        anchor_base_phases = {"baseline"}
        settle_phases = {"settle"}
        washout_phases = {"washout"}
        viab_phases = {"viability_positive_control"}
    else:
        anchor_base_phases = set(anchor.baseline_events["phase"].astype(str))
        ev_roles = ev_with_phase.assign(
            _role=ev_with_phase["role"].astype(str).str.lower()
            if "role" in ev_with_phase.columns
            else "",
            _phase_l=ev_with_phase["phase"].astype(str).str.lower(),
        )
        settle_phases = {
            str(r.phase)
            for r in ev_with_phase.itertuples(index=False)
            if _is_settle_phase_or_role(str(getattr(r, "role", "") or ""), str(r.phase))
        }
        washout_phases = set(
            ev_with_phase.loc[
                ev_roles["_role"].isin({"washout", "recovery"})
                | ev_roles["_phase_l"].str.startswith(("washout", "recovery")),
                "phase",
            ].astype(str)
        )
        viab_phases = set(
            ev_with_phase.loc[
                ev_roles["_role"].isin({"viability_positive_control", "challenge_depolarizing"})
                | ev_roles["_phase_l"].str.startswith(("viability", "high_k", "high-k", "kcl")),
                "phase",
            ].astype(str)
        )

    base_p = next((p for p in phases_ordered if p in anchor_base_phases), phases_ordered[0]) if phases_ordered else ""
    base_idx = phases_ordered.index(base_p) if base_p in phases_ordered else 0
    post_candidates = [
        p
        for idx_p, p in enumerate(phases_ordered)
        if idx_p > base_idx
        and p not in anchor_base_phases
        and p not in settle_phases
        and p not in washout_phases
        and p not in viab_phases
    ]
    post_p = (
        post_candidates[0]
        if post_candidates
        else next(
            (
                p
                for p in phases_ordered
                if p not in anchor_base_phases
                and p not in settle_phases
                and p not in washout_phases
                and p not in viab_phases
            ),
            next((p for p in phases_ordered if p != base_p and p not in settle_phases), None),
        )
    )
    wash_p = next((p for p in phases_ordered if p in washout_phases), None)

    contrasts: list[tuple[str, str]] = []
    if len(phases_ordered) >= 2:
        for other_p in phases_ordered:
            if other_p != base_p:
                contrasts.append((base_p, other_p))
        if post_p is not None and wash_p is not None and wash_p != post_p:
            contrasts.append((post_p, wash_p))

    strat_cols = [
        c
        for c in ("group", "treatment_arm")
        if c in subj_df.columns and subj_df[c].astype(str).nunique() > 1
    ]
    stats_df = (
        engine.paired_contrasts(subj_df, contrasts, stratify_by=strat_cols or None)
        if contrasts
        else pd.DataFrame(columns=_EMPTY_CONTRAST_COLS)
    )
    if not stats_df.empty:
        if detrend_applied:
            anchor_phases = anchor_base_phases | washout_phases if phases_ordered else washout_phases
            zero_anchor_mask = (
                stats_df["endpoint"].astype(str).str.endswith(("_detrended_log2fc", "_detrended_delta"))
                & stats_df["reference"].astype(str).isin(anchor_phases)
                & stats_df["comparison"].astype(str).isin(anchor_phases)
            )
            if zero_anchor_mask.any():
                stats_df.loc[zero_anchor_mask, "p_value"] = np.nan
                stats_df.loc[zero_anchor_mask, "test_status"] = "excluded_algebraic_detrend_anchor"
        # Isolate positive-control viability contrasts AND separate raw primary endpoints
        # from derived secondary transforms (*_log2fc_vs_baseline, *_delta_vs_baseline)
        # so redundant transforms of the same firing rate never penalize primary BH-FDR 3x.
        viab_mask = (
            stats_df["reference"].astype(str).isin(viab_phases)
            | stats_df["comparison"].astype(str).isin(viab_phases)
        )
        stats_df = _bh_adjust_by_tier(stats_df, viability_mask=viab_mask)
    stat_audit_df = pd.DataFrame(stat_rows) if stat_rows else pd.DataFrame(columns=_EMPTY_STATIONARITY_COLS)
    viab_df = pd.DataFrame(viab_rows) if viab_rows else pd.DataFrame(columns=_EMPTY_VIABILITY_COLS)

    did_executed = False
    if "treatment_arm" in subj_df.columns and post_p is not None:
        did_parts: list[pd.DataFrame] = []
        for grp_name, grp_sub in subj_df.groupby("group", sort=True, observed=True):
            arms = sorted(grp_sub["treatment_arm"].astype(str).unique())
            if str(vehicle_arm) not in arms:
                continue
            if not {base_p, post_p} <= set(grp_sub["analysis_label"].astype(str)):
                continue
            for t_arm in [a for a in arms if a != str(vehicle_arm)]:
                arm_pair_sub = grp_sub.loc[
                    grp_sub["treatment_arm"].astype(str).isin({str(vehicle_arm), str(t_arm)})
                ]
                pair_pre_u = set(
                    arm_pair_sub.loc[arm_pair_sub["analysis_label"].astype(str) == base_p, "inference_unit_id"].astype(str)
                )
                pair_post_u = set(
                    arm_pair_sub.loc[arm_pair_sub["analysis_label"].astype(str) == post_p, "inference_unit_id"].astype(str)
                )
                if not (pair_pre_u & pair_post_u):
                    continue
                did_tbl = engine.difference_in_differences(
                    grp_sub,
                    pre_label=base_p,
                    post_label=post_p,
                    vehicle_arm=str(vehicle_arm),
                    treatment_arm=t_arm,
                    endpoints=(
                        "firing_rate_hz",
                        "firing_rate_hz_log2fc_vs_baseline",
                        "burst_rate_per_min",
                        "active_entity_fraction",
                    ),
                )
                did_tbl.insert(0, "group", str(grp_name))
                did_parts.append(did_tbl)
        if did_parts:
            did_all = pd.concat(did_parts, ignore_index=True)
            did_all = _bh_adjust_by_tier(did_all)
            _write_pair(out_dir, "vehicle_did_statistics", did_all)
            did_executed = bool(
                ((did_all["n_vehicle_subjects"] > 0) & (did_all["n_treatment_subjects"] > 0)).any()
            )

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
        x_order=phases_ordered,
    )
    out_summary: dict[str, Any] = {
        "recipe": "washin-washout",
        "inference_unit_type": engine.inference_unit_type,
        "n_inference_units": int(subj_df["inference_unit_id"].nunique()),
        "rundown_detrend_applied": detrend_applied,
        "stratified_by": strat_cols,
        "vehicle_did_executed": did_executed,
        "n_contrasts": len(stats_df),
        "figures": figs,
    }
    if use_semantic_stages:
        out_summary["expected_table_analysis_labels"] = {
            "subject_phase_summary": sorted(set(subj_df["analysis_label"].astype(str)))
        }
    return out_summary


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
    # Attach concentration_nM from events only when the column exists; fill verified
    # baseline events with 0.0 nM when positive doses carry concentration_nM.
    if "concentration_nM" in bundle.events.columns:
        conc_ev = bundle.events[["recording_id", "event_id", "concentration_nM"]].drop_duplicates().copy()
        conc_num = pd.to_numeric(conc_ev["concentration_nM"], errors="coerce")
        conc_ev["concentration_nM"] = conc_num
        if (conc_num > 0).any():
            role_ev = (
                bundle.events["role"].astype(str).str.strip().str.lower()
                if "role" in bundle.events.columns
                else pd.Series("", index=bundle.events.index)
            )
            ph_ev = (
                bundle.events["phase"].astype(str).str.strip().str.lower()
                if "phase" in bundle.events.columns
                else bundle.events["condition"].astype(str).str.strip().str.lower()
            )
            base_ev_keys = set(
                zip(
                    bundle.events.loc[role_ev.eq("baseline") | ph_ev.str.startswith("baseline"), "recording_id"].astype(str),
                    bundle.events.loc[role_ev.eq("baseline") | ph_ev.str.startswith("baseline"), "event_id"].astype(str),
                )
            )
            is_base_conc = [
                (str(r), str(e)) in base_ev_keys
                for r, e in zip(conc_ev["recording_id"], conc_ev["event_id"], strict=True)
            ]
            conc_ev.loc[np.asarray(is_base_conc, dtype=bool) & conc_num.isna(), "concentration_nM"] = 0.0
        unit_df = unit_df.merge(conc_ev, on=["recording_id", "event_id"], how="left")
    else:
        unit_df["concentration_nM"] = np.nan

    engine = SubjectInferenceEngine(bundle.recordings, minimum_n_for_test=minimum_n_for_test)
    if unit_df.empty:
        subj_df = pd.DataFrame(columns=["inference_unit_id", "inference_unit_type", "group", "analysis_label", "firing_rate_hz"])
        _write_pair(out_dir, "unit_dose_features", unit_df)
        _write_pair(out_dir, "subject_dose_summary", subj_df)
        _write_pair(out_dir, "dose_vs_baseline_statistics", pd.DataFrame(columns=_EMPTY_CONTRAST_COLS))
        _write_pair(out_dir, "subject_monotonic_trend", pd.DataFrame(columns=_EMPTY_TREND_COLS))
        _write_pair(
            out_dir,
            "baseline_stationarity_audit",
            pd.DataFrame(stat_rows) if stat_rows else pd.DataFrame(columns=_EMPTY_STATIONARITY_COLS),
        )
        return {
            "recipe": "dose-response",
            "inference_unit_type": engine.inference_unit_type,
            "n_inference_units": 0,
            "stratified_by": [],
            "median_spearman_rho": None,
            "monotonicity_n_subjects": 0,
            "monotonicity_p_value": None,
            "monotonicity_test_status": "no_curated_entities",
            "hill_ec50_nM": None,
            "hill_r2": None,
            "strata_hill_fits": [],
            "figures": [],
        }
    subj_df = engine.aggregate_to_inference_units(unit_df, label_column="phase")

    ev_with_phase_dr = _events_with_phase(bundle.events)
    ev_sorted = ev_with_phase_dr.sort_values("start_s")
    phases_ordered = list(dict.fromkeys(ev_sorted["phase"].astype(str)))
    strat_cols = [
        c
        for c in ("group", "treatment_arm")
        if c in subj_df.columns and subj_df[c].astype(str).nunique() > 1
    ]
    base_phase_set: set[str] = set()
    try:
        base_phase_set = set(BaselineAnchor.from_events(ev_with_phase_dr).baseline_events["phase"].astype(str))
    except ValueError:
        pass
    if strat_cols:
        contrast_parts: list[pd.DataFrame] = []
        for skey, s_sub in subj_df.groupby(strat_cols, sort=True, observed=True):
            s_present = set(s_sub["analysis_label"].astype(str))
            s_ordered = [p for p in phases_ordered if p in s_present]
            if len(s_ordered) < 2:
                continue
            s_base = next((p for p in s_ordered if p in base_phase_set), s_ordered[0])
            s_contrasts = [(s_base, p) for p in s_ordered if p != s_base]
            if s_contrasts:
                part = engine.paired_contrasts(s_sub, s_contrasts, stratify_by=strat_cols)
                if not part.empty:
                    contrast_parts.append(part)
        stats_df = (
            pd.concat(contrast_parts, ignore_index=True)
            if contrast_parts
            else pd.DataFrame(columns=_EMPTY_CONTRAST_COLS)
        )
    else:
        base_dr = next((p for p in phases_ordered if p in base_phase_set), phases_ordered[0]) if phases_ordered else ""
        contrasts = [(base_dr, p) for p in phases_ordered if p != base_dr] if len(phases_ordered) >= 2 else []
        stats_df = (
            engine.paired_contrasts(subj_df, contrasts, stratify_by=None)
            if contrasts
            else pd.DataFrame(columns=_EMPTY_CONTRAST_COLS)
        )

    # Identify non-dose phases (washout / recovery / viability) to exclude from monotonic dose trend
    # and isolate positive-control viability contrasts from primary drug BH-FDR.
    non_dose_phases: set[str] = set()
    viab_dose_phases: set[str] = set()
    for row in ev_sorted.to_dict(orient="records"):
        role_val = str(row.get("role") or "").strip().lower()
        ph_val = str(row.get("phase") or row.get("condition") or "")
        low_ph = ph_val.lower()
        if (
            _is_settle_phase_or_role(role_val, ph_val)
            or role_val in {"washout", "recovery", "viability_positive_control"}
            or low_ph.startswith(("washout", "recovery", "viability"))
        ):
            non_dose_phases.add(ph_val)
        if role_val in {"viability_positive_control", "challenge_depolarizing"} or low_ph.startswith(
            ("viability", "high_k", "kcl")
        ):
            viab_dose_phases.add(ph_val)
    if not stats_df.empty:
        viab_m = (
            stats_df["reference"].astype(str).isin(viab_dose_phases)
            | stats_df["comparison"].astype(str).isin(viab_dose_phases)
        )
        stats_df = _bh_adjust_by_tier(stats_df, viability_mask=viab_m)
    dose_phases = [p for p in phases_ordered if p not in non_dose_phases]

    # Per-subject Spearman monotonic dose trend on log2FC across baseline + escalating dose levels only
    trend_rows: list[dict[str, Any]] = []
    phase_order_idx = {p: i for i, p in enumerate(dose_phases)}
    trend_group_cols = ["inference_unit_id"] + (
        ["group"] if "group" in subj_df.columns else []
    ) + [c for c in strat_cols if c != "group"]
    for key_vals, grp in subj_df.groupby(trend_group_cols, sort=False, observed=True):
        uid = str(key_vals[0]) if isinstance(key_vals, tuple) else str(key_vals)
        dose_grp = grp.loc[grp["analysis_label"].astype(str).isin(phase_order_idx)].copy()
        ordered = dose_grp.assign(_ord=dose_grp["analysis_label"].map(phase_order_idx)).sort_values("_ord")
        x_dose = (
            pd.to_numeric(ordered["concentration_nM"], errors="coerce").to_numpy(float)
            if "concentration_nM" in ordered.columns and pd.to_numeric(ordered["concentration_nM"], errors="coerce").notna().sum() >= 3
            else ordered["_ord"].to_numpy(float)
        )
        y_resp = pd.to_numeric(ordered["firing_rate_hz_log2fc_vs_baseline"], errors="coerce").to_numpy(float)
        valid = np.isfinite(x_dose) & np.isfinite(y_resp)
        if np.count_nonzero(valid) >= 3 and np.ptp(x_dose[valid]) > 0 and np.ptp(y_resp[valid]) > 0:
            rho = float(stats.spearmanr(x_dose[valid], y_resp[valid]).statistic)
        else:
            rho = float("nan")
        t_row: dict[str, Any] = {
            "inference_unit_id": uid,
            "group": str(grp["group"].iloc[0]),
            "n_dose_levels": int(np.count_nonzero(valid)),
            "spearman_dose_rho": rho,
        }
        if "treatment_arm" in grp.columns:
            t_row["treatment_arm"] = str(grp["treatment_arm"].iloc[0])
        trend_rows.append(t_row)
    trend_df = pd.DataFrame(trend_rows)

    # Stratified cohort-level monotonicity Wilcoxon test on per-subject Spearman rho vs 0
    eff_min_n = max(4, int(minimum_n_for_test))
    finite_rhos = trend_df["spearman_dose_rho"].dropna().to_numpy(float) if not trend_df.empty else np.empty(0)
    mono_strata_cols = [c for c in ("group", "treatment_arm") if c in trend_df.columns and trend_df[c].astype(str).nunique() > 1]
    strata_mono_rows: list[dict[str, Any]] = []
    if not trend_df.empty:
        mono_groups = (
            list(trend_df.groupby(mono_strata_cols, sort=True, observed=True))
            if mono_strata_cols
            else [(("all",), trend_df)]
        )
        for skey, sgrp in mono_groups:
            skey_t = skey if isinstance(skey, tuple) else (skey,)
            f_rhos = sgrp["spearman_dose_rho"].dropna().to_numpy(float)
            n_nonzero = int(np.sum(np.abs(f_rhos) > 1e-12))
            if len(f_rhos) >= eff_min_n:
                if n_nonzero >= eff_min_n:
                    from ..downstream.inference import _wilcoxon_two_sided_exact_ties

                    sp = _wilcoxon_two_sided_exact_ties(f_rhos)
                    sst = "tested_wilcoxon_vs_zero"
                elif n_nonzero == 0:
                    sp = 1.0
                    sst = "tested_wilcoxon_all_zero_ties"
                else:
                    sp = float("nan")
                    sst = f"descriptive_underpowered_nonzero_n<{eff_min_n}"
            else:
                sp = float("nan")
                sst = f"descriptive_underpowered_n<{eff_min_n}"
            strata_mono_rows.append(
                {
                    **dict(zip(mono_strata_cols, [str(v) for v in skey_t])),
                    "n_subjects": int(len(f_rhos)),
                    "median_spearman_rho": float(np.median(f_rhos)) if len(f_rhos) else float("nan"),
                    "p_value": sp,
                    "test_status": sst,
                }
            )
    if strata_mono_rows:
        from ..group import _bh_adjust

        mono_df = pd.DataFrame(strata_mono_rows)
        mono_df["fdr_q_value"] = _bh_adjust(mono_df["p_value"])
        _write_pair(out_dir, "stratified_monotonic_trend_statistics", mono_df)
    mono_p = float(strata_mono_rows[0]["p_value"]) if len(strata_mono_rows) == 1 else float("nan")
    mono_status = (
        str(strata_mono_rows[0]["test_status"])
        if len(strata_mono_rows) == 1
        else ("stratified_monotonic_tests" if strata_mono_rows else f"descriptive_underpowered_n<{eff_min_n}")
    )

    # Stratified baseline-anchored 3PL Hill EC50/IC50 fit on linear relative response
    # y_rel(C) = (R(C) - R0) / (R0 + floor) = top / (1 + (EC50/C)^n), y(0)=0 -> df >= 1 at 4 doses.
    # Fitting in linear relative space keeps EC50/IC50 invariant to R0 and rate_floor (unlike log2FC,
    # where half-maximal log2FC on a full inhibitor corresponds to ~IC90-IC95).
    ec50_nM: float | None = None
    hill_r2: float | None = None
    hill_primary_stratum: str | None = None
    strata_hill_fits: list[dict[str, Any]] = []
    if "concentration_nM" in subj_df.columns:
        dose_only = subj_df.loc[subj_df["analysis_label"].astype(str).isin(phase_order_idx)].copy()
        dose_only["_conc"] = pd.to_numeric(dose_only["concentration_nM"], errors="coerce")
        base_phase_lbl = dose_phases[0] if dose_phases else (phases_ordered[0] if phases_ordered else None)
        eff_base_labels = base_phase_set if base_phase_set else ({str(base_phase_lbl)} if base_phase_lbl is not None else set())
        use_mean_rate = False
        if (
            "firing_rate_hz_mean" in dose_only.columns
            and eff_base_labels
            and "firing_rate_hz" in dose_only.columns
        ):
            base_rows_d = dose_only.loc[dose_only["analysis_label"].astype(str).isin(eff_base_labels)]
            med_b = pd.to_numeric(base_rows_d["firing_rate_hz"], errors="coerce").median()
            mean_b = pd.to_numeric(base_rows_d["firing_rate_hz_mean"], errors="coerce").median()
            if (not np.isfinite(med_b) or float(med_b) <= 0.05) and np.isfinite(mean_b) and float(mean_b) > 0.05:
                use_mean_rate = True
        if use_mean_rate and eff_base_labels:
            key_cols_b = ["inference_unit_id"] + [
                c for c in ("group", "treatment_arm") if c in dose_only.columns
            ]
            base_m = (
                dose_only.loc[dose_only["analysis_label"].astype(str).isin(eff_base_labels), [*key_cols_b, "firing_rate_hz_mean"]]
                .groupby(key_cols_b, sort=False, observed=True)["firing_rate_hz_mean"]
                .mean()
                .rename("_r_base_mean")
                .reset_index()
            )
            dose_only = dose_only.merge(base_m, on=key_cols_b, how="left")
            r_cur = pd.to_numeric(dose_only["firing_rate_hz_mean"], errors="coerce")
            r_base = pd.to_numeric(dose_only["_r_base_mean"], errors="coerce")
            dose_only["_y"] = np.where(r_base.notna() & (r_base > 1e-6), (r_cur - r_base) / r_base, np.nan)
        elif {"firing_rate_hz", "firing_rate_hz_baseline"} <= set(dose_only.columns):
            r_cur = pd.to_numeric(dose_only["firing_rate_hz"], errors="coerce")
            r_base = pd.to_numeric(dose_only["firing_rate_hz_baseline"], errors="coerce")
            dose_only["_y"] = np.where(r_base.notna() & (r_base > 1e-6), (r_cur - r_base) / r_base, np.nan)
        else:
            log2_y = pd.to_numeric(dose_only["firing_rate_hz_log2fc_vs_baseline"], errors="coerce")
            dose_only["_y"] = np.power(2.0, log2_y) - 1.0
        pos_dose = dose_only.loc[(dose_only["_conc"] > 0) & dose_only["_y"].notna()]
        hill_strata_cols = [c for c in ("group", "treatment_arm") if c in pos_dose.columns and pos_dose[c].astype(str).nunique() > 1]
        hill_groups = (
            list(pos_dose.groupby(hill_strata_cols, sort=True, observed=True))
            if hill_strata_cols
            else [(("all",), pos_dose)]
        )
        for skey, sgrp in hill_groups:
            skey_t = skey if isinstance(skey, tuple) else (skey,)
            stratum_label = (
                ";".join(f"{c}={v}" for c, v in zip(hill_strata_cols, skey_t, strict=True))
                if hill_strata_cols
                else "all"
            )
            med_by_conc = sgrp.groupby("_conc", observed=True)["_y"].median().sort_index()
            n_subj_stratum = int(sgrp["inference_unit_id"].nunique())
            fit_ec50: float | None = None
            fit_r2: float | None = None
            fit_r2_obs: float | None = None
            fit_hill_n: float | None = None
            fit_ec50_log10_se: float | None = None
            hill_fit_status = "insufficient_doses_or_subjects"
            boundary_hit = False
            if len(med_by_conc) >= 3 and len(sgrp) >= 4 and n_subj_stratum >= 2:
                try:
                    from scipy.optimize import curve_fit

                    lx_obs = np.log10(sgrp["_conc"].to_numpy(float))
                    yy_obs = sgrp["_y"].to_numpy(float)
                    lx_med = np.log10(med_by_conc.index.to_numpy(float))
                    yy_med = med_by_conc.to_numpy(float)

                    def _hill_3pl(log_c: np.ndarray, top: float, log_ec50: float, hill_n: float) -> np.ndarray:
                        return top / (1.0 + 10.0 ** ((log_ec50 - log_c) * hill_n))

                    idx_peak = int(np.argmax(np.abs(yy_med)))
                    top_init = float(yy_med[idx_peak]) if abs(float(yy_med[idx_peak])) > 1e-6 else -0.5
                    top_init = max(-1.0, top_init)
                    lo_ec50 = float(lx_med.min()) - 1.0
                    hi_ec50 = float(lx_med.max()) + 1.0
                    p0 = [top_init, float(np.median(lx_med)), 1.0]
                    bounds = ([-1.05, lo_ec50, 0.2], [np.inf, hi_ec50, 5.0])
                    # Fit on subject-level observations (df = N*K - 3) rather than collapsed 4-point medians.
                    popt, pcov = curve_fit(_hill_3pl, lx_obs, yy_obs, p0=p0, bounds=bounds, maxfev=5000)
                    pred_obs = _hill_3pl(lx_obs, *popt)
                    ss_tot_obs = float(np.sum((yy_obs - np.mean(yy_obs)) ** 2))
                    r2_obs = 1.0 - float(np.sum((yy_obs - pred_obs) ** 2)) / ss_tot_obs if ss_tot_obs > 0 else float("nan")
                    pred_med = _hill_3pl(lx_med, *popt)
                    ss_tot_med = float(np.sum((yy_med - np.mean(yy_med)) ** 2))
                    r2_med = 1.0 - float(np.sum((yy_med - pred_med) ** 2)) / ss_tot_med if ss_tot_med > 0 else float("nan")
                    boundary_hit = bool(
                        abs(float(popt[1]) - lo_ec50) <= 1e-3
                        or abs(float(popt[1]) - hi_ec50) <= 1e-3
                        or abs(float(popt[2]) - 0.2) <= 1e-3
                        or abs(float(popt[2]) - 5.0) <= 1e-3
                        or abs(float(popt[0]) - (-1.05)) <= 1e-3
                    )
                    if np.isfinite(r2_med) and r2_med >= 0.5 and not boundary_hit:
                        fit_ec50 = float(10.0 ** popt[1])
                        fit_r2 = float(r2_med)
                        fit_r2_obs = float(r2_obs) if np.isfinite(r2_obs) else None
                        fit_hill_n = float(popt[2])
                        if n_subj_stratum >= minimum_n_for_test:
                            hill_fit_status = "fitted_subject_level"
                            if pcov is not None and pcov.shape == (3, 3) and np.isfinite(pcov[1, 1]) and pcov[1, 1] >= 0:
                                fit_ec50_log10_se = float(np.sqrt(pcov[1, 1]))
                        else:
                            hill_fit_status = "descriptive_underpowered"
                            fit_ec50_log10_se = None
                    else:
                        hill_fit_status = "boundary_or_low_r2"
                except (RuntimeError, ValueError, TypeError, FloatingPointError):
                    fit_ec50 = None
                    fit_r2 = None
                    fit_r2_obs = None
                    fit_hill_n = None
                    fit_ec50_log10_se = None
                    hill_fit_status = "fit_failed"
            strata_hill_fits.append(
                {
                    **dict(zip(hill_strata_cols, [str(v) for v in skey_t])),
                    "stratum_label": stratum_label,
                    "n_subjects": n_subj_stratum,
                    "n_positive_concentrations": int(len(med_by_conc)),
                    "n_subject_dose_obs": int(len(sgrp)),
                    "hill_model": "3pl_subject_level_baseline_anchored_linear_relative",
                    "hill_fit_status": hill_fit_status,
                    "rate_basis": "firing_rate_hz_mean" if use_mean_rate else "firing_rate_hz",
                    "hill_ec50_nM": fit_ec50,
                    "ec50_log10_se": fit_ec50_log10_se,
                    "hill_n": fit_hill_n,
                    "hill_r2": fit_r2,
                    "hill_r2_subject_obs": fit_r2_obs,
                    "hill_boundary_hit": boundary_hit,
                }
            )
            is_vehicle_stratum = "treatment_arm=Vehicle" in stratum_label or "treatment_arm=vehicle" in stratum_label.lower()
            if fit_ec50 is not None and (
                ec50_nM is None or (hill_primary_stratum is not None and "treatment_arm=vehicle" in hill_primary_stratum.lower() and not is_vehicle_stratum)
            ):
                ec50_nM = fit_ec50
                hill_r2 = fit_r2
                hill_primary_stratum = stratum_label

    if strata_hill_fits:
        _write_pair(out_dir, "strata_hill_fits", pd.DataFrame(strata_hill_fits))
    _write_pair(out_dir, "unit_dose_features", unit_df)
    _write_pair(out_dir, "subject_dose_summary", subj_df)
    _write_pair(
        out_dir,
        "dose_vs_baseline_statistics",
        stats_df if len(stats_df.columns) > 0 else pd.DataFrame(columns=_EMPTY_CONTRAST_COLS),
    )
    _write_pair(
        out_dir,
        "subject_monotonic_trend",
        trend_df if len(trend_df.columns) > 0 else pd.DataFrame(columns=_EMPTY_TREND_COLS),
    )
    _write_pair(
        out_dir,
        "baseline_stationarity_audit",
        pd.DataFrame(stat_rows) if stat_rows else pd.DataFrame(columns=_EMPTY_STATIONARITY_COLS),
    )

    figs = _save_trajectory_svg(
        out_dir,
        "dose_response_curve",
        subj_df,
        x_col="analysis_label",
        y_col="firing_rate_hz_log2fc_vs_baseline",
        title="Cumulative Dose-Response Curve",
        y_label="Firing Rate log2FC vs Baseline",
        x_order=phases_ordered,
    )
    return {
        "recipe": "dose-response",
        "inference_unit_type": engine.inference_unit_type,
        "n_inference_units": int(subj_df["inference_unit_id"].nunique()),
        "stratified_by": strat_cols,
        "median_spearman_rho": float(trend_df["spearman_dose_rho"].median()) if not trend_df.empty else None,
        "monotonicity_n_subjects": int(len(finite_rhos)),
        "monotonicity_p_value": mono_p if np.isfinite(mono_p) else None,
        "monotonicity_test_status": mono_status,
        "hill_ec50_nM": ec50_nM,
        "hill_r2": hill_r2,
        "hill_primary_stratum": hill_primary_stratum,
        "strata_hill_fits": strata_hill_fits,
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
    valid_submodes = ("auto", "pulse_evoked", "chemical_challenge")
    if mode not in valid_submodes:
        raise ValueError(
            f"Unknown blocker-challenge submode {submode!r}; choose from {valid_submodes}"
        )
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
                bundle.unit_spike_trains(rid, clean_only=True),
                pulses,
                bundle.events,
                entity_channels=bundle.unit_channel_map(rid) or None,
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
        strat_cols = [
            c
            for c in ("group", "treatment_arm")
            if c in subj_df.columns and subj_df[c].astype(str).nunique() > 1
        ]
        ev_pe_all = _events_with_phase(bundle.events)
        ev_roles_pe = ev_pe_all.assign(
            _role=ev_pe_all["role"].astype(str).str.strip().str.lower()
            if "role" in ev_pe_all.columns
            else "",
            _phase_l=ev_pe_all["phase"].astype(str).str.strip().str.lower(),
        )
        base_pe_phases = set(
            ev_pe_all.loc[
                ev_roles_pe["_role"].eq("baseline") | ev_roles_pe["_phase_l"].str.startswith("baseline"),
                "phase",
            ].astype(str)
        )
        viab_pe_phases = set(
            ev_pe_all.loc[
                ev_roles_pe["_role"].eq("viability_positive_control")
                | ev_roles_pe["_phase_l"].str.startswith("viability"),
                "phase",
            ].astype(str)
        )
        if strat_cols:
            pe_parts: list[pd.DataFrame] = []
            for _, s_sub in subj_df.groupby(strat_cols, sort=True, observed=True):
                s_present = set(s_sub["analysis_label"].astype(str))
                s_ordered = [p for p in phases_ordered if p in s_present]
                if len(s_ordered) < 2:
                    continue
                s_base = next((p for p in s_ordered if p in base_pe_phases), s_ordered[0])
                s_contrasts = [(s_base, p) for p in s_ordered if p != s_base]
                if s_contrasts:
                    part = engine.paired_contrasts(s_sub, s_contrasts, stratify_by=strat_cols)
                    if not part.empty:
                        pe_parts.append(part)
            stats_df = (
                pd.concat(pe_parts, ignore_index=True)
                if pe_parts
                else pd.DataFrame(columns=_EMPTY_CONTRAST_COLS)
            )
        else:
            base_pe = next((p for p in phases_ordered if p in base_pe_phases), phases_ordered[0]) if phases_ordered else ""
            contrasts = [(base_pe, p) for p in phases_ordered if p != base_pe] if len(phases_ordered) >= 2 else []
            stats_df = (
                engine.paired_contrasts(subj_df, contrasts, stratify_by=None)
                if contrasts
                else pd.DataFrame(columns=_EMPTY_CONTRAST_COLS)
            )
        if not stats_df.empty:
            viab_pe_mask = (
                stats_df["reference"].astype(str).isin(viab_pe_phases)
                | stats_df["comparison"].astype(str).isin(viab_pe_phases)
            )
            stats_df = _bh_adjust_by_tier(stats_df, viability_mask=viab_pe_mask)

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
            x_order=phases_ordered,
        )
        return {
            "recipe": "blocker-challenge",
            "challenge_submode": "pulse_evoked",
            "inference_unit_type": engine.inference_unit_type,
            "n_inference_units": int(subj_df["inference_unit_id"].nunique()),
            "expected_analysis_labels": sorted(set(subj_df["analysis_label"].astype(str))),
            "stratified_by": strat_cols,
            "figures": figs,
        }

    # Sub-mode: chemical_challenge (e.g. Pretreatment Blocker + High K+ / 4-AP)
    tc_all, kin_ent_all, kin_rec_all = [], [], []
    for rid in bundle.recording_ids:
        qc = bundle.channel_qc(rid)
        good_ch = (
            tuple(qc.loc[qc["is_good"], "channel_id"].astype(str))
            if "is_good" in qc.columns
            else None
        )
        clock = ExposureClock(
            rid,
            bundle.recording_duration_s(rid),
            bad_intervals=bundle.bad_intervals(rid),
            pulses=bundle.pulses(rid),
            retained_channel_ids=good_ch,
        )
        k_ext = ChallengeKineticsExtractor(clock, bin_s=10.0)
        tc, ek, rk = k_ext.extract(
            bundle.unit_spike_trains(rid),
            bundle.events,
            entity_channels=bundle.unit_channel_map(rid) or None,
        )
        tc_all.append(tc)
        kin_ent_all.append(ek)
        kin_rec_all.append(rk)

    tc_df = pd.concat(tc_all, ignore_index=True)
    kin_ent_df = pd.concat(kin_ent_all, ignore_index=True)
    kin_rec_df = pd.concat(kin_rec_all, ignore_index=True)
    subj_df = engine.aggregate_to_inference_units(kin_rec_df, label_column="phase")

    # Statistical contrasts for chemical_challenge: paired across challenge phases AND between-arm/group contrasts
    ev_cc_all = _events_with_phase(bundle.events)
    ev_roles_cc = ev_cc_all.assign(
        _role=ev_cc_all["role"].astype(str).str.strip().str.lower()
        if "role" in ev_cc_all.columns
        else "",
        _phase_l=ev_cc_all["phase"].astype(str).str.strip().str.lower(),
    )
    viab_cc_phases = set(
        ev_cc_all.loc[
            ev_roles_cc["_role"].eq("viability_positive_control")
            | ev_roles_cc["_phase_l"].str.startswith("viability"),
            "phase",
        ].astype(str)
    )
    phase_stats_df = pd.DataFrame()
    arm_stats_df = pd.DataFrame()
    chal_phases = list(dict.fromkeys(subj_df["analysis_label"].astype(str)))
    if len(chal_phases) >= 2:
        chal_contrasts = [(chal_phases[0], p) for p in chal_phases[1:]]
        strat_cols = [
            c
            for c in ("group", "treatment_arm")
            if c in subj_df.columns and subj_df[c].astype(str).nunique() > 1
        ]
        phase_stats_df = engine.paired_contrasts(
            subj_df, chal_contrasts, stratify_by=strat_cols or None
        )
        if not phase_stats_df.empty:
            viab_ph_m = (
                phase_stats_df["reference"].astype(str).isin(viab_cc_phases)
                | phase_stats_df["comparison"].astype(str).isin(viab_cc_phases)
            )
            phase_stats_df = _bh_adjust_by_tier(phase_stats_df, viability_mask=viab_ph_m)

    compare_col = (
        "treatment_arm"
        if "treatment_arm" in subj_df.columns and subj_df["treatment_arm"].astype(str).nunique() >= 2
        else ("group" if subj_df["group"].astype(str).nunique() >= 2 else None)
    )
    if compare_col is not None:
        from ..downstream.inference import (
            _hedges_g,
            _stratified_partially_paired_permutation_p,
            _wilcoxon_two_sided_exact_ties,
        )

        levels = sorted(subj_df[compare_col].astype(str).unique())
        ref_lvl = "Vehicle" if "Vehicle" in levels else levels[0]
        stat_rows_c: list[dict[str, Any]] = []
        cand_eps = [
            ep
            for ep in (
                "mean_net_auc_spikes",
                "mean_peak_rate_hz",
                "recruited_entity_fraction",
                "depolarization_block_entity_fraction",
            )
            if ep in subj_df.columns
        ]
        strata_cols = ["analysis_label"]
        if compare_col == "treatment_arm" and "group" in subj_df.columns and subj_df["group"].astype(str).nunique() > 1:
            strata_cols.append("group")
        eff_min_n = max(4, int(minimum_n_for_test))
        for strata_keys, ph_sub in subj_df.groupby(strata_cols, sort=False, observed=True):
            if not isinstance(strata_keys, tuple):
                strata_keys = (strata_keys,)
            ph_lbl = str(strata_keys[0])
            extra_strata = (
                {"group": str(strata_keys[1])}
                if len(strata_keys) > 1
                else {}
            )
            for comp_lvl in [lvl for lvl in levels if lvl != ref_lvl]:
                ref_rows_c = ph_sub.loc[ph_sub[compare_col].astype(str) == ref_lvl]
                comp_rows_c = ph_sub.loc[ph_sub[compare_col].astype(str) == comp_lvl]
                for ep in cand_eps:
                    ref_s = (
                        ref_rows_c[["inference_unit_id", ep]]
                        .assign(_v=pd.to_numeric(ref_rows_c[ep], errors="coerce"))
                        .dropna(subset=["_v"])
                        .groupby("inference_unit_id", observed=True)["_v"]
                        .mean()
                    )
                    comp_s = (
                        comp_rows_c[["inference_unit_id", ep]]
                        .assign(_v=pd.to_numeric(comp_rows_c[ep], errors="coerce"))
                        .dropna(subset=["_v"])
                        .groupby("inference_unit_id", observed=True)["_v"]
                        .mean()
                    )
                    x = ref_s.to_numpy(float)
                    y = comp_s.to_numpy(float)
                    shared_u = sorted(set(ref_s.index.astype(str)) & set(comp_s.index.astype(str)))
                    unpaired_r = sorted(set(ref_s.index.astype(str)) - set(shared_u))
                    unpaired_c = sorted(set(comp_s.index.astype(str)) - set(shared_u))
                    n_paired_c = len(shared_u)
                    x_rep, y_rep = x, y
                    n_excl_unmatched = 0
                    if n_paired_c > 0 and not unpaired_r and not unpaired_c:
                        x_p_c = ref_s.loc[shared_u].to_numpy(float)
                        y_p_c = comp_s.loc[shared_u].to_numpy(float)
                        diffs_c = y_p_c - x_p_c
                        tol_c = 1e-12 * max(
                            float(np.max(np.abs(x_p_c))) if len(x_p_c) else 0.0,
                            float(np.max(np.abs(y_p_c))) if len(y_p_c) else 0.0,
                            1e-30,
                        )
                        n_nz_c = int(np.count_nonzero(np.abs(diffs_c) > tol_c))
                        if n_paired_c < eff_min_n:
                            p_val = np.nan
                            t_status = f"descriptive_underpowered_n<{eff_min_n}"
                        elif n_nz_c == 0:
                            p_val = 1.0
                            t_status = "tested_wilcoxon_paired_all_zero_ties"
                        elif n_nz_c < eff_min_n:
                            p_val = np.nan
                            t_status = f"descriptive_underpowered_nonzero_n<{eff_min_n}"
                        else:
                            p_val = _wilcoxon_two_sided_exact_ties(diffs_c, zero_tol=tol_c)
                            t_status = "tested_wilcoxon_paired"
                        med_diff_c = float(np.median(diffs_c))
                    elif n_paired_c > 0 and unpaired_r and unpaired_c:
                        if min(len(x), len(y)) >= eff_min_n:
                            p_val = _stratified_partially_paired_permutation_p(
                                ref_s.loc[shared_u].to_numpy(float),
                                comp_s.loc[shared_u].to_numpy(float),
                                ref_s.loc[unpaired_r].to_numpy(float),
                                comp_s.loc[unpaired_c].to_numpy(float),
                                n_perm=9999,
                                seed=engine.random_seed,
                            )
                            t_status = "tested_stratified_permutation_partially_paired"
                        else:
                            p_val = np.nan
                            t_status = f"descriptive_underpowered_n<{eff_min_n}"
                        med_diff_c = float(np.median(y) - np.median(x))
                    elif n_paired_c > 0:
                        x_rep = ref_s.loc[shared_u].to_numpy(float)
                        y_rep = comp_s.loc[shared_u].to_numpy(float)
                        n_excl_unmatched = int(len(unpaired_r) + len(unpaired_c))
                        diffs_c = y_rep - x_rep
                        tol_c = 1e-12 * max(
                            float(np.max(np.abs(x_rep))) if len(x_rep) else 0.0,
                            float(np.max(np.abs(y_rep))) if len(y_rep) else 0.0,
                            1e-30,
                        )
                        n_nz_c = int(np.count_nonzero(np.abs(diffs_c) > tol_c))
                        if n_paired_c < eff_min_n:
                            p_val = np.nan
                            t_status = f"descriptive_underpowered_n<{eff_min_n}"
                        elif n_nz_c == 0:
                            p_val = 1.0
                            t_status = "tested_wilcoxon_paired_all_zero_ties"
                        elif n_nz_c < eff_min_n:
                            p_val = np.nan
                            t_status = f"descriptive_underpowered_nonzero_n<{eff_min_n}"
                        else:
                            p_val = _wilcoxon_two_sided_exact_ties(diffs_c, zero_tol=tol_c)
                            t_status = "tested_wilcoxon_paired_unpaired_excluded"
                        med_diff_c = float(np.median(diffs_c))
                    else:
                        if len(x) >= eff_min_n and len(y) >= eff_min_n:
                            p_val = float(stats.mannwhitneyu(y, x, alternative="two-sided").pvalue)
                            t_status = "tested_mannwhitney_independent"
                        else:
                            p_val = np.nan
                            t_status = f"descriptive_underpowered_n<{eff_min_n}"
                        med_diff_c = float(np.median(y) - np.median(x)) if (len(x) and len(y)) else np.nan
                    stat_rows_c.append(
                        {
                            "phase": ph_lbl,
                            **extra_strata,
                            "factor": compare_col,
                            "reference_level": ref_lvl,
                            "comparison_level": comp_lvl,
                            "endpoint": ep,
                            "n_reference_subjects": len(x_rep),
                            "n_comparison_subjects": len(y_rep),
                            "n_paired_subjects": n_paired_c,
                            "n_excluded_unmatched": n_excl_unmatched,
                            "reference_median": float(np.median(x_rep)) if len(x_rep) else np.nan,
                            "comparison_median": float(np.median(y_rep)) if len(y_rep) else np.nan,
                            "median_difference": med_diff_c,
                            "hedges_g": _hedges_g(y_rep, x_rep) if (len(x_rep) >= 2 and len(y_rep) >= 2) else np.nan,
                            "p_value": p_val,
                            "test_status": t_status,
                        }
                    )
        arm_stats_df = pd.DataFrame(stat_rows_c)
        if not arm_stats_df.empty:
            viab_arm_m = arm_stats_df["phase"].astype(str).isin(viab_cc_phases)
            arm_stats_df = _bh_adjust_by_tier(arm_stats_df, viability_mask=viab_arm_m)

    _write_pair(out_dir, "challenge_timecourse", tc_df)
    _write_pair(out_dir, "challenge_unit_kinetics", kin_ent_df)
    _write_pair(out_dir, "challenge_subject_kinetics", subj_df)
    if not arm_stats_df.empty:
        _write_pair(out_dir, "challenge_blocker_statistics", arm_stats_df)
        if not phase_stats_df.empty:
            _write_pair(out_dir, "challenge_phase_contrasts", phase_stats_df)
    elif not phase_stats_df.empty:
        _write_pair(out_dir, "challenge_blocker_statistics", phase_stats_df)

    ch_phases_ordered = list(dict.fromkeys(kin_rec_df["phase"].astype(str))) if "phase" in kin_rec_df.columns else None
    figs = _save_trajectory_svg(
        out_dir,
        "blocker_challenge_kinetics",
        subj_df,
        x_col="analysis_label",
        y_col="mean_net_auc_spikes",
        title="Depolarizing Challenge Kinetics (Net Evoked Spikes AUC)",
        y_label="Mean Net Challenge AUC (spikes)",
        x_order=ch_phases_ordered,
    )
    return {
        "recipe": "blocker-challenge",
        "challenge_submode": "chemical_challenge",
        "inference_unit_type": engine.inference_unit_type,
        "n_inference_units": int(subj_df["inference_unit_id"].nunique()),
        "expected_analysis_labels": sorted(set(subj_df["analysis_label"].astype(str))),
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
    if unit_df.empty:
        subj_df = pd.DataFrame(columns=["inference_unit_id", "inference_unit_type", "group", "analysis_label", "firing_rate_hz"])
        _write_pair(out_dir, "cohort_unit_features", unit_df)
        _write_pair(out_dir, "cohort_subject_summary", subj_df)
        _write_pair(out_dir, "subject_semantic_stage_summary", subj_df)
        _write_pair(out_dir, "baseline_stationarity_audit", pd.DataFrame(stat_rows))
        return {
            "recipe": "cohort-compare",
            "inference_unit_type": engine.inference_unit_type,
            "n_inference_units": 0,
            "groups": sorted(bundle.recordings["group"].astype(str).unique()) if "group" in bundle.recordings.columns else [],
            "vehicle_did_executed": False,
            "vehicle_did_arms": [],
            "figures": [],
        }

    ev_cc_phase = _events_with_phase(bundle.events)
    subj_df = engine.aggregate_to_inference_units(unit_df, label_column="phase")

    # Build semantic protocol stages per recording so groups with distinct baseline display names
    # (e.g. `baseline_Sham` vs `baseline_SNI`) or arm-specific drug names (`drug_Vehicle` vs `drug_Ketamine`)
    # align cleanly on their verified protocol roles.
    anchor = BaselineAnchor.from_events(ev_cc_phase)
    base_keys = set(
        zip(
            anchor.baseline_events["recording_id"].astype(str),
            anchor.baseline_events["event_id"].astype(str),
        )
    )
    stage_rows: list[dict[str, str]] = []
    for rec_id, r_ev in ev_cc_phase.sort_values("start_s").groupby("recording_id", sort=False):
        trt_slot = 0
        wash_slot = 0
        for ev_row in r_ev.to_dict(orient="records"):
            ev_id = str(ev_row["event_id"])
            role = str(ev_row.get("role") or "").strip().lower()
            phase = str(ev_row.get("phase") or ev_row.get("condition") or "")
            low_p = phase.lower()
            if (str(rec_id), ev_id) in base_keys:
                sem = "baseline"
            elif _is_settle_phase_or_role(role, phase):
                sem = "settle"
            elif role in {"washout", "recovery"} or low_p.startswith(("washout", "recovery")):
                wash_slot += 1
                sem = "washout" if wash_slot == 1 else f"washout_{wash_slot}"
            elif role in {"viability_positive_control", "challenge_depolarizing"} or low_p.startswith(
                ("viability", "high_k", "high-k", "kcl")
            ):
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
    _write_pair(
        out_dir,
        "baseline_stationarity_audit",
        pd.DataFrame(stat_rows) if stat_rows else pd.DataFrame(columns=_EMPTY_STATIONARITY_COLS),
    )

    # Between-group baseline Mann-Whitney comparisons anchored by verified baseline role across ALL groups.
    # Collapse split-animal arm rows to 1 row per (inference_unit_id, group) to prevent pseudoreplication.
    base_sub_raw = stage_subj_df.loc[stage_subj_df["analysis_label"] == "baseline"]
    base_eps = [ep for ep in ("firing_rate_hz", "burst_rate_per_min", "isi_cv", "cv2", "active_entity_fraction") if ep in base_sub_raw.columns]
    if not base_sub_raw.empty and base_eps:
        base_sub = (
            base_sub_raw.groupby(["inference_unit_id", "group"], sort=False, observed=True)[base_eps]
            .mean()
            .reset_index()
        )
    else:
        base_sub = base_sub_raw.drop_duplicates(subset=["inference_unit_id", "group"]).copy()
    groups = sorted(base_sub["group"].astype(str).unique())
    if healthy_group is not None and str(healthy_group) not in groups:
        raise ValueError(
            f"Requested healthy_group={healthy_group!r} not found in cohort baseline; available groups: {groups}"
        )
    if disease_group is not None and str(disease_group) not in groups:
        raise ValueError(
            f"Requested disease_group={disease_group!r} not found in cohort baseline; available groups: {groups}"
        )

    eff_min_n = max(4, int(minimum_n_for_test))
    healthy_priority = ("sham", "wt", "wildtype", "healthy", "control", "ctrl", "naive", "veh", "vehicle")
    resolved_healthy_group: str | None = str(healthy_group) if healthy_group in groups else None
    if resolved_healthy_group is None and groups:
        for tok in healthy_priority:
            hits = [g for g in groups if g.strip().lower() == tok or g.strip().lower().startswith(f"{tok}_")]
            if hits:
                resolved_healthy_group = hits[0]
                break
        if resolved_healthy_group is None:
            resolved_healthy_group = groups[0]

    between_rows: list[dict[str, Any]] = []
    if len(groups) >= 2 and resolved_healthy_group is not None:
        from ..downstream.inference import (
            _stratified_partially_paired_permutation_p,
            _wilcoxon_two_sided_exact_ties,
        )

        g_ref = resolved_healthy_group
        base_grp_str = base_sub["group"].astype(str)
        for g_comp in [g for g in groups if g != g_ref]:
            ref_tbl = base_sub.loc[base_grp_str == g_ref]
            comp_tbl = base_sub.loc[base_grp_str == g_comp]
            for ep in ("firing_rate_hz", "burst_rate_per_min", "isi_cv", "cv2", "active_entity_fraction"):
                if ep not in base_sub.columns:
                    continue
                ref_s = (
                    ref_tbl.assign(_v=pd.to_numeric(ref_tbl[ep], errors="coerce"))
                    .dropna(subset=["_v"])
                    .set_index(ref_tbl.loc[pd.to_numeric(ref_tbl[ep], errors="coerce").notna(), "inference_unit_id"].astype(str))["_v"]
                )
                comp_s = (
                    comp_tbl.assign(_v=pd.to_numeric(comp_tbl[ep], errors="coerce"))
                    .dropna(subset=["_v"])
                    .set_index(comp_tbl.loc[pd.to_numeric(comp_tbl[ep], errors="coerce").notna(), "inference_unit_id"].astype(str))["_v"]
                )
                from ..downstream.inference import _hodges_lehmann

                x = ref_s.to_numpy(float)
                y = comp_s.to_numpy(float)
                x_rep, y_rep = x, y
                n_excl_unmatched = 0
                shared_u = sorted(set(ref_s.index) & set(comp_s.index))
                unp_ref_u = sorted(set(ref_s.index) - set(comp_s.index))
                unp_comp_u = sorted(set(comp_s.index) - set(ref_s.index))
                use_paired_summary = False
                if len(shared_u) > 0:
                    x_p = ref_s.loc[shared_u].to_numpy(float)
                    y_p = comp_s.loc[shared_u].to_numpy(float)
                    diffs_p = y_p - x_p
                    scale_p = max(
                        float(np.max(np.abs(x_p))) if len(x_p) else 0.0,
                        float(np.max(np.abs(y_p))) if len(y_p) else 0.0,
                        1e-30,
                    )
                    tol_p = 1e-12 * scale_p
                    n_nz_p = int(np.count_nonzero(np.abs(diffs_p) > tol_p))
                    if len(unp_ref_u) == 0 and len(unp_comp_u) == 0:
                        use_paired_summary = True
                        x_rep, y_rep = x_p, y_p
                        if len(shared_u) < eff_min_n:
                            pval = np.nan
                            t_status = f"descriptive_underpowered_n<{eff_min_n}"
                        elif n_nz_p == 0:
                            pval = 1.0
                            t_status = "tested_wilcoxon_paired_all_zero_ties"
                        elif n_nz_p < eff_min_n:
                            pval = np.nan
                            t_status = f"descriptive_underpowered_nonzero_n<{eff_min_n}"
                        else:
                            pval = _wilcoxon_two_sided_exact_ties(diffs_p, zero_tol=tol_p)
                            t_status = "tested_wilcoxon_paired"
                    elif len(unp_ref_u) > 0 and len(unp_comp_u) > 0:
                        if len(x) >= eff_min_n and len(y) >= eff_min_n:
                            pval = _stratified_partially_paired_permutation_p(
                                x_p,
                                y_p,
                                ref_s.loc[unp_ref_u].to_numpy(float),
                                comp_s.loc[unp_comp_u].to_numpy(float),
                                seed=engine.random_seed,
                            )
                            t_status = "tested_stratified_permutation_partially_paired"
                        else:
                            pval = np.nan
                            t_status = f"descriptive_underpowered_n<{eff_min_n}"
                    else:
                        use_paired_summary = True
                        x_rep, y_rep = x_p, y_p
                        n_excl_unmatched = int(len(unp_ref_u) + len(unp_comp_u))
                        if len(shared_u) < eff_min_n:
                            pval = np.nan
                            t_status = f"descriptive_underpowered_n<{eff_min_n}"
                        elif n_nz_p == 0:
                            pval = 1.0
                            t_status = "tested_wilcoxon_paired_all_zero_ties"
                        elif n_nz_p < eff_min_n:
                            pval = np.nan
                            t_status = f"descriptive_underpowered_nonzero_n<{eff_min_n}"
                        else:
                            pval = _wilcoxon_two_sided_exact_ties(diffs_p, zero_tol=tol_p)
                            t_status = "tested_wilcoxon_paired_unpaired_excluded"
                elif len(x) >= eff_min_n and len(y) >= eff_min_n:
                    pval = float(stats.mannwhitneyu(y, x, alternative="two-sided").pvalue)
                    t_status = "tested_mannwhitney_independent"
                else:
                    pval = np.nan
                    t_status = f"descriptive_underpowered_n<{eff_min_n}"
                hl_diff = (
                    _hodges_lehmann(diffs_p)
                    if use_paired_summary
                    else (float(np.median(y_rep[:, None] - x_rep[None, :])) if (len(x_rep) and len(y_rep)) else np.nan)
                )
                med_diff_out = (
                    float(np.median(diffs_p))
                    if use_paired_summary
                    else (float(np.median(y_rep) - np.median(x_rep)) if (len(x_rep) and len(y_rep)) else np.nan)
                )
                between_rows.append(
                    {
                        "phase": "baseline",
                        "reference_group": g_ref,
                        "comparison_group": g_comp,
                        "endpoint": ep,
                        "n_reference_subjects": len(x_rep),
                        "n_comparison_subjects": len(y_rep),
                        "n_paired_subjects": len(shared_u),
                        "n_excluded_unmatched": n_excl_unmatched,
                        "reference_median": float(np.median(x_rep)) if len(x_rep) else np.nan,
                        "comparison_median": float(np.median(y_rep)) if len(y_rep) else np.nan,
                        "median_difference": med_diff_out,
                        "hodges_lehmann_difference": hl_diff,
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
                    arm_pair_sub = grp_sub.loc[
                        grp_sub["treatment_arm"].astype(str).isin({str(vehicle_arm), str(t_arm)})
                    ]
                    pair_pre_u = set(
                        arm_pair_sub.loc[
                            arm_pair_sub["analysis_label"].astype(str) == "baseline", "inference_unit_id"
                        ].astype(str)
                    )
                    pair_post_u = set(
                        arm_pair_sub.loc[
                            arm_pair_sub["analysis_label"].astype(str) == post_stage, "inference_unit_id"
                        ].astype(str)
                    )
                    if not (pair_pre_u & pair_post_u):
                        continue
                    did_tbl = engine.difference_in_differences(
                        grp_sub,
                        pre_label="baseline",
                        post_label=post_stage,
                        vehicle_arm=vehicle_arm,
                        treatment_arm=t_arm,
                        endpoints=(
                            "firing_rate_hz",
                            "firing_rate_hz_log2fc_vs_baseline",
                            "burst_rate_per_min",
                            "active_entity_fraction",
                        ),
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
            did_all = _bh_adjust_by_tier(pd.concat(did_parts, ignore_index=True))
            _write_pair(out_dir, "vehicle_did_statistics", did_all)
            did_executed = bool(
                ((did_all["n_vehicle_subjects"] > 0) & (did_all["n_treatment_subjects"] > 0)).any()
            )

    cohort_phases_ordered = list(dict.fromkeys(ev_cc_phase.sort_values("start_s")["phase"].astype(str)))
    figs = _save_trajectory_svg(
        out_dir,
        "cohort_comparison_summary",
        subj_df,
        x_col="analysis_label",
        y_col="firing_rate_hz",
        title="Cohort Subject-Level Firing Rate Summary",
        y_label="Subject Median Firing Rate (Hz)",
        x_order=cohort_phases_ordered,
    )
    return {
        "recipe": "cohort-compare",
        "inference_unit_type": engine.inference_unit_type,
        "n_inference_units": int(subj_df["inference_unit_id"].nunique()),
        "expected_table_analysis_labels": {
            "subject_semantic_stage_summary": sorted(set(stage_subj_df["analysis_label"].astype(str)))
        },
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
    detrend: bool = False,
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
    raw_out = (
        Path(output_dir)
        if output_dir is not None
        else (bundle.derivatives / "recipes" / key)
    )
    out = _validate_safe_recipe_output_dir(raw_out, bundle.derivatives)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Build the ENTIRE new recipe directory (tables, figures, summary, run_manifest) inside a
    # sibling staging directory first, then swap it atomically into `out` with automatic rollback
    # so neither validation failures nor mid-commit I/O errors can ever destroy existing results.
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{out.name}.staging_", dir=str(out.parent)))
    try:
        if key == "washin-washout":
            summary = _run_washin_washout(
                bundle,
                stage_dir,
                detrend=detrend,
                vehicle_arm=vehicle_arm,
                minimum_n_for_test=minimum_n_for_test,
            )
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
        summary_clean = _sanitize_json_value(summary)
        (stage_dir / "recipe_summary.json").write_text(
            json.dumps(summary_clean, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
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
                "treatment_arm": treatment_arm,
                "healthy_group": healthy_group,
                "disease_group": disease_group,
                "minimum_n_for_test": minimum_n_for_test,
            },
            extra=summary_clean,
        )
        _commit_staged_directory(stage_dir, out)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
    return summary_clean
