"""Unified Cohort Comparison Engine: one locked statistical & visual contract across all groups.

Eliminates inconsistent ad-hoc cross-group comparisons by freezing a single
``ComparisonSpec`` (`comparison_methodology_lock.json`) across every group,
treatment arm, phase, endpoint, table, and multi-panel publication figure:

1. Identical unit filter (`quality_tiers`, `exclude_duplicate_candidates`);
2. Identical unit-to-subject reducer (`entity_reducer`: `"median"` or `"mean"`);
3. Identical baseline normalization (`baseline_transform`: `"log2fc"`, `"delta"`, or `"raw"`)
   and rundown detrending (`detrend_method`);
4. Cohort-wide uniform statistical test family (never switching test families across
   different group pairs inside the same contrast table), plus Kruskal-Wallis omnibus
   when >= 3 independent strata exist and single-family Benjamini-Hochberg FDR;
5. Identical Okabe-Ito color mapping locked across every generated figure.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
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

from ..core.bundle import bundle_lock_path, load_canonical_bundle
from ..network import compute_sttc_edges, detect_network_bursts, summarize_network
from ..provenance import full_sha256, write_run_manifest
from .baseline import BaselineAnchor, detrend_rundown
from .exposure import ExposureClock
from .inference import (
    SubjectInferenceEngine,
    _hedges_g,
    _hodges_lehmann,
    _wilcoxon_two_sided_exact_ties,
    bh_adjust,
)
from .plotting import (
    build_cohort_palette,
    plot_paired_trajectory_and_shift_panel,
    plot_unified_group_comparison_grid,
    resolve_stratum_column,
)
from .validator import validate_custom_analysis_dir


@dataclass(frozen=True)
class ComparisonSpec:
    """Frozen methodology specification applied uniformly to every group/arm comparison."""

    quality_tiers: tuple[str, ...] = ("SUA_strict", "SUA_lenient")
    exclude_duplicate_candidates: bool = True
    entity_reducer: str = "median"  # "median" | "mean"
    baseline_transform: str = "log2fc"  # "log2fc" | "delta" | "raw"
    detrend_method: str = "none"  # "none" | "baseline_washout_linear" | "vehicle_cohort_curve"
    arm_column: str = "treatment_arm"
    vehicle_arm: str = "Vehicle"
    between_group_policy: str = "uniform_auto"  # "uniform_auto" | "independent_mannwhitney" | "paired_wilcoxon"
    minimum_n_for_test: int = 6

    def validate(self) -> None:
        if self.entity_reducer not in {"median", "mean"}:
            raise ValueError(f"entity_reducer must be 'median' or 'mean', got {self.entity_reducer!r}")
        if self.baseline_transform not in {"log2fc", "delta", "raw"}:
            raise ValueError(
                f"baseline_transform must be 'log2fc', 'delta', or 'raw', got {self.baseline_transform!r}"
            )
        if self.detrend_method not in {"none", "baseline_washout_linear", "vehicle_cohort_curve"}:
            raise ValueError(f"Unsupported detrend_method={self.detrend_method!r}")
        if self.between_group_policy not in {"uniform_auto", "independent_mannwhitney", "paired_wilcoxon"}:
            raise ValueError(f"Unsupported between_group_policy={self.between_group_policy!r}")
        if int(self.minimum_n_for_test) < 4:
            raise ValueError(
                f"minimum_n_for_test must be >= 4 (scientific floor for exact nonparametric tests), got {self.minimum_n_for_test}"
            )


def _write_pair(out_dir: Path, stem: str, df: pd.DataFrame) -> None:
    df.to_parquet(out_dir / f"{stem}.parquet", index=False)
    df.to_csv(out_dir / f"{stem}.csv", index=False)


def _validate_safe_output_dir(raw_out: str | Path, derivatives_dir: Path) -> Path:
    raw = Path(raw_out).expanduser()
    tmp_root = Path(tempfile.gettempdir())
    home_root = Path.home()
    cwd_root = Path.cwd()
    base_anc = {Path("/"), Path("/tmp"), Path("/var"), tmp_root, *tmp_root.parents, home_root, *home_root.parents, cwd_root, *cwd_root.parents}
    for comp in (raw, *raw.parents):
        if comp in base_anc:
            continue
        if comp.is_symlink():
            raise ValueError(f"Refusing to write unified comparison outputs through symlink: {comp}")
    out = raw.resolve()
    deriv = Path(derivatives_dir).expanduser().resolve()
    if out.exists() and not out.is_dir():
        raise ValueError(f"Output path exists and is not a directory: {out}")
    if (
        out == out.parent
        or home_root.resolve().is_relative_to(out)
        or cwd_root.resolve().is_relative_to(out)
        or tmp_root.resolve().is_relative_to(out)
        or deriv.is_relative_to(out)
        or out == deriv
        or any(out.is_relative_to(deriv / sub) for sub in ("metadata", "recordings", "group", "validation"))
    ):
        raise ValueError(f"Refusing to write unified comparison outputs to unsafe directory: {out}")
    return out


def _commit_staged_dir(stage_dir: Path, out: Path) -> None:
    if not out.exists():
        shutil.move(str(stage_dir), str(out))
        return
    backup = out.parent / f".{out.name}.backup_{uuid.uuid4().hex[:10]}"
    shutil.move(str(out), str(backup))
    try:
        shutil.move(str(stage_dir), str(out))
    except BaseException:
        if out.exists() and backup.exists():
            shutil.rmtree(out, ignore_errors=True)
        if backup.exists():
            try:
                os.rename(backup, out)
            except OSError:
                shutil.move(str(backup), str(out))
        raise
    shutil.rmtree(backup, ignore_errors=True)


def _events_with_phase(events: pd.DataFrame) -> pd.DataFrame:
    out = events.copy()
    if "phase" not in out.columns:
        out["phase"] = out["condition"].astype(str)
    else:
        miss = out["phase"].isna() | (out["phase"].astype(str).str.strip() == "")
        if miss.any() and "condition" in out.columns:
            out.loc[miss, "phase"] = out.loc[miss, "condition"].astype(str)
    return out


def network_spike_trains(bundle, rid, trains, quality_tiers, *, exclude_duplicates=True):
    """Apply the pairwise-network eligibility policy independently of rate analysis."""
    if not exclude_duplicates:
        return trains
    cu = bundle.curated_units(rid, quality_tiers=quality_tiers)
    if "duplicate_candidate_exclude" not in cu:
        return trains
    excluded = set(cu.loc[cu["duplicate_candidate_exclude"].fillna(False).astype(bool), "unit_id"].astype(str))
    return {uid: values for uid, values in trains.items() if str(uid) not in excluded}


def comparison_network_config(n_nodes: int) -> dict[str, Any]:
    """Settings shared by comparison, atlas and their reproducibility records."""
    return {
        "sttc_dt_s": 0.02,
        "sttc_min_spikes": 5,
        "sttc_min_spikes_per_event": 5,
        "sttc_min_spikes_total": 5,
        "sttc_node_scope": "recording",
        "max_pairs": max(200_000, n_nodes * max(0, n_nodes - 1) // 2 + 1),
        "bin_s": 0.05,
        "burst_threshold_mad": 3.5,
        "burst_min_duration_s": 0.10,
        "burst_merge_gap_s": 0.15,
        "burst_min_participants": max(2, min(3, n_nodes)),
        "burst_threshold_scope": "recording",
    }


def network_method_note() -> str:
    cfg = comparison_network_config(3)
    return (
        f"Network metrics use STTC ±{cfg['sttc_dt_s'] * 1000:g} ms with at least "
        f"{cfg['sttc_min_spikes_per_event']} spikes per event per unit. "
        f"Bursts use {cfg['bin_s'] * 1000:g} ms bins, a {cfg['burst_threshold_mad']:g} MAD multiplier, "
        f"a {cfg['burst_merge_gap_s'] * 1000:g} ms merge gap and a minimum duration of "
        f"{cfg['burst_min_duration_s'] * 1000:g} ms. Partial trailing bins are excluded. "
        "The upstream network stage may use different settings."
    )


def recording_network_summary(
    rec_id: str,
    trains: dict[str, np.ndarray],
    rec_events: pd.DataFrame,
    bad_intervals: pd.DataFrame | None,
    pulses: pd.DataFrame | None,
    duration_s: float,
    unit_channels: dict[str, str] | None,
    *,
    edge_tables: list[pd.DataFrame] | None = None,
) -> pd.DataFrame:
    keep = ["recording_id", "event_id", "mean_sttc", "network_bursts_per_min"]
    ev_keys = rec_events[["recording_id", "event_id"]].drop_duplicates().copy()
    ev_keys["recording_id"] = ev_keys["recording_id"].astype(str)
    ev_keys["event_id"] = ev_keys["event_id"].astype(str)

    valid_ev = rec_events.copy()
    valid_ev["start_s"] = pd.to_numeric(valid_ev["start_s"], errors="coerce").clip(lower=0.0, upper=float(duration_s))
    valid_ev["stop_s"] = pd.to_numeric(valid_ev["stop_s"], errors="coerce").clip(lower=0.0, upper=float(duration_s))
    valid_ev = valid_ev.loc[valid_ev["stop_s"] > valid_ev["start_s"]].copy()
    if valid_ev.empty or len(trains) < 2:
        out = ev_keys.copy()
        out["mean_sttc"] = np.nan
        out["network_bursts_per_min"] = np.nan
        return out[keep]

    sp_parts = [
        pd.DataFrame({"recording_id": str(rec_id), "unit_id": str(uid), "time_s": np.asarray(ts, dtype=float)})
        for uid, ts in trains.items()
        if len(ts) > 0
    ]
    spikes_df = (
        pd.concat(sp_parts, ignore_index=True)
        if sp_parts
        else pd.DataFrame(columns=["recording_id", "unit_id", "time_s"])
    )
    cfg = comparison_network_config(len(trains))
    edges = compute_sttc_edges(
        spikes_df,
        valid_ev,
        cfg,
        node_column="unit_id",
        bad_intervals=bad_intervals,
        pulses=pulses,
        unit_channels=unit_channels,
    )
    if edge_tables is not None:
        edge_tables.append(edges)
    bursts = detect_network_bursts(
        spikes_df,
        valid_ev,
        cfg,
        node_column="unit_id",
        bad_intervals=bad_intervals,
        pulses=pulses,
    )
    summary_df, _ = summarize_network(
        edges,
        bursts,
        descriptive_threshold=0.2,
        events=valid_ev,
        bad_intervals=bad_intervals,
        pulses=pulses,
    )
    for col in keep:
        if col not in summary_df.columns:
            summary_df[col] = np.nan
    summary_df["recording_id"] = summary_df["recording_id"].astype(str)
    summary_df["event_id"] = summary_df["event_id"].astype(str)
    merged = ev_keys.merge(summary_df[keep], on=["recording_id", "event_id"], how="left")
    return merged[keep]


def _bh_adjust_family(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    if out.empty or "p_value" not in out.columns:
        return out
    sec_sfx = (
        "_log2fc_vs_baseline",
        "_delta_vs_baseline",
        "_detrended_log2fc",
        "_vehicle_adjusted_log2fc",
    )
    out["endpoint_tier"] = [
        "secondary_transform" if str(ep).endswith(sec_sfx) else "primary"
        for ep in out["endpoint"].astype(str)
    ]
    out["fdr_q_value"] = np.nan
    by_cols = [c for c in group_cols if c in out.columns] + ["endpoint_tier"]
    by_key: str | list[str] = by_cols[0] if len(by_cols) == 1 else by_cols
    for idx in out.groupby(by_key, sort=False, observed=True).groups.values():
        out.loc[idx, "fdr_q_value"] = bh_adjust(pd.to_numeric(out.loc[idx, "p_value"], errors="coerce"))
    return out


def _resolve_uniform_between_policy(
    subj_df: pd.DataFrame,
    stratum_col: str,
    strata: list[str],
    requested: str,
) -> str:
    """Resolve ONE uniform between-stratum test family across the entire cohort."""
    if requested == "independent_mannwhitney":
        return "uniform_independent_mannwhitney"
    if requested == "paired_wilcoxon":
        return "uniform_paired_wilcoxon"

    # uniform_auto: use paired_wilcoxon ONLY if every stratum shares the exact same biological subject set
    if len(strata) >= 2:
        subj_sets = [
            set(subj_df.loc[subj_df[stratum_col].astype(str) == s, "inference_unit_id"].astype(str))
            for s in strata
        ]
        if all(s_set and s_set == subj_sets[0] for s_set in subj_sets[1:]):
            return "uniform_paired_wilcoxon"
    return "uniform_independent_mannwhitney"


def run_unified_cohort_comparison(
    derivatives_dir: str | Path,
    output_dir: str | Path,
    *,
    spec: ComparisonSpec | None = None,
) -> dict[str, Any]:
    """Run a single-contract, methodology-locked comparison across all groups, arms, and phases."""
    cfg = spec if spec is not None else ComparisonSpec()
    cfg.validate()

    bundle = load_canonical_bundle(derivatives_dir, verify_hashes=True)
    out = _validate_safe_output_dir(output_dir, bundle.derivatives)
    out.parent.mkdir(parents=True, exist_ok=True)
    eff_min_n = max(4, int(cfg.minimum_n_for_test))

    ev_all = _events_with_phase(bundle.events)
    if ev_all.duplicated(["recording_id", "phase"]).any():
        raise ValueError("Repeated phase names require distinct phase labels per dose and washout.")
    phases_ordered = list(dict.fromkeys(ev_all.sort_values("start_s")["phase"].astype(str)))

    # Step 1: Measure complete rectangular unit x event features + network summary per recording
    unit_parts: list[pd.DataFrame] = []
    net_parts: list[pd.DataFrame] = []
    network_ids: dict[str, list[str]] = {}
    for rid in bundle.recording_ids:
        rec_ev = ev_all.loc[ev_all["recording_id"].astype(str) == str(rid)].copy()
        if rec_ev.empty:
            continue
        qc = bundle.channel_qc(rid)
        good_ch = (
            tuple(qc.loc[qc["is_good"].astype(bool), "channel_id"].astype(str))
            if qc is not None and not qc.empty and {"channel_id", "is_good"} <= set(qc.columns)
            else None
        )
        clock = ExposureClock(
            rid,
            bundle.recording_duration_s(rid),
            bad_intervals=bundle.bad_intervals(rid),
            pulses=bundle.pulses(rid),
            retained_channel_ids=good_ch,
        )
        trains = bundle.unit_spike_trains(rid, quality_tiers=cfg.quality_tiers, clean_only=True)
        ch_map = bundle.unit_channel_map(rid) or None
        measured = clock.measure_spike_trains(
            trains,
            rec_ev,
            entity_column="unit_id",
            window_id_column="event_id",
            entity_channels=ch_map,
        )
        if not measured.empty:
            # Attach optional waveform width for downstream inspection
            wf = bundle.waveform_features(rid)
            if wf is not None and not wf.empty and {"unit_id", "trough_to_peak_ms_upsampled"} <= set(wf.columns):
                wf_sub = wf[["unit_id", "trough_to_peak_ms_upsampled"]].drop_duplicates("unit_id").copy()
                wf_sub["unit_id"] = wf_sub["unit_id"].astype(str)
                measured = measured.merge(wf_sub, on="unit_id", how="left")
            unit_parts.append(measured)

        # Exclude duplicate candidates for pairwise STTC / network synchrony when configured
        net_trains = network_spike_trains(
            bundle, rid, trains, cfg.quality_tiers, exclude_duplicates=cfg.exclude_duplicate_candidates
        )
        network_ids[str(rid)] = sorted(map(str, net_trains))
        net_parts.append(
            recording_network_summary(
                rid,
                net_trains,
                rec_ev,
                bundle.bad_intervals(rid),
                bundle.pulses(rid),
                bundle.recording_duration_s(rid),
                ch_map,
            )
        )

    if not unit_parts:
        raise ValueError("No curated units found across any recording in the Canonical MEA Bundle.")

    unit_df = pd.concat(unit_parts, ignore_index=True)
    net_df = pd.concat(net_parts, ignore_index=True) if net_parts else pd.DataFrame()
    anchor = BaselineAnchor.from_events(ev_all)
    unit_norm = anchor.normalize_features(
        unit_df,
        value_columns=("firing_rate_hz", "burst_rate_per_min"),
        entity_column="unit_id",
        window_id_column="event_id",
    )

    detrend_applied = "none"
    if cfg.detrend_method != "none":
        try:
            unit_norm = detrend_rundown(
                unit_norm,
                anchor,
                method=cfg.detrend_method,
                value_column="firing_rate_hz",
                vehicle_arm=cfg.vehicle_arm,
                recordings_metadata=bundle.recordings,
            )
            detrend_applied = cfg.detrend_method
        except ValueError:
            detrend_applied = "none_fallback_insufficient_anchors"

    passthrough = (cfg.arm_column,) if cfg.arm_column in bundle.recordings.columns else ()
    engine = SubjectInferenceEngine(
        bundle.recordings,
        inference_unit="auto",
        minimum_n_for_test=eff_min_n,
    )
    subj_df = engine.aggregate_to_inference_units(
        unit_norm,
        label_column="phase",
        reducer=cfg.entity_reducer,
        passthrough_recording_cols=passthrough,
    )

    # Merge recording-level network synchrony uniformly into subject_df
    if not net_df.empty:
        net_with_phase = net_df.merge(
            ev_all[["recording_id", "event_id", "phase"]].drop_duplicates(),
            on=["recording_id", "event_id"],
            how="left",
        )
        net_subj = engine.aggregate_to_inference_units(
            net_with_phase,
            label_column="phase",
            reducer=cfg.entity_reducer,
            passthrough_recording_cols=passthrough,
        )
        join_keys = [
            c
            for c in ("inference_unit_id", "inference_unit_type", "group", "analysis_label", *passthrough)
            if c in subj_df.columns and c in net_subj.columns
        ]
        net_cols = [c for c in ("mean_sttc", "network_bursts_per_min") if c in net_subj.columns]
        if net_cols:
            subj_df = subj_df.merge(net_subj[[*join_keys, *net_cols]], on=join_keys, how="left")

    # Identify primary firing-rate endpoint matching locked baseline_transform + detrend_applied
    if detrend_applied == "baseline_washout_linear" and "firing_rate_hz_detrended_log2fc" in subj_df.columns:
        primary_fr_shift_col = "firing_rate_hz_detrended_log2fc"
    elif detrend_applied == "vehicle_cohort_curve" and "firing_rate_hz_vehicle_adjusted_log2fc" in subj_df.columns:
        primary_fr_shift_col = "firing_rate_hz_vehicle_adjusted_log2fc"
    elif cfg.baseline_transform == "log2fc":
        primary_fr_shift_col = "firing_rate_hz_log2fc_vs_baseline"
    elif cfg.baseline_transform == "delta":
        primary_fr_shift_col = "firing_rate_hz_delta_vs_baseline"
    else:
        primary_fr_shift_col = "firing_rate_hz"

    core_endpoints = [
        ep
        for ep in (
            "firing_rate_hz",
            primary_fr_shift_col,
            "burst_rate_per_min",
            "active_entity_fraction",
            "mean_sttc",
            "network_bursts_per_min",
        )
        if ep in subj_df.columns and pd.to_numeric(subj_df[ep], errors="coerce").notna().any()
    ]
    core_endpoints = list(dict.fromkeys(core_endpoints))

    # Step 2: Uniform within-group longitudinal paired contrasts vs baseline
    base_phases = set(anchor.baseline_events["phase"].astype(str))
    roles = ev_all.get("role", pd.Series("", index=ev_all.index)).astype(str).str.strip().str.lower()
    settle_phases = set(ev_all.loc[
        roles.isin({"settle", "settling", "equilibration", "pre_baseline_settle"})
        | ev_all["phase"].str.lower().str.startswith(("settle", "pre_baseline_settle", "equilibration")), "phase"
    ])
    strat_cols = [
        c
        for c in ("group", cfg.arm_column)
        if c in subj_df.columns and subj_df[c].astype(str).nunique() > 1
    ]
    within_parts: list[pd.DataFrame] = []
    within_groups = (
        list(subj_df.groupby(strat_cols, sort=True, observed=True))
        if strat_cols
        else [(("all",), subj_df)]
    )
    for _, s_sub in within_groups:
        present = set(s_sub["analysis_label"].astype(str))
        ordered = [p for p in phases_ordered if p in present]
        if len(ordered) < 2:
            continue
        base_lbl = next((p for p in ordered if p in base_phases), ordered[0])
        contrasts = [(base_lbl, p) for p in ordered if p != base_lbl and p not in settle_phases]
        if not contrasts:
            continue
        part = engine.paired_contrasts(
            s_sub,
            contrasts,
            endpoints=core_endpoints,
            stratify_by=strat_cols or None,
        )
        if not part.empty:
            within_parts.append(part)

    within_df = (
        _bh_adjust_family(pd.concat(within_parts, ignore_index=True), strat_cols)
        if within_parts
        else pd.DataFrame(
            columns=["reference", "comparison", "endpoint", "n_pairs", "median_delta", "p_value", "fdr_q_value", "test_status"]
        )
    )

    # Step 3: Uniform between-stratum comparisons (ONE locked test family across all pairs!)
    plot_df, stratum_col, strata = resolve_stratum_column(
        subj_df, group_col="group", arm_col=cfg.arm_column
    )
    uniform_between_family = _resolve_uniform_between_policy(
        plot_df, stratum_col, strata, cfg.between_group_policy
    )
    omnibus_family = "kruskal_wallis" if (len(strata) >= 3 and uniform_between_family == "uniform_independent_mannwhitney") else "none"

    between_rows: list[dict[str, Any]] = []
    if len(strata) >= 2:
        for ph_lbl in phases_ordered:
            ph_sub = plot_df.loc[plot_df["analysis_label"].astype(str) == ph_lbl]
            if ph_sub.empty:
                continue
            for ep in core_endpoints:
                # Omnibus Kruskal-Wallis when >= 3 independent strata
                kw_p = float("nan")
                if omnibus_family == "kruskal_wallis":
                    arrays = [
                        pd.to_numeric(ph_sub.loc[ph_sub[stratum_col] == s, ep], errors="coerce").dropna().to_numpy(float)
                        for s in strata
                    ]
                    if all(len(a) >= eff_min_n for a in arrays) and len(arrays) >= 3:
                        pooled_kw = np.concatenate(arrays)
                        if np.unique(pooled_kw).size <= 1:
                            kw_p = 1.0
                        else:
                            try:
                                kw_p = float(stats.kruskal(*arrays).pvalue)
                                if not np.isfinite(kw_p):
                                    kw_p = 1.0
                            except ValueError:
                                kw_p = 1.0

                for s_ref, s_comp in combinations(strata, 2):
                    ref_sub = ph_sub.loc[ph_sub[stratum_col] == s_ref]
                    comp_sub = ph_sub.loc[ph_sub[stratum_col] == s_comp]
                    ref_s = (
                        ref_sub.assign(_v=pd.to_numeric(ref_sub[ep], errors="coerce"))
                        .dropna(subset=["_v"])
                        .groupby("inference_unit_id", observed=True)["_v"]
                        .mean()
                    )
                    comp_s = (
                        comp_sub.assign(_v=pd.to_numeric(comp_sub[ep], errors="coerce"))
                        .dropna(subset=["_v"])
                        .groupby("inference_unit_id", observed=True)["_v"]
                        .mean()
                    )
                    x = ref_s.to_numpy(float)
                    y = comp_s.to_numpy(float)
                    if len(x) == 0 and len(y) == 0:
                        continue

                    if uniform_between_family == "uniform_paired_wilcoxon":
                        shared = sorted(set(ref_s.index) & set(comp_s.index))
                        xp = ref_s.loc[shared].to_numpy(float)
                        yp = comp_s.loc[shared].to_numpy(float)
                        diffs = yp - xp
                        med_diff = float(np.median(diffs)) if len(diffs) else float("nan")
                        hl_diff = _hodges_lehmann(diffs) if len(diffs) else float("nan")
                        scale = max(float(np.max(np.abs(xp))) if len(xp) else 0.0, float(np.max(np.abs(yp))) if len(yp) else 0.0, 1e-30)
                        tol = 1e-12 * scale
                        n_nz = int(np.count_nonzero(np.abs(diffs) > tol))
                        if len(shared) < eff_min_n:
                            pval = float("nan")
                            t_status = f"descriptive_underpowered_n<{eff_min_n}"
                        elif n_nz == 0:
                            pval = 1.0
                            t_status = "tested_uniform_paired_wilcoxon_all_zero_ties"
                        elif n_nz < eff_min_n:
                            pval = float("nan")
                            t_status = f"descriptive_underpowered_nonzero_n<{eff_min_n}"
                        else:
                            pval = _wilcoxon_two_sided_exact_ties(diffs, zero_tol=tol)
                            t_status = "tested_uniform_paired_wilcoxon"
                        n_ref_out, n_comp_out, n_pair_out = len(shared), len(shared), len(shared)
                    else:
                        med_diff = float(np.median(y) - np.median(x)) if (len(x) and len(y)) else float("nan")
                        hl_diff = (
                            float(np.median((y[:, None] - x[None, :]).ravel()))
                            if (len(x) and len(y))
                            else float("nan")
                        )
                        if len(x) >= eff_min_n and len(y) >= eff_min_n:
                            pval = float(stats.mannwhitneyu(y, x, alternative="two-sided").pvalue)
                            t_status = "tested_uniform_mannwhitney"
                        else:
                            pval = float("nan")
                            t_status = f"descriptive_underpowered_n<{eff_min_n}"
                        n_ref_out, n_comp_out, n_pair_out = len(x), len(y), 0

                    between_rows.append(
                        {
                            "phase": ph_lbl,
                            "reference_stratum": s_ref,
                            "comparison_stratum": s_comp,
                            "endpoint": ep,
                            "test_family": uniform_between_family,
                            "omnibus_p_value": kw_p,
                            "n_reference_subjects": int(n_ref_out),
                            "n_comparison_subjects": int(n_comp_out),
                            "n_paired_subjects": int(n_pair_out),
                            "reference_median": float(np.median(x)) if len(x) else float("nan"),
                            "comparison_median": float(np.median(y)) if len(y) else float("nan"),
                            "median_difference": med_diff,
                            "hodges_lehmann_difference": hl_diff,
                            "hedges_g": _hedges_g(y, x) if (len(x) >= 2 and len(y) >= 2) else float("nan"),
                            "p_value": pval,
                            "test_status": t_status,
                        }
                    )

    between_df = (
        _bh_adjust_family(pd.DataFrame(between_rows), ["phase"])
        if between_rows
        else pd.DataFrame(
            columns=[
                "phase",
                "reference_stratum",
                "comparison_stratum",
                "endpoint",
                "test_family",
                "n_reference_subjects",
                "n_comparison_subjects",
                "median_difference",
                "p_value",
                "fdr_q_value",
                "test_status",
            ]
        )
    )

    # Step 4: Optional uniform Time-Matched Vehicle DiD when vehicle_arm + >=1 treatment arm exist
    did_parts: list[pd.DataFrame] = []
    if cfg.arm_column in subj_df.columns:
        non_base_phases = [p for p in phases_ordered if p not in base_phases | settle_phases]
        base_main = next((p for p in phases_ordered if p in base_phases), phases_ordered[0])
        for g_name, g_sub in subj_df.groupby("group", sort=True, observed=True):
            arms_here = sorted(g_sub[cfg.arm_column].astype(str).unique())
            if cfg.vehicle_arm not in arms_here:
                continue
            for t_arm in [a for a in arms_here if a != cfg.vehicle_arm]:
                for post_p in non_base_phases:
                    if not {base_main, post_p} <= set(g_sub["analysis_label"].astype(str)):
                        continue
                    try:
                        d_tbl = engine.difference_in_differences(
                            g_sub,
                            pre_label=base_main,
                            post_label=post_p,
                            vehicle_arm=cfg.vehicle_arm,
                            treatment_arm=t_arm,
                            arm_column=cfg.arm_column,
                            endpoints=core_endpoints,
                        )
                        d_tbl.insert(0, "group", str(g_name))
                        d_tbl.insert(1, "post_phase", str(post_p))
                        did_parts.append(d_tbl)
                    except ValueError:
                        continue
    did_df = _bh_adjust_family(pd.concat(did_parts, ignore_index=True), ["group", "post_phase"]) if did_parts else pd.DataFrame()

    # Step 5: Stage outputs, write methodology lock, render 2 multi-panel publication figures, validate
    palette = build_cohort_palette(strata)
    methodology_lock: dict[str, Any] = {
        "spec": asdict(cfg),
        "network_config_by_recording": {rid: comparison_network_config(len(ids)) for rid, ids in network_ids.items()},
        "quality_tiers": list(cfg.quality_tiers),
        "inference_unit_type": engine.inference_unit_type,
        "detrend_method_applied": detrend_applied,
        "primary_firing_rate_shift_column": primary_fr_shift_col,
        "endpoints_compared": core_endpoints,
        "within_group_test_family": "exact_two_sided_paired_wilcoxon",
        "between_group_test_family": uniform_between_family,
        "omnibus_test_family": omnibus_family,
        "fdr_method": "Benjamini-Hochberg (tiered: primary vs secondary_transform)",
        "minimum_n_for_test": eff_min_n,
        "strata_order": strata,
        "cohort_palette_hex": palette,
    }
    meth_banner = (
        f"Locked Methodology: reducer={cfg.entity_reducer} | transform={cfg.baseline_transform} | "
        f"detrend={detrend_applied} | between={uniform_between_family} | within=paired_wilcoxon | "
        f"FDR=BH | min_N={eff_min_n}"
    )

    stage_dir = Path(tempfile.mkdtemp(prefix=f".{out.name}.staging_", dir=str(out.parent)))
    try:
        _write_pair(stage_dir, "unified_unit_features", unit_norm)
        _write_pair(stage_dir, "unified_subject_summary", subj_df)
        _write_pair(stage_dir, "within_group_phase_contrasts", within_df)
        _write_pair(stage_dir, "between_group_contrasts", between_df)
        if not did_df.empty:
            _write_pair(stage_dir, "vehicle_did_contrasts", did_df)
        (stage_dir / "comparison_methodology_lock.json").write_text(
            json.dumps(methodology_lock, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        figs_dash = plot_unified_group_comparison_grid(
            stage_dir,
            "unified_group_comparison_dashboard",
            subj_df,
            group_col="group",
            arm_col=cfg.arm_column,
            x_order=phases_ordered,
            methodology_summary=meth_banner,
            primary_shift=primary_fr_shift_col,
        )
        figs_traj = plot_paired_trajectory_and_shift_panel(
            stage_dir,
            "unified_phase_trajectories",
            subj_df,
            x_col="analysis_label",
            y_col="firing_rate_hz",
            shift_col=primary_fr_shift_col,
            reference_labels=sorted(base_phases | settle_phases),
            title="Unified Cohort Firing Rate Trajectories",
            y_label="Subject Firing Rate (Hz)",
            shift_y_label=f"Primary Shift ({primary_fr_shift_col})",
            group_col="group",
            arm_col=cfg.arm_column,
            x_order=phases_ordered,
            stats_df=between_df if not between_df.empty else within_df,
        )
        all_figs = [str(p).replace(str(stage_dir), str(out)) for p in (*figs_dash, *figs_traj)]

        report_lines = [
            "# Unified Multi-Group / Multi-Arm Cohort Comparison Report",
            "",
            "Every group, treatment arm, phase, endpoint, table, and figure in this directory shares **one frozen methodology contract** (`comparison_methodology_lock.json`):",
            "",
            f"- **Inference Unit**: `{engine.inference_unit_type}` (N = `{subj_df['inference_unit_id'].nunique()}` across `{len(bundle.recording_ids)}` recordings)",
            f"- **Unit-to-Subject Reducer**: `{cfg.entity_reducer}` | **Baseline Transform**: `{cfg.baseline_transform}` | **Detrend**: `{detrend_applied}`",
            "- **Within-Group Phase Contrasts**: `exact_two_sided_paired_wilcoxon` (Walsh Hodges-Lehmann Δ)",
            f"- **Between-Group / Arm Contrasts**: `{uniform_between_family}` (Omnibus: `{omnibus_family}`)",
            f"- **Multiple-Testing Correction**: Benjamini-Hochberg FDR (tiered by primary vs secondary transforms) | **Inferential Floor**: `N >= {eff_min_n}`",
            f"- {network_method_note()}",
            f"- **Locked Okabe-Ito Palette**: `{palette}`",
            "",
            "## Between-Stratum Contrast Preview",
            "",
            *(
                ["```text", between_df.head(20).to_string(index=False), "```"]
                if not between_df.empty
                else ["(single-stratum cohort: see `within_group_phase_contrasts.csv`)"]
            ),
            "",
        ]
        (stage_dir / "report.md").write_text("\n".join(report_lines), encoding="utf-8")

        expected_pairs = {
            str(subj): sorted(set(s_grp["analysis_label"].astype(str)))
            for subj, s_grp in subj_df.groupby("inference_unit_id", sort=True, observed=True)
        }
        write_run_manifest(
            stage_dir / "run_manifest.json",
            command="downstream:unified-cohort-comparison",
            inputs=[bundle_lock_path(bundle.derivatives)],
            config={
                "quality_tiers": list(cfg.quality_tiers),
                "exclude_duplicate_candidates": bool(cfg.exclude_duplicate_candidates),
                "entity_reducer": cfg.entity_reducer,
                "baseline_transform": cfg.baseline_transform,
                "detrend_method": detrend_applied,
                "arm_column": cfg.arm_column,
                "vehicle_arm": cfg.vehicle_arm,
                "between_group_policy": uniform_between_family,
                "minimum_n_for_test": eff_min_n,
            },
            extra={
                "inference_unit_type": engine.inference_unit_type,
                "n_recordings": len(bundle.recording_ids),
                "expected_analysis_labels": sorted(set(subj_df["analysis_label"].astype(str))),
                "expected_subject_stage_pairs": expected_pairs,
                "network_unit_ids": network_ids,
                "methodology_lock_file": "comparison_methodology_lock.json",
                "methodology_lock_sha256": full_sha256(stage_dir / "comparison_methodology_lock.json"),
                "output_sha256": {p.name: full_sha256(p) for p in sorted(stage_dir.iterdir())
                                  if p.suffix in {".csv", ".parquet"}},
                "figures": all_figs,
            },
        )
        ok, val_issues = validate_custom_analysis_dir(stage_dir, bundle.derivatives)
        if not ok:
            raise RuntimeError(f"Unified cohort comparison failed self-validation: {val_issues}")
        _commit_staged_dir(stage_dir, out)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    return {
        "output_dir": str(out),
        "inference_unit_type": engine.inference_unit_type,
        "n_inference_units": int(subj_df["inference_unit_id"].nunique()),
        "strata": strata,
        "between_group_test_family": uniform_between_family,
        "omnibus_test_family": omnibus_family,
        "detrend_method_applied": detrend_applied,
        "figures": all_figs,
    }


__all__ = [
    "ComparisonSpec",
    "run_unified_cohort_comparison",
]
