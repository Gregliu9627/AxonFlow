#!/usr/bin/env python3
"""Split channel-, MUA-, SUA-, and network-level outputs by a MaxOne boundary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from maxone_mea.contracts import read_table

from maxone_mea.config import load_config
from maxone_mea.io import extract_well_rec, read_mapping
from maxone_mea.paths import AUTOMATIC_METRICS_NAME, ProjectLayout
from maxone_mea.network import detect_network_bursts, summarize_network
from maxone_mea.provenance import write_run_manifest
from maxone_mea.spatial_split import (
    ElectrodeBoundary,
    annotate_channel_sides,
    annotate_unit_sides,
)
from maxone_mea.waveform_review import manual_curation_ignored, resolve_quality_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--derivatives", type=Path, required=True)
    parser.add_argument("--recording-id", required=True)
    parser.add_argument("--sorter", help="Detected when only one sorter carries SUA.")
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--top-electrode", type=int, required=True)
    parser.add_argument("--bottom-electrode", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--on-side-disagreement",
        choices=["error", "exclude"],
        default="error",
        help=(
            "What to do when a unit's localization side and main-channel side "
            "disagree (physically expected within ~1 electrode pitch of the cut): "
            "'error' aborts (default, previous behavior); 'exclude' drops the "
            "disagreeing units from both sides, writes them to "
            "boundary_disagreement_units and records the count in the manifest."
        ),
    )
    parser.add_argument(
        "--ignore-manual-curation",
        action="store_true",
        help=(
            "Bypass the mandatory manual SUA review and use automatic quality tiers "
            "(also enabled by MEA_IGNORE_MANUAL_CURATION; recorded in run_manifest.json)."
        ),
    )
    return parser.parse_args()


def _write_table(frame: pd.DataFrame, path: Path, csv: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    if csv:
        frame.to_csv(path.with_suffix(".csv"), index=False)


def _phase_rate_summary(
    rates: pd.DataFrame,
    entity_column: str,
    events: pd.DataFrame,
    prefix: str,
) -> pd.DataFrame:
    grouped = rates.groupby(["recording_id", "event_id", "condition"], observed=True)
    summary = grouped.agg(
        **{
            f"n_{prefix}_entities": (entity_column, "nunique"),
            f"total_{prefix}_spikes": ("n_spikes", "sum"),
            f"mean_{prefix}_rate_hz": ("firing_rate_hz", "mean"),
            f"median_{prefix}_rate_hz": ("firing_rate_hz", "median"),
            f"active_{prefix}_fraction": ("n_spikes", lambda values: float((values > 0).mean())),
            "valid_duration_s": ("valid_duration_s", "first"),
        }
    ).reset_index()
    return summary.merge(
        events[["recording_id", "event_id", "phase"]],
        on=["recording_id", "event_id"],
        how="left",
        validate="one_to_one",
    )


def _phase_contrast_pairs(
    phases: list[str], events: pd.DataFrame
) -> list[tuple[str, str]]:
    """Derive reference/comparison phase pairs from role prefixes (no drug names).

    For a baseline_/drug_/washout_after_ three-role design this yields the
    treatment-vs-baseline, recovery-vs-treatment and recovery-vs-baseline pairs;
    for any other phase set it falls back to consecutive CHRONOLOGICAL pairs.
    The incoming ``phases`` list follows the pandas pivot column order, which is
    lexical, so the fallback re-orders phases by each phase's earliest event
    ``start_s`` from the events table instead of trusting that order.
    """
    def first(prefix: str) -> str | None:
        return next((phase for phase in phases if str(phase).startswith(prefix)), None)

    baseline = first("baseline_")
    treatment = first("drug_")
    recovery = first("washout_after_")
    if baseline and treatment and recovery:
        return [(baseline, treatment), (treatment, recovery), (baseline, recovery)]
    phase_starts = events.groupby("phase", observed=True)["start_s"].min()
    ordered = sorted(
        (phase for phase in phases if isinstance(phase, str)),
        key=lambda phase: float(phase_starts.get(phase, np.inf)),
    )
    return [(ordered[i], ordered[i + 1]) for i in range(len(ordered) - 1)]


def _percent_change(comparison: float, reference: float) -> float:
    """Percent change with an explicit NaN for zero/near-zero references."""
    if not np.isfinite(reference) or abs(reference) <= 1e-12:
        return float("nan")
    return float(100 * (comparison / reference - 1))


def _rate_contrasts(
    rates: pd.DataFrame,
    events: pd.DataFrame,
    entity_column: str,
    signal: str,
    slice_side: str,
) -> list[dict[str, object]]:
    phase = rates.merge(
        events[["recording_id", "event_id", "phase"]],
        on=["recording_id", "event_id"],
        how="left",
        validate="many_to_one",
    )
    pivot = phase.pivot(index=entity_column, columns="phase", values="firing_rate_hz")
    pairs = _phase_contrast_pairs(list(pivot.columns), events)
    rows: list[dict[str, object]] = []
    for reference, comparison in pairs:
        reference_rate = pd.to_numeric(pivot[reference], errors="coerce")
        comparison_rate = pd.to_numeric(pivot[comparison], errors="coerce")
        finite_pair = reference_rate.notna() & comparison_rate.notna()
        ref_v = reference_rate.loc[finite_pair]
        comp_v = comparison_rate.loc[finite_pair]
        difference = comp_v - ref_v
        nonzero = finite_pair & (reference_rate > 0)
        mean_ref = float(ref_v.mean()) if not ref_v.empty else float("nan")
        mean_comp = float(comp_v.mean()) if not comp_v.empty else float("nan")
        median_ref = float(ref_v.median()) if not ref_v.empty else float("nan")
        median_comp = float(comp_v.median()) if not comp_v.empty else float("nan")
        mean_change = _percent_change(mean_comp, mean_ref)
        median_change = _percent_change(median_comp, median_ref)
        rows.append(
            {
                "slice_side": slice_side,
                "signal": signal,
                "reference": reference,
                "comparison": comparison,
                "n_entities": int(len(ref_v)),
                "mean_reference_rate_hz": mean_ref,
                "mean_comparison_rate_hz": mean_comp,
                "mean_rate_change_percent": mean_change,
                "median_rate_change_percent": median_change,
                # Percent change against a zero/near-zero reference is
                # undefined and reported as NaN; these flags say so explicitly.
                "mean_rate_change_percent_defined": bool(np.isfinite(mean_change)),
                "median_rate_change_percent_defined": bool(np.isfinite(median_change)),
                "fraction_decreased": float((difference < 0).mean()) if not difference.empty else float("nan"),
                "fraction_increased": float((difference > 0).mean()) if not difference.empty else float("nan"),
                "median_ratio_nonzero_reference": (
                    float((comparison_rate[nonzero] / reference_rate[nonzero]).median())
                    if nonzero.any()
                    else float("nan")
                ),
            }
        )
    return rows


def main() -> int:
    args = parse_args()
    LAYOUT = ProjectLayout.resolve(
        args.derivatives, args.recording_id, args.sorter, events=args.events
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    boundary = ElectrodeBoundary(args.top_electrode, args.bottom_electrode)
    config = load_config(args.config)
    events = read_table(args.events)
    if "recording_id" in events.columns:
        events = events.loc[events["recording_id"].astype(str) == str(args.recording_id)].copy()
    if events.empty:
        raise ValueError(f"events table has no rows for recording_id={args.recording_id!r}")

    well, rec = extract_well_rec(config.get("input", {}).get("reader_kwargs"))
    channel_map = annotate_channel_sides(read_mapping(args.recording, well=well, rec=rec), boundary)
    eff_qc_path = LAYOUT.artifacts / "channel_qc_effective.parquet"
    qc_path = eff_qc_path if eff_qc_path.is_file() else (LAYOUT.qc / "channel_qc.parquet")
    qc = pd.read_parquet(qc_path)
    qc["channel_id"] = qc["channel_id"].astype(str)
    qc = qc.drop(columns=["electrode_id", "x_um", "y_um"], errors="ignore").merge(
        channel_map,
        on="channel_id",
        how="left",
        validate="one_to_one",
    )
    if qc["slice_side"].isna().any():
        raise ValueError("Some QC channels could not be assigned to a slice")
    channel_map = channel_map.merge(
        qc[["channel_id", "is_good", "qc_label"]],
        on="channel_id",
        how="left",
        validate="one_to_one",
    )

    quality_path, curation_audit = resolve_quality_metrics(
        LAYOUT.sua / AUTOMATIC_METRICS_NAME,
        ignore_manual_curation=bool(args.ignore_manual_curation or manual_curation_ignored()),
    )
    quality = pd.read_parquet(quality_path)
    quality["unit_id"] = quality["unit_id"].astype(str)
    curated_tier_mask = quality["quality_tier"].isin(["SUA_strict", "SUA_lenient"])
    if "quality_tier_enhanced" in quality.columns:
        curated_tier_mask |= quality["quality_tier_enhanced"].isin(["SUA_strict", "SUA_lenient"])
    curated_unit_ids = set(quality.loc[curated_tier_mask, "unit_id"].astype(str))

    waveforms = pd.read_parquet(LAYOUT.sua / "putative_waveform_classes.parquet")
    waveforms["unit_id"] = waveforms["unit_id"].astype(str)
    tier_cols = [c for c in ("quality_tier", "quality_tier_enhanced") if c in quality.columns and c in waveforms.columns]
    if tier_cols:
        q_idx = quality.set_index("unit_id")[tier_cols].reindex(waveforms["unit_id"])
        for col in tier_cols:
            waveforms[col] = np.where(q_idx[col].notna().to_numpy(), q_idx[col].to_numpy(), waveforms[col].to_numpy())
    unit_map = annotate_unit_sides(waveforms, channel_map, boundary)
    all_units_agree = bool(unit_map["side_assignment_agrees"].all())
    disagreeing_units = unit_map.loc[~unit_map["side_assignment_agrees"]].copy()
    excluded_unit_ids: set[str] = set()
    if not disagreeing_units.empty:
        if args.on_side_disagreement == "error":
            raise ValueError(
                f"{len(disagreeing_units)} unit(s) have disagreeing localization vs "
                "main-channel side assignments "
                f"({sorted(disagreeing_units['unit_id'].astype(str))}); rerun with "
                "--on-side-disagreement exclude to drop them from both sides"
            )
        # 'exclude': boundary-straddling units (localization one side, main
        # channel the other — physically expected within ~1 pitch of the cut)
        # are dropped from BOTH sides and reported in their own table.
        excluded_unit_ids = set(disagreeing_units["unit_id"].astype(str))
        _write_table(
            disagreeing_units,
            args.output_dir / "boundary_disagreement_units.parquet",
            csv=True,
        )
        unit_map = unit_map.loc[unit_map["side_assignment_agrees"]].copy()

    _write_table(channel_map, args.output_dir / "channel_slice_map.parquet", csv=True)
    _write_table(unit_map, args.output_dir / "unit_slice_map.parquet", csv=True)

    vendor_rates_path = LAYOUT.vendor_mua / "vendor_mua_condition_rates.parquet"
    vendor_spikes_path = LAYOUT.vendor_mua / "vendor_mua_spikes.parquet"
    vendor_bins_path = LAYOUT.vendor_mua / "vendor_population_rate_1s.parquet"
    has_vendor_mua = (
        vendor_rates_path.is_file()
        and vendor_spikes_path.is_file()
        and vendor_bins_path.is_file()
    )
    vendor_rates = pd.read_parquet(vendor_rates_path) if has_vendor_mua else pd.DataFrame()
    vendor_spikes = pd.read_parquet(vendor_spikes_path) if has_vendor_mua else pd.DataFrame()
    vendor_bins = pd.read_parquet(vendor_bins_path) if has_vendor_mua else pd.DataFrame()

    unit_features_path = LAYOUT.features / "unit_condition_features.parquet"
    sorted_spikes_path = LAYOUT.features / "sorted_unit_spikes.parquet"
    edges_path = LAYOUT.network / "sttc_edges.parquet"
    bad_path = LAYOUT.artifacts / "bad_intervals.parquet"
    has_network = edges_path.is_file()

    unit_features = pd.read_parquet(unit_features_path)
    sorted_spikes = pd.read_parquet(sorted_spikes_path)
    all_edges = pd.read_parquet(edges_path) if has_network else pd.DataFrame()
    bad_intervals = (
        pd.read_parquet(bad_path)
        if bad_path.is_file()
        else pd.DataFrame(columns=["recording_id", "start_s", "stop_s"])
    )
    pulses_path: Path | None = None
    for cand in (
        LAYOUT.artifacts.parent / "pulses" / "stim_pulses.parquet",
        LAYOUT.artifacts / "stim_pulses.parquet",
        LAYOUT.metadata / "pulses.csv",
    ):
        if cand.is_file():
            pulses_path = cand
            break
    pulses_df = read_table(pulses_path) if pulses_path is not None else None
    sorting_duration_s: float | None = None
    sorting_summary_path = LAYOUT.sorting / "sorting_summary.json"
    if sorting_summary_path.is_file():
        ss_payload = json.loads(sorting_summary_path.read_text(encoding="utf-8"))
        for dur_key in ("duration_s", "total_duration_s", "sorting_duration_s"):
            raw_dur = ss_payload.get(dur_key)
            if raw_dur is not None:
                try:
                    cand_dur = float(raw_dur)
                    if np.isfinite(cand_dur) and cand_dur > 0:
                        sorting_duration_s = cand_dur
                        break
                except (TypeError, ValueError):
                    pass
    if sorting_duration_s is None and "sorting_duration_s" in sorted_spikes.columns and not sorted_spikes.empty:
        dur_vals = pd.to_numeric(sorted_spikes["sorting_duration_s"], errors="coerce").dropna()
        if not dur_vals.empty and np.isfinite(float(dur_vals.max())) and float(dur_vals.max()) > 0:
            sorting_duration_s = float(dur_vals.max())
    if sorting_duration_s is not None:
        events["start_s"] = pd.to_numeric(events["start_s"], errors="coerce").clip(
            lower=0.0, upper=sorting_duration_s
        )
        events["stop_s"] = pd.to_numeric(events["stop_s"], errors="coerce").clip(
            lower=0.0, upper=sorting_duration_s
        )
    duplicate_flagged_units: set[str] = set()
    if "duplicate_candidate_exclude" in quality.columns:
        dup_mask = quality["duplicate_candidate_exclude"].fillna(False).astype(bool)
        duplicate_flagged_units = set(quality.loc[dup_mask, "unit_id"].astype(str))

    if has_vendor_mua:
        vendor_rates["channel_id"] = vendor_rates["channel_id"].astype(str)
        vendor_spikes["channel_id"] = vendor_spikes["channel_id"].astype(str)
    unit_features["unit_id"] = unit_features["unit_id"].astype(str)
    sorted_spikes["unit_id"] = sorted_spikes["unit_id"].astype(str)
    if has_network and not all_edges.empty:
        all_edges["source"] = all_edges["source"].astype(str)
        all_edges["target"] = all_edges["target"].astype(str)

    channel_side = channel_map.set_index("channel_id")["slice_side"]
    unit_side = unit_map.set_index("unit_id")["slice_side"]
    unassigned_vendor_spikes = (
        vendor_spikes.loc[~vendor_spikes["channel_id"].isin(channel_side.index)].copy()
        if has_vendor_mua
        else pd.DataFrame()
    )
    if has_vendor_mua:
        _write_table(
            unassigned_vendor_spikes,
            args.output_dir / "unassigned_vendor_spikes.parquet",
        )
    if has_network and not all_edges.empty:
        if excluded_unit_ids:
            # Edges touching an excluded boundary-straddling unit belong to
            # neither side and must not trip the unassigned-node check below.
            all_edges = all_edges.loc[
                ~(
                    all_edges["source"].isin(excluded_unit_ids)
                    | all_edges["target"].isin(excluded_unit_ids)
                )
            ].copy()
        all_edges["source_slice_side"] = all_edges["source"].map(unit_side)
        all_edges["target_slice_side"] = all_edges["target"].map(unit_side)
        if all_edges[["source_slice_side", "target_slice_side"]].isna().any().any():
            raise ValueError("Some network nodes could not be assigned to a slice")

    condition_summaries: list[pd.DataFrame] = []
    contrast_rows: list[dict[str, object]] = []
    side_counts: dict[str, dict[str, int]] = {}
    for side in ("left", "right"):
        side_dir = args.output_dir / side
        side_dir.mkdir(parents=True, exist_ok=True)
        side_channels = set(channel_map.loc[channel_map["slice_side"] == side, "channel_id"])
        side_units_all = set(unit_map.loc[unit_map["slice_side"] == side, "unit_id"])
        side_units_curated = side_units_all & curated_unit_ids

        side_qc = qc.loc[qc["slice_side"] == side].copy()
        side_unit_features = unit_features.loc[
            unit_features["unit_id"].isin(side_units_curated)
        ].copy()
        side_sorted_spikes = sorted_spikes.loc[
            sorted_spikes["unit_id"].isin(side_units_curated)
        ].copy()
        side_quality = quality.loc[quality["unit_id"].isin(side_units_all)].copy()
        side_waveforms = unit_map.loc[unit_map["slice_side"] == side].copy()

        _write_table(side_qc, side_dir / "channel_qc.parquet", csv=True)
        _write_table(side_unit_features, side_dir / "unit_condition_features.parquet")
        _write_table(side_sorted_spikes, side_dir / "sorted_unit_spikes.parquet")
        _write_table(side_quality, side_dir / "unit_quality_metrics.parquet")
        _write_table(side_waveforms, side_dir / "putative_waveform_classes.parquet")

        if has_vendor_mua:
            side_vendor_rates = vendor_rates.loc[vendor_rates["channel_id"].isin(side_channels)].copy()
            side_vendor_spikes = vendor_spikes.loc[
                vendor_spikes["channel_id"].isin(side_channels)
            ].copy()
            _write_table(side_vendor_rates, side_dir / "vendor_mua_condition_rates.parquet")
            _write_table(side_vendor_spikes, side_dir / "vendor_mua_spikes.parquet")
            bin_counts = (
                side_vendor_spikes.loc[
                    side_vendor_spikes.get("population_time_is_good", side_vendor_spikes["time_is_good"])
                    & side_vendor_spikes["channel_is_good"]
                ]
                .assign(start_s=lambda frame: np.floor(frame["time_s"]))
                .groupby("start_s", observed=True)
                .size()
            )
            side_bins = vendor_bins.copy()
            side_bins["n_spikes"] = side_bins["start_s"].map(bin_counts).fillna(0).astype(int)
            side_bins["population_rate_hz"] = np.where(
                side_bins["valid_duration_s"] > 0,
                side_bins["n_spikes"] / side_bins["valid_duration_s"],
                np.nan,
            )
            n_good_side = int(side_qc["is_good"].fillna(False).astype(bool).sum())
            if "mean_channel_rate_hz" in side_bins.columns or n_good_side >= 0:
                side_bins["mean_channel_rate_hz"] = np.where(
                    (side_bins["valid_duration_s"] > 0) & (n_good_side > 0),
                    side_bins["population_rate_hz"] / max(n_good_side, 1),
                    np.nan,
                )
            _write_table(side_bins, side_dir / "vendor_population_rate_1s.parquet")
        else:
            side_vendor_rates = pd.DataFrame()
            side_vendor_spikes = pd.DataFrame()

        sua_summary = _phase_rate_summary(
            side_unit_features, "unit_id", events, "sua"
        )
        if has_vendor_mua and not side_vendor_rates.empty:
            mua_summary = _phase_rate_summary(
                side_vendor_rates, "channel_id", events, "mua"
            ).rename(columns={"valid_duration_s": "_mua_valid_duration_s"})
            combined = mua_summary.merge(
                sua_summary,
                on=["recording_id", "event_id", "condition", "phase"],
                how="outer",
                validate="one_to_one",
            )
            combined["valid_duration_s"] = combined["valid_duration_s"].combine_first(
                combined["_mua_valid_duration_s"]
            )
            combined = combined.drop(columns=["_mua_valid_duration_s"])
        else:
            combined = sua_summary.copy()

        if has_network:
            side_dup_excl = (
                duplicate_flagged_units & side_units_curated
                if len(side_units_curated - duplicate_flagged_units) > 0
                else set()
            )
            if not all_edges.empty:
                side_edges = all_edges.loc[
                    (all_edges["source_slice_side"] == side)
                    & (all_edges["target_slice_side"] == side)
                ].drop(columns=["source_slice_side", "target_slice_side"])
                if side_dup_excl:
                    side_edges = side_edges.loc[
                        ~(
                            side_edges["source"].isin(side_dup_excl)
                            | side_edges["target"].isin(side_dup_excl)
                        )
                    ].copy()
            else:
                side_edges = all_edges.copy()
            # n_nodes_universe is the edge computation's own eligible-node universe
            # and must survive the split unchanged; the curated-SUA cohort size is
            # a different count and gets its own column.
            side_edges["n_curated_side_units"] = len(side_units_curated)
            side_spikes_net = (
                side_sorted_spikes.loc[~side_sorted_spikes["unit_id"].isin(side_dup_excl)].copy()
                if side_dup_excl
                else side_sorted_spikes
            )
            side_bursts = detect_network_bursts(
                side_spikes_net,
                events,
                config["network"],
                node_column="unit_id",
                bad_intervals=bad_intervals,
                pulses=pulses_df,
            )
            network_summary, node_metrics = summarize_network(
                side_edges,
                side_bursts,
                descriptive_threshold=float(config["network"]["descriptive_edge_threshold"]),
                events=events,
                bad_intervals=bad_intervals,
                pulses=pulses_df,
            )
            _write_table(side_edges, side_dir / "sttc_edges.parquet")
            _write_table(side_bursts, side_dir / "network_bursts.parquet")
            _write_table(network_summary, side_dir / "network_condition_summary.parquet", csv=True)
            _write_table(node_metrics, side_dir / "network_node_metrics.parquet")
            combined = combined.merge(
                network_summary,
                on=["recording_id", "event_id", "condition"],
                how="outer",
                validate="one_to_one",
                suffixes=("", "_network"),
            )

        combined.insert(0, "slice_side", side)
        combined.insert(
            0,
            "experimental_unit_id",
            combined["recording_id"].astype(str) + "__slice_" + side,
        )
        combined.insert(1, "slice_id", combined["experimental_unit_id"])
        condition_summaries.append(combined)
        if has_vendor_mua and not side_vendor_rates.empty:
            contrast_rows.extend(
                _rate_contrasts(side_vendor_rates, events, "channel_id", "MUA", side)
            )
        if not side_unit_features.empty:
            contrast_rows.extend(
                _rate_contrasts(side_unit_features, events, "unit_id", "SUA", side)
            )
        side_counts[side] = {
            "n_routed_channels": len(side_channels),
            "n_good_channels": int(side_qc["is_good"].sum()),
            "n_all_sorted_units": len(side_units_all),
            "n_curated_sua": len(side_units_curated),
            "n_vendor_spikes": len(side_vendor_spikes),
            "n_good_channel_vendor_spikes": (
                int(side_vendor_spikes["channel_is_good"].sum()) if has_vendor_mua else 0
            ),
            "n_curated_sorted_spikes": len(side_sorted_spikes),
        }

    combined_summary = pd.concat(condition_summaries, ignore_index=True)
    _write_table(combined_summary, args.output_dir / "slice_condition_summary.parquet", csv=True)
    _write_table(pd.DataFrame(contrast_rows), args.output_dir / "slice_rate_contrasts.parquet", csv=True)

    if has_network and not all_edges.empty:
        cross = all_edges.loc[
            all_edges["source_slice_side"] != all_edges["target_slice_side"]
        ].copy()
        if cross.empty:
            cross_summary = pd.DataFrame(
                {
                    "recording_id": pd.Series(dtype="object"),
                    "event_id": pd.Series(dtype="object"),
                    "condition": pd.Series(dtype="object"),
                    "n_cross_slice_pairs": pd.Series(dtype="int64"),
                    "n_estimable_pairs": pd.Series(dtype="int64"),
                    "mean_sttc": pd.Series(dtype="float64"),
                    "median_sttc": pd.Series(dtype="float64"),
                    "sttc_q95": pd.Series(dtype="float64"),
                    "sttc_q99": pd.Series(dtype="float64"),
                    "n_edges_at_0_05": pd.Series(dtype="int64"),
                }
            )
        else:
            cross_summary = (
                cross.groupby(["recording_id", "event_id", "condition"], observed=True)
                .apply(
                    lambda group: pd.Series(
                        {
                            "n_cross_slice_pairs": len(group),
                            "n_estimable_pairs": int(group["value"].notna().sum()),
                            "mean_sttc": float(group["value"].mean()),
                            "median_sttc": float(group["value"].median()),
                            "sttc_q95": float(group["value"].quantile(0.95)),
                            "sttc_q99": float(group["value"].quantile(0.99)),
                            "n_edges_at_0_05": int((group["value"] >= 0.05).sum()),
                        }
                    ),
                    include_groups=False,
                )
                .reset_index()
            )
        _write_table(cross_summary, args.output_dir / "cross_slice_sttc_summary.parquet", csv=True)

    curated_in_map = unit_map.loc[unit_map["unit_id"].astype(str).isin(curated_unit_ids)]
    min_curated_dist: float | None = (
        float(curated_in_map["signed_x_distance_um"].abs().min())
        if not curated_in_map.empty
        else None
    )
    min_channel_dist: float | None = (
        float(channel_map["signed_x_distance_um"].abs().min())
        if not channel_map.empty
        else None
    )
    report_fields = {
        "recording": str(args.recording.resolve()),
        "recording_dir": str(LAYOUT.recording_root),
        "sorter": LAYOUT.sorter,
        "events": str(args.events.resolve()),
        "config_path": str(args.config.resolve()),
        "channel_qc_path": str(qc_path),
        "quality_metrics_path": str(quality_path),
        "manual_curation": curation_audit,
        "has_vendor_mua": has_vendor_mua,
        "has_network": has_network,
        "boundary": boundary.as_dict(),
        "all_unit_side_assignment_agreement": all_units_agree,
        "on_side_disagreement": args.on_side_disagreement,
        "n_boundary_disagreement_units_excluded": len(excluded_unit_ids),
        "minimum_absolute_channel_distance_to_boundary_um": min_channel_dist,
        "minimum_absolute_curated_unit_distance_to_boundary_um": min_curated_dist,
        "side_counts": side_counts,
        "n_unassigned_vendor_spikes_without_routed_coordinates": len(
            unassigned_vendor_spikes
        ),
        "raw_h5_split": False,
        "raw_h5_note": "The immutable raw H5 remains shared; channel_slice_map selects each slice without duplicating raw data.",
    }
    manifest_inputs = [
        args.recording,
        args.events,
        qc_path,
        quality_path,
        LAYOUT.sua / "putative_waveform_classes.parquet",
        unit_features_path,
        sorted_spikes_path,
    ]
    if bad_path.is_file():
        manifest_inputs.append(bad_path)
    if pulses_path is not None and pulses_path.is_file():
        manifest_inputs.append(pulses_path)
    if has_vendor_mua:
        manifest_inputs.extend([vendor_rates_path, vendor_spikes_path, vendor_bins_path])
    if has_network:
        manifest_inputs.append(edges_path)
    write_run_manifest(
        args.output_dir / "run_manifest.json",
        command="split-maxone-slices",
        metadata_inputs={"events": args.events},
        inputs=manifest_inputs,
        config=config,
        extra=report_fields,
        report_fields=report_fields,
    )
    print(json.dumps(report_fields, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
