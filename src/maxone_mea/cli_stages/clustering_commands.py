"""Group waveform, baseline activity, hierarchical taxonomy, and cluster-downstream CLI commands."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer

from ..activity_clusters import cluster_baseline_activity, compute_baseline_activity_features
from ..celltypes import (
    cluster_waveform_features_detailed,
    waveform_eligible_mask,
    waveform_feature_weights,
    waveform_fit_cohorts,
)
from ..cluster_downstream import run_cluster_downstream, trajectory_cluster_permutation_test
from ..config import load_config
from ..contracts import read_table
from ..hierarchical_clusters import cluster_hierarchical_taxonomy
from ..paths import (
    AUTOMATIC_METRICS_NAME,
    CURATED_METRICS_NAME,
    recording_id_from_path,
    run_manifest_path,
)
from ..waveform_review import manual_curation_ignored
from ..provenance import input_fingerprint, write_run_manifest
from .common import (
    DEFAULT_CONFIG_PATH,
    ConfigOption,
    _mkdir,
    _read_many_tables,
    _resolve_pulses_path,
    _write_table_pair,
)


def _load_pooled_group_waveforms(
    waveform_paths: list[Path],
    template_paths: list[Path] | None,
    manual_decisions_path: Path | None,
    allow_unbound_manual_decisions: bool,
    ignore_manual_curation: bool,
    recordings_path: Path | None,
    wave_cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame, str, list[Path], int, bool | None, bool, Path | None]:
    """Pool per-recording waveform tables, enforce manual review, and refit pooled PCA."""
    from ..celltypes import pool_waveform_tables, refit_pooled_waveform_pca
    from ..waveform_review import (
        apply_manual_exclusions,
        manual_curation_ignored,
        require_bound_manual_decisions,
        require_decisions_match_applied_review,
    )

    if not waveform_paths:
        raise typer.BadParameter("At least one --waveform-table is required")
    recordings_meta = read_table(recordings_path) if recordings_path is not None else None
    try:
        combined = pool_waveform_tables(
            [pd.read_parquet(path) for path in waveform_paths],
            [recording_id_from_path(path) or path.parent.parent.name for path in waveform_paths],
            recordings=recordings_meta,
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error

    n_manually_excluded = 0
    manual_decisions_bound: bool | None = None
    review_bypassed = bool(ignore_manual_curation or manual_curation_ignored())
    if manual_decisions_path is None and not review_bypassed:
        raise typer.BadParameter(
            "manual SUA review is required: pass --manual-decisions "
            "(manual_waveform_decisions.csv written by apply-waveform-curation). "
            "Pass --ignore-manual-curation only to bypass the review deliberately."
        )
    if review_bypassed:
        manual_decisions_path = None
        typer.echo("Manual review BYPASSED on request; pooling every unit")
    if manual_decisions_path is not None:
        try:
            require_bound_manual_decisions(dict.fromkeys(path.parent for path in waveform_paths))
            manual_decisions_bound = True
        except ValueError as error:
            if not allow_unbound_manual_decisions:
                raise typer.BadParameter(str(error)) from error
            manual_decisions_bound = False
            typer.echo(f"WARNING: unbound manual decisions applied on request: {error}")
        manual_decisions = read_table(manual_decisions_path)
        if manual_decisions_bound:
            try:
                require_decisions_match_applied_review(
                    manual_decisions, dict.fromkeys(path.parent for path in waveform_paths)
                )
            except ValueError as error:
                raise typer.BadParameter(str(error)) from error
        before = len(combined)
        combined = apply_manual_exclusions(combined, manual_decisions, unit_column="source_unit_id")
        n_manually_excluded = before - len(combined)
        typer.echo(f"Manual curation excluded {n_manually_excluded} units from the shared model")

    resolved_template_paths = (
        list(template_paths)
        if template_paths
        else [
            candidate
            for candidate in (path.with_name("unit_template_waveforms.parquet") for path in waveform_paths)
            if candidate.exists()
        ]
    )
    template_parts: list[pd.DataFrame] = []
    for path in resolved_template_paths:
        current = pd.read_parquet(path)
        if "recording_id" not in current:
            current["recording_id"] = recording_id_from_path(path) or path.parent.parent.name
        template_parts.append(current)
    pooled_templates = pd.concat(template_parts, ignore_index=True) if template_parts else None
    eligible = waveform_eligible_mask(combined, wave_cfg)
    combined, pooled_pca_diagnostics = refit_pooled_waveform_pca(
        combined, pooled_templates, fit_unit_ids=set(combined.loc[eligible, "unit_id"].astype(str))
    )
    waveform_pca_basis = "pooled_refit" if not pooled_pca_diagnostics.empty else "dropped_no_templates"
    if pooled_pca_diagnostics.empty:
        typer.echo(
            "No pooled templates available: waveform PCA features dropped; "
            "clustering falls back to the scalar morphology feature set."
        )
    return (
        combined,
        pooled_templates,
        pooled_pca_diagnostics,
        waveform_pca_basis,
        resolved_template_paths,
        n_manually_excluded,
        manual_decisions_bound,
        review_bypassed,
        manual_decisions_path,
    )


def _compute_group_waveform_loro(
    combined: pd.DataFrame,
    assignments: pd.DataFrame,
    clustering,
    pooled_templates: pd.DataFrame | None,
    wave_cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute global-vs-local concordance and leave-one-recording-out waveform stability."""
    from sklearn.metrics import adjusted_rand_score
    from sklearn.mixture import GaussianMixture

    from ..celltypes import _canonicalize_labels, refit_pooled_waveform_pca
    from ..clustering import PhenotypeScaler

    concordance_rows = []
    for recording_id, group in assignments.groupby("recording_id", observed=True):
        valid = group[["local_waveform_cluster", "waveform_cluster"]].dropna()
        concordance_rows.append(
            {
                "recording_id": recording_id,
                "n_units_compared": len(valid),
                "adjusted_rand_global_vs_local": (
                    float(adjusted_rand_score(valid["local_waveform_cluster"], valid["waveform_cluster"]))
                    if len(valid) >= 2
                    else np.nan
                ),
                "note": (
                    "ARI is label-invariant; low values indicate that per-recording "
                    "phenotypes do not reproduce under the shared model."
                ),
            }
        )
    concordance = pd.DataFrame(concordance_rows)

    selected = clustering.model_diagnostics.loc[
        clustering.model_diagnostics["selected_primary"].fillna(False)
    ].iloc[0]
    feature_sets = wave_cfg.get("feature_sets") or {"shape": wave_cfg["features"]}
    selected_features = list(feature_sets[str(selected["feature_set"])])
    selected_feature_weights = waveform_feature_weights(
        str(selected["feature_set"]), selected_features, wave_cfg
    )
    selected_cohort = str(selected["fit_cohort"])
    eligible = waveform_eligible_mask(combined, wave_cfg)
    fit_cohort = waveform_fit_cohorts(combined, wave_cfg)[selected_cohort]
    loro_rows = []
    for held_out_recording in sorted(combined["recording_id"].astype(str).unique()):
        if not bool(selected["converged"]):
            continue
        held_out = combined["recording_id"].astype(str).eq(held_out_recording)
        training_mask = eligible & fit_cohort & ~held_out
        fold = combined
        if any(name.startswith("waveform_pc") for name in selected_features):
            fold, _ = refit_pooled_waveform_pca(
                combined, pooled_templates, fit_unit_ids=set(combined.loc[training_mask, "unit_id"])
            )
            if not set(selected_features).issubset(fold):
                continue
        finite = np.isfinite(fold[selected_features].to_numpy(float)).all(axis=1)
        training_mask &= finite
        held_out_mask = eligible & held_out & finite
        if training_mask.sum() < max(2, int(selected["n_clusters"]) * 2) or not held_out_mask.any():
            continue
        scaler = PhenotypeScaler(str(wave_cfg.get("scaler", "robust")).lower())
        train_values = scaler.fit_transform(fold.loc[training_mask, selected_features]) * selected_feature_weights
        held_out_values = (
            scaler.transform(fold.loc[held_out_mask, selected_features]) * selected_feature_weights
        )
        model = GaussianMixture(
            n_components=int(selected["n_clusters"]),
            covariance_type=str(selected["covariance_type"]),
            random_state=int(wave_cfg.get("random_seed", 0)),
            n_init=20,
            reg_covar=float(wave_cfg.get("gmm_reg_covar", 1e-6)),
        ).fit(train_values)
        train_raw = model.predict(train_values)
        _, label_mapping = _canonicalize_labels(train_raw, fold.loc[training_mask])
        held_out_raw = model.predict(held_out_values)
        held_out_labels = [label_mapping.get(int(label), "waveform_unmapped") for label in held_out_raw]
        held_out_keys = combined.loc[held_out_mask, "unit_id"].astype(str)
        global_lookup = assignments.set_index("cluster_unit_key")["waveform_cluster"]
        for unit_key, label, probability in zip(
            held_out_keys,
            held_out_labels,
            np.max(model.predict_proba(held_out_values), axis=1),
            strict=True,
        ):
            if int(selected["n_clusters"]) == 1:
                label = "single_waveform_continuum"
            elif probability < float(wave_cfg.get("minimum_assignment_probability", 0.80)):
                label = "waveform_ambiguous"
            loro_rows.append(
                {
                    "held_out_recording_id": held_out_recording,
                    "cluster_unit_key": unit_key,
                    "global_waveform_cluster": global_lookup.get(unit_key, pd.NA),
                    "leave_one_recording_out_waveform_cluster": label,
                    "leave_one_recording_out_probability": float(probability),
                }
            )
    loro_assignments = pd.DataFrame(
        loro_rows,
        columns=[
            "held_out_recording_id",
            "cluster_unit_key",
            "global_waveform_cluster",
            "leave_one_recording_out_waveform_cluster",
            "leave_one_recording_out_probability",
        ],
    )
    loro_summary_rows = []
    if not loro_assignments.empty:
        for recording_id, group in loro_assignments.groupby("held_out_recording_id", observed=True):
            valid = group[["global_waveform_cluster", "leave_one_recording_out_waveform_cluster"]].dropna()
            loro_summary_rows.append(
                {
                    "held_out_recording_id": recording_id,
                    "n_units_compared": len(valid),
                    "adjusted_rand_global_vs_leave_one_recording_out": (
                        float(
                            adjusted_rand_score(
                                valid["global_waveform_cluster"],
                                valid["leave_one_recording_out_waveform_cluster"],
                            )
                        )
                        if len(valid) >= 2
                        else np.nan
                    ),
                }
            )
    loro_summary = pd.DataFrame(
        loro_summary_rows,
        columns=[
            "held_out_recording_id",
            "n_units_compared",
            "adjusted_rand_global_vs_leave_one_recording_out",
        ],
    )
    return concordance, loro_assignments, loro_summary


def cluster_waveforms_group_command(
    waveform_paths: Annotated[
        list[Path],
        typer.Option(
            "--waveform-table",
            exists=True,
            readable=True,
            help="Repeat for each recording's putative_waveform_classes.parquet.",
        ),
    ],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    template_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--template-waveforms",
            exists=True,
            readable=True,
            help=(
                "Repeat for each recording's unit_template_waveforms.parquet. "
                "Defaults to the sibling file of each --waveform-table."
            ),
        ),
    ] = None,
    manual_decisions_path: Annotated[
        Path | None,
        typer.Option(
            "--manual-decisions",
            exists=True,
            readable=True,
            help=(
                "manual_waveform_decisions.csv from apply-waveform-curation; "
                "manually deleted units are excluded from the shared model. "
                "Every --waveform-table must have a fresh curated quality "
                "table beside it (the decisions' binding to the current "
                "postprocessing run)."
            ),
        ),
    ] = None,
    allow_unbound_manual_decisions: Annotated[
        bool,
        typer.Option(
            "--allow-unbound-manual-decisions",
            help=(
                "Escape hatch: apply --manual-decisions although they cannot "
                "be verified against the current quality-metrics tables "
                "(recorded in the run manifest). The default abort is correct "
                "after a re-sort — re-export and re-apply the review."
            ),
        ),
    ] = False,
    ignore_manual_curation: Annotated[
        bool,
        typer.Option(
            "--ignore-manual-curation",
            help=(
                "Bypass the mandatory manual review and pool every unit of the "
                "waveform tables (also enabled by MEA_IGNORE_MANUAL_CURATION). "
                "Recorded in the run manifest."
            ),
        ),
    ] = False,
    recordings_path: Annotated[
        Path | None,
        typer.Option(
            "--recordings",
            exists=True,
            readable=True,
            help=(
                "Optional recordings metadata table carrying subject_id/animal_id/donor_id "
                "so W-view stability and leave-one-group-out CV group by biological subject."
            ),
        ),
    ] = None,
) -> None:
    """Fit one auditable waveform model shared across recordings/slices."""
    cfg = load_config(config)
    wave_cfg = cfg["waveform_clustering"]
    (
        combined,
        pooled_templates,
        pooled_pca_diagnostics,
        waveform_pca_basis,
        resolved_template_paths,
        n_manually_excluded,
        manual_decisions_bound,
        review_bypassed,
        manual_decisions_path,
    ) = _load_pooled_group_waveforms(
        waveform_paths,
        template_paths,
        manual_decisions_path,
        allow_unbound_manual_decisions,
        ignore_manual_curation,
        recordings_path,
        wave_cfg,
    )
    quality_columns = [
        column
        for column in ("unit_id", "quality_tier", "quality_tier_enhanced", "duplicate_candidate_exclude")
        if column in combined
    ]
    clustering = cluster_waveform_features_detailed(
        combined.drop(
            columns=[
                column
                for column in (
                    "quality_tier",
                    "quality_tier_enhanced",
                    "duplicate_candidate_exclude",
                    "source_unit_id",
                    "local_waveform_cluster",
                )
                if column in combined
            ]
        ),
        combined[quality_columns],
        wave_cfg,
    )
    source_keys = combined[["unit_id", "source_unit_id", "local_waveform_cluster"]]
    assignments = clustering.assignments.merge(source_keys, on="unit_id", how="left", validate="one_to_one")
    assignments["cluster_unit_key"] = assignments["unit_id"]
    assignments["unit_id"] = assignments["source_unit_id"]
    assignments = assignments.drop(columns="source_unit_id")

    output_dir = _mkdir(output_dir)
    assignments.to_parquet(output_dir / "global_waveform_cluster_assignments.parquet", index=False)
    clustering.centers.to_parquet(output_dir / "global_waveform_cluster_centers.parquet", index=False)
    clustering.model_diagnostics.to_parquet(
        output_dir / "global_waveform_cluster_model_diagnostics.parquet", index=False
    )
    clustering.sensitivity_assignments.to_parquet(
        output_dir / "global_waveform_cluster_sensitivity_assignments.parquet", index=False
    )
    clustering.feature_manifest.to_parquet(
        output_dir / "global_waveform_cluster_feature_manifest.parquet", index=False
    )
    pooled_pca_diagnostics.to_parquet(
        output_dir / "global_waveform_cluster_pca_explained_variance.parquet", index=False
    )
    clustering.selection_summary.to_parquet(
        output_dir / "global_waveform_cluster_selection_summary.parquet", index=False
    )
    clustering.feature_modality_diagnostics.to_parquet(
        output_dir / "global_waveform_cluster_feature_modality_diagnostics.parquet", index=False
    )

    concordance, loro_assignments, loro_summary = _compute_group_waveform_loro(
        combined, assignments, clustering, pooled_templates, wave_cfg
    )
    concordance.to_parquet(output_dir / "global_vs_local_waveform_concordance.parquet", index=False)
    loro_assignments.to_parquet(output_dir / "leave_one_recording_out_waveform_assignments.parquet", index=False)
    loro_summary.to_parquet(output_dir / "leave_one_recording_out_waveform_stability.parquet", index=False)

    write_run_manifest(
        run_manifest_path(output_dir),
        command="cluster-waveforms-group",
        inputs=[
            *waveform_paths,
            *resolved_template_paths,
            *([manual_decisions_path] if manual_decisions_path is not None else []),
            *([recordings_path] if recordings_path is not None else []),
            *(
                candidate
                for path in dict.fromkeys(item.parent for item in waveform_paths)
                for candidate in (path / AUTOMATIC_METRICS_NAME, path / CURATED_METRICS_NAME)
                if candidate.exists()
            ),
        ],
        config=cfg,
        extra={
            "output_fingerprints": {
                name: input_fingerprint(output_dir / name)
                for name in (
                    "global_waveform_cluster_assignments.parquet",
                    "global_waveform_cluster_centers.parquet",
                    "global_waveform_cluster_selection_summary.parquet",
                )
            },
            "n_recordings": int(assignments["recording_id"].nunique()),
            "n_units": len(assignments),
            "n_clusters": int(clustering.selection_summary.iloc[0]["selected_k"]),
            "waveform_clustering_outcome": str(clustering.selection_summary.iloc[0]["outcome"]),
            "waveform_clustering_selection_reason": str(
                clustering.selection_summary.iloc[0]["selection_reason"]
            ),
            "labels_are_shared_across_recordings": True,
            "leave_one_recording_out_stability_computed": bool(not loro_summary.empty),
            "waveform_pca_basis": waveform_pca_basis,
            "n_pooled_template_tables": len(resolved_template_paths),
            "n_manually_excluded_units": n_manually_excluded,
            "manual_decisions_bound_to_current_metrics": manual_decisions_bound,
            "manual_review_bypassed": review_bypassed,
        },
    )
    typer.echo(
        f"Global waveform clustering complete: {len(assignments)} units from "
        f"{assignments['recording_id'].nunique()} recordings"
    )


def _resolve_baseline_activity_inputs(
    spike_paths: list[Path],
    bad_interval_paths: list[Path] | None,
    pulse_paths: list[Path] | None,
    unit_quality_paths: list[Path] | None,
    quality_tiers: str,
    *,
    ignore_manual_curation: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, list[Path], pd.DataFrame | None, list[Path]]:
    """Load spikes, bad intervals, sibling pulses, and optional curated unit universe."""
    from ..paths import AUTOMATIC_METRICS_NAME, CURATED_METRICS_NAME
    from ..waveform_review import verify_manual_curation_freshness

    spikes = _read_many_tables(spike_paths)
    bad_intervals = _read_many_tables(bad_interval_paths)
    resolved_pulse_paths: list[Path] = list(pulse_paths or [])
    if not resolved_pulse_paths and bad_interval_paths:
        for bi_path in bad_interval_paths:
            sib = _resolve_pulses_path(None, bad_intervals_path=bi_path)
            if sib is not None and sib not in resolved_pulse_paths:
                resolved_pulse_paths.append(sib)
    pulses_df = _read_many_tables(resolved_pulse_paths) if resolved_pulse_paths else None
    curated_units: pd.DataFrame | None = None
    resolved_quality_paths: list[Path] = []
    if unit_quality_paths:
        selected_tiers = [item.strip() for item in quality_tiers.split(",") if item.strip()]
        if not selected_tiers:
            raise typer.BadParameter("--quality-tiers must contain at least one tier")
        for uq_path in unit_quality_paths:
            uq_res = uq_path.expanduser().resolve()
            if not (ignore_manual_curation or manual_curation_ignored()):
                if uq_res.name == CURATED_METRICS_NAME:
                    auto_sib = uq_res.parent / AUTOMATIC_METRICS_NAME
                    if auto_sib.is_file():
                        try:
                            verify_manual_curation_freshness(uq_res, auto_sib)
                        except ValueError as exc:
                            raise typer.BadParameter(str(exc)) from exc
                    resolved_quality_paths.append(uq_res)
                elif uq_res.name == AUTOMATIC_METRICS_NAME:
                    cur_sib = uq_res.parent / CURATED_METRICS_NAME
                    if cur_sib.is_file():
                        try:
                            verify_manual_curation_freshness(cur_sib, uq_res)
                        except ValueError as exc:
                            raise typer.BadParameter(str(exc)) from exc
                        resolved_quality_paths.append(cur_sib)
                    else:
                        resolved_quality_paths.append(uq_res)
                else:
                    resolved_quality_paths.append(uq_res)
            else:
                resolved_quality_paths.append(uq_res)
        quality = _read_many_tables(resolved_quality_paths)
        selected_mask = quality["quality_tier"].isin(selected_tiers)
        if "quality_tier_enhanced" in quality:
            selected_mask |= quality["quality_tier_enhanced"].isin(selected_tiers)
        curated_units = quality.loc[selected_mask, ["recording_id", "unit_id"]].copy()
    return spikes, bad_intervals, pulses_df, resolved_pulse_paths, curated_units, resolved_quality_paths


def cluster_baseline_activity_command(
    recordings_path: Annotated[Path, typer.Option("--recordings", exists=True, readable=True)],
    events_path: Annotated[Path, typer.Option("--events", exists=True, readable=True)],
    spike_paths: Annotated[
        list[Path],
        typer.Option(
            "--spikes",
            exists=True,
            readable=True,
            help="Repeat for each recording's sorted_unit_spikes.parquet.",
        ),
    ],
    baseline_label: Annotated[
        str,
        typer.Option("--baseline-label", help="Exact reviewed baseline label; treatment periods are excluded."),
    ],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    bad_interval_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--bad-intervals",
            exists=True,
            readable=True,
            help="Repeat for each recording; exact clean intervals are required.",
        ),
    ] = None,
    unit_quality_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--unit-quality",
            exists=True,
            readable=True,
            help=(
                "Optional: repeat for each recording's unit_quality_metrics"
                "[_manual_curated].parquet. Widens the unit universe to the "
                "full curated list so curated zero-spike units are excluded "
                "explicitly (reason no_baseline_spikes) instead of being "
                "silently absent."
            ),
        ),
    ] = None,
    quality_tiers: Annotated[
        str,
        typer.Option("--quality-tiers", help="Tiers defining curated units when --unit-quality is supplied."),
    ] = "SUA_strict,SUA_lenient",
    label_column: Annotated[str, typer.Option("--label-column")] = "phase",
    pulse_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--pulses",
            exists=True,
            readable=True,
            help="Optional: repeat for each recording's stim_pulses.parquet so baseline test pulses are subtracted.",
        ),
    ] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    ignore_manual_curation: Annotated[
        bool,
        typer.Option("--ignore-manual-curation", help="Bypass curated-metrics freshness/upgrade checks."),
    ] = False,
) -> None:
    """Fit group-blind SUA activity phenotypes from declared baseline only."""
    cfg = load_config(config)
    activity_cfg = {**cfg.get("features", {}), **cfg.get("baseline_activity_clustering", {})}
    (
        spikes,
        bad_intervals,
        pulses_df,
        resolved_pulse_paths,
        curated_units,
        resolved_quality_paths,
    ) = _resolve_baseline_activity_inputs(
        spike_paths,
        bad_interval_paths,
        pulse_paths,
        unit_quality_paths,
        quality_tiers,
        ignore_manual_curation=ignore_manual_curation,
    )
    events = read_table(events_path)
    recordings = read_table(recordings_path)
    features = compute_baseline_activity_features(
        spikes,
        events,
        baseline_label=baseline_label,
        label_column=label_column,
        bad_intervals=bad_intervals,
        config=activity_cfg,
        curated_units=curated_units,
        pulses=pulses_df,
    )
    result = cluster_baseline_activity(features, recordings, activity_cfg)
    output_dir = _mkdir(output_dir)
    for name, table in (
        ("baseline_activity_features", features),
        ("baseline_activity_cluster_assignments", result.assignments),
        ("baseline_activity_cluster_centers", result.centers),
        ("baseline_activity_cluster_model_diagnostics", result.model_diagnostics),
        ("baseline_activity_cluster_feature_manifest", result.feature_manifest),
        ("baseline_activity_cluster_exclusions", result.exclusions),
        ("baseline_activity_cluster_selection_summary", result.selection_summary),
    ):
        _write_table_pair(output_dir, name, table)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="cluster-baseline-activity",
        metadata_inputs={"recordings": recordings_path, "events": events_path},
        inputs=[
            recordings_path,
            events_path,
            *spike_paths,
            *(bad_interval_paths or []),
            *resolved_pulse_paths,
            *resolved_quality_paths,
        ],
        config={
            "baseline_label": baseline_label,
            "label_column": label_column,
            "baseline_activity_clustering": activity_cfg,
        },
        pipeline_config=cfg,
        extra={
            "curated_unit_universe_supplied": curated_units is not None,
            "n_curated_units": int(len(curated_units)) if curated_units is not None else 0,
            "phase_scope": "declared_baseline_only",
            "group_labels_used_for_clustering": False,
            "treatment_or_washout_features_used": False,
            "stationarity_metrics_used_for_clustering": False,
            "n_units": int(len(result.assignments)),
            "selection": (
                result.selection_summary.iloc[0].to_dict() if not result.selection_summary.empty else {}
            ),
        },
    )
    outcome_label = (
        str(result.selection_summary.iloc[0]["outcome"])
        if not result.selection_summary.empty and "outcome" in result.selection_summary.columns
        else "empty"
    )
    typer.echo(
        "Baseline activity clustering complete: "
        f"{len(result.assignments)} units; "
        f"{outcome_label}"
    )


def cluster_hierarchical_taxonomy_command(
    recordings_path: Annotated[Path, typer.Option("--recordings", exists=True, readable=True)],
    events_path: Annotated[Path, typer.Option("--events", exists=True, readable=True)],
    spike_paths: Annotated[
        list[Path],
        typer.Option(
            "--spikes",
            exists=True,
            readable=True,
            help="Repeat for each recording's sorted_unit_spikes.parquet.",
        ),
    ],
    baseline_label: Annotated[
        str,
        typer.Option("--baseline-label", help="Exact reviewed baseline label; treatment periods are excluded."),
    ],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    waveform_classes_path: Annotated[
        Path | None,
        typer.Option(
            "--waveform-classes",
            exists=True,
            readable=True,
            help=(
                "Group global_waveform_cluster_assignments.parquet. Preferred "
                "over --waveform-table: its labels come from ONE fitted model "
                "shared across recordings, so waveform_class_2 means the same "
                "morphology stratum in every slice."
            ),
        ),
    ] = None,
    waveform_table_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--waveform-table",
            exists=True,
            readable=True,
            help=(
                "Repeat for each recording's putative_waveform_classes.parquet. "
                "Used only when --waveform-classes is absent."
            ),
        ),
    ] = None,
    bad_interval_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--bad-intervals",
            exists=True,
            readable=True,
            help="Repeat for each recording; exact clean intervals are required.",
        ),
    ] = None,
    unit_quality_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--unit-quality",
            exists=True,
            readable=True,
            help=(
                "Optional: repeat for each recording's unit_quality_metrics"
                "[_manual_curated].parquet. Widens the unit universe to the "
                "full curated list so curated zero-spike units are excluded "
                "explicitly (reason no_baseline_spikes) instead of being "
                "silently absent."
            ),
        ),
    ] = None,
    quality_tiers: Annotated[
        str,
        typer.Option("--quality-tiers", help="Tiers defining curated units when --unit-quality is supplied."),
    ] = "SUA_strict,SUA_lenient",
    label_column: Annotated[str, typer.Option("--label-column")] = "phase",
    pulse_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--pulses",
            exists=True,
            readable=True,
            help="Optional: repeat for each recording's stim_pulses.parquet so baseline test pulses are subtracted.",
        ),
    ] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    ignore_manual_curation: Annotated[
        bool,
        typer.Option("--ignore-manual-curation", help="Bypass curated-metrics freshness/upgrade checks."),
    ] = False,
) -> None:
    """Fit the two-level taxonomy: W strata (verbatim) x within-stratum activity."""
    cfg = load_config(config)
    taxonomy_cfg = {
        **cfg.get("features", {}),
        **cfg.get("baseline_activity_clustering", {}),
        **cfg.get("hierarchical_taxonomy", {}),
    }
    if waveform_classes_path is None and not waveform_table_paths:
        raise typer.BadParameter(
            "supply --waveform-classes (preferred) or one or more "
            "--waveform-table; level 1 consumes an existing waveform solution "
            "and never fits one"
        )
    if waveform_classes_path is not None:
        waveform_classes = read_table(waveform_classes_path)
        waveform_source = "global_waveform_cluster_assignments"
        waveform_inputs = [waveform_classes_path]
        if waveform_table_paths:
            typer.echo(
                "Note: --waveform-classes supplied, so "
                f"{len(waveform_table_paths)} per-recording --waveform-table "
                "input(s) were NOT used (the group solution is preferred "
                "because its labels share one fitted model)."
            )
    else:
        waveform_classes = _read_many_tables(waveform_table_paths)
        waveform_source = "per_recording_putative_waveform_classes"
        waveform_inputs = list(waveform_table_paths or [])

    (
        spikes,
        bad_intervals,
        pulses_df,
        resolved_pulse_paths,
        curated_units,
        resolved_quality_paths,
    ) = _resolve_baseline_activity_inputs(
        spike_paths,
        bad_interval_paths,
        pulse_paths,
        unit_quality_paths,
        quality_tiers,
        ignore_manual_curation=ignore_manual_curation,
    )
    events = read_table(events_path)
    recordings = read_table(recordings_path)
    features = compute_baseline_activity_features(
        spikes,
        events,
        baseline_label=baseline_label,
        label_column=label_column,
        bad_intervals=bad_intervals,
        config=taxonomy_cfg,
        curated_units=curated_units,
        pulses=pulses_df,
    )
    result = cluster_hierarchical_taxonomy(
        features,
        waveform_classes,
        recordings,
        taxonomy_cfg,
        waveform_source=waveform_source,
    )
    output_dir = _mkdir(output_dir)
    for name, table in (
        ("hierarchical_taxonomy_baseline_activity_features", features),
        ("hierarchical_taxonomy_assignments", result.assignments),
        ("hierarchical_taxonomy_stratum_summary", result.stratum_summary),
        ("hierarchical_taxonomy_level2_model_diagnostics", result.level2_model_diagnostics),
        ("hierarchical_taxonomy_exclusions", result.exclusions),
        ("hierarchical_taxonomy_feature_manifest", result.feature_manifest),
        ("hierarchical_taxonomy_selection_summary", result.selection_summary),
        ("hierarchical_taxonomy_group_blindness_manifest", result.group_blindness_manifest),
    ):
        _write_table_pair(output_dir, name, table)
    manifest_row = (
        result.group_blindness_manifest.iloc[0].to_dict() if not result.group_blindness_manifest.empty else {}
    )
    n_subdivided = int(
        result.selection_summary.get("stratum_subdivided", pd.Series(dtype=bool)).fillna(False).sum()
    )
    write_run_manifest(
        run_manifest_path(output_dir),
        command="cluster-hierarchical-taxonomy",
        metadata_inputs={"recordings": recordings_path, "events": events_path},
        inputs=[
            recordings_path,
            events_path,
            *spike_paths,
            *waveform_inputs,
            *(bad_interval_paths or []),
            *resolved_pulse_paths,
            *resolved_quality_paths,
        ],
        config={
            "baseline_label": baseline_label,
            "label_column": label_column,
            "hierarchical_taxonomy": taxonomy_cfg,
        },
        pipeline_config=cfg,
        extra={
            "curated_unit_universe_supplied": curated_units is not None,
            "n_curated_units": int(len(curated_units)) if curated_units is not None else 0,
            "waveform_source": waveform_source,
            "level1_refit": False,
            "level1_selected_method": "waveform_view_validated_solution",
            "phase_scope": "declared_baseline_only",
            "group_label_used": False,
            "response_or_treatment_features_used": False,
            "waveform_used_as_level1_stratum_only": True,
            "n_units": int(len(result.assignments)),
            "n_strata": int(len(result.selection_summary)),
            "n_subdivided_strata": n_subdivided,
            "group_blindness_manifest": manifest_row,
        },
    )
    typer.echo(
        "Hierarchical taxonomy complete: "
        f"{len(result.assignments)} units; "
        f"{len(result.selection_summary)} stratum(s); "
        f"{n_subdivided} subdivided"
    )


def _run_trajectory_permutations(
    trajectory_path: Path | None,
    trajectory_first: str | None,
    trajectory_second: str | None,
    paired: bool,
    downstream_cfg: dict,
    cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run optional trajectory cluster permutation tests across (view, phenotype) curves."""
    if trajectory_path is None:
        return pd.DataFrame(), pd.DataFrame()
    if trajectory_first is None or trajectory_second is None:
        raise typer.BadParameter(
            "--trajectory-first and --trajectory-second are required with --trajectory-table"
        )
    curves = read_table(trajectory_path)
    missing = sorted({"view", "phenotype"} - set(curves))
    if missing:
        raise typer.BadParameter(f"trajectory table is missing: {missing}")

    trajectory_results: list[pd.DataFrame] = []
    trajectory_coverage: list[pd.DataFrame] = []
    for (view, phenotype), subset in curves.groupby(["view", "phenotype"], observed=True):
        result, coverage = trajectory_cluster_permutation_test(
            subset,
            first=trajectory_first,
            second=trajectory_second,
            design="paired" if paired else "independent",
            n_permutations=int(downstream_cfg.get("permutations", 2000)),
            random_seed=int(downstream_cfg.get("random_seed", cfg.get("project", {}).get("random_seed", 0))),
            minimum_bin_coverage=float(downstream_cfg.get("minimum_trajectory_bin_coverage", 0.80)),
        )
        if not result.empty:
            result["view"] = view
            result["phenotype"] = phenotype
            trajectory_results.append(result)
        if not coverage.empty:
            coverage["view"] = view
            coverage["phenotype"] = phenotype
            trajectory_coverage.append(coverage)
    return (
        pd.concat(trajectory_results, ignore_index=True) if trajectory_results else pd.DataFrame(),
        pd.concat(trajectory_coverage, ignore_index=True) if trajectory_coverage else pd.DataFrame(),
    )


def sua_cluster_downstream_command(
    recordings_path: Annotated[Path, typer.Option("--recordings", exists=True, readable=True)],
    events_path: Annotated[Path, typer.Option("--events", exists=True, readable=True)],
    feature_paths: Annotated[
        list[Path],
        typer.Option(
            "--features",
            exists=True,
            readable=True,
            help="Repeat for each unit_condition_features.parquet.",
        ),
    ],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    waveform_classes_path: Annotated[
        Path | None, typer.Option("--waveform-classes", exists=True, readable=True)
    ] = None,
    baseline_activity_path: Annotated[
        Path | None, typer.Option("--baseline-activity-classes", exists=True, readable=True)
    ] = None,
    hierarchical_taxonomy_path: Annotated[
        Path | None,
        typer.Option(
            "--hierarchical-taxonomy-classes",
            exists=True,
            readable=True,
            help=(
                "hierarchical_taxonomy_assignments.parquet. Labels are used "
                "fixed: this stage never refits or renames them."
            ),
        ),
    ] = None,
    pharmacodynamic_paths: Annotated[
        list[Path] | None, typer.Option("--pharmacodynamic-patterns", exists=True, readable=True)
    ] = None,
    evoked_paths: Annotated[
        list[Path] | None, typer.Option("--evoked-response-classes", exists=True, readable=True)
    ] = None,
    network_edge_paths: Annotated[
        list[Path] | None, typer.Option("--network-edges", exists=True, readable=True)
    ] = None,
    primary_view: Annotated[
        str,
        typer.Option(
            "--primary-view",
            help="none or a prespecified supplied view; never chosen by group difference.",
        ),
    ] = "none",
    network_view: Annotated[
        str,
        typer.Option("--network-view", help="Explicit supplied view or none; auto is prohibited."),
    ] = "none",
    paired: Annotated[bool, typer.Option("--paired/--independent")] = False,
    label_column: Annotated[str, typer.Option("--label-column")] = "phase",
    trajectory_path: Annotated[
        Path | None,
        typer.Option(
            "--trajectory-table",
            exists=True,
            readable=True,
            help=(
                "Optional inference-unit curves with group, view, phenotype, "
                "time_bin_center_s, and value columns."
            ),
        ),
    ] = None,
    trajectory_first: Annotated[str | None, typer.Option("--trajectory-first")] = None,
    trajectory_second: Annotated[str | None, typer.Option("--trajectory-second")] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
) -> None:
    """Run animal/donor-level inference with fixed group-blind SUA labels."""
    cfg = load_config(config)
    recordings = read_table(recordings_path)
    events = read_table(events_path)
    features = _read_many_tables(feature_paths)
    if label_column not in features and label_column in events:
        event_labels = events[["recording_id", "event_id", label_column]].drop_duplicates()
        features = features.merge(event_labels, on=["recording_id", "event_id"], how="left", validate="many_to_one")
    views: dict[str, pd.DataFrame] = {}
    if waveform_classes_path is not None:
        views["waveform"] = read_table(waveform_classes_path)
    if baseline_activity_path is not None:
        views["baseline_activity"] = read_table(baseline_activity_path)
    if hierarchical_taxonomy_path is not None:
        views["hierarchical_taxonomy"] = read_table(hierarchical_taxonomy_path)
    if pharmacodynamic_paths:
        views["pharmacodynamic"] = _read_many_tables(pharmacodynamic_paths)
    if evoked_paths:
        views["evoked"] = _read_many_tables(evoked_paths)
    if not views:
        raise typer.BadParameter("Supply at least one fixed SUA phenotype assignment table")
    if network_view == "auto":
        raise typer.BadParameter("--network-view auto is prohibited; explicitly name a supplied view")
    if primary_view == "auto":
        raise typer.BadParameter("--primary-view auto is prohibited; explicitly name a supplied view or 'none'")
    if trajectory_path is not None:
        if trajectory_first is None or trajectory_second is None:
            raise typer.BadParameter(
                "--trajectory-first and --trajectory-second are required with --trajectory-table"
            )
        traj_preview = read_table(trajectory_path)
        missing_traj = sorted({"view", "phenotype"} - set(traj_preview))
        if missing_traj:
            raise typer.BadParameter(f"trajectory table is missing: {missing_traj}")

    downstream_cfg = cfg.get("cluster_downstream", {})
    tables = run_cluster_downstream(
        recordings,
        features,
        views,
        primary_view=primary_view,
        paired=paired,
        n_permutations=int(downstream_cfg.get("permutations", 2000)),
        random_seed=int(downstream_cfg.get("random_seed", cfg.get("project", {}).get("random_seed", 0))),
        network_edges=_read_many_tables(network_edge_paths),
        network_view=network_view,
        minimum_n_for_test=int(
            downstream_cfg.get("minimum_n_for_test", cfg.get("group", {}).get("minimum_n_for_test", 6))
        ),
        analysis_label_column=label_column,
    )
    output_dir = _mkdir(output_dir)
    for name, table in (
        ("cluster_view_catalog", tables.cluster_view_catalog),
        ("integrated_candidate_units", tables.integrated_units),
        ("composition_recording_level", tables.composition_recording),
        ("composition_inference_unit_level", tables.composition_inference_unit),
        ("composition_group_contrasts", tables.composition_contrasts),
        ("composition_permanova", tables.composition_permanova),
        ("phenotype_diversity", tables.phenotype_diversity),
        ("within_phenotype_inference_unit_level", tables.within_phenotype_inference_unit),
        ("within_phenotype_group_contrasts", tables.within_phenotype_contrasts),
        ("cross_view_reorganization", tables.cross_view_reorganization),
        ("cross_view_group_contrasts", tables.cross_view_contrasts),
        ("network_by_explicit_phenotype", tables.network_by_phenotype),
    ):
        _write_table_pair(output_dir, name, table)

    traj_res, traj_cov = _run_trajectory_permutations(
        trajectory_path, trajectory_first, trajectory_second, paired, downstream_cfg, cfg
    )
    _write_table_pair(output_dir, "trajectory_cluster_permutation", traj_res)
    _write_table_pair(output_dir, "trajectory_bin_coverage", traj_cov)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="sua-cluster-downstream",
        metadata_inputs={"recordings": recordings_path, "events": events_path},
        inputs=[
            recordings_path,
            events_path,
            *feature_paths,
            *([waveform_classes_path] if waveform_classes_path else []),
            *([baseline_activity_path] if baseline_activity_path else []),
            *([hierarchical_taxonomy_path] if hierarchical_taxonomy_path else []),
            *(pharmacodynamic_paths or []),
            *(evoked_paths or []),
            *(network_edge_paths or []),
            *([trajectory_path] if trajectory_path else []),
        ],
        config={
            "primary_view": primary_view,
            "network_view": network_view,
            "paired": paired,
            "label_column": label_column,
            "cluster_downstream": downstream_cfg,
        },
        pipeline_config=cfg,
        extra={
            "labels_refit": False,
            "composition_includes_unassigned_part": True,
            "network_view_auto_selection": False,
            "inference_level": "subject_or_experimental_unit",
        },
    )
    typer.echo(f"SUA cluster downstream complete: {len(tables.cluster_view_catalog)} supplied view(s)")
