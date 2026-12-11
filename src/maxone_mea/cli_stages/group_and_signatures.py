"""Validation, group summary, phenotype signature, and sorter-comparison CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
import typer
import yaml

from ..config import load_config
from ..contracts import read_table, validate_analysis_contracts
from ..group import summarize_experiment_files
from ..paths import run_manifest_path, sorter_from_path
from ..provenance import write_run_manifest
from ..signatures import (
    build_phenotype_matrix,
    fit_disease_signature,
    score_external_signature,
    screen_reversible_features,
)
from ..sorting import load_saved_sorting
from .common import (
    DEFAULT_CONFIG_PATH,
    ConfigOption,
    _mkdir,
    _read_many_tables,
    _save_json,
    _write_table_pair,
)


def validate_command(
    recordings_path: Annotated[Path, typer.Option("--recordings", exists=True, readable=True)],
    events_path: Annotated[Path, typer.Option("--events", exists=True, readable=True)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")] = Path("derivatives/validation"),
    skip_source_check: Annotated[
        bool,
        typer.Option(help="Validate metadata without requiring recording files to be mounted."),
    ] = False,
) -> None:
    """Validate recording/event contracts and biological replicate identifiers."""
    recordings, events, issues, report = validate_analysis_contracts(
        read_table(recordings_path),
        read_table(events_path),
        base_dir=recordings_path.parent,
        require_source_files=not skip_source_check,
    )
    output_dir = _mkdir(output_dir)
    recordings.to_csv(output_dir / "recordings_validated.csv", index=False)
    events.to_csv(output_dir / "events_validated.csv", index=False)
    issues.to_csv(output_dir / "validation_issues.csv", index=False)
    _save_json(output_dir / "validation_report.json", report)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="validate",
        metadata_inputs={"recordings": recordings_path, "events": events_path},
        inputs=[recordings_path, events_path],
        config={"skip_source_check": bool(skip_source_check)},
        extra=report,
    )
    typer.echo(
        f"Validation: {report['n_errors']} error(s), {report['n_warnings']} warning(s); "
        f"{report.get('n_experimental_units', 0)} experimental units"
    )
    if not report["valid"]:
        raise typer.Exit(code=2)


def group_summary_command(
    recordings_path: Annotated[Path, typer.Option("--recordings", exists=True, readable=True)],
    events_path: Annotated[Path, typer.Option("--events", exists=True, readable=True)],
    feature_paths: Annotated[
        list[Path],
        typer.Option("--features", exists=True, readable=True, help="Repeat for each recording."),
    ],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    network_paths: Annotated[
        list[Path] | None,
        typer.Option("--network-summary", exists=True, readable=True),
    ] = None,
    mua_paths: Annotated[
        list[Path] | None,
        typer.Option("--mua-rates", exists=True, readable=True),
    ] = None,
    analysis_plan: Annotated[Path | None, typer.Option("--analysis-plan", exists=True, readable=True)] = None,
) -> None:
    """Aggregate endpoints at the declared experimental-unit level."""
    plan: dict = {}
    if analysis_plan is not None:
        raw_plan = yaml.safe_load(analysis_plan.read_text(encoding="utf-8"))
        if raw_plan is None:
            plan = {}
        elif not isinstance(raw_plan, dict):
            raise typer.BadParameter(
                f"Analysis plan {analysis_plan} must be a YAML mapping, got {type(raw_plan).__name__}"
            )
        else:
            plan = raw_plan
    tables = summarize_experiment_files(
        recordings_path,
        events_path,
        feature_paths,
        network_paths=network_paths,
        mua_paths=mua_paths,
        label_column=str(plan.get("label_column", "phase")),
        contrasts=list(plan.get("contrasts", [])),
        minimum_n_for_test=int(plan.get("minimum_n_for_test", 6)),
        inference_unit_column=str(plan.get("inference_unit", "auto")),
    )
    output_dir = _mkdir(output_dir)
    for name, table in tables.items():
        table.to_parquet(output_dir / f"{name}.parquet", index=False)
        table.to_csv(output_dir / f"{name}.csv", index=False)
    diagnostics = tables.get("contrast_diagnostics")
    contrast_warnings = (
        diagnostics.loc[diagnostics["status"] != "ok"]
        if diagnostics is not None and not diagnostics.empty
        else pd.DataFrame()
    )
    inf_tbl = tables["inference_unit_level"]
    unit_type = str(inf_tbl["inference_unit_type"].iloc[0]) if not inf_tbl.empty else "none"
    summary_payload = {
        "replicate_level": unit_type,
        "label_column": plan.get("label_column", "phase"),
        "minimum_n_for_test": int(plan.get("minimum_n_for_test", 6)),
        "multiplicity": "Benjamini-Hochberg across executed paired contrasts",
        "n_recording_rows": len(tables["recording_level"]),
        "n_experimental_unit_rows": len(tables["experimental_unit_level"]),
        "n_inference_unit_rows": len(inf_tbl),
        "n_contrast_warnings": int(len(contrast_warnings)),
    }
    _save_json(output_dir / "group_summary.json", summary_payload)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="group-summary",
        metadata_inputs={"recordings": recordings_path, "events": events_path},
        inputs=[
            recordings_path,
            events_path,
            *feature_paths,
            *(network_paths or []),
            *(mua_paths or []),
            *([analysis_plan] if analysis_plan else []),
        ],
        config={"analysis_plan": plan},
        extra=summary_payload,
    )
    for row in contrast_warnings.itertuples(index=False):
        typer.echo(f"WARNING: contrast {row.contrast!r} produced no result ({row.status}): {row.detail}")
    n_units = inf_tbl["inference_unit_id"].nunique() if not inf_tbl.empty else 0
    typer.echo(f"Group summary complete: {n_units} inference units ({unit_type})")


def _fit_and_write_disease_signatures(
    output_dir: Path,
    tables,
    plan: dict,
    signature_cfg: dict,
) -> tuple[object, pd.DataFrame, int, str]:
    """Run reversal screen, circular-selection audit, and disease signature fitting."""
    for name, table in (
        ("phenotype_recording_level", tables.recording_level),
        ("phenotype_experimental_unit_level", tables.experimental_unit_level),
        ("phenotype_inference_unit_level", tables.inference_unit_level),
        ("phenotype_feature_catalog", tables.feature_catalog),
        ("phenotype_diagnostics", tables.diagnostics),
    ):
        _write_table_pair(output_dir, name, table)

    reversal = screen_reversible_features(
        tables.inference_unit_level,
        tables.feature_catalog,
        plan,
        signature_cfg,
    )
    _write_table_pair(output_dir, "feature_reversal_statistics", reversal)

    plan_model_features = [str(item) for item in (plan.get("model_features") or [])]
    screen_selected: set[str] = set()
    if not reversal.empty and "selected_reversible_feature" in reversal.columns:
        screen_selected = set(
            reversal.loc[
                reversal["selected_reversible_feature"].fillna(False).astype(bool),
                "feature",
            ].astype(str)
        )
    model_features_overlap_with_screen = sorted(set(plan_model_features) & screen_selected)
    if model_features_overlap_with_screen:
        typer.echo(
            "WARNING: signature-plan model_features overlap the reversal "
            f"screen's selected features: {model_features_overlap_with_screen}. "
            "Hand-picking model features that were selected by the reversal "
            "screen constitutes circular selection — the reversal evidence for "
            "these features must not be reported as independent validation.",
            err=True,
        )
    try:
        signature = fit_disease_signature(
            tables.inference_unit_level,
            tables.feature_catalog,
            plan,
            signature_cfg,
        )
    except ValueError as error:
        _save_json(
            output_dir / "signature_model_status.json",
            {
                "status": "not_fitted",
                "reason": str(error),
                "feature_screen_completed": True,
            },
        )
        raise typer.BadParameter(str(error)) from error

    for name, table in (
        ("signature_cv_predictions", signature.cv_predictions),
        ("signature_model_performance", signature.model_performance),
        ("signature_model_coefficients", signature.coefficients),
        ("sample_disease_scores", signature.sample_scores),
        ("compound_screen_scores", signature.intervention_scores),
    ):
        _write_table_pair(output_dir, name, table)
    signature.model_artifact["model_features_overlap_with_screen"] = model_features_overlap_with_screen
    _save_json(output_dir / "disease_signature_model.json", signature.model_artifact)
    selected = int(reversal["selected_reversible_feature"].sum()) if not reversal.empty else 0
    inference_type = str(tables.inference_unit_level["inference_unit_type"].iloc[0])
    _save_json(
        output_dir / "signature_summary.json",
        {
            "status": "complete",
            "inference_unit_type": inference_type,
            "n_inference_units": int(tables.inference_unit_level["inference_unit_id"].nunique()),
            "n_candidate_features": int(len(tables.feature_catalog)),
            "n_selected_reversible_feature_intervention_pairs": selected,
            "validation_scope": signature.model_artifact["validation_scope"],
            "external_validation_required": True,
            "toxicity_or_viability_assessed": False,
        },
    )
    return signature, reversal, selected, inference_type


def phenotype_signatures_command(
    recordings_path: Annotated[Path, typer.Option("--recordings", exists=True, readable=True)],
    events_path: Annotated[Path, typer.Option("--events", exists=True, readable=True)],
    feature_paths: Annotated[
        list[Path],
        typer.Option(
            "--features",
            exists=True,
            readable=True,
            help="Repeat for each recording's unit_condition_features.parquet.",
        ),
    ],
    signature_plan: Annotated[
        Path,
        typer.Option(
            "--signature-plan",
            exists=True,
            readable=True,
            help="Reviewed healthy/disease, baseline, and intervention labels.",
        ),
    ],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    network_paths: Annotated[
        list[Path] | None,
        typer.Option("--network-summary", exists=True, readable=True),
    ] = None,
    mua_paths: Annotated[
        list[Path] | None,
        typer.Option("--mua-rates", exists=True, readable=True),
    ] = None,
    lfp_paths: Annotated[
        list[Path] | None,
        typer.Option("--lfp-band-power", exists=True, readable=True),
    ] = None,
    waveform_classes_path: Annotated[
        Path | None,
        typer.Option(
            "--waveform-classes",
            exists=True,
            readable=True,
            help=(
                "Prefer global_waveform_cluster_assignments.parquet so class "
                "labels are shared across recordings."
            ),
        ),
    ] = None,
    hierarchical_taxonomy_classes_path: Annotated[
        Path | None,
        typer.Option(
            "--hierarchical-taxonomy-classes",
            exists=True,
            readable=True,
            help="Baseline taxonomy leaves for descriptive phenotype summaries.",
        ),
    ] = None,
    baseline_activity_classes_path: Annotated[
        Path | None,
        typer.Option(
            "--baseline-activity-classes",
            exists=True,
            readable=True,
            help=(
                "Baseline-only A phenotypes; eligible for the baseline disease "
                "axis because treatment/washout data were excluded during fit."
            ),
        ),
    ] = None,
    pharmacodynamic_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--pharmacodynamic-patterns",
            exists=True,
            readable=True,
            help=(
                "Optional post-treatment P labels. They are descriptive and "
                "forbidden from baseline disease-axis training."
            ),
        ),
    ] = None,
    endpoint_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--endpoint-table",
            exists=True,
            readable=True,
            help=(
                "Optional recording/event tables such as evoked or spatial "
                "features; each filename becomes a feature prefix."
            ),
        ),
    ] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
) -> None:
    """Discover reversible endpoints and fit a subject-grouped disease axis."""
    cfg = load_config(config)
    raw_plan = yaml.safe_load(signature_plan.read_text(encoding="utf-8"))
    if raw_plan is None:
        plan = {}
    elif not isinstance(raw_plan, dict):
        raise typer.BadParameter(
            f"Signature plan {signature_plan} must be a YAML mapping, got {type(raw_plan).__name__}"
        )
    else:
        plan = raw_plan
    required_plan = {"healthy_group", "disease_group", "baseline_label", "interventions"}
    missing_plan = sorted(required_plan - set(plan))
    if missing_plan:
        raise typer.BadParameter(f"Signature plan is missing required keys: {missing_plan}")
    signature_cfg = cfg.get("phenotype_signatures", {})
    endpoint_tables: dict[str, pd.DataFrame] = {}
    for path in endpoint_paths or []:
        source = path.stem
        if source in endpoint_tables:
            source = f"{path.parent.name}_{source}"
        if source in endpoint_tables:
            raise typer.BadParameter(f"Endpoint table names are not unique after prefix resolution: {path}")
        endpoint_tables[source] = read_table(path)
    tables = build_phenotype_matrix(
        read_table(recordings_path),
        read_table(events_path),
        _read_many_tables(feature_paths),
        network_summary=_read_many_tables(network_paths),
        mua_rates=_read_many_tables(mua_paths),
        lfp_band_power=_read_many_tables(lfp_paths),
        waveform_classes=(read_table(waveform_classes_path) if waveform_classes_path is not None else None),
        baseline_activity_classes=(
            read_table(baseline_activity_classes_path) if baseline_activity_classes_path is not None else None
        ),
        hierarchical_taxonomy_classes=(
            read_table(hierarchical_taxonomy_classes_path) if hierarchical_taxonomy_classes_path else None
        ),
        pharmacodynamic_patterns=_read_many_tables(pharmacodynamic_paths),
        endpoint_tables=endpoint_tables,
        label_column=str(plan.get("label_column", "phase")),
        inference_unit_column=str(plan.get("inference_unit", cfg.get("group", {}).get("inference_unit", "auto"))),
        config=signature_cfg,
    )
    output_dir = _mkdir(output_dir)
    signature, _, selected, inference_type = _fit_and_write_disease_signatures(
        output_dir, tables, plan, signature_cfg
    )
    inputs = [
        recordings_path,
        events_path,
        signature_plan,
        *feature_paths,
        *(network_paths or []),
        *(mua_paths or []),
        *(lfp_paths or []),
        *([waveform_classes_path] if waveform_classes_path else []),
        *([baseline_activity_classes_path] if baseline_activity_classes_path else []),
        *([hierarchical_taxonomy_classes_path] if hierarchical_taxonomy_classes_path else []),
        *(pharmacodynamic_paths or []),
        *(endpoint_paths or []),
    ]
    write_run_manifest(
        run_manifest_path(output_dir),
        command="phenotype-signatures",
        metadata_inputs={"recordings": recordings_path, "events": events_path},
        inputs=inputs,
        config={"pipeline": cfg, "signature_plan": plan},
        pipeline_config=cfg,
        extra={
            "inference_unit_type": inference_type,
            "n_model_features": len(signature.model_artifact["features"]),
            "external_validation_required": True,
            "feature_selection_and_modeling_note": (
                "The disease axis is trained only on healthy/disease baseline "
                "rows; intervention labels are projected after model freezing."
            ),
        },
    )
    typer.echo(
        "Phenotype signature complete: "
        f"{len(signature.model_artifact['features'])} model features, "
        f"{selected} reversible feature/intervention pair(s)"
    )


def score_phenotype_signature_command(
    phenotype_path: Annotated[Path, typer.Option("--phenotype-matrix", exists=True, readable=True)],
    model_path: Annotated[Path, typer.Option("--model", exists=True, readable=True)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    signature_plan: Annotated[Path | None, typer.Option("--signature-plan", exists=True, readable=True)] = None,
    off_axis_weight: Annotated[float, typer.Option("--off-axis-weight")] = 0.25,
) -> None:
    """Apply a frozen disease signature to an independent validation cohort."""
    phenotype = read_table(phenotype_path)
    artifact = json.loads(model_path.read_text(encoding="utf-8"))
    if signature_plan is not None:
        raw_ext_plan = yaml.safe_load(signature_plan.read_text(encoding="utf-8"))
        if raw_ext_plan is None:
            plan = {}
        elif not isinstance(raw_ext_plan, dict):
            raise typer.BadParameter(
                f"Signature plan {signature_plan} must be a YAML mapping, got {type(raw_ext_plan).__name__}"
            )
        else:
            plan = raw_ext_plan
    else:
        plan = None
    scored, summary = score_external_signature(
        phenotype,
        artifact,
        intervention_plan=plan,
        off_axis_weight=off_axis_weight,
    )
    output_dir = _mkdir(output_dir)
    _write_table_pair(output_dir, "external_sample_disease_scores", scored)
    if not summary.empty:
        _write_table_pair(output_dir, "external_compound_screen_scores", summary)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="score-phenotype-signature",
        inputs=[phenotype_path, model_path, *([signature_plan] if signature_plan else [])],
        config={"off_axis_weight": off_axis_weight, "model_schema_version": artifact.get("schema_version")},
        extra={
            "n_scored_rows": len(scored),
            "model_refit": False,
            "application_scope": "frozen_external_application",
        },
    )
    typer.echo(f"Applied frozen phenotype signature to {len(scored)} row(s)")


def compare_sorters_command(
    primary_path: Annotated[Path, typer.Option("--primary", exists=True, readable=True)],
    comparison_paths: Annotated[
        list[Path],
        typer.Option(
            "--comparison",
            exists=True,
            readable=True,
            help="Repeat for each comparison sorter's saved sorting folder.",
        ),
    ],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    delta_time_ms: Annotated[float, typer.Option("--delta-time-ms")] = 0.4,
    match_score: Annotated[float, typer.Option("--match-score")] = 0.5,
    chance_score: Annotated[float, typer.Option("--chance-score")] = 0.1,
) -> None:
    """Quantify unit/spike agreement between the primary and comparison sorters."""
    from spikeinterface.comparison import compare_two_sorters

    primary = load_saved_sorting(primary_path)
    output_dir = _mkdir(output_dir)
    match_parts = []
    summary_rows = []
    for comparison_path in comparison_paths:
        comparison_name = sorter_from_path(comparison_path) or comparison_path.parent.name
        other = load_saved_sorting(comparison_path)
        comparison = compare_two_sorters(
            primary,
            other,
            sorting1_name="primary",
            sorting2_name=comparison_name,
            delta_time=float(delta_time_ms),
            match_score=float(match_score),
            chance_score=float(chance_score),
            agreement_method="count",
        )
        match_12, _ = comparison.get_matching()
        rows = []
        match_cols = [
            "comparison_sorter",
            "primary_unit_id",
            "comparison_unit_id",
            "agreement_score",
            "matched_at_threshold",
        ]
        for primary_unit_id, comparison_unit_id in match_12.items():
            is_matched = pd.notna(comparison_unit_id) and comparison_unit_id not in (-1, "-1", "", None)
            agreement = (
                float(comparison.get_agreement_fraction(primary_unit_id, comparison_unit_id))
                if is_matched
                else 0.0
            )
            rows.append(
                {
                    "comparison_sorter": comparison_name,
                    "primary_unit_id": str(primary_unit_id),
                    "comparison_unit_id": (str(comparison_unit_id) if is_matched else pd.NA),
                    "agreement_score": agreement,
                    "matched_at_threshold": bool(is_matched and agreement >= float(match_score)),
                }
            )
        current_matches = pd.DataFrame(rows, columns=match_cols)
        match_parts.append(current_matches)
        n_matched = int(current_matches["matched_at_threshold"].sum())
        matched_comparison_units = int(
            current_matches.loc[current_matches["matched_at_threshold"], "comparison_unit_id"].nunique()
        )
        summary_rows.append(
            {
                "comparison_sorter": comparison_name,
                "n_primary_units": int(primary.get_num_units()),
                "n_comparison_units": int(other.get_num_units()),
                "n_primary_units_matched": n_matched,
                "n_comparison_units_matched": matched_comparison_units,
                "fraction_primary_units_matched": (
                    n_matched / primary.get_num_units() if primary.get_num_units() else np.nan
                ),
                "fraction_comparison_units_matched": (
                    matched_comparison_units / other.get_num_units() if other.get_num_units() else np.nan
                ),
                "median_matched_agreement": (
                    float(
                        current_matches.loc[
                            current_matches["matched_at_threshold"],
                            "agreement_score",
                        ].median()
                    )
                    if n_matched
                    else np.nan
                ),
                "delta_time_ms": float(delta_time_ms),
                "match_score_threshold": float(match_score),
                "interpretation": "Sorter agreement is sensitivity evidence, not ground-truth accuracy.",
            }
        )
    matches = (
        pd.concat(match_parts, ignore_index=True)
        if match_parts
        else pd.DataFrame(
            columns=[
                "comparison_sorter",
                "primary_unit_id",
                "comparison_unit_id",
                "agreement_score",
                "matched_at_threshold",
            ]
        )
    )
    summary = pd.DataFrame(summary_rows)
    matches.to_parquet(output_dir / "sorter_unit_matches.parquet", index=False)
    summary.to_parquet(output_dir / "sorter_comparison_summary.parquet", index=False)
    summary.to_csv(output_dir / "sorter_comparison_summary.csv", index=False)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="compare-sorters",
        inputs=[primary_path, *comparison_paths],
        config={
            "delta_time_ms": delta_time_ms,
            "match_score": match_score,
            "chance_score": chance_score,
        },
        extra={"n_comparison_sorters": len(comparison_paths)},
    )
    typer.echo(f"Compared primary sorting with {len(comparison_paths)} sorter(s)")
