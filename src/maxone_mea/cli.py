from __future__ import annotations

# ruff: noqa: E402 -- native thread limits must precede numerical imports.

import glob
import json
import os
from pathlib import Path
from typing import Annotated

# This server exposes more CPU cores than the packaged OpenBLAS thread table
# supports.  Bound native pools before NumPy/pandas/Kilosort are imported to
# prevent oversubscription and OpenBLAS crashes during template learning, while
# respecting explicit HPC/scheduler settings when MEA_NATIVE_THREADS is unset.
_EXPLICIT_NATIVE_THREADS = os.environ.get("MEA_NATIVE_THREADS")
_NATIVE_THREADS = _EXPLICIT_NATIVE_THREADS or "8"
for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    if _EXPLICIT_NATIVE_THREADS is not None:
        os.environ[_variable] = _EXPLICIT_NATIVE_THREADS
    else:
        os.environ.setdefault(_variable, _NATIVE_THREADS)

import numpy as np
import pandas as pd
import typer
import yaml

from .artifacts import reconcile_channel_qc_with_artifacts, scan_artifacts
from .drift_audit import audit_recording_drift
from .stim_blanking import audit_optogenetic_becquerel_artifact, resolve_stimulus_pulses
from .activity_clusters import (
    cluster_baseline_activity,
    compute_baseline_activity_features,
)
from .celltypes import (
    cluster_waveform_features_detailed,
    extract_normalized_templates,
    extract_template_features,
    waveform_feature_weights,
    waveform_eligible_mask,
    waveform_fit_cohorts,
)
from .config import _resolve_config_file, bundled_config_path, load_config
from .cluster_downstream import (
    run_cluster_downstream,
    trajectory_cluster_permutation_test,
)
from .contracts import read_table, validate_analysis_contracts
from .events import parse_inventory_events, parse_inventory_timepoints
from .features import unit_condition_features
from .group import summarize_experiment_files
from .hierarchical_clusters import cluster_hierarchical_taxonomy
from .io import build_inventory, inspect_maxwell_h5, load_recording
from .lfp import (
    _get_traces as _get_lfp_traces,
    assess_lfp_eligibility,
    audit_global_cmr_synchrony_cancellation,
    build_lfp_recording,
    compute_band_timecourse,
    compute_condition_psd,
    compute_lfp_coherence,
    compute_lfp_spectrogram,
    valid_analysis_windows,
)
from .network import compute_sttc_edges, detect_network_bursts, summarize_network
from .postprocessing import analyze_sorting
from .paths import (
    AUTOMATIC_METRICS_NAME,
    CURATED_METRICS_NAME,
    MANUAL_CURATION_MANIFEST_NAME,
    list_recording_ids,
    detect_sorter,
    recording_id_from_path,
    require_current_layout,
    run_manifest_path,
    sorter_from_path,
    stage_dir,
)
from .provenance import input_fingerprint, read_run_manifest, write_run_manifest
from .qc import compute_sampled_qc
from .sorting import (
    load_saved_sorting,
    prepare_sorting_binary,
    run_sorting,
    run_sorting_from_prepared_binary,
)
from .signatures import (
    build_phenotype_matrix,
    fit_disease_signature,
    score_external_signature,
    screen_reversible_features,
)
from .vendor_spikes import export_vendor_spikes


app = typer.Typer(
    no_args_is_help=True,
    help="Reproducible, adapter-based extracellular MEA spike-analysis pipeline.",
)

DEFAULT_CONFIG_PATH = bundled_config_path("default.yaml")

def _resolve_cli_config_path(value: Path) -> Path:
    resolved = _resolve_config_file(value)
    if not resolved.is_file():
        raise typer.BadParameter(f"Directory or file '{value}' does not exist.")
    return resolved


ConfigOption = Annotated[
    Path,
    typer.Option(
        "--config",
        "-c",
        callback=_resolve_cli_config_path,
        help="Pipeline YAML configuration (file path or bundled config name such as maxwell_pharmacology.yaml).",
    ),
]


def _mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _resolve_effective_channel_qc_path(
    channel_qc_path: Path | None,
    *,
    bad_intervals_path: Path | None = None,
    output_dir: Path | None = None,
    upgrade_when_none: bool = False,
) -> Path | None:
    """Auto-upgrade sampled ``qc/channel_qc.parquet`` to closed-loop ``channel_qc_effective.parquet``."""
    if channel_qc_path is None:
        if upgrade_when_none and bad_intervals_path is not None:
            sibling = bad_intervals_path.parent / "channel_qc_effective.parquet"
            if sibling.is_file():
                return sibling
        return None
    if channel_qc_path.name == "channel_qc_effective.parquet":
        return channel_qc_path
    if bad_intervals_path is not None:
        sibling = bad_intervals_path.parent / "channel_qc_effective.parquet"
        if sibling.is_file():
            return sibling
    if channel_qc_path.name == "channel_qc.parquet":
        if channel_qc_path.parent.name == "qc":
            sibling = channel_qc_path.parent.parent / "artifacts" / "channel_qc_effective.parquet"
            if sibling.is_file():
                return sibling
        if output_dir is not None:
            for base in (output_dir.parent, output_dir.parent.parent.parent):
                sibling = base / "artifacts" / "channel_qc_effective.parquet"
                if sibling.is_file():
                    return sibling
    return channel_qc_path


def _resolve_lfp_siblings(
    *,
    channel_qc_path: Path | None = None,
    bad_intervals_path: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path | None, Path | None]:
    """Locate sibling vendor MUA condition rates and resolved stimulus pulses for LFP stages."""
    rec_roots: list[Path] = []
    for candidate in (bad_intervals_path, channel_qc_path):
        if candidate is not None and candidate.parent.name in {"artifacts", "qc"}:
            rec_roots.append(candidate.parent.parent)
    if output_dir is not None:
        if output_dir.name in {"lfp", "lfp_pac"}:
            rec_roots.append(output_dir.parent)
        if output_dir.parent.parent.name == "spikes":
            rec_roots.append(output_dir.parent.parent.parent)

    mua_path: Path | None = None
    pulses_path: Path | None = None
    if bad_intervals_path is not None:
        cand = bad_intervals_path.parent / "stim_pulses.parquet"
        if cand.is_file():
            pulses_path = cand
    for root in rec_roots:
        if mua_path is None:
            cand_mua = root / "vendor_mua" / "vendor_mua_condition_rates.parquet"
            if cand_mua.is_file():
                mua_path = cand_mua
        if pulses_path is None:
            for rel in (("artifacts", "stim_pulses.parquet"), ("pulses", "stim_pulses.parquet")):
                cand_p = root.joinpath(*rel)
                if cand_p.is_file():
                    pulses_path = cand_p
                    break
    return mua_path, pulses_path


def _default_recording_id(h5_path: Path | str) -> str:
    from .io import split_recording_paths

    parts = split_recording_paths(h5_path)
    return parts[0].stem if parts else Path(h5_path).stem


def _stage_config(cfg: dict, section: str) -> dict:
    """Attach the platform adapter to a stage without duplicating YAML keys."""
    result = dict(cfg[section])
    input_config = cfg.get("input", {})
    if "reader" in input_config:
        result["reader"] = input_config["reader"]
    if "reader_kwargs" in input_config:
        result["reader_kwargs"] = input_config["reader_kwargs"]
    if section in {"preprocessing", "lfp", "drift_audit"}:
        art_cfg = cfg.get("artifact_scan", {})
        if "adc_min_count" not in result and art_cfg.get("adc_min_count") is not None:
            result["adc_min_count"] = art_cfg["adc_min_count"]
        if "adc_max_count" not in result and art_cfg.get("adc_max_count") is not None:
            result["adc_max_count"] = art_cfg["adc_max_count"]
    return result


def _check_events_binding(artifact: Path | None, events: Path | None) -> None:
    """Also protect direct CLI calls that consume pipeline-generated QC or masks."""
    if artifact is None or events is None:
        return
    manifest = read_run_manifest(run_manifest_path(artifact.parent)) or {}
    if manifest.get("command") not in {"qc", "scan-artifacts"}:
        return  # standalone, user-supplied table
    saved = manifest.get("input_fingerprints", {})
    current_fp = input_fingerprint(events)
    meta_events = (manifest.get("metadata_inputs") or {}).get("events")
    if meta_events:
        if saved.get(meta_events) == current_fp:
            return
    else:
        inputs = manifest.get("inputs", [])
        pos = 1 if manifest["command"] == "qc" else 2
        if len(inputs) > pos and saved.get(inputs[pos]) == current_fp:
            return
    from click import get_current_context

    context = get_current_context(silent=True)
    if context and context.find_root().params.get("allow_stale_upstream"):
        typer.echo(f"WARNING: overriding different event binding on {artifact}", err=True)
        return
    raise typer.BadParameter(f"{artifact} was produced with a different or missing events table. "
                             "Rerun qc and scan-artifacts with the current --events.")


def _read_many_tables(paths: list[Path] | None) -> pd.DataFrame:
    return pd.concat([read_table(path) for path in paths], ignore_index=True) if paths else pd.DataFrame()


def _write_table_pair(output_dir: Path, name: str, table: pd.DataFrame) -> None:
    table.to_parquet(output_dir / f"{name}.parquet", index=False)
    table.to_csv(output_dir / f"{name}.csv", index=False)


def _gated_quality_metrics(
    quality_metrics_path: Path | None, ignore_manual_curation: bool
) -> tuple[Path | None, dict]:
    """Run the shared manual-review gate at execution time (see waveform_review)."""
    from .waveform_review import manual_curation_ignored, resolve_quality_metrics

    if quality_metrics_path is None:
        return None, {}
    try:
        resolved, audit = resolve_quality_metrics(
            quality_metrics_path,
            ignore_manual_curation=ignore_manual_curation or manual_curation_ignored(),
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    if audit["manual_curation_applied"]:
        typer.echo(f"Manual curation verified and applied: {resolved}")
    elif audit["manual_curation_ignored"]:
        typer.echo(f"Manual curation IGNORED on request; using {resolved}")
    return resolved, audit


def _validate_recording_option(value: Path | None) -> Path | None:
    """Validate single or `;`-separated multi-H5 recording paths for Typer CLI options."""
    if value is None:
        return None
    from .io import split_recording_paths

    try:
        parts = split_recording_paths(value)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    for part in parts:
        if not part.exists():
            raise typer.BadParameter(f"Recording path does not exist: {part}")
        if not os.access(part, os.R_OK):
            raise typer.BadParameter(f"Recording path is not readable: {part}")
    return value


def _version_callback(value: bool) -> None:
    if value:
        from . import __version__

        typer.echo(f"axonflow {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    allow_stale_upstream: Annotated[bool, typer.Option(help="Use artifacts bound to different events.")] = False,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Print the pipeline version and exit.",
        ),
    ] = False,
) -> None:
    """Reproducible, adapter-based extracellular MEA spike-analysis pipeline."""


@app.command("validate")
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
    typer.echo(
        f"Validation: {report['n_errors']} error(s), {report['n_warnings']} warning(s); "
        f"{report.get('n_experimental_units', 0)} experimental units"
    )
    if not report["valid"]:
        raise typer.Exit(code=2)


@app.command("group-summary")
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
    plan = {}
    if analysis_plan is not None:
        plan = yaml.safe_load(analysis_plan.read_text(encoding="utf-8")) or {}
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
    _save_json(
        output_dir / "group_summary.json",
        {
            "replicate_level": str(tables["inference_unit_level"]["inference_unit_type"].iloc[0]),
            "label_column": plan.get("label_column", "phase"),
            "minimum_n_for_test": int(plan.get("minimum_n_for_test", 6)),
            "multiplicity": "Benjamini-Hochberg across executed paired contrasts",
            "n_recording_rows": len(tables["recording_level"]),
            "n_experimental_unit_rows": len(tables["experimental_unit_level"]),
            "n_inference_unit_rows": len(tables["inference_unit_level"]),
            "n_contrast_warnings": int(len(contrast_warnings)),
        },
    )
    for row in contrast_warnings.itertuples(index=False):
        typer.echo(f"WARNING: contrast {row.contrast!r} produced no result ({row.status}): {row.detail}")
    n_units = tables["inference_unit_level"]["inference_unit_id"].nunique()
    unit_type = tables["inference_unit_level"]["inference_unit_type"].iloc[0]
    typer.echo(f"Group summary complete: {n_units} inference units ({unit_type})")


@app.command("phenotype-signatures")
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
        Path | None, typer.Option("--hierarchical-taxonomy-classes", exists=True, readable=True,
                                  help="Baseline taxonomy leaves for descriptive phenotype summaries.")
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
    plan = yaml.safe_load(signature_plan.read_text(encoding="utf-8")) or {}
    required_plan = {
        "healthy_group",
        "disease_group",
        "baseline_label",
        "interventions",
    }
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
            read_table(baseline_activity_classes_path)
            if baseline_activity_classes_path is not None
            else None
        ),
        hierarchical_taxonomy_classes=(
            read_table(hierarchical_taxonomy_classes_path) if hierarchical_taxonomy_classes_path else None
        ),
        pharmacodynamic_patterns=_read_many_tables(pharmacodynamic_paths),
        endpoint_tables=endpoint_tables,
        label_column=str(plan.get("label_column", "phase")),
        inference_unit_column=str(
            plan.get(
                "inference_unit",
                cfg.get("group", {}).get("inference_unit", "auto"),
            )
        ),
        config=signature_cfg,
    )
    output_dir = _mkdir(output_dir)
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
    # Circular-selection audit: features the user pinned into the model that
    # ALSO passed the reversal screen were (indirectly) selected on the very
    # intervention outcome the model is later evaluated against.
    plan_model_features = [str(item) for item in (plan.get("model_features") or [])]
    screen_selected: set[str] = set()
    if not reversal.empty and "selected_reversible_feature" in reversal.columns:
        screen_selected = set(
            reversal.loc[
                reversal["selected_reversible_feature"].fillna(False).astype(bool),
                "feature",
            ].astype(str)
        )
    model_features_overlap_with_screen = sorted(
        set(plan_model_features) & screen_selected
    )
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
    signature.model_artifact["model_features_overlap_with_screen"] = (
        model_features_overlap_with_screen
    )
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
    inputs = [
        recordings_path,
        events_path,
        signature_plan,
        *feature_paths,
        *(network_paths or []),
        *(mua_paths or []),
        *(lfp_paths or []),
        *([waveform_classes_path] if waveform_classes_path else []),
        *(
            [baseline_activity_classes_path]
            if baseline_activity_classes_path
            else []
        ),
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


@app.command("score-phenotype-signature")
def score_phenotype_signature_command(
    phenotype_path: Annotated[
        Path,
        typer.Option("--phenotype-matrix", exists=True, readable=True),
    ],
    model_path: Annotated[Path, typer.Option("--model", exists=True, readable=True)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    signature_plan: Annotated[
        Path | None,
        typer.Option("--signature-plan", exists=True, readable=True),
    ] = None,
    off_axis_weight: Annotated[float, typer.Option("--off-axis-weight")] = 0.25,
) -> None:
    """Apply a frozen disease signature to an independent validation cohort."""
    phenotype = read_table(phenotype_path)
    artifact = json.loads(model_path.read_text(encoding="utf-8"))
    plan = (
        yaml.safe_load(signature_plan.read_text(encoding="utf-8")) or {}
        if signature_plan is not None
        else None
    )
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
        inputs=[
            phenotype_path,
            model_path,
            *([signature_plan] if signature_plan else []),
        ],
        config={
            "off_axis_weight": off_axis_weight,
            "model_schema_version": artifact.get("schema_version"),
        },
        extra={
            "n_scored_rows": len(scored),
            "model_refit": False,
            "application_scope": "frozen_external_application",
        },
    )
    typer.echo(f"Applied frozen phenotype signature to {len(scored)} row(s)")


@app.command("cluster-waveforms-group")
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
    from maxone_mea.celltypes import (
        _canonicalize_labels,
        pool_waveform_tables,
        refit_pooled_waveform_pca,
    )
    from maxone_mea.waveform_review import (
        apply_manual_exclusions,
        require_bound_manual_decisions,
        require_decisions_match_applied_review,
    )
    from sklearn.mixture import GaussianMixture
    from sklearn.metrics import adjusted_rand_score
    from maxone_mea.clustering import PhenotypeScaler

    cfg = load_config(config)
    if not waveform_paths:
        raise typer.BadParameter("At least one --waveform-table is required")
    recordings_meta = read_table(recordings_path) if recordings_path is not None else None
    try:
        combined = pool_waveform_tables(
            [pd.read_parquet(path) for path in waveform_paths],
            [
                recording_id_from_path(path) or path.parent.parent.name
                for path in waveform_paths
            ],
            recordings=recordings_meta,
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error

    n_manually_excluded = 0
    manual_decisions_bound: bool | None = None
    from maxone_mea.waveform_review import manual_curation_ignored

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
        # Shared manual-review gate: the decisions are keyed on sorter unit
        # ids, so they are only valid for the postprocessing run they were
        # applied to. The curated table beside each waveform table is that
        # binding, verified here, when the stage runs.
        try:
            require_bound_manual_decisions(
                dict.fromkeys(path.parent for path in waveform_paths)
            )
            manual_decisions_bound = True
        except ValueError as error:
            if not allow_unbound_manual_decisions:
                raise typer.BadParameter(str(error)) from error
            manual_decisions_bound = False
            typer.echo(f"WARNING: unbound manual decisions applied on request: {error}")
        # This branch reads putative_waveform_classes.parquet directly, so it
        # bypasses the unit-features tier gate and needs its own exclusion.
        manual_decisions = read_table(manual_decisions_path)
        if manual_decisions_bound:
            # The curated tables are the verified record of the review; the CSV
            # must name exactly the same excluded units, or it is another review.
            try:
                require_decisions_match_applied_review(
                    manual_decisions, dict.fromkeys(path.parent for path in waveform_paths)
                )
            except ValueError as error:
                raise typer.BadParameter(str(error)) from error
        before = len(combined)
        combined = apply_manual_exclusions(
            combined, manual_decisions, unit_column="source_unit_id"
        )
        n_manually_excluded = before - len(combined)
        typer.echo(f"Manual curation excluded {n_manually_excluded} units from the shared model")

    resolved_template_paths = (
        list(template_paths)
        if template_paths
        else [
            candidate
            for candidate in (
                path.with_name("unit_template_waveforms.parquet") for path in waveform_paths
            )
            if candidate.exists()
        ]
    )
    template_parts: list[pd.DataFrame] = []
    for index, path in enumerate(resolved_template_paths):
        current = pd.read_parquet(path)
        if "recording_id" not in current:
            current["recording_id"] = (
                recording_id_from_path(path) or path.parent.parent.name
            )
        template_parts.append(current)
    pooled_templates = (
        pd.concat(template_parts, ignore_index=True) if template_parts else None
    )
    wave_cfg = cfg["waveform_clustering"]
    eligible = waveform_eligible_mask(combined, wave_cfg)
    combined, pooled_pca_diagnostics = refit_pooled_waveform_pca(
        combined, pooled_templates, fit_unit_ids=set(combined.loc[eligible, "unit_id"].astype(str))
    )
    waveform_pca_basis = (
        "pooled_refit" if not pooled_pca_diagnostics.empty else "dropped_no_templates"
    )
    if pooled_pca_diagnostics.empty:
        typer.echo(
            "No pooled templates available: waveform PCA features dropped; "
            "clustering falls back to the scalar morphology feature set."
        )

    quality_columns = [
        column
        for column in (
            "unit_id",
            "quality_tier",
            "quality_tier_enhanced",
            "duplicate_candidate_exclude",
        )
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
        cfg["waveform_clustering"],
    )
    source_keys = combined[["unit_id", "source_unit_id", "local_waveform_cluster"]]
    assignments = clustering.assignments.merge(source_keys, on="unit_id", how="left", validate="one_to_one")
    assignments["cluster_unit_key"] = assignments["unit_id"]
    assignments["unit_id"] = assignments["source_unit_id"]
    assignments = assignments.drop(columns="source_unit_id")

    concordance_rows = []
    for recording_id, group in assignments.groupby("recording_id", observed=True):
        valid = group[["local_waveform_cluster", "waveform_cluster"]].dropna()
        concordance_rows.append(
            {
                "recording_id": recording_id,
                "n_units_compared": len(valid),
                "adjusted_rand_global_vs_local": (
                    float(
                        adjusted_rand_score(
                            valid["local_waveform_cluster"],
                            valid["waveform_cluster"],
                        )
                    )
                    if len(valid) >= 2
                    else np.nan
                ),
                "note": (
                    "ARI is label-invariant; low values indicate that per-recording "
                    "phenotypes do not reproduce under the shared model."
                ),
            }
        )
    output_dir = _mkdir(output_dir)
    assignments.to_parquet(output_dir / "global_waveform_cluster_assignments.parquet", index=False)
    clustering.centers.to_parquet(output_dir / "global_waveform_cluster_centers.parquet", index=False)
    clustering.model_diagnostics.to_parquet(
        output_dir / "global_waveform_cluster_model_diagnostics.parquet",
        index=False,
    )
    clustering.sensitivity_assignments.to_parquet(
        output_dir / "global_waveform_cluster_sensitivity_assignments.parquet",
        index=False,
    )
    clustering.feature_manifest.to_parquet(
        output_dir / "global_waveform_cluster_feature_manifest.parquet",
        index=False,
    )
    # DataFrame.attrs do not survive pd.concat, so the clustering result's own
    # PCA diagnostics are empty here; the pooled refit is the real basis.
    pooled_pca_diagnostics.to_parquet(
        output_dir / "global_waveform_cluster_pca_explained_variance.parquet",
        index=False,
    )
    clustering.selection_summary.to_parquet(
        output_dir / "global_waveform_cluster_selection_summary.parquet",
        index=False,
    )
    # Same report-only marginal modality table as the per-recording path, on the
    # pooled group model's own fit rows. Never read by a gate.
    clustering.feature_modality_diagnostics.to_parquet(
        output_dir / "global_waveform_cluster_feature_modality_diagnostics.parquet",
        index=False,
    )
    concordance = pd.DataFrame(concordance_rows)
    selected = clustering.model_diagnostics.loc[
        clustering.model_diagnostics["selected_primary"].fillna(False)
    ].iloc[0]
    feature_sets = wave_cfg.get("feature_sets") or {"shape": wave_cfg["features"]}
    selected_features = list(feature_sets[str(selected["feature_set"])])
    selected_feature_weights = waveform_feature_weights(
        str(selected["feature_set"]),
        selected_features,
        cfg["waveform_clustering"],
    )
    selected_cohort = str(selected["fit_cohort"])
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
        if training_mask.sum() < max(2, int(selected["n_clusters"]) * 2):
            continue
        if not held_out_mask.any():
            continue
        scaler = PhenotypeScaler(str(wave_cfg.get("scaler", "robust")).lower())
        train_values = (
            scaler.fit_transform(fold.loc[training_mask, selected_features]) * selected_feature_weights
        )
        held_out_values = (
            scaler.transform(fold.loc[held_out_mask, selected_features]) * selected_feature_weights
        )
        model = GaussianMixture(
            n_components=int(selected["n_clusters"]),
            covariance_type=str(selected["covariance_type"]),
            random_state=int(cfg["waveform_clustering"].get("random_seed", 0)),
            n_init=20,
            reg_covar=float(cfg["waveform_clustering"].get("gmm_reg_covar", 1e-6)),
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
            valid = group[
                [
                    "global_waveform_cluster",
                    "leave_one_recording_out_waveform_cluster",
                ]
            ].dropna()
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
    concordance.to_parquet(output_dir / "global_vs_local_waveform_concordance.parquet", index=False)
    loro_assignments.to_parquet(
        output_dir / "leave_one_recording_out_waveform_assignments.parquet",
        index=False,
    )
    loro_summary.to_parquet(
        output_dir / "leave_one_recording_out_waveform_stability.parquet",
        index=False,
    )
    write_run_manifest(
        run_manifest_path(output_dir),
        command="cluster-waveforms-group",
        # Everything the model was fitted from: the waveform tables, the pooled
        # templates, and the review that decided which units entered it.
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
            "output_fingerprints": {name: input_fingerprint(output_dir / name) for name in (
                "global_waveform_cluster_assignments.parquet", "global_waveform_cluster_centers.parquet",
                "global_waveform_cluster_selection_summary.parquet",
            )},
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


@app.command("cluster-baseline-activity")
def cluster_baseline_activity_command(
    recordings_path: Annotated[
        Path,
        typer.Option("--recordings", exists=True, readable=True),
    ],
    events_path: Annotated[
        Path,
        typer.Option("--events", exists=True, readable=True),
    ],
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
        typer.Option(
            "--baseline-label",
            help="Exact reviewed baseline label; treatment periods are excluded.",
        ),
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
        typer.Option(
            "--quality-tiers",
            help="Tiers defining curated units when --unit-quality is supplied.",
        ),
    ] = "SUA_strict,SUA_lenient",
    label_column: Annotated[
        str,
        typer.Option("--label-column"),
    ] = "phase",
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
) -> None:
    """Fit group-blind SUA activity phenotypes from declared baseline only."""
    cfg = load_config(config)
    activity_cfg = {
        **cfg.get("features", {}),
        **cfg.get("baseline_activity_clustering", {}),
    }
    spikes = _read_many_tables(spike_paths)
    bad_intervals = _read_many_tables(bad_interval_paths)
    resolved_pulse_paths: list[Path] = list(pulse_paths or [])
    if not resolved_pulse_paths and bad_interval_paths:
        for bi_path in bad_interval_paths:
            sib = _resolve_pulses_path(None, bad_intervals_path=bi_path)
            if sib is not None and sib not in resolved_pulse_paths:
                resolved_pulse_paths.append(sib)
    pulses_df = _read_many_tables(resolved_pulse_paths) if resolved_pulse_paths else None
    events = read_table(events_path)
    recordings = read_table(recordings_path)
    curated_units: pd.DataFrame | None = None
    if unit_quality_paths:
        selected_tiers = [item.strip() for item in quality_tiers.split(",") if item.strip()]
        if not selected_tiers:
            raise typer.BadParameter("--quality-tiers must contain at least one tier")
        quality = _read_many_tables(unit_quality_paths)
        selected_mask = quality["quality_tier"].isin(selected_tiers)
        if "quality_tier_enhanced" in quality:
            selected_mask |= quality["quality_tier_enhanced"].isin(selected_tiers)
        curated_units = quality.loc[selected_mask, ["recording_id", "unit_id"]].copy()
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
    result = cluster_baseline_activity(
        features,
        recordings,
        activity_cfg,
    )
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
            *(unit_quality_paths or []),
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
                result.selection_summary.iloc[0].to_dict()
                if not result.selection_summary.empty
                else {}
            ),
        },
    )
    typer.echo(
        "Baseline activity clustering complete: "
        f"{len(result.assignments)} units; "
        f"{result.selection_summary.iloc[0]['outcome']}"
    )


@app.command("cluster-hierarchical-taxonomy")
def cluster_hierarchical_taxonomy_command(
    recordings_path: Annotated[
        Path,
        typer.Option("--recordings", exists=True, readable=True),
    ],
    events_path: Annotated[
        Path,
        typer.Option("--events", exists=True, readable=True),
    ],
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
        typer.Option(
            "--baseline-label",
            help="Exact reviewed baseline label; treatment periods are excluded.",
        ),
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
        typer.Option(
            "--quality-tiers",
            help="Tiers defining curated units when --unit-quality is supplied.",
        ),
    ] = "SUA_strict,SUA_lenient",
    label_column: Annotated[
        str,
        typer.Option("--label-column"),
    ] = "phase",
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
) -> None:
    """Fit the two-level taxonomy: W strata (verbatim) x within-stratum activity.

    Level 1 consumes the accepted waveform assignments and NEVER refits them.
    Level 2 fits the same group-blind activity contract as
    ``cluster-baseline-activity``, but INSIDE each waveform stratum and on
    stratum-local standardized coordinates, because activity patterns are only
    comparable within a putative waveform class.
    """
    cfg = load_config(config)
    # The taxonomy inherits the A view's eligibility gates and acceptance
    # thresholds verbatim (level 2 IS the A view applied to a subset) and only
    # overrides the nesting knobs from its own block.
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
    spikes = _read_many_tables(spike_paths)
    bad_intervals = _read_many_tables(bad_interval_paths)
    resolved_pulse_paths: list[Path] = list(pulse_paths or [])
    if not resolved_pulse_paths and bad_interval_paths:
        for bi_path in bad_interval_paths:
            sib = _resolve_pulses_path(None, bad_intervals_path=bi_path)
            if sib is not None and sib not in resolved_pulse_paths:
                resolved_pulse_paths.append(sib)
    pulses_df = _read_many_tables(resolved_pulse_paths) if resolved_pulse_paths else None
    events = read_table(events_path)
    recordings = read_table(recordings_path)
    curated_units: pd.DataFrame | None = None
    if unit_quality_paths:
        selected_tiers = [item.strip() for item in quality_tiers.split(",") if item.strip()]
        if not selected_tiers:
            raise typer.BadParameter("--quality-tiers must contain at least one tier")
        quality = _read_many_tables(unit_quality_paths)
        selected_mask = quality["quality_tier"].isin(selected_tiers)
        if "quality_tier_enhanced" in quality:
            selected_mask |= quality["quality_tier_enhanced"].isin(selected_tiers)
        curated_units = quality.loc[selected_mask, ["recording_id", "unit_id"]].copy()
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
        (
            "hierarchical_taxonomy_level2_model_diagnostics",
            result.level2_model_diagnostics,
        ),
        ("hierarchical_taxonomy_exclusions", result.exclusions),
        ("hierarchical_taxonomy_feature_manifest", result.feature_manifest),
        (
            "hierarchical_taxonomy_selection_summary",
            result.selection_summary,
        ),
        (
            "hierarchical_taxonomy_group_blindness_manifest",
            result.group_blindness_manifest,
        ),
    ):
        _write_table_pair(output_dir, name, table)
    manifest_row = (
        result.group_blindness_manifest.iloc[0].to_dict()
        if not result.group_blindness_manifest.empty
        else {}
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
            *(unit_quality_paths or []),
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
            # The level-1 contract, restated where a provenance reader looks.
            "level1_refit": False,
            "level1_selected_method": "waveform_view_validated_solution",
            "phase_scope": "declared_baseline_only",
            "group_label_used": False,
            "response_or_treatment_features_used": False,
            "waveform_used_as_level1_stratum_only": True,
            "n_units": int(len(result.assignments)),
            "n_strata": int(len(result.selection_summary)),
            "n_subdivided_strata": int(
                result.selection_summary.get(
                    "stratum_subdivided", pd.Series(dtype=bool)
                )
                .fillna(False)
                .sum()
            ),
            "group_blindness_manifest": manifest_row,
        },
    )
    typer.echo(
        "Hierarchical taxonomy complete: "
        f"{len(result.assignments)} units; "
        f"{len(result.selection_summary)} stratum(s); "
        f"{int(result.selection_summary.get('stratum_subdivided', pd.Series(dtype=bool)).fillna(False).sum())} subdivided"
    )


@app.command("sua-cluster-downstream")
def sua_cluster_downstream_command(
    recordings_path: Annotated[
        Path,
        typer.Option("--recordings", exists=True, readable=True),
    ],
    events_path: Annotated[
        Path,
        typer.Option("--events", exists=True, readable=True),
    ],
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
        Path | None,
        typer.Option(
            "--waveform-classes",
            exists=True,
            readable=True,
        ),
    ] = None,
    baseline_activity_path: Annotated[
        Path | None,
        typer.Option(
            "--baseline-activity-classes",
            exists=True,
            readable=True,
        ),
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
        list[Path] | None,
        typer.Option(
            "--pharmacodynamic-patterns",
            exists=True,
            readable=True,
        ),
    ] = None,
    evoked_paths: Annotated[
        list[Path] | None,
        typer.Option(
            "--evoked-response-classes",
            exists=True,
            readable=True,
        ),
    ] = None,
    network_edge_paths: Annotated[
        list[Path] | None,
        typer.Option("--network-edges", exists=True, readable=True),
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
        typer.Option(
            "--network-view",
            help="Explicit supplied view or none; auto is prohibited.",
        ),
    ] = "none",
    paired: Annotated[
        bool,
        typer.Option("--paired/--independent"),
    ] = False,
    label_column: Annotated[
        str,
        typer.Option("--label-column"),
    ] = "phase",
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
    trajectory_first: Annotated[
        str | None,
        typer.Option("--trajectory-first"),
    ] = None,
    trajectory_second: Annotated[
        str | None,
        typer.Option("--trajectory-second"),
    ] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
) -> None:
    """Run animal/donor-level inference with fixed group-blind SUA labels."""
    cfg = load_config(config)
    recordings = read_table(recordings_path)
    events = read_table(events_path)
    features = _read_many_tables(feature_paths)
    if label_column not in features and label_column in events:
        event_labels = events[
            ["recording_id", "event_id", label_column]
        ].drop_duplicates()
        features = features.merge(
            event_labels,
            on=["recording_id", "event_id"],
            how="left",
            validate="many_to_one",
        )
    views: dict[str, pd.DataFrame] = {}
    if waveform_classes_path is not None:
        views["waveform"] = read_table(waveform_classes_path)
    if baseline_activity_path is not None:
        views["baseline_activity"] = read_table(baseline_activity_path)
    if hierarchical_taxonomy_path is not None:
        views["hierarchical_taxonomy"] = read_table(hierarchical_taxonomy_path)
    if pharmacodynamic_paths:
        views["pharmacodynamic"] = _read_many_tables(
            pharmacodynamic_paths
        )
    if evoked_paths:
        views["evoked"] = _read_many_tables(evoked_paths)
    if not views:
        raise typer.BadParameter(
            "Supply at least one fixed SUA phenotype assignment table"
        )
    if network_view == "auto":
        raise typer.BadParameter(
            "--network-view auto is prohibited; explicitly name a supplied view"
        )
    # The hierarchical taxonomy is an explicit choice like every other view: it
    # gets no automatic path either, in EITHER selector.
    if primary_view == "auto":
        raise typer.BadParameter(
            "--primary-view auto is prohibited; explicitly name a supplied "
            "view or 'none'"
        )
    downstream_cfg = cfg.get("cluster_downstream", {})
    network_edges = _read_many_tables(network_edge_paths)
    tables = run_cluster_downstream(
        recordings,
        features,
        views,
        primary_view=primary_view,
        paired=paired,
        n_permutations=int(
            downstream_cfg.get("permutations", 2000)
        ),
        random_seed=int(
            downstream_cfg.get(
                "random_seed", cfg.get("project", {}).get("random_seed", 0)
            )
        ),
        network_edges=network_edges,
        network_view=network_view,
        minimum_n_for_test=int(
            downstream_cfg.get(
                "minimum_n_for_test",
                cfg.get("group", {}).get("minimum_n_for_test", 6),
            )
        ),
        analysis_label_column=label_column,
    )
    output_dir = _mkdir(output_dir)
    for name, table in (
        ("cluster_view_catalog", tables.cluster_view_catalog),
        ("integrated_candidate_units", tables.integrated_units),
        ("composition_recording_level", tables.composition_recording),
        (
            "composition_inference_unit_level",
            tables.composition_inference_unit,
        ),
        ("composition_group_contrasts", tables.composition_contrasts),
        ("composition_permanova", tables.composition_permanova),
        ("phenotype_diversity", tables.phenotype_diversity),
        (
            "within_phenotype_inference_unit_level",
            tables.within_phenotype_inference_unit,
        ),
        (
            "within_phenotype_group_contrasts",
            tables.within_phenotype_contrasts,
        ),
        (
            "cross_view_reorganization",
            tables.cross_view_reorganization,
        ),
        ("cross_view_group_contrasts", tables.cross_view_contrasts),
        ("network_by_explicit_phenotype", tables.network_by_phenotype),
    ):
        _write_table_pair(output_dir, name, table)

    trajectory_results: list[pd.DataFrame] = []
    trajectory_coverage: list[pd.DataFrame] = []
    if trajectory_path is not None:
        if trajectory_first is None or trajectory_second is None:
            raise typer.BadParameter(
                "--trajectory-first and --trajectory-second are required "
                "with --trajectory-table"
            )
        curves = read_table(trajectory_path)
        required = {"view", "phenotype"}
        missing = sorted(required - set(curves))
        if missing:
            raise typer.BadParameter(
                f"trajectory table is missing: {missing}"
            )
        for (view, phenotype), subset in curves.groupby(
            ["view", "phenotype"], observed=True
        ):
            result, coverage = trajectory_cluster_permutation_test(
                subset,
                first=trajectory_first,
                second=trajectory_second,
                design="paired" if paired else "independent",
                n_permutations=int(
                    downstream_cfg.get("permutations", 2000)
                ),
                random_seed=int(
                    downstream_cfg.get(
                        "random_seed",
                        cfg.get("project", {}).get("random_seed", 0),
                    )
                ),
                minimum_bin_coverage=float(
                    downstream_cfg.get(
                        "minimum_trajectory_bin_coverage", 0.80
                    )
                ),
            )
            if not result.empty:
                result["view"] = view
                result["phenotype"] = phenotype
                trajectory_results.append(result)
            if not coverage.empty:
                coverage["view"] = view
                coverage["phenotype"] = phenotype
                trajectory_coverage.append(coverage)
    _write_table_pair(
        output_dir,
        "trajectory_cluster_permutation",
        pd.concat(trajectory_results, ignore_index=True)
        if trajectory_results
        else pd.DataFrame(),
    )
    _write_table_pair(
        output_dir,
        "trajectory_bin_coverage",
        pd.concat(trajectory_coverage, ignore_index=True)
        if trajectory_coverage
        else pd.DataFrame(),
    )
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
            *(
                [hierarchical_taxonomy_path]
                if hierarchical_taxonomy_path
                else []
            ),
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
    typer.echo(
        "SUA cluster downstream complete: "
        f"{len(tables.cluster_view_catalog)} supplied view(s)"
    )


@app.command("compare-sorters")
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
        for primary_unit_id, comparison_unit_id in match_12.items():
            is_matched = comparison_unit_id not in (-1, "", None)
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
        current_matches = pd.DataFrame(rows)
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
                "interpretation": ("Sorter agreement is sensitivity evidence, not ground-truth accuracy."),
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


@app.command("inventory")
def inventory_command(
    input_glob: Annotated[str, typer.Option("--input-glob", help="Glob selecting MaxOne H5 files.")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    hash_mode: Annotated[str | None, typer.Option(help="none, fast, or full")] = None,
) -> None:
    """Audit H5 structure and create filename-derived perfusion intervals."""
    cfg = load_config(config)
    paths = sorted(Path(item) for item in glob.glob(input_glob))
    if not paths:
        raise typer.BadParameter(f"No files match: {input_glob}")
    output_dir = _mkdir(output_dir)
    selected_hash_mode = hash_mode or cfg["project"].get("hash_mode", "fast")
    frame = build_inventory(paths, hash_mode=selected_hash_mode)
    frame.to_parquet(output_dir / "inventory.parquet", index=False)
    metadata_template = frame[["recording_id", "file_path"]].copy()
    metadata_template["animal_id"] = (
        metadata_template["recording_id"] if cfg["events"].get("one_recording_per_animal", False) else ""
    )
    metadata_template["slice_id"] = metadata_template["recording_id"]
    metadata_template["experimental_unit"] = cfg["events"].get("experimental_unit", "recording")
    metadata_template["experimental_unit_id"] = metadata_template["slice_id"]
    metadata_template["subject_id"] = metadata_template["animal_id"]
    metadata_template["group"] = ""
    for column in [
        "subject_group",
        "sex",
        "age",
        "brain_region",
        "hemisphere",
        "temperature_c",
        "perfusion_rate",
        "drug_concentration_notes",
        "operator",
        "chip_id",
        "notes",
    ]:
        metadata_template[column] = ""
    metadata_template.to_csv(output_dir / "recordings_metadata_template.csv", index=False)
    events, warnings = parse_inventory_events(frame, cfg["events"])
    events.to_csv(output_dir / "events.csv", index=False)
    # Retain the original path while existing manifests and batch commands are
    # migrated to the canonical confirmed table.
    events.to_csv(output_dir / "events_draft.csv", index=False)
    timepoints = parse_inventory_timepoints(frame, cfg["events"])
    timepoints.to_csv(output_dir / "perfusion_timepoints.csv", index=False)
    timepoints.to_csv(output_dir / "stimulus_timepoints_draft.csv", index=False)
    warnings.to_csv(output_dir / "event_parse_warnings.csv", index=False)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="inventory",
        inputs=paths,
        config=cfg,
        extra={"n_recordings": len(paths), "hash_mode": selected_hash_mode},
    )
    typer.echo(f"Wrote {len(frame)} recordings and {len(events)} perfusion intervals to {output_dir}")


@app.command("qc")
def qc_command(
    h5_path: Annotated[Path, typer.Option("--recording", callback=_validate_recording_option)],
    events_path: Annotated[Path | None, typer.Option("--events", exists=True, readable=True)] = None,
    pulses_path: Annotated[Path | None, typer.Option("--pulses", exists=True, readable=True)] = None,
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")] = Path("derivatives/qc"),
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    recording_id: Annotated[str | None, typer.Option("--recording-id")] = None,
) -> None:
    """Run fast distributed-chunk channel QC on one recording."""
    from maxone_mea.stim_blanking import resolve_stimulus_pulses

    cfg = load_config(config)
    events = read_table(events_path) if events_path is not None else None
    selected_recording_id = recording_id or _default_recording_id(h5_path)
    if events is not None:
        events = events.loc[events["recording_id"] == selected_recording_id]
        if events.empty:
            raise typer.BadParameter(f"No event rows for {selected_recording_id}")
    auto_h5_pulses = bool(pulses_path is not None or cfg.get("artifact_scan", {}).get("auto_read_h5_events", False))
    prep_cfg = cfg.get("preprocessing", {})
    pulses = (
        resolve_stimulus_pulses(
            recording_id=str(selected_recording_id),
            h5_path=h5_path if auto_h5_pulses else None,
            pulses_table=pulses_path,
            auto_read_h5_events=auto_h5_pulses,
            default_blank_before_ms=float(prep_cfg.get("stim_blank_before_ms", 0.2)),
            default_blank_after_ms=float(prep_cfg.get("stim_blank_after_ms", 1.5)),
        )
        if auto_h5_pulses
        else None
    )
    output_dir = _mkdir(output_dir)
    channel_qc, chunks, summary = compute_sampled_qc(
        h5_path,
        _stage_config(cfg, "qc"),
        events=events,
        recording_id=selected_recording_id,
        pulses=pulses,
    )
    channel_qc.to_parquet(output_dir / "channel_qc.parquet", index=False)
    chunks.to_parquet(output_dir / "sampled_chunks_qc.parquet", index=False)
    _save_json(output_dir / "qc_summary.json", summary)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="qc",
        metadata_inputs={"events": events_path},
        inputs=[h5_path] + ([events_path] if events_path else []) + ([pulses_path] if pulses_path else []),
        config=cfg,
        extra=summary,
    )
    typer.echo(f"QC complete: {summary['n_good_channels']}/{summary['n_channels']} channels pass sampled QC")


@app.command("scan-artifacts")
def scan_artifacts_command(
    h5_path: Annotated[Path, typer.Option("--recording", callback=_validate_recording_option)],
    channel_qc_path: Annotated[Path, typer.Option("--channel-qc", exists=True, readable=True)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    events_path: Annotated[Path | None, typer.Option("--events", exists=True, readable=True)] = None,
    pulses_path: Annotated[Path | None, typer.Option("--pulses", exists=True, readable=True)] = None,
    train_specs_path: Annotated[Path | None, typer.Option("--train-specs", exists=True, readable=True)] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    max_duration_s: Annotated[
        float | None, typer.Option(help="Smoke test only: scan the initial N seconds.")
    ] = None,
    recording_id: Annotated[str | None, typer.Option("--recording-id")] = None,
) -> None:
    """Scan voltage over time, apply closed-loop channel demotion, and generate sorting-safe bad intervals."""
    _check_events_binding(channel_qc_path, events_path)
    cfg = load_config(config)
    channel_qc = pd.read_parquet(channel_qc_path)
    events = read_table(events_path) if events_path else None
    selected_recording_id = recording_id or _default_recording_id(h5_path)
    if events is not None:
        events = events.loc[events["recording_id"].astype(str) == str(selected_recording_id)]
        if events.empty:
            raise typer.BadParameter(f"No event rows for {selected_recording_id}")
    artifact_cfg = _stage_config(cfg, "artifact_scan")
    auto_h5_pulses = bool(
        pulses_path is not None
        or train_specs_path is not None
        or artifact_cfg.get("auto_read_h5_events", False)
    )
    prep_cfg = cfg.get("preprocessing", {})
    pulses = resolve_stimulus_pulses(
        recording_id=str(selected_recording_id),
        h5_path=h5_path if auto_h5_pulses else None,
        pulses_table=pulses_path,
        train_specs=train_specs_path,
        auto_read_h5_events=auto_h5_pulses,
        default_blank_before_ms=float(prep_cfg.get("stim_blank_before_ms", 0.2)),
        default_blank_after_ms=float(prep_cfg.get("stim_blank_after_ms", 1.5)),
    )
    artifact_cfg["transition_exclude_before_s"] = cfg["events"]["transition_exclude_before_s"]
    artifact_cfg["transition_exclude_after_s"] = cfg["events"]["transition_exclude_after_s"]
    output_dir = _mkdir(output_dir)
    # Run base scan first so we can persist effective_qc explicitly when closed-loop demotion is active.
    run_cfg = dict(artifact_cfg)
    want_closed_loop = bool(run_cfg.pop("closed_loop_channel_demotion", False))
    intervals, candidates, summary = scan_artifacts(
        h5_path,
        channel_qc,
        run_cfg,
        events=events,
        max_duration_s=max_duration_s,
        recording_id=selected_recording_id,
        pulses=pulses if not pulses.empty else None,
    )
    effective_qc_for_audit = channel_qc
    if want_closed_loop:
        effective_qc, intervals, demotion_report = reconcile_channel_qc_with_artifacts(
            channel_qc=channel_qc,
            candidates=candidates,
            scan_summary=summary,
            config=artifact_cfg,
            events=events,
            pulses=pulses if not pulses.empty else None,
        )
        effective_qc_for_audit = effective_qc
        effective_qc.to_parquet(output_dir / "channel_qc_effective.parquet", index=False)
        from .intervals import bad_for_recording as _bfr

        scan_dur = float(summary["scan_duration_s"])
        shared_union = _bfr(intervals, str(selected_recording_id))
        masked_s = float((shared_union.stop_s - shared_union.start_s).sum()) if not shared_union.empty else 0.0
        shared_only = _bfr(intervals, str(selected_recording_id), ())
        shared_s = float((shared_only.stop_s - shared_only.start_s).sum()) if not shared_only.empty else 0.0
        summary.update(
            {
                "shared_bad_duration_s": shared_s,
                "shared_bad_fraction": shared_s / scan_dur if scan_dur else 0.0,
                "additional_local_bad_duration_s": masked_s - shared_s,
                "additional_local_bad_fraction": (masked_s - shared_s) / scan_dur if scan_dur else 0.0,
                "n_bad_intervals": len(intervals),
                "bad_duration_s": masked_s,
                "bad_fraction": masked_s / scan_dur if scan_dur else 0.0,
                "closed_loop_demotion": demotion_report,
            }
        )
    if (
        not pulses.empty
        and "stim_type" in pulses.columns
        and (pulses["stim_type"].astype(str).str.lower() == "optogenetic").any()
    ):
        rec_for_opto = load_recording(
            h5_path,
            reader=str(cfg.get("input", {}).get("reader", "auto")),
            reader_kwargs=cfg.get("input", {}).get("reader_kwargs"),
        )
        if effective_qc_for_audit is not None and not effective_qc_for_audit.empty and "is_good" in effective_qc_for_audit.columns:
            avail_opto = {str(ch): ch for ch in rec_for_opto.channel_ids}
            good_opto = [
                avail_opto[str(ch)]
                for ch in effective_qc_for_audit.loc[effective_qc_for_audit["is_good"], "channel_id"].astype(str)
                if str(ch) in avail_opto
            ]
            if good_opto:
                rec_for_opto = rec_for_opto.select_channels(good_opto)
        becquerel_df = audit_optogenetic_becquerel_artifact(
            rec_for_opto,
            pulses,
            recording_id=str(selected_recording_id),
        )
        becquerel_df.to_parquet(output_dir / "optogenetic_becquerel_audit.parquet", index=False)
        summary["optogenetic_becquerel_audit_run"] = True
        summary["n_optogenetic_becquerel_suspect_channels"] = (
            int(becquerel_df["becquerel_suspect"].fillna(False).sum())
            if not becquerel_df.empty
            else 0
        )
    stim_pulses_file = output_dir / "stim_pulses.parquet"
    if not pulses.empty:
        pulses.to_parquet(stim_pulses_file, index=False)
    elif stim_pulses_file.exists():
        stim_pulses_file.unlink()
    intervals.to_parquet(output_dir / "bad_intervals.parquet", index=False)
    candidates.to_parquet(output_dir / "artifact_candidate_bins.parquet", index=False)
    _save_json(output_dir / "artifact_scan_summary.json", summary)
    manifest_inputs = [h5_path, channel_qc_path]
    if events_path:
        manifest_inputs.append(events_path)
    if pulses_path:
        manifest_inputs.append(pulses_path)
    if train_specs_path:
        manifest_inputs.append(train_specs_path)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="scan-artifacts",
        metadata_inputs={"events": events_path},
        inputs=manifest_inputs,
        config=cfg,
        extra=summary,
    )
    typer.echo(
        f"Artifact scan complete: {summary['n_bad_intervals']} intervals, "
        f"{summary['bad_fraction']:.3%} of scanned time"
    )


@app.command("drift-audit")
def drift_audit_command(
    h5_path: Annotated[Path, typer.Option("--recording", callback=_validate_recording_option)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    channel_qc_path: Annotated[Path | None, typer.Option("--channel-qc", exists=True, readable=True)] = None,
    bad_intervals_path: Annotated[Path | None, typer.Option("--bad-intervals", exists=True, readable=True)] = None,
    vendor_spikes_path: Annotated[Path | None, typer.Option("--vendor-spikes", exists=True, readable=True)] = None,
    events_path: Annotated[Path | None, typer.Option("--events", exists=True, readable=True)] = None,
    pulses_path: Annotated[Path | None, typer.Option("--pulses", exists=True, readable=True)] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    recording_id: Annotated[str | None, typer.Option("--recording-id")] = None,
) -> None:
    """Audit longitudinal MUA decline, spike-amplitude Z-coupling decay, MAD drift, and XY shift."""
    cfg = load_config(config)
    selected_recording_id = str(recording_id or _default_recording_id(h5_path))
    resolved_qc_path = _resolve_effective_channel_qc_path(
        channel_qc_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    resolved_pulses_path = _resolve_pulses_path(
        pulses_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    channel_qc = pd.read_parquet(resolved_qc_path) if resolved_qc_path else None
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    vendor_spikes = pd.read_parquet(vendor_spikes_path) if vendor_spikes_path else None
    events = read_table(events_path) if events_path else None
    pulses_df = read_table(resolved_pulses_path) if resolved_pulses_path else None
    drift_cfg = _stage_config(cfg, "drift_audit") if "drift_audit" in cfg else {"reader": cfg.get("input", {}).get("reader", "auto")}
    window_df, summary = audit_recording_drift(
        h5_path,
        channel_qc=channel_qc,
        config=drift_cfg,
        bad_intervals=bad_intervals,
        vendor_spikes=vendor_spikes,
        events=events,
        recording_id=selected_recording_id,
        pulses=pulses_df,
    )
    output_dir = _mkdir(output_dir)
    _write_table_pair(output_dir, "recording_drift_audit", window_df)
    _save_json(output_dir / "drift_audit_summary.json", summary)
    inputs = [h5_path]
    for opt_path in (resolved_qc_path, bad_intervals_path, vendor_spikes_path, events_path, resolved_pulses_path):
        if opt_path is not None:
            inputs.append(opt_path)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="drift-audit",
        inputs=inputs,
        config=cfg,
        extra=summary,
    )
    typer.echo(f"Drift audit complete: {summary['primary_status']} ({summary['n_estimable_windows']} windows)")


@app.command("vendor-mua")
def vendor_mua_command(
    h5_path: Annotated[Path, typer.Option("--recording", callback=_validate_recording_option)],
    events_path: Annotated[Path, typer.Option("--events", exists=True, readable=True)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    channel_qc_path: Annotated[Path | None, typer.Option("--channel-qc", exists=True, readable=True)] = None,
    bad_intervals_path: Annotated[
        Path | None, typer.Option("--bad-intervals", exists=True, readable=True)
    ] = None,
    pulses_path: Annotated[Path | None, typer.Option("--pulses", exists=True, readable=True)] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    recording_id: Annotated[str | None, typer.Option("--recording-id")] = None,
) -> None:
    """Export MaxLab detections as electrode-level MUA, never as SUA."""
    _check_events_binding(bad_intervals_path, events_path)
    cfg = load_config(config)
    selected_recording_id = recording_id or _default_recording_id(h5_path)
    events = read_table(events_path)
    events = events.loc[events["recording_id"].astype(str) == selected_recording_id]
    if events.empty:
        raise typer.BadParameter(f"No event rows for {selected_recording_id}")
    resolved_qc_path = _resolve_effective_channel_qc_path(
        channel_qc_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    resolved_pulses_path = _resolve_pulses_path(
        pulses_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    channel_qc = pd.read_parquet(resolved_qc_path) if resolved_qc_path else None
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    pulses_df = read_table(resolved_pulses_path) if resolved_pulses_path else None
    output_dir = _mkdir(output_dir)
    spikes, rates, network_rate, summary = export_vendor_spikes(
        h5_path,
        events,
        channel_qc,
        bad_intervals=bad_intervals,
        recording_id=selected_recording_id,
        allow_unmasked_frame_drops=bool(
            cfg.get("vendor_mua", {}).get("allow_unmasked_frame_drops", False)
        ),
        pulses=pulses_df,
        reader_kwargs=cfg.get("input", {}).get("reader_kwargs"),
    )
    spikes.to_parquet(output_dir / "vendor_mua_spikes.parquet", index=False)
    rates.to_parquet(output_dir / "vendor_mua_condition_rates.parquet", index=False)
    network_rate.to_parquet(output_dir / "vendor_population_rate_1s.parquet", index=False)
    _save_json(output_dir / "vendor_mua_summary.json", summary)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="vendor-mua",
        metadata_inputs={"events": events_path},
        inputs=[h5_path, events_path]
        + ([resolved_qc_path] if resolved_qc_path else [])
        + ([bad_intervals_path] if bad_intervals_path else [])
        + ([resolved_pulses_path] if resolved_pulses_path else []),
        config=cfg,
        extra=summary,
    )
    if summary["partial_qc_match"]:
        typer.echo(f"WARNING: {summary['n_unmatched_qc_spikes']:,} detections outside the QC table; "
                   f"matched {summary['qc_channel_match_fraction']:.1%} of channel IDs and "
                   f"{summary['qc_spike_match_fraction']:.1%} of detections.", err=True)
    typer.echo(f"Exported {len(spikes):,} electrode-level detections; "
               f"{summary['n_spikes_in_condition_rates']:,} included in condition rates.")


@app.command("array-waveform-map")
def array_waveform_map_command(
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    channel_qc_path: Annotated[
        Path, typer.Option("--channel-qc", exists=True, readable=True)
    ],
    h5_path: Annotated[
        Path | None,
        typer.Option(
            "--recording",
            callback=_validate_recording_option,
            help="Raw recording, required for the MUA view and for the verified LSB.",
        ),
    ] = None,
    mua_spikes_path: Annotated[
        Path | None,
        typer.Option("--mua-spikes", exists=True, readable=True, help="vendor_mua_spikes.parquet"),
    ] = None,
    waveform_features_path: Annotated[
        Path | None,
        typer.Option(
            "--waveform-features",
            exists=True,
            readable=True,
            help="unit_waveform_features.parquet, enables the SUA view.",
        ),
    ] = None,
    templates_path: Annotated[
        Path | None,
        typer.Option("--templates", exists=True, readable=True, help="unit_template_waveforms.parquet"),
    ] = None,
    analyzer_dir: Annotated[
        Path | None,
        typer.Option(
            "--sorting-analyzer",
            exists=True,
            readable=True,
            help="Fallback template source when --templates is unavailable.",
        ),
    ] = None,
    quality_metrics_path: Annotated[
        Path | None, typer.Option("--quality-metrics", exists=True, readable=True)
    ] = None,
    events_path: Annotated[
        Path | None, typer.Option("--events", exists=True, readable=True)
    ] = None,
    bad_intervals_path: Annotated[
        Path | None, typer.Option("--bad-intervals", exists=True, readable=True)
    ] = None,
    window_label: Annotated[
        str | None,
        typer.Option(
            "--window-label",
            help="Reviewed event label the MUA average is built from, e.g. baseline_VEHICLE.",
        ),
    ] = None,
    label_column: Annotated[str, typer.Option("--label-column")] = "phase",
    recording_id: Annotated[str | None, typer.Option("--recording-id")] = None,
    quality_tiers: Annotated[
        str, typer.Option("--quality-tiers")
    ] = "SUA_strict,SUA_lenient",
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    ignore_manual_curation: Annotated[
        bool,
        typer.Option(
            "--ignore-manual-curation",
            help=(
                "Use the automatic quality tiers even when a manually curated "
                "table exists beside --quality-metrics (also enabled by "
                "MEA_IGNORE_MANUAL_CURATION). Recorded in the run manifest."
            ),
        ),
    ] = False,
) -> None:
    """Draw MUA and SUA waveforms at the electrode positions that recorded them."""
    from .array_waveform_map import (
        extract_mua_channel_waveforms,
        extract_sua_template_waveforms,
        glyph_crowding,
        plot_array_waveform_map,
    )

    _check_events_binding(bad_intervals_path, events_path)
    cfg = load_config(config)
    quality_metrics_path, curation_audit = _gated_quality_metrics(
        quality_metrics_path, ignore_manual_curation
    )
    map_cfg = _stage_config(cfg, "array_waveform_map")
    selected_recording_id = recording_id or (
        _default_recording_id(h5_path)
        if h5_path
        else recording_id_from_path(channel_qc_path) or channel_qc_path.parent.parent.name
    )
    resolved_qc_path = _resolve_effective_channel_qc_path(
        channel_qc_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    assert resolved_qc_path is not None
    channel_qc = pd.read_parquet(resolved_qc_path)
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    events = read_table(events_path) if events_path else None
    output_dir = _mkdir(output_dir)

    # A verified LSB is the only thing that licenses a µV axis; without the raw
    # header the map stays in native ADC counts and says so.
    lsb_uv: float | None = None
    if h5_path is not None:
        try:
            info = inspect_maxwell_h5(h5_path)
            if info.lsb_volts:
                lsb_uv = float(info.lsb_volts) * 1e6
        except Exception as error:  # non-MaxWell inputs simply keep counts
            typer.echo(f"Could not read a verified LSB ({error}); amplitudes stay in ADC counts")

    results = []
    inputs: list[Path] = [resolved_qc_path]
    if bad_intervals_path is not None:
        inputs.append(bad_intervals_path)
    if events_path is not None:
        inputs.append(events_path)
    if h5_path is not None:
        inputs.append(h5_path)
    if mua_spikes_path is not None:
        if h5_path is None:
            raise typer.BadParameter("--recording is required to average MUA waveforms")
        recording = load_recording(
            h5_path,
            reader=cfg["input"].get("reader", "auto"),
            reader_kwargs=cfg["input"].get("reader_kwargs"),
        )
        mua = extract_mua_channel_waveforms(
            recording,
            pd.read_parquet(mua_spikes_path),
            channel_qc,
            recording_id=selected_recording_id,
            preprocessing_config=_stage_config(cfg, "preprocessing"),
            events=events,
            bad_intervals=bad_intervals,
            window_label=window_label,
            label_column=label_column,
            min_spikes_per_channel=int(map_cfg.get("min_spikes_per_channel", 100)),
            max_spikes_per_channel=int(map_cfg.get("max_spikes_per_channel", 24)),
            ms_before=float(cfg["postprocessing"].get("waveform_ms_before", 1.0)),
            ms_after=float(cfg["postprocessing"].get("waveform_ms_after", 2.0)),
            lsb_uv=lsb_uv,
        )
        results.append(mua)
        inputs.append(mua_spikes_path)
    if waveform_features_path is not None:
        templates = pd.read_parquet(templates_path) if templates_path else None
        sua = extract_sua_template_waveforms(
            pd.read_parquet(waveform_features_path),
            templates,
            quality_metrics=(
                pd.read_parquet(quality_metrics_path) if quality_metrics_path else None
            ),
            quality_tiers=[item.strip() for item in quality_tiers.split(",") if item.strip()],
            analyzer_dir=analyzer_dir,
            lsb_uv=lsb_uv,
        )
        results.append(sua)
        inputs.append(waveform_features_path)
        if templates_path is not None:
            inputs.append(templates_path)
        if analyzer_dir is not None:
            inputs.append(analyzer_dir)
        if quality_metrics_path is not None:
            inputs.append(quality_metrics_path)
    if not results:
        raise typer.BadParameter(
            "Nothing to draw: pass --mua-spikes (with --recording) and/or --waveform-features"
        )

    glyph_width = float(map_cfg.get("glyph_width_um", 125.0))
    glyph_height = float(map_cfg.get("glyph_height_um", 86.0))
    # Source data first: the figure must be redrawable without the raw file.
    summaries = pd.concat([result.summary for result in results], ignore_index=True)
    waveform_table = pd.concat(
        [result.waveform_table() for result in results], ignore_index=True
    )
    _write_table_pair(output_dir, "array_waveform_map_sites", summaries)
    _write_table_pair(output_dir, "array_waveform_map_waveforms", waveform_table)

    figure = plot_array_waveform_map(
        results,
        channel_qc,
        glyph_width_um=glyph_width,
        glyph_height_um=glyph_height,
        colormap=str(map_cfg.get("colormap", "viridis")),
    )
    formats = [str(item) for item in map_cfg.get("formats", ["png", "svg", "pdf"])]
    for suffix in formats:
        figure.savefig(
            output_dir / f"array_waveform_map.{suffix}",
            dpi=int(map_cfg.get("dpi", 300)),
            bbox_inches="tight",
        )
    figure.clf()
    import matplotlib.pyplot as plt

    plt.close(figure)

    summary = {
        "recording_id": selected_recording_id,
        "views": [result.view for result in results],
        "amplitude_unit": results[0].amplitude_unit,
        "glyph_normalization": "shape_normalized_amplitude_in_colour_only",
        "crowding": {
            result.view: glyph_crowding(result.summary, glyph_width) for result in results
        },
        "views_detail": {result.view: result.metadata for result in results},
        "formats": formats,
        "manual_curation": curation_audit,
    }
    _save_json(output_dir / "array_waveform_map_summary.json", summary)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="array-waveform-map",
        metadata_inputs={"events": events_path},
        inputs=inputs,
        config=cfg,
        extra=summary,
    )
    for result in results:
        typer.echo(f"{result.view}: {len(result.summary)} glyphs ({result.amplitude_unit})")


def _resolve_pulses_path(
    pulses_path: Path | None,
    *,
    bad_intervals_path: Path | None = None,
    output_dir: Path | None = None,
) -> Path | None:
    """Resolve an explicit `--pulses` file or sibling `stim_pulses.parquet`."""
    if pulses_path is not None:
        return pulses_path
    _, sibling = _resolve_lfp_siblings(
        bad_intervals_path=bad_intervals_path,
        output_dir=output_dir,
    )
    return sibling


@app.command("sort")
def sort_command(
    h5_path: Annotated[Path, typer.Option("--recording", callback=_validate_recording_option)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    channel_qc_path: Annotated[Path | None, typer.Option("--channel-qc", exists=True, readable=True)] = None,
    bad_intervals_path: Annotated[
        Path | None, typer.Option("--bad-intervals", exists=True, readable=True)
    ] = None,
    pulses_path: Annotated[
        Path | None, typer.Option("--pulses", exists=True, readable=True)
    ] = None,
    sorter: Annotated[str | None, typer.Option(help="Override the configured sorter.")] = None,
    duration_s: Annotated[
        float | None, typer.Option(help="Smoke test only: sort the initial N seconds.")
    ] = None,
    max_channels: Annotated[
        int | None, typer.Option(help="Smoke test only: deterministic channel subset.")
    ] = None,
    recording_id: Annotated[
        str | None,
        typer.Option(
            "--recording-id",
            help="Recording key used to select bad-interval rows (default: the H5 stem).",
        ),
    ] = None,
    allow_filtered_input_for_native_sorter: Annotated[
        bool,
        typer.Option(
            "--allow-filtered-input-for-native-sorter",
            help=(
                "Escape hatch: run a native-preprocessing sorter (kilosort*) on "
                "externally band-passed traces anyway (double filtering). The "
                "default error is correct — keep "
                "preprocessing.kilosort_native_preprocessing true instead."
            ),
        ),
    ] = False,
) -> None:
    """Run sorting. Omit duration/max-channels for a production full-recording run."""
    cfg = load_config(config)
    if sorter is not None:
        cfg.setdefault("sorting", {})["primary_sorter"] = str(sorter)
    resolved_qc_path = _resolve_effective_channel_qc_path(
        channel_qc_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    channel_qc = pd.read_parquet(resolved_qc_path) if resolved_qc_path else None
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    resolved_pulses_path = _resolve_pulses_path(
        pulses_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    pulses_df = read_table(resolved_pulses_path) if resolved_pulses_path else None
    _, summary = run_sorting(
        h5_path=h5_path,
        output_dir=output_dir,
        preprocessing_config=_stage_config(cfg, "preprocessing"),
        sorting_config=cfg["sorting"],
        channel_qc=channel_qc,
        bad_intervals=bad_intervals,
        sorter_name=sorter,
        duration_s=duration_s,
        max_channels=max_channels,
        recording_id=recording_id or _default_recording_id(h5_path),
        allow_filtered_input_for_native_sorter=allow_filtered_input_for_native_sorter,
        pulses=pulses_df,
    )
    write_run_manifest(
        run_manifest_path(Path(output_dir)),
        command="sort",
        inputs=[h5_path]
        + ([resolved_qc_path] if resolved_qc_path else [])
        + ([bad_intervals_path] if bad_intervals_path else [])
        + ([resolved_pulses_path] if resolved_pulses_path else []),
        config=cfg,
        extra=summary,
    )
    typer.echo(f"Sorting complete: {summary['n_units']} units ({summary['sorter_name']})")


@app.command("postprocess")
def postprocess_command(
    h5_path: Annotated[Path, typer.Option("--recording", callback=_validate_recording_option)],
    sorting_path: Annotated[Path, typer.Option("--sorting", exists=True, readable=True)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    recording_id: Annotated[str | None, typer.Option("--recording-id")] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    channel_qc_path: Annotated[Path | None, typer.Option("--channel-qc", exists=True, readable=True)] = None,
    bad_intervals_path: Annotated[
        Path | None,
        typer.Option(
            "--bad-intervals",
            exists=True,
            readable=True,
            help=(
                "artifacts/bad_intervals.parquet; enables valid-time quality "
                "metrics and masks the H5 fallback recording."
            ),
        ),
    ] = None,
    prepared_binary_path: Annotated[
        Path | None, typer.Option("--prepared-binary", exists=True, readable=True)
    ] = None,
    prepared_metadata_path: Annotated[
        Path | None, typer.Option("--prepared-metadata", exists=True, readable=True)
    ] = None,
    events_path: Annotated[
        Path | None,
        typer.Option(
            "--events",
            exists=True,
            readable=True,
            help="Optional reviewed events table; protects SUA curation during depolarizing challenges.",
        ),
    ] = None,
    pulses_path: Annotated[
        Path | None, typer.Option("--pulses", exists=True, readable=True)
    ] = None,
) -> None:
    """Compute sparse waveforms, quality metrics, locations, and SUA tiers."""
    cfg = load_config(config)
    output_dir = _mkdir(output_dir)
    resolved_qc_path = _resolve_effective_channel_qc_path(
        channel_qc_path,
        bad_intervals_path=bad_intervals_path,
        output_dir=output_dir,
        upgrade_when_none=True,
    )
    channel_qc = pd.read_parquet(resolved_qc_path) if resolved_qc_path else None
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    events_df = read_table(events_path) if events_path else None
    resolved_pulses_path = _resolve_pulses_path(
        pulses_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    pulses_df = read_table(resolved_pulses_path) if resolved_pulses_path else None
    recording_id = (
        recording_id or recording_id_from_path(output_dir) or output_dir.parent.name
    )
    metrics, analyzer = analyze_sorting(
        h5_path=h5_path,
        sorting_path=sorting_path,
        analyzer_dir=output_dir / "sorting_analyzer",
        preprocessing_config=_stage_config(cfg, "preprocessing"),
        curation_config=cfg["curation"],
        postprocessing_config=cfg.get("postprocessing", {}),
        channel_qc=channel_qc,
        prepared_binary_path=prepared_binary_path,
        prepared_metadata_path=prepared_metadata_path,
        bad_intervals=bad_intervals,
        recording_id=recording_id,
        events=events_df,
        pulses=pulses_df,
    )
    if "recording_id" not in metrics:
        metrics.insert(0, "recording_id", recording_id)
    metrics.to_parquet(output_dir / "unit_quality_metrics.parquet", index=False)
    waveform_features = extract_template_features(
        analyzer,
        fit_unit_ids=set(metrics.loc[waveform_eligible_mask(metrics, cfg["waveform_clustering"]), "unit_id"].astype(str)),
        waveform_upsample_factor=int(cfg["waveform_clustering"].get("waveform_upsample_factor", 10)),
    )
    if "recording_id" not in waveform_features:
        waveform_features.insert(0, "recording_id", recording_id)
    # Pandas serializes ``DataFrame.attrs`` into Parquet metadata.  The
    # waveform table carries its PCA diagnostics as a DataFrame attribute for
    # the clustering stage, which is intentionally not JSON serializable.
    # Preserve the in-memory attributes for clustering while writing a clean
    # table to disk; the diagnostics are exported below as their own Parquet
    # file.
    waveform_features_for_export = waveform_features.copy()
    waveform_features_for_export.attrs = {}
    waveform_features_for_export.to_parquet(
        output_dir / "unit_waveform_features.parquet", index=False
    )
    # The group-level model needs the templates themselves: per-recording PCA
    # scores live in per-recording bases and are not a shared feature space.
    template_waveforms = extract_normalized_templates(analyzer)
    if "recording_id" not in template_waveforms:
        template_waveforms.insert(0, "recording_id", recording_id)
    template_waveforms.to_parquet(
        output_dir / "unit_template_waveforms.parquet", index=False
    )
    clustering = cluster_waveform_features_detailed(
        waveform_features,
        metrics,
        cfg["waveform_clustering"],
    )
    clustering.assignments.to_parquet(output_dir / "putative_waveform_classes.parquet", index=False)
    clustering.centers.to_parquet(output_dir / "waveform_cluster_centers.parquet", index=False)
    clustering.model_diagnostics.to_parquet(
        output_dir / "waveform_cluster_model_diagnostics.parquet", index=False
    )
    clustering.sensitivity_assignments.to_parquet(
        output_dir / "waveform_cluster_sensitivity_assignments.parquet", index=False
    )
    clustering.feature_manifest.to_parquet(
        output_dir / "waveform_cluster_feature_manifest.parquet", index=False
    )
    clustering.pca_explained_variance.to_parquet(
        output_dir / "waveform_cluster_pca_explained_variance.parquet",
        index=False,
    )
    clustering.selection_summary.to_parquet(
        output_dir / "waveform_cluster_selection_summary.parquet", index=False
    )
    # Report-only 1-D marginal modality statistics for the feature set the
    # selected waveform model actually used. They answer the question a reader
    # asks of a trough-to-peak histogram ("is that marginal really bimodal?")
    # with a number instead of an eyeball, and they enter NO acceptance gate -
    # k is decided multivariately, which is a strictly stronger test.
    clustering.feature_modality_diagnostics.to_parquet(
        output_dir / "waveform_cluster_feature_modality_diagnostics.parquet",
        index=False,
    )
    duplicate_pairs = getattr(analyzer, "_maxone_duplicate_candidate_pairs", pd.DataFrame())
    duplicate_pairs.to_parquet(output_dir / "duplicate_unit_candidates.parquet", index=False)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="postprocess",
        metadata_inputs={"events": events_path},
        inputs=[h5_path, sorting_path]
        + ([resolved_qc_path] if resolved_qc_path else [])
        + ([bad_intervals_path] if bad_intervals_path else [])
        + ([resolved_pulses_path] if (resolved_pulses_path and resolved_pulses_path.exists()) else [])
        + ([prepared_binary_path, prepared_metadata_path] if prepared_binary_path else [])
        + ([events_path] if events_path else []),
        config=cfg,
        extra={
            "recording_id": recording_id,
            "n_units": len(metrics),
            "n_waveform_clusters": int(clustering.selection_summary.iloc[0]["selected_k"]),
            "waveform_clustering_outcome": str(clustering.selection_summary.iloc[0]["outcome"]),
            "waveform_clustering_selection_reason": str(
                clustering.selection_summary.iloc[0]["selection_reason"]
            ),
            "selected_waveform_model": str(
                clustering.model_diagnostics.loc[
                    clustering.model_diagnostics["selected_primary"].fillna(False),
                    "model_id",
                ].iloc[0]
            ),
            "n_duplicate_candidates": int(
                duplicate_pairs.get("duplicate_candidate", pd.Series(dtype=bool)).fillna(False).sum()
            ),
        },
    )
    typer.echo(f"Postprocessed {len(metrics)} units")


@app.command("prepare")
def prepare_command(
    h5_path: Annotated[Path, typer.Option("--recording", callback=_validate_recording_option)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    channel_qc_path: Annotated[Path | None, typer.Option("--channel-qc", exists=True, readable=True)] = None,
    bad_intervals_path: Annotated[
        Path | None, typer.Option("--bad-intervals", exists=True, readable=True)
    ] = None,
    pulses_path: Annotated[
        Path | None, typer.Option("--pulses", exists=True, readable=True)
    ] = None,
    sorter: Annotated[
        str | None, typer.Option("--sorter", help="Override sorting.primary_sorter when preparing AP binary.")
    ] = None,
    recording_id: Annotated[
        str | None,
        typer.Option(
            "--recording-id",
            help="Recording key used to select bad-interval rows (default: the H5 stem).",
        ),
    ] = None,
) -> None:
    """Materialize centered/masked AP data before launching a GPU sorter."""
    cfg = load_config(config)
    if sorter is not None:
        cfg.setdefault("sorting", {})["primary_sorter"] = str(sorter)
    resolved_qc_path = _resolve_effective_channel_qc_path(
        channel_qc_path,
        bad_intervals_path=bad_intervals_path,
        output_dir=output_dir,
        upgrade_when_none=True,
    )
    channel_qc = pd.read_parquet(resolved_qc_path) if resolved_qc_path else None
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    sibling_pulses = bad_intervals_path.parent / "stim_pulses.parquet" if bad_intervals_path else None
    resolved_pulses_path = pulses_path or (sibling_pulses if sibling_pulses and sibling_pulses.is_file() else None)
    pulses_df = read_table(resolved_pulses_path) if resolved_pulses_path else None
    binary_path, metadata = prepare_sorting_binary(
        h5_path=h5_path,
        output_dir=output_dir,
        preprocessing_config=_stage_config(cfg, "preprocessing"),
        sorting_config=cfg["sorting"],
        channel_qc=channel_qc,
        bad_intervals=bad_intervals,
        recording_id=recording_id or _default_recording_id(h5_path),
        pulses=pulses_df,
        sorter_name=sorter,
    )
    write_run_manifest(
        run_manifest_path(output_dir),
        command="prepare",
        inputs=[h5_path]
        + ([resolved_qc_path] if resolved_qc_path else [])
        + ([bad_intervals_path] if bad_intervals_path else [])
        + ([resolved_pulses_path] if resolved_pulses_path else []),
        config=cfg,
        extra={
            "binary_path": str(binary_path.resolve()),
            "n_channels": metadata["n_channels"],
            "n_frames": metadata["n_frames"],
            "expected_bytes": metadata["expected_bytes"],
            "fast_hash_blake2b": metadata["fast_hash_blake2b"],
            "signal_preprocessing": metadata["signal_preprocessing"],
            "n_pulses_blanked": int(len(pulses_df)) if pulses_df is not None else 0,
        },
    )
    typer.echo(f"Prepared {metadata['n_channels']} channels, {metadata['expected_bytes']:,} bytes")


@app.command("sort-prepared")
def sort_prepared_command(
    binary_path: Annotated[Path, typer.Option("--binary", exists=True, readable=True)],
    metadata_path: Annotated[Path, typer.Option("--metadata", exists=True, readable=True)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    sorter: Annotated[str | None, typer.Option(help="Override the configured sorter.")] = None,
    allow_filtered_input_for_native_sorter: Annotated[
        bool,
        typer.Option(
            "--allow-filtered-input-for-native-sorter",
            help=(
                "Escape hatch: run a native-preprocessing sorter (kilosort*) on an "
                "externally filtered prepared binary anyway. The default error is "
                "correct — regenerate the binary with `prepare` instead."
            ),
        ),
    ] = False,
) -> None:
    """Run a sorter in a fresh process from a validated prepared AP binary."""
    cfg = load_config(config)
    if sorter is not None:
        cfg.setdefault("sorting", {})["primary_sorter"] = str(sorter)
    _, summary = run_sorting_from_prepared_binary(
        binary_path=binary_path,
        metadata_path=metadata_path,
        output_dir=output_dir,
        sorting_config=cfg["sorting"],
        sorter_name=sorter,
        allow_filtered_input_for_native_sorter=allow_filtered_input_for_native_sorter,
    )
    write_run_manifest(
        run_manifest_path(output_dir),
        command="sort-prepared",
        inputs=[binary_path, metadata_path],
        config=cfg,
        extra=summary,
    )
    typer.echo(f"Sorting complete: {summary['n_units']} units ({summary['sorter_name']})")


@app.command("unit-features")
def unit_features_command(
    sorting_path: Annotated[Path, typer.Option("--sorting", exists=True, readable=True)],
    events_path: Annotated[Path, typer.Option("--events", exists=True, readable=True)],
    recording_id: Annotated[str, typer.Option("--recording-id")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    bad_intervals_path: Annotated[
        Path | None, typer.Option("--bad-intervals", exists=True, readable=True)
    ] = None,
    pulses_path: Annotated[
        Path | None, typer.Option("--pulses", exists=True, readable=True)
    ] = None,
    quality_metrics_path: Annotated[
        Path | None, typer.Option("--quality-metrics", exists=True, readable=True)
    ] = None,
    quality_tiers: Annotated[
        str,
        typer.Option(
            "--quality-tiers",
            help="Comma-separated tiers retained when --quality-metrics is supplied.",
        ),
    ] = "SUA_strict,SUA_lenient",
    ignore_manual_curation: Annotated[
        bool,
        typer.Option(
            "--ignore-manual-curation",
            help=(
                "Bypass the mandatory manual review and use the automatic "
                "quality tiers (also enabled by MEA_IGNORE_MANUAL_CURATION). "
                "Recorded in the run manifest."
            ),
        ),
    ] = False,
) -> None:
    """Compute condition-wise firing and ISI features for manually reviewed SUA."""
    _check_events_binding(bad_intervals_path, events_path)
    cfg = load_config(config)
    quality_metrics_path, curation_audit = _gated_quality_metrics(
        quality_metrics_path, ignore_manual_curation
    )
    sorting = load_saved_sorting(sorting_path)
    selected_tiers: list[str] | None = None
    if quality_metrics_path is not None:
        quality_metrics = pd.read_parquet(quality_metrics_path)
        selected_tiers = [item.strip() for item in quality_tiers.split(",") if item.strip()]
        if not selected_tiers:
            raise typer.BadParameter("--quality-tiers must contain at least one tier")
        selected_mask = quality_metrics["quality_tier"].isin(selected_tiers)
        if "quality_tier_enhanced" in quality_metrics:
            selected_mask |= quality_metrics["quality_tier_enhanced"].isin(selected_tiers)
        selected_ids = quality_metrics.loc[selected_mask, "unit_id"].astype(str)
        available = {str(unit_id): unit_id for unit_id in sorting.unit_ids}
        unit_ids = [available[unit_id] for unit_id in selected_ids if unit_id in available]
        if not unit_ids:
            typer.echo(
                f"WARNING: no sorting units match quality tiers {', '.join(selected_tiers)} "
                "(e.g. all candidates manually excluded); writing empty, schema-stable feature tables.",
                err=True,
            )
        sorting = sorting.select_units(unit_ids)
    events = read_table(events_path)
    events = events.loc[events["recording_id"] == recording_id]
    if events.empty:
        raise typer.BadParameter(f"No events for {recording_id}")
    summary_path = sorting_path.parent / "sorting_summary.json"
    sorting_duration_s = None
    if summary_path.exists():
        sorting_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        sorting_duration_s = sorting_summary.get("duration_s")
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    resolved_pulses_path = _resolve_pulses_path(
        pulses_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    pulses_df = read_table(resolved_pulses_path) if resolved_pulses_path else None
    unit_channels: dict[str, str] = {}
    if quality_metrics_path is not None:
        wf_sibling = quality_metrics_path.parent / "unit_waveform_features.parquet"
        if wf_sibling.exists():
            try:
                wf_df = pd.read_parquet(wf_sibling)
                if {"unit_id", "main_channel_id"}.issubset(wf_df.columns):
                    for uid_v, ch_v in zip(
                        wf_df["unit_id"].astype(str), wf_df["main_channel_id"], strict=True
                    ):
                        if pd.notna(ch_v) and str(ch_v).strip():
                            unit_channels[uid_v] = str(ch_v).strip()
            except Exception:
                pass
        if not unit_channels:
            qm_df = pd.read_parquet(quality_metrics_path)
            for ch_col in ("main_channel_id", "extremum_channel_id", "channel_id"):
                if {"unit_id", ch_col}.issubset(qm_df.columns):
                    for uid_v, ch_v in zip(
                        qm_df["unit_id"].astype(str), qm_df[ch_col], strict=True
                    ):
                        if pd.notna(ch_v) and str(ch_v).strip():
                            unit_channels[uid_v] = str(ch_v).strip()
                    break
    features, spikes = unit_condition_features(
        sorting,
        events,
        cfg["features"],
        recording_id,
        sorting_duration_s=sorting_duration_s,
        bad_intervals=bad_intervals,
        pulses=pulses_df,
        unit_channels=unit_channels or None,
    )
    output_dir = _mkdir(output_dir)
    features_file = output_dir / "unit_condition_features.parquet"
    spikes_file = output_dir / "sorted_unit_spikes.parquet"
    features.to_parquet(features_file, index=False)
    spikes.to_parquet(spikes_file, index=False)
    unit_spike_counts = {
        str(uid): int(len(sorting.get_unit_spike_train(unit_id=uid, segment_index=0)))
        for uid in sorting.unit_ids
    }
    write_run_manifest(
        run_manifest_path(output_dir),
        command="unit-features",
        metadata_inputs={"events": events_path},
        inputs=[sorting_path, events_path]
        + ([bad_intervals_path] if bad_intervals_path else [])
        + ([resolved_pulses_path] if resolved_pulses_path else [])
        + ([quality_metrics_path] if quality_metrics_path else []),
        config=cfg,
        extra={
            "n_units": int(features["unit_id"].nunique()),
            "n_spikes": len(spikes),
            "quality_tiers": selected_tiers,
            "manual_curation": curation_audit,
            "unit_spike_counts": unit_spike_counts,
            "output_fingerprints": {
                "sorted_unit_spikes.parquet": input_fingerprint(spikes_file),
                "unit_condition_features.parquet": input_fingerprint(features_file),
            },
        },
    )
    typer.echo(f"Computed condition features for {features['unit_id'].nunique()} units")


@app.command("network")
def network_command(
    spikes_path: Annotated[Path, typer.Option("--spikes", exists=True, readable=True)],
    events_path: Annotated[Path, typer.Option("--events", exists=True, readable=True)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    node_column: Annotated[str, typer.Option(help="unit_id for SUA or channel_id for MUA.")] = "unit_id",
    bad_intervals_path: Annotated[
        Path | None, typer.Option("--bad-intervals", exists=True, readable=True)
    ] = None,
    pulses_path: Annotated[
        Path | None, typer.Option("--pulses", exists=True, readable=True)
    ] = None,
    include_duplicate_candidates: Annotated[
        bool,
        typer.Option(
            "--include-duplicate-candidates",
            help="Include units flagged duplicate_candidate_exclude in sibling quality_metrics.",
        ),
    ] = False,
) -> None:
    """Detect network bursts and compute condition-wise STTC edges."""
    _check_events_binding(bad_intervals_path, events_path)
    cfg = load_config(config)
    spikes = pd.read_parquet(spikes_path)
    excluded_duplicate_candidates_n = 0
    qm_used_path: Path | None = None
    if node_column == "unit_id" and not include_duplicate_candidates and not spikes.empty:
        qm_candidates = [
            spikes_path.parent / "unit_quality_metrics_manual_curated.parquet",
            spikes_path.parent / "unit_quality_metrics.parquet",
            spikes_path.parent.parent / "sua" / "unit_quality_metrics_manual_curated.parquet",
            spikes_path.parent.parent / "sua" / "unit_quality_metrics.parquet",
        ]
        qm_path = next((p for p in qm_candidates if p.exists()), None)
        if qm_path is not None:
            try:
                qm_tbl = pd.read_parquet(qm_path)
                qm_used_path = qm_path
                if {"unit_id", "duplicate_candidate_exclude"}.issubset(qm_tbl.columns):
                    dup_rows = qm_tbl.loc[
                        qm_tbl["duplicate_candidate_exclude"].fillna(False).astype(bool)
                    ]
                    if not dup_rows.empty:
                        if "recording_id" in dup_rows.columns and "recording_id" in spikes.columns:
                            dup_keys = set(
                                zip(
                                    dup_rows["recording_id"].astype(str),
                                    dup_rows["unit_id"].astype(str),
                                    strict=True,
                                )
                            )
                            keep_mask = [
                                (r, u) not in dup_keys
                                for r, u in zip(
                                    spikes["recording_id"].astype(str),
                                    spikes["unit_id"].astype(str),
                                    strict=True,
                                )
                            ]
                            excluded_duplicate_candidates_n = int(len(dup_keys))
                            spikes = spikes.loc[keep_mask].copy()
                        else:
                            dup_ids = set(dup_rows["unit_id"].astype(str))
                            excluded_duplicate_candidates_n = int(len(dup_ids))
                            spikes = spikes.loc[~spikes["unit_id"].astype(str).isin(dup_ids)].copy()
            except Exception:
                pass
    events = read_table(events_path)
    recording_ids = spikes["recording_id"].dropna().unique()
    events = events.loc[events["recording_id"].isin(recording_ids)]
    if "sorting_duration_s" in spikes.columns:
        duration_by_recording = spikes.groupby("recording_id", observed=True)["sorting_duration_s"].first()
        clipped = []
        for recording_id, event_group in events.groupby("recording_id", observed=True):
            duration = float(duration_by_recording.loc[recording_id])
            event_group = event_group.loc[event_group["start_s"] < duration].copy()
            event_group["stop_s"] = event_group["stop_s"].clip(upper=duration)
            clipped.append(event_group.loc[event_group["stop_s"] > event_group["start_s"]])
        events = pd.concat(clipped, ignore_index=True) if clipped else events.iloc[0:0].copy()
    if node_column not in spikes.columns:
        raise typer.BadParameter(f"{node_column!r} is not present in {spikes_path}")
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    resolved_pulses_path = _resolve_pulses_path(
        pulses_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    pulses_df = read_table(resolved_pulses_path) if resolved_pulses_path else None
    output_dir = _mkdir(output_dir)
    bursts = detect_network_bursts(
        spikes,
        events,
        cfg["network"],
        node_column=node_column,
        bad_intervals=bad_intervals,
        pulses=pulses_df,
    )
    edges = compute_sttc_edges(
        spikes,
        events,
        cfg["network"],
        node_column=node_column,
        bad_intervals=bad_intervals,
        pulses=pulses_df,
    )
    summary, node_metrics = summarize_network(
        edges,
        bursts,
        descriptive_threshold=float(cfg["network"]["descriptive_edge_threshold"]),
        events=events,
        bad_intervals=bad_intervals,
        pulses=pulses_df,
    )
    bursts.to_parquet(output_dir / "network_bursts.parquet", index=False)
    edges.to_parquet(output_dir / "sttc_edges.parquet", index=False)
    summary.to_parquet(output_dir / "network_condition_summary.parquet", index=False)
    node_metrics.to_parquet(output_dir / "network_node_metrics.parquet", index=False)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="network",
        metadata_inputs={"events": events_path},
        inputs=[spikes_path, events_path]
        + ([bad_intervals_path] if bad_intervals_path else [])
        + ([resolved_pulses_path] if resolved_pulses_path else [])
        + ([qm_used_path] if qm_used_path is not None else []),
        config=cfg,
        extra={
            "node_column": node_column,
            "n_bursts": len(bursts),
            "n_edges": len(edges),
            "descriptive_edge_threshold": cfg["network"]["descriptive_edge_threshold"],
            "include_duplicate_candidates": bool(include_duplicate_candidates),
            "excluded_duplicate_candidates_n": int(excluded_duplicate_candidates_n),
        },
    )
    typer.echo(f"Network complete: {len(bursts)} bursts, {len(edges)} STTC edges")


def _inspect_lfp_eligibility_inputs(
    recording_path: Path | str,
    cfg: dict,
    lfp_cfg: dict,
) -> tuple[float | None, bool, bool]:
    """Read (hardware_hpf_hz, spike_only, has_continuous) for MaxWell or non-MaxWell readers."""
    input_cfg = cfg.get("input", {}) if isinstance(cfg.get("input"), dict) else {}
    reader = str(lfp_cfg.get("reader", input_cfg.get("reader", "auto"))).strip().lower()
    try:
        info = inspect_maxwell_h5(recording_path)
        return float(info.hardware_hpf_hz), bool(info.spike_only), bool(not info.spike_only)
    except (ValueError, OSError):
        if reader == "maxwell":
            raise
        rec = load_recording(
            recording_path,
            reader=reader,
            reader_kwargs=lfp_cfg.get("reader_kwargs", input_cfg.get("reader_kwargs")),
        )
        has_continuous = int(rec.get_num_frames()) > 0 and int(rec.get_num_channels()) > 0
        cfg_hpf = lfp_cfg.get("hardware_hpf_hz")
        hpf_hz = float(cfg_hpf) if cfg_hpf is not None else None
        return hpf_hz, (not has_continuous), has_continuous


@app.command("lfp")
def lfp_command(
    h5_path: Annotated[Path, typer.Option("--recording", callback=_validate_recording_option)],
    events_path: Annotated[Path, typer.Option("--events", exists=True, readable=True)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    channel_qc_path: Annotated[Path | None, typer.Option("--channel-qc", exists=True, readable=True)] = None,
    bad_intervals_path: Annotated[
        Path | None, typer.Option("--bad-intervals", exists=True, readable=True)
    ] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    recording_id: Annotated[str | None, typer.Option("--recording-id")] = None,
    max_duration_s: Annotated[
        float | None, typer.Option(help="Smoke test only: analyze the initial N seconds.")
    ] = None,
) -> None:
    """Compute LFP PSD/band power/timecourse/spectrogram on an eligible recording.

    The eligibility gate reads the recording's hardware HPF; a 300 Hz-HPF
    acquisition is refused (its sub-cutoff signal cannot be restored) unless
    lfp.enforce_eligibility is turned off, in which case outputs are labelled as
    300-Hz-HPF residual, never standard LFP.
    """
    _check_events_binding(bad_intervals_path, events_path)
    cfg = load_config(config)
    lfp_cfg = _stage_config(cfg, "lfp")
    selected_recording_id = recording_id or _default_recording_id(h5_path)
    hpf_hz, spike_only, has_continuous = _inspect_lfp_eligibility_inputs(h5_path, cfg, lfp_cfg)
    verdict = assess_lfp_eligibility(hpf_hz, spike_only, has_continuous, lfp_cfg)
    output_dir = _mkdir(output_dir)
    _save_json(output_dir / "lfp_eligibility.json", verdict)
    enforce = bool(lfp_cfg.get("enforce_eligibility", True))
    if not verdict["eligible"] and enforce:
        write_run_manifest(
            run_manifest_path(output_dir),
            command="lfp",
            metadata_inputs={"events": events_path},
            inputs=[h5_path, events_path],
            config=cfg,
            extra={"eligibility": verdict, "computed": False},
        )
        typer.echo(
            f"LFP refused: {verdict['status']} — {verdict['reason']} "
            f"Permitted: {verdict['permitted_outputs']}"
        )
        return

    events = read_table(events_path)
    events = events.loc[events["recording_id"] == selected_recording_id]
    if events.empty:
        raise typer.BadParameter(f"No event rows for {selected_recording_id}")
    resolved_qc_path = _resolve_effective_channel_qc_path(
        channel_qc_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    channel_qc = pd.read_parquet(resolved_qc_path) if resolved_qc_path else None
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    mua_rates_path, pulses_sibling_path = _resolve_lfp_siblings(
        channel_qc_path=channel_qc_path,
        bad_intervals_path=bad_intervals_path,
        output_dir=output_dir,
    )
    mua_rates = pd.read_parquet(mua_rates_path) if mua_rates_path else None
    pulses_df = read_table(pulses_sibling_path) if pulses_sibling_path else None

    recording = build_lfp_recording(
        h5_path,
        lfp_cfg,
        channel_qc=channel_qc,
        mua_rates=mua_rates,
        pulses=pulses_df,
        recording_id=str(selected_recording_id),
        bad_intervals=bad_intervals,
    )
    if max_duration_s is not None:
        stop = min(
            recording.get_num_frames(),
            int(round(float(max_duration_s) * recording.sampling_frequency)),
        )
        recording = recording.frame_slice(start_frame=0, end_frame=stop)

    global_cmr_audit: dict[str, object] | None = None
    ref_scope = str(lfp_cfg.get("reference_scope", "global")).strip().lower()
    ref_op = str(lfp_cfg.get("reference", "") or "").strip().lower()
    if ref_scope == "global" and ref_op not in {"", "none"} and recording.get_num_channels() >= 2:
        unref = build_lfp_recording(
            h5_path,
            {**lfp_cfg, "reference": "none", "reference_scope": "none"},
            channel_qc=channel_qc,
            mua_rates=mua_rates,
            pulses=pulses_df,
            recording_id=str(selected_recording_id),
            bad_intervals=bad_intervals,
        )
        if max_duration_s is not None:
            unref_stop = min(
                unref.get_num_frames(),
                int(round(float(max_duration_s) * unref.sampling_frequency)),
            )
            unref = unref.frame_slice(start_frame=0, end_frame=unref_stop)
        from .intervals import bad_for_recording as _bfr_lfp

        rec_bad_lfp = _bfr_lfp(bad_intervals, str(selected_recording_id))
        unref_fs = float(unref.sampling_frequency)
        unref_dur = unref.get_num_frames() / unref_fs if unref_fs > 0 else 0.0
        sample_win: tuple[float, float] | None = None
        for ev_row in events.itertuples(index=False):
            wins = valid_analysis_windows(
                max(0.0, float(ev_row.start_s)),
                min(unref_dur, float(ev_row.stop_s)),
                rec_bad_lfp,
                chunk_s=10.0,
                min_window_s=min(2.0, unref_dur),
            )
            if wins:
                sample_win = (wins[0][0], min(wins[0][1], wins[0][0] + 10.0))
                break
        if sample_win is None and unref_dur > 0:
            sample_win = (0.0, min(10.0, unref_dur))
        if sample_win is not None:
            s_f = max(0, int(round(sample_win[0] * unref_fs)))
            e_f = min(unref.get_num_frames(), int(round(sample_win[1] * unref_fs)))
            if e_f - s_f >= 2:
                global_cmr_audit = audit_global_cmr_synchrony_cancellation(
                    _get_lfp_traces(unref, s_f, e_f)
                )

    # Long Maxwell recordings are expensive to filter/reference/resample.  An
    # opt-in binary cache materializes that deterministic preprocessing once so
    # PSD, timecourse, and spectrogram do not each decode the raw H5 again.
    cache_cfg = lfp_cfg.get("cache_processed_recording", {})
    if bool(cache_cfg.get("enabled", False)):
        import shutil as _shutil

        import spikeinterface as si
        from .io import split_recording_paths
        from .provenance import config_fingerprint

        cache_dir = output_dir / str(cache_cfg.get("folder_name", "processed_recording_cache"))
        cache_descriptor = cache_dir / "si_folder.json"
        cache_fp_path = cache_dir / "cache_fingerprint.json"
        expected_cache_fp = {
            "recording_id": str(selected_recording_id),
            "max_duration_s": float(max_duration_s) if max_duration_s is not None else None,
            "h5_inputs": [input_fingerprint(p) for p in split_recording_paths(h5_path)],
            "channel_qc": input_fingerprint(resolved_qc_path) if resolved_qc_path else None,
            "bad_intervals": input_fingerprint(bad_intervals_path) if bad_intervals_path else None,
            "pulses": input_fingerprint(pulses_sibling_path) if pulses_sibling_path else None,
            "mua_rates": input_fingerprint(mua_rates_path) if mua_rates_path else None,
            "config_fingerprint": config_fingerprint("lfp", cfg),
        }
        cache_valid = False
        if cache_descriptor.exists() and cache_fp_path.is_file():
            try:
                cache_valid = json.loads(cache_fp_path.read_text(encoding="utf-8")) == expected_cache_fp
            except (OSError, json.JSONDecodeError):
                cache_valid = False
        if cache_valid:
            # Loading the folder supplies the base path needed by the relative
            # trace path stored in ``si_folder.json``.
            recording = si.load(cache_dir)
            # A full-channel preprocessing cache may be reused by a declared
            # QC/spatial subset. Preserve the cached reference/filter domain,
            # then select the requested channel IDs for spectral computation.
            if channel_qc is not None:
                requested = channel_qc.loc[channel_qc["is_good"], "channel_id"].astype(str).tolist()
                available = {str(item): item for item in recording.channel_ids}
                selected = [available[item] for item in requested if item in available]
                if not selected:
                    raise ValueError("No QC-passing channels match the processed LFP cache")
                recording = recording.select_channels(selected)
        else:
            if cache_dir.exists():
                _shutil.rmtree(cache_dir)
            recording = recording.save(
                folder=cache_dir,
                format="binary",
                dtype=str(cache_cfg.get("dtype", "float32")),
                n_jobs=int(cache_cfg.get("n_jobs", 8)),
                chunk_duration=str(cache_cfg.get("chunk_duration", "10s")),
                progress_bar=True,
                verbose=True,
            )
            _save_json(cache_fp_path, expected_cache_fp)

    # SciPy's pocketfft defaults to one worker.  The LFP arrays contain many
    # independent channel FFTs, so use the configured bounded worker pool.
    from scipy import fft as scipy_fft

    # Stamp the output class into every per-row table so a residual audit can
    # never be mistaken for standard LFP by a downstream table reader.
    output_class = "standard_lfp" if verdict["eligible"] else "300hz_hpf_residual"
    with scipy_fft.set_workers(int(lfp_cfg.get("fft_workers", 1))):
        channel_band_power, condition_psd, summary = compute_condition_psd(
            recording,
            events,
            lfp_cfg,
            bad_intervals=bad_intervals,
            recording_id=selected_recording_id,
            output_class=output_class,
        )
        timecourse = compute_band_timecourse(
            recording,
            events,
            lfp_cfg,
            bad_intervals=bad_intervals,
            recording_id=selected_recording_id,
            output_class=output_class,
        )
        coherence = compute_lfp_coherence(
            recording,
            events,
            lfp_cfg,
            bad_intervals=bad_intervals,
            recording_id=selected_recording_id,
            output_class=output_class,
        )
        spectrogram = compute_lfp_spectrogram(
            recording,
            lfp_cfg,
            max_duration_s=lfp_cfg.get("spectrogram", {}).get("max_duration_s"),
            bad_intervals=bad_intervals,
            recording_id=selected_recording_id,
            channel_qc_applied=channel_qc is not None,
            output_class=output_class,
        )

    summary.update({"eligibility": verdict, "output_class": output_class, "computed": True,
                    "bad_intervals_applied": bad_intervals is not None,
                    "hard_mask_candidate_reasons": cfg["artifact_scan"]["hard_mask_candidate_reasons"],
                    "candidate_policy": "Only supplied bad intervals exclude windows; other candidate bins remain in spectra."})
    if global_cmr_audit is not None:
        summary["global_cmr_audit"] = global_cmr_audit
    channel_band_power.to_parquet(output_dir / "lfp_channel_band_power.parquet", index=False)
    condition_psd.to_parquet(output_dir / "lfp_condition_psd.parquet", index=False)
    timecourse.to_parquet(output_dir / "lfp_band_power_timecourse.parquet", index=False)
    if not coherence.empty:
        coherence.to_parquet(output_dir / "lfp_coherence.parquet", index=False)
    np.savez(output_dir / "lfp_spectrogram.npz", **spectrogram)
    _save_json(output_dir / "lfp_summary.json", summary)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="lfp",
        metadata_inputs={"events": events_path},
        inputs=[h5_path, events_path]
        + ([resolved_qc_path] if resolved_qc_path else [])
        + ([bad_intervals_path] if bad_intervals_path else [])
        + ([mua_rates_path] if mua_rates_path else [])
        + ([pulses_sibling_path] if pulses_sibling_path else []),
        config=cfg,
        extra=summary,
    )
    typer.echo(
        f"LFP complete ({output_class}): {len(channel_band_power)} channel-condition rows, "
        f"{condition_psd['event_id'].nunique() if not condition_psd.empty else 0} conditions"
    )



def _eligible_lfp_recording(
    command: str,
    h5_path: Path,
    events_path: Path,
    output_dir: Path,
    cfg: dict,
    recording_id: str,
    channel_qc_path: Path | None,
    max_duration_s: float | None,
    bad_intervals_path: Path | None = None,
):
    """Run the LFP eligibility gate and build the LFP recording for a coupling stage.

    Returns ``None`` after writing the eligibility report and a manifest when
    the recording is refused: phase-resolved analyses have no meaning on an
    acquisition whose slow band was removed at the amplifier.
    """
    lfp_cfg = _stage_config(cfg, "lfp")
    hpf_hz, spike_only, has_continuous = _inspect_lfp_eligibility_inputs(h5_path, cfg, lfp_cfg)
    verdict = assess_lfp_eligibility(hpf_hz, spike_only, has_continuous, lfp_cfg)
    _save_json(output_dir / "lfp_eligibility.json", verdict)
    if not verdict["eligible"] and bool(lfp_cfg.get("enforce_eligibility", True)):
        write_run_manifest(
            run_manifest_path(output_dir),
            command=command,
            metadata_inputs={"events": events_path},
            inputs=[h5_path, events_path],
            config=cfg,
            extra={"eligibility": verdict, "computed": False},
        )
        typer.echo(f"{command} refused: {verdict['status']} — {verdict['reason']}")
        return None
    events = read_table(events_path)
    events = events.loc[events["recording_id"].astype(str) == str(recording_id)]
    if events.empty:
        raise typer.BadParameter(f"No event rows for {recording_id}")
    resolved_qc_path = _resolve_effective_channel_qc_path(
        channel_qc_path, bad_intervals_path=bad_intervals_path, output_dir=output_dir
    )
    channel_qc = pd.read_parquet(resolved_qc_path) if resolved_qc_path else None
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    mua_rates_path, pulses_sibling_path = _resolve_lfp_siblings(
        channel_qc_path=channel_qc_path,
        bad_intervals_path=bad_intervals_path,
        output_dir=output_dir,
    )
    mua_rates = pd.read_parquet(mua_rates_path) if mua_rates_path else None
    pulses_df = read_table(pulses_sibling_path) if pulses_sibling_path else None
    recording = build_lfp_recording(
        h5_path,
        lfp_cfg,
        channel_qc=channel_qc,
        mua_rates=mua_rates,
        pulses=pulses_df,
        recording_id=str(recording_id),
        bad_intervals=bad_intervals,
    )
    if max_duration_s is not None:
        stop = min(
            recording.get_num_frames(),
            int(round(float(max_duration_s) * recording.sampling_frequency)),
        )
        recording = recording.frame_slice(start_frame=0, end_frame=stop)
    output_class = "standard_lfp" if verdict["eligible"] else "300hz_hpf_residual"
    resolved_paths = {
        "channel_qc": resolved_qc_path,
        "mua_rates": mua_rates_path,
        "pulses": pulses_sibling_path,
    }
    return recording, events, channel_qc, lfp_cfg, verdict, output_class, resolved_paths


@app.command("lfp-pac")
def lfp_pac_command(
    h5_path: Annotated[Path, typer.Option("--recording", callback=_validate_recording_option)],
    events_path: Annotated[Path, typer.Option("--events", exists=True, readable=True)],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    channel_qc_path: Annotated[Path | None, typer.Option("--channel-qc", exists=True, readable=True)] = None,
    bad_intervals_path: Annotated[
        Path | None, typer.Option("--bad-intervals", exists=True, readable=True)
    ] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    recording_id: Annotated[str | None, typer.Option("--recording-id")] = None,
    max_duration_s: Annotated[
        float | None, typer.Option(help="Smoke test only: analyze the initial N seconds.")
    ] = None,
) -> None:
    """Phase-amplitude coupling (Tort MI, phase profile, preferred phase) per condition.

    Runs the LFP eligibility gate first; a 300 Hz-HPF acquisition gets only the
    eligibility report.
    """
    from .lfp_coupling import compute_pac, plot_pac_profiles

    _check_events_binding(bad_intervals_path, events_path)
    cfg = load_config(config)
    selected_recording_id = recording_id or _default_recording_id(h5_path)
    output_dir = _mkdir(output_dir)
    prepared = _eligible_lfp_recording(
        "lfp-pac", h5_path, events_path, output_dir, cfg, selected_recording_id,
        channel_qc_path, max_duration_s, bad_intervals_path=bad_intervals_path,
    )
    if prepared is None:
        return
    recording, events, _, lfp_cfg, verdict, output_class, resolved_paths = prepared
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    try:
        pac, profiles, summary_table, summary = compute_pac(
            recording,
            events,
            lfp_cfg,
            cfg.get("lfp_pac", {}),
            bad_intervals=bad_intervals,
            recording_id=selected_recording_id,
            output_class=output_class,
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    _write_table_pair(output_dir, "lfp_pac_channel", pac)
    profiles.to_parquet(output_dir / "lfp_pac_phase_profile.parquet", index=False)
    _write_table_pair(output_dir, "lfp_pac_condition_summary", summary_table)
    figures_dir = _mkdir(output_dir / "figures")
    drew = plot_pac_profiles(profiles, pac, figures_dir / "lfp_pac_phase_profile.png")
    summary.update(
        {"eligibility": verdict, "output_class": output_class, "computed": True, "figure_written": drew}
    )
    _save_json(output_dir / "lfp_pac_summary.json", summary)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="lfp-pac",
        metadata_inputs={"events": events_path},
        inputs=[h5_path, events_path]
        + ([resolved_paths["channel_qc"]] if resolved_paths["channel_qc"] else [])
        + ([bad_intervals_path] if bad_intervals_path else [])
        + ([resolved_paths["mua_rates"]] if resolved_paths["mua_rates"] else [])
        + ([resolved_paths["pulses"]] if resolved_paths["pulses"] else []),
        config=cfg,
        extra=summary,
    )
    typer.echo(
        f"PAC complete ({output_class}): {int(pac['estimable'].sum()) if len(pac) else 0} "
        f"estimable channel/band-pair/condition rows"
    )


@app.command("spike-field")
def spike_field_command(
    h5_path: Annotated[Path, typer.Option("--recording", callback=_validate_recording_option)],
    events_path: Annotated[Path, typer.Option("--events", exists=True, readable=True)],
    spikes_path: Annotated[
        Path,
        typer.Option(
            "--spikes",
            exists=True,
            readable=True,
            help="sorted_unit_spikes.parquet from unit-features (manually reviewed units).",
        ),
    ],
    waveform_features_path: Annotated[
        Path,
        typer.Option(
            "--waveform-features",
            exists=True,
            readable=True,
            help="unit_waveform_features.parquet (main-channel position of each unit).",
        ),
    ],
    channel_qc_path: Annotated[
        Path,
        typer.Option(
            "--channel-qc", exists=True, readable=True, help="channel_qc.parquet (electrode geometry)."
        ),
    ],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o")],
    bad_intervals_path: Annotated[
        Path | None, typer.Option("--bad-intervals", exists=True, readable=True)
    ] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    recording_id: Annotated[str | None, typer.Option("--recording-id")] = None,
    max_duration_s: Annotated[
        float | None, typer.Option(help="Smoke test only: analyze the initial N seconds.")
    ] = None,
) -> None:
    """Spike-LFP phase locking (PPC, preferred phase, Rayleigh, surrogate null) per condition.

    Runs the LFP eligibility gate first. The spike table comes from
    unit-features, so only manually reviewed units are analyzed.
    """
    from .lfp_coupling import assign_lfp_channels, compute_spike_field, plot_spike_field_summary

    _check_events_binding(bad_intervals_path, events_path)
    cfg = load_config(config)
    selected_recording_id = recording_id or _default_recording_id(h5_path)
    output_dir = _mkdir(output_dir)
    prepared = _eligible_lfp_recording(
        "spike-field", h5_path, events_path, output_dir, cfg, selected_recording_id,
        channel_qc_path, max_duration_s, bad_intervals_path=bad_intervals_path,
    )
    if prepared is None:
        return
    recording, events, channel_qc, lfp_cfg, verdict, output_class, resolved_paths = prepared
    spike_field_cfg = cfg.get("spike_field", {})
    bad_intervals = pd.read_parquet(bad_intervals_path) if bad_intervals_path else None
    spikes = pd.read_parquet(spikes_path)
    unit_locations = pd.read_parquet(waveform_features_path)
    required = {"unit_id", "main_channel_x_um", "main_channel_y_um"}
    if not required.issubset(unit_locations.columns):
        raise typer.BadParameter(
            f"{waveform_features_path} lacks {sorted(required - set(unit_locations.columns))}"
        )
    if "recording_id" in unit_locations.columns:
        unit_locations = unit_locations.loc[
            unit_locations["recording_id"].astype(str) == str(selected_recording_id)
        ]
    if not {"x_um", "y_um"}.issubset(channel_qc.columns):
        raise typer.BadParameter(f"{channel_qc_path} carries no x_um/y_um electrode geometry")
    lfp_channel_ids = {str(item) for item in recording.channel_ids}
    geometry = channel_qc.loc[channel_qc["channel_id"].astype(str).isin(lfp_channel_ids)]
    unit_channels = assign_lfp_channels(
        unit_locations,
        geometry,
        min_distance_um=float(spike_field_cfg.get("min_field_distance_um", 100.0)),
        max_distance_um=float(spike_field_cfg.get("max_field_distance_um", 300.0)),
    )
    try:
        units, histograms, summary_table, summary = compute_spike_field(
            recording,
            spikes,
            events,
            unit_channels,
            lfp_cfg,
            spike_field_cfg,
            bad_intervals=bad_intervals,
            recording_id=selected_recording_id,
            output_class=output_class,
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    _write_table_pair(output_dir, "spike_field_unit_band", units)
    histograms.to_parquet(output_dir / "spike_field_phase_histogram.parquet", index=False)
    _write_table_pair(output_dir, "spike_field_condition_summary", summary_table)
    unit_channels.to_parquet(output_dir / "spike_field_unit_channels.parquet", index=False)
    figures_dir = _mkdir(output_dir / "figures")
    drew = plot_spike_field_summary(units, figures_dir / "spike_field_summary.png")
    summary.update(
        {"eligibility": verdict, "output_class": output_class, "computed": True, "figure_written": drew}
    )
    _save_json(output_dir / "spike_field_summary.json", summary)
    write_run_manifest(
        run_manifest_path(output_dir),
        command="spike-field",
        metadata_inputs={"events": events_path},
        inputs=[h5_path, events_path, spikes_path, waveform_features_path]
        + ([resolved_paths["channel_qc"]] if resolved_paths["channel_qc"] else [])
        + ([bad_intervals_path] if bad_intervals_path else [])
        + ([resolved_paths["mua_rates"]] if resolved_paths["mua_rates"] else [])
        + ([resolved_paths["pulses"]] if resolved_paths["pulses"] else []),
        config=cfg,
        extra=summary,
    )
    typer.echo(
        f"Spike-field complete ({output_class}): "
        f"{int(units['estimable'].sum()) if len(units) else 0} estimable unit/band/condition rows"
    )



def _review_layout(
    derivatives: Path, recording_ids: list[str] | None, sorter: str | None
) -> tuple[str, list[tuple[str, Path, Path]]]:
    """Resolve (sorter, [(recording_id, sua_dir, qc_dir)]) through the layout."""
    try:
        require_current_layout(derivatives)
        sorter_name = sorter or detect_sorter(derivatives)
    except SystemExit as error:
        raise typer.BadParameter(str(error)) from error
    selected = list(recording_ids) if recording_ids else list_recording_ids(derivatives)
    if not selected:
        raise typer.BadParameter(f"no recordings under {derivatives}/recordings")
    rows = []
    for recording_id in selected:
        try:
            sua_dir = stage_dir(derivatives, "sua", recording=recording_id, sorter=sorter_name)
            qc_dir = stage_dir(derivatives, "qc", recording=recording_id)
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
        rows.append((recording_id, sua_dir, qc_dir))
    return sorter_name, rows


@app.command("export-waveform-review")
def export_waveform_review_command(
    derivatives: Annotated[
        Path,
        typer.Option(
            "--derivatives",
            exists=True,
            readable=True,
            help="Derivatives root (holds recordings/ and group/).",
        ),
    ],
    recording_ids: Annotated[
        list[str] | None,
        typer.Option(
            "--recording-id",
            help="Repeat to restrict to some recordings; default: every recording.",
        ),
    ] = None,
    sorter: Annotated[
        str | None,
        typer.Option(
            "--sorter",
            help="Sorter tree to review; detected when only one carries SUA.",
        ),
    ] = None,
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir", "-o", help="Default: group/<sorter>/waveform_review."
        ),
    ] = None,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
    all_units: Annotated[
        bool,
        typer.Option("--all-units", help="Also review units outside the primary SUA tiers."),
    ] = False,
) -> None:
    """Render one offline HTML page for manual spike-waveform review."""
    from .provenance import full_sha256
    from .waveform_review import (
        REVIEW_INDEX_COLUMNS,
        REVIEW_RECORDINGS_NAME,
        SOURCE_METRICS_HASH_COLUMN,
        build_review_index,
        build_review_units,
        build_units_payload,
        load_unit_snippets,
        payload_fingerprint,
        render_review_html,
        snippet_summary,
        triage_sort,
        unit_key,
    )

    cfg = load_config(config)
    review_cfg = cfg.get("waveform_review", {})
    primary_tiers = list(review_cfg.get("primary_tiers", ["SUA_strict", "SUA_lenient"]))
    max_spikes = int(review_cfg.get("max_spikes_per_unit", 500))
    quantile_low = float(review_cfg.get("snippet_quantile_low", 0.10))
    quantile_high = float(review_cfg.get("snippet_quantile_high", 0.90))
    sorter_name, review_rows = _review_layout(derivatives, recording_ids, sorter)
    output_dir = _mkdir(
        output_dir or stage_dir(derivatives, "waveform_review", sorter=sorter_name)
    )

    unit_parts: list[pd.DataFrame] = []
    summaries: dict[str, dict] = {}
    time_axes: dict[str, np.ndarray] = {}
    inputs: list[Path] = []
    # Content hash of each recording's automatic metrics table.  It travels in
    # the index/manifest so apply-waveform-curation can refuse a review whose
    # source table was regenerated (reused unit ids would name different
    # neurons after a re-sort).
    source_metrics_hashes: dict[str, str] = {}
    reviewable_counts: dict[str, int] = {}
    for _layout_recording_id, sua_dir, qc_dir in review_rows:
        root = sua_dir
        quality_path = sua_dir / AUTOMATIC_METRICS_NAME
        features_path = sua_dir / "unit_waveform_features.parquet"
        channel_qc_path = _resolve_effective_channel_qc_path(qc_dir / "channel_qc.parquet")
        if not quality_path.exists() or not features_path.exists():
            raise typer.BadParameter(
                f"{sua_dir} is not a postprocessed SUA directory (run postprocess first)"
            )
        inputs.extend([quality_path, features_path])
        if channel_qc_path is not None and channel_qc_path.exists():
            inputs.append(channel_qc_path)
        quality_sha256 = full_sha256(quality_path)
        quality = pd.read_parquet(quality_path)
        features = pd.read_parquet(features_path)
        channel_qc = (
            pd.read_parquet(channel_qc_path)
            if channel_qc_path is not None and channel_qc_path.exists()
            else None
        )
        dup_path = sua_dir / "duplicate_unit_candidates.parquet"
        dup_pairs = pd.read_parquet(dup_path) if dup_path.is_file() else None
        units = build_review_units(
            quality,
            features,
            channel_qc,
            primary_tiers=primary_tiers,
            all_units=all_units,
            duplicate_pairs=dup_pairs,
        )
        if units.empty:
            # A recording with nothing to review is a valid outcome, not an
            # omission: record its binding so the review can still be applied
            # and the recording can finish the workflow with zero SUA.
            empty_recording_id = (
                str(quality["recording_id"].iloc[0])
                if len(quality) and "recording_id" in quality
                else _layout_recording_id
            )
            source_metrics_hashes[empty_recording_id] = quality_sha256
            reviewable_counts[empty_recording_id] = 0
            typer.echo(f"No reviewable units in {root}; recorded as zero-unit review")
            continue
        snippets = load_unit_snippets(
            str(sua_dir / "sorting_analyzer"), max_spikes_per_unit=max_spikes
        )
        try:
            from .waveform_review import load_unit_footprints

            footprints = load_unit_footprints(str(sua_dir / "sorting_analyzer"))
        except Exception:
            footprints = {}
        analyzer_fs: float | None = None
        try:
            import spikeinterface as _si

            analyzer_fs = float(_si.load_sorting_analyzer(str(sua_dir / "sorting_analyzer"), load_extensions=False).sampling_frequency)
        except Exception:
            analyzer_fs = None
        analyzer_recording_id = str(units["recording_id"].iloc[0])
        source_metrics_hashes[analyzer_recording_id] = quality_sha256
        reviewable_counts[analyzer_recording_id] = int(len(units))
        for unit_id in units["unit_id"]:
            key = unit_key(analyzer_recording_id, unit_id)
            if str(unit_id) not in snippets:
                raise typer.BadParameter(
                    f"{root}: unit {unit_id} is in the quality table but not in the sorting analyzer"
                )
            summary = snippet_summary(
                snippets[str(unit_id)],
                quantile_low=quantile_low,
                quantile_high=quantile_high,
            )
            if str(unit_id) in footprints:
                summary["footprint"] = footprints[str(unit_id)]
            summaries[key] = summary
            n_samples = len(summary["mean"])
            ms_before = float(cfg["postprocessing"].get("waveform_ms_before", 1.0))
            ms_after = float(cfg["postprocessing"].get("waveform_ms_after", 2.0))
            if analyzer_fs is not None and analyzer_fs > 0:
                dt_ms = 1000.0 / analyzer_fs
                nbefore = int(round(ms_before * analyzer_fs / 1000.0))
                time_axes[key] = (np.arange(n_samples, dtype=float) - nbefore) * dt_ms
            else:
                dt_ms = (ms_before + ms_after) / max(1, n_samples)
                time_axes[key] = -ms_before + np.arange(n_samples, dtype=float) * dt_ms
        unit_parts.append(units)

    if unit_parts:
        ordered = triage_sort(pd.concat(unit_parts, ignore_index=True))
        ordered["n_review_waveforms"] = [
            int(summaries[key]["n_waveforms"]) for key in ordered["unit_key"]
        ]
        index = build_review_index(ordered)
        payload = build_units_payload(ordered, summaries, time_ms=time_axes)
    else:
        # No recording has a reviewable unit: an empty page and index are the
        # truthful result, and the review is applied without a decisions file.
        ordered = pd.DataFrame(columns=["recording_id", "unit_key"])
        index = pd.DataFrame(columns=REVIEW_INDEX_COLUMNS)
        payload = []
    # Content fingerprint of this exact export: namespaces the page's browser
    # storage and travels with the index/CSV so decisions from another export
    # (e.g. an older sorting) can never be applied here.
    review_fingerprint = payload_fingerprint(payload)
    index["review_fingerprint"] = review_fingerprint
    index[SOURCE_METRICS_HASH_COLUMN] = (
        index["recording_id"].astype(str).map(source_metrics_hashes)
    )

    html_path = output_dir / "spike_waveform_review.html"
    index_path = output_dir / "waveform_review_index.csv"
    units_path = output_dir / "units.json"
    html_path.write_text(
        render_review_html(payload, review_fingerprint=review_fingerprint),
        encoding="utf-8",
    )
    index.to_csv(index_path, index=False)
    # One row per exported recording, including those with nothing to review:
    # the binding apply-waveform-curation checks must not depend on a recording
    # having contributed unit rows to the index.
    pd.DataFrame(
        {
            "recording_id": list(source_metrics_hashes),
            SOURCE_METRICS_HASH_COLUMN: list(source_metrics_hashes.values()),
            "n_reviewable_units": [reviewable_counts[key] for key in source_metrics_hashes],
            "review_fingerprint": review_fingerprint,
        }
    ).to_csv(output_dir / REVIEW_RECORDINGS_NAME, index=False)
    units_path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    write_run_manifest(
        run_manifest_path(output_dir),
        command="export-waveform-review",
        inputs=inputs,
        config=cfg,
        extra={
            "n_units": len(ordered),
            "n_recordings": int(len(source_metrics_hashes)),
            "n_recordings_without_reviewable_units": int(
                sum(count == 0 for count in reviewable_counts.values())
            ),
            "scope": "all_units" if all_units else "primary_sua_tiers",
            "primary_tiers": primary_tiers,
            "review_order": (
                "duplicate_candidates, invalid waveform metrics, tier, ascending SNR"
            ),
            "default_semantics": "unmarked units pass; marked units are deleted",
            "review_numbers_are_stable": False,
            "review_fingerprint": review_fingerprint,
            "source_metrics_sha256": source_metrics_hashes,
            "html_sha256": full_sha256(html_path),
            "index_sha256": full_sha256(index_path),
            "units_json_sha256": full_sha256(units_path),
        },
    )
    typer.echo(
        f"Waveform review page ready: {len(ordered)} units from "
        f"{ordered['recording_id'].nunique()} recording(s) -> {html_path} "
        f"(page fingerprint {review_fingerprint})"
    )


@app.command("apply-waveform-curation")
def apply_waveform_curation_command(
    derivatives: Annotated[
        Path,
        typer.Option(
            "--derivatives",
            exists=True,
            readable=True,
            help="Derivatives root (holds recordings/ and group/).",
        ),
    ],
    review_dir: Annotated[
        Path | None,
        typer.Option(
            "--review-dir",
            exists=True,
            readable=True,
            help=(
                "Directory holding waveform_review_index.csv "
                "(default: group/<sorter>/waveform_review)."
            ),
        ),
    ] = None,
    recording_ids: Annotated[
        list[str] | None,
        typer.Option(
            "--recording-id",
            help="Repeat to restrict to some recordings; default: every recording.",
        ),
    ] = None,
    sorter: Annotated[
        str | None,
        typer.Option(
            "--sorter",
            help="Sorter tree to review; detected when only one carries SUA.",
        ),
    ] = None,
    browser_csv: Annotated[
        Path | None,
        typer.Option(
            "--browser-csv",
            exists=True,
            readable=True,
            help="CSV downloaded from the review page (preferred: keyed on unit_key).",
        ),
    ] = None,
    numbers_file: Annotated[
        Path | None,
        typer.Option(
            "--numbers-file",
            exists=True,
            readable=True,
            help="Plain list of review numbers copied from the page (fallback).",
        ),
    ] = None,
    review_fingerprint: Annotated[
        str | None,
        typer.Option(
            "--review-fingerprint",
            help=(
                "Fingerprint printed on the review page. Required with "
                "--numbers-file: review numbers are only meaningful for one "
                "generated page."
            ),
        ),
    ] = None,
    output_dir: Annotated[Path | None, typer.Option("--output-dir", "-o")] = None,
    allow_stale_metrics: Annotated[
        bool,
        typer.Option(
            "--allow-stale-metrics",
            help=(
                "Escape hatch: apply the review although the quality-metrics "
                "table no longer matches the one the review was exported from "
                "(records stale_metrics_override in the manifest). The default "
                "abort is correct after a re-sort — re-export the review."
            ),
        ),
    ] = False,
    config: ConfigOption = DEFAULT_CONFIG_PATH,
) -> None:
    """Apply a completed waveform review; unmarked units pass, marked ones are dropped."""
    from .provenance import full_sha256
    from .waveform_review import (
        DECISION_DELETE,
        SOURCE_METRICS_HASH_COLUMN,
        REVIEW_RECORDINGS_NAME,
        _decisions_from_keys,
        check_curation_source_metrics,
        curate_quality_metrics,
        parse_browser_csv,
        parse_numbers_file,
    )

    cfg = load_config(config)
    review_cfg = cfg.get("waveform_review", {})
    primary_tiers = list(review_cfg.get("primary_tiers", ["SUA_strict", "SUA_lenient"]))
    if browser_csv is not None and numbers_file is not None:
        raise typer.BadParameter("Pass only one of --browser-csv or --numbers-file")
    sorter_name, review_rows = _review_layout(derivatives, recording_ids, sorter)
    review_dir = review_dir or stage_dir(derivatives, "waveform_review", sorter=sorter_name)
    index_path = review_dir / "waveform_review_index.csv"
    if not index_path.exists():
        raise typer.BadParameter(f"{index_path} not found; run export-waveform-review first")
    export_manifest = read_run_manifest(run_manifest_path(review_dir)) or {}
    index_hash = export_manifest.get("extra", {}).get("index_sha256")
    if index_hash and full_sha256(index_path) != index_hash:
        raise typer.BadParameter("The waveform review index changed after export. Export a fresh review page.")
    index = pd.read_csv(index_path, dtype={"unit_key": str, "recording_id": str, "unit_id": str,
                                          "review_fingerprint": str}, keep_default_na=False)
    if browser_csv is None and numbers_file is None and len(index):
        raise typer.BadParameter(
            "Pass exactly one of --browser-csv or --numbers-file (a decisions "
            "file may only be omitted when the review page lists no unit)"
        )
    # Per-recording bindings, including recordings that had nothing to review.
    recordings_path = review_dir / REVIEW_RECORDINGS_NAME
    binding = index.reindex(columns=["recording_id", SOURCE_METRICS_HASH_COLUMN]).dropna()
    if recordings_path.exists():
        binding = pd.concat(
            [
                binding,
                pd.read_csv(recordings_path, dtype=str).reindex(
                    columns=["recording_id", SOURCE_METRICS_HASH_COLUMN]
                ),
            ],
            ignore_index=True,
        ).dropna().drop_duplicates()
    expected_fingerprint: str | None = None
    if "review_fingerprint" in index.columns and len(index):
        fingerprints = set(index["review_fingerprint"].astype(str).str.strip())
        if len(fingerprints) != 1:
            raise typer.BadParameter(
                f"{index_path} carries conflicting review fingerprints: {sorted(fingerprints)}"
            )
        expected_fingerprint = fingerprints.pop()
    decision_path = browser_csv if browser_csv is not None else numbers_file
    try:
        decisions = (
            _decisions_from_keys(index, set(), "no_reviewable_units")
            if decision_path is None
            else parse_browser_csv(
                decision_path.read_text(encoding="utf-8"),
                index,
                expected_fingerprint=expected_fingerprint,
            )
            if browser_csv is not None
            else parse_numbers_file(
                decision_path.read_text(encoding="utf-8"),
                index,
                expected_fingerprint=expected_fingerprint,
                provided_fingerprint=review_fingerprint,
            )
        )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error

    output_dir = _mkdir(output_dir or review_dir)
    exports = []

    per_recording: dict[str, dict] = {}
    stale_metrics_override_used = False
    for layout_recording_id, sua_dir, _qc_dir in review_rows:
        metrics_path = sua_dir / AUTOMATIC_METRICS_NAME
        if not metrics_path.exists():
            raise typer.BadParameter(f"{metrics_path} not found")
        metrics = pd.read_parquet(metrics_path)
        recording_id = (
            str(metrics["recording_id"].iloc[0]) if len(metrics) else layout_recording_id
        )
        # The review binds to the exact metrics table it was exported from; a
        # regenerated table means the unit ids may name different neurons.
        try:
            metrics_audit = check_curation_source_metrics(
                binding,
                recording_id,
                metrics_path,
                allow_stale_metrics=allow_stale_metrics,
            )
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
        stale_metrics_override_used |= bool(metrics_audit["stale_metrics_override"])
        curated = curate_quality_metrics(metrics, decisions, primary_tiers=primary_tiers)
        # Bind the curated table to the automatic table it was curated FROM so
        # every later consumer can verify freshness before preferring it.
        curated[SOURCE_METRICS_HASH_COLUMN] = metrics_audit["current_metrics_sha256"]
        # A new file: the automated table stays exactly as the pipeline wrote it.
        curated_path = sua_dir / CURATED_METRICS_NAME
        exports.append((curated_path, curated))
        per_recording[recording_id] = {
            "n_units": int(len(curated)),
            "n_reviewed": int(curated["manual_waveform_reviewed"].sum()),
            "n_manually_excluded": int(curated["manual_waveform_exclude"].sum()),
            "n_primary_after_curation": int(curated["include_in_primary_sua_manual"].sum()),
            "curated_table": str(curated_path),
            "source_metrics_sha256": metrics_audit["current_metrics_sha256"],
            "stale_metrics_override": bool(metrics_audit["stale_metrics_override"]),
        }
        typer.echo(
            f"{recording_id}: {per_recording[recording_id]['n_manually_excluded']} units excluded, "
            f"{per_recording[recording_id]['n_primary_after_curation']} primary SUA remain"
        )

    for curated_path, curated in exports:
        curated.to_parquet(curated_path, index=False)
    decisions.to_csv(output_dir / "manual_waveform_decisions.csv", index=False)
    drops = decisions.loc[decisions["manual_decision"].eq(DECISION_DELETE)]
    drops.to_csv(output_dir / "manual_waveform_drop_units.csv", index=False)

    write_run_manifest(
        output_dir / MANUAL_CURATION_MANIFEST_NAME,
        command="apply-waveform-curation",
        inputs=[index_path] + ([decision_path] if decision_path is not None else []),
        config=cfg,
        extra={
            "decision_input": str(decision_path) if decision_path is not None else None,
            "decision_input_sha256": (
                full_sha256(decision_path) if decision_path is not None else None
            ),
            "review_index_sha256": full_sha256(index_path),
            "review_fingerprint": expected_fingerprint,
            "stale_metrics_override": stale_metrics_override_used,
            "n_reviewed_units": int(len(decisions)),
            "n_deleted_units": int(len(drops)),
            "default_semantics": "unmarked units pass; marked units are deleted",
            "preservation_policy": (
                "automated tiers frozen as automated_quality_tier[_enhanced]; "
                "unit_quality_metrics.parquet is never modified"
            ),
            "per_recording": per_recording,
        },
    )


from .cli_human.commands import register_human_commands

register_human_commands(app)


if __name__ == "__main__":
    app()
