"""Streamlined, stateful project-level CLI commands for human users (`mea <cmd>`).

Wraps the 22-stage engine and 5 legacy helper scripts into a guided, stateful
workflow bound to a single ``project.yaml`` + ``experiment_sheet.xlsx``:

  mea doctor    -> Check Python, GPU/CUDA, sorters, and free disk vs cache size
  mea init      -> Scan .h5 folder and create pre-filled experiment_sheet.xlsx
  mea precheck  -> Validate sheet, run closed-loop QC + drift audit + LFP, render qc_report.html
  mea upstream  -> Run sorting + postprocessing + export spike_waveform_review.html
  mea status    -> Inspect per-recording stage completion, drift badges, and lock state
  mea resume    -> Apply manual waveform review CSV, compute unit features, freeze bundle_lock.json
  mea analyze   -> Run washin-washout / dose-response / blocker-challenge / cohort-compare in seconds
  mea report    -> Render summary_report.html and auto-filled English methods_draft.md
  mea clean     -> Dry-run-first removal of prepared_ap/recording.dat ONLY after bundle_lock.json
"""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Annotated, Any

import pandas as pd
import typer
import yaml

from .. import __version__
from ..config import bundled_config_path, load_config, resolve_config_path
from ..contracts import read_table
from ..core.bundle import (
    BUNDLE_LOCK_NAME,
    bundle_lock_path,
    freeze_canonical_bundle,
    unit_features_stale_reasons,
)
from ..io import inspect_maxwell_h5
from ..paths import (
    AUTOMATIC_METRICS_NAME,
    CURATED_METRICS_NAME,
    ProjectLayout,
    list_recording_ids,
    run_manifest_path,
    safe_name,
)
from ..provenance import stale_manifest_config, stale_manifest_inputs
from ..recipes import AVAILABLE_RECIPES, run_standard_recipe
from .excel_sheet import compile_experiment_sheet, init_experiment_project
from .reports import generate_qc_report_html, generate_summary_report_html

HUMAN_PANEL = "Project Workflow Commands (Recommended)"
STATE_FILENAME = "project_state.json"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def resolve_project_context(path: Path, *, sorter_override: str | None = None) -> dict[str, Any]:
    """Resolve either a project folder (with `project.yaml`) or a `derivatives/` folder."""
    target = Path(path).expanduser().resolve()
    proj_yaml = target / "project.yaml"
    state_file = target / STATE_FILENAME
    state_data = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
    if proj_yaml.is_file():
        meta = yaml.safe_load(proj_yaml.read_text(encoding="utf-8")) or {}
        deriv = Path(meta.get("derivatives_dir", target / "derivatives")).expanduser()
        if not deriv.is_absolute():
            deriv = (target / deriv).resolve()
        sheet = Path(meta.get("sheet_path", target / "experiment_sheet.xlsx")).expanduser()
        if not sheet.is_absolute():
            sheet = (target / sheet).resolve()
        raw_cfg = meta.get("config_path")
        if raw_cfg:
            cfg = Path(raw_cfg).expanduser()
            if not cfg.is_absolute():
                cfg = (target / cfg).resolve()
            if not cfg.is_file() and (bundled_config_path(cfg.name)).is_file():
                cfg = bundled_config_path(cfg.name)
        else:
            cfg = bundled_config_path("maxwell_pharmacology.yaml")
        resolved_sorter = str(
            sorter_override
            or state_data.get("active_sorter")
            or meta.get("primary_sorter", "kilosort4")
        )
        return {
            "project_dir": target,
            "derivatives_dir": deriv,
            "sheet_path": sheet,
            "config_path": cfg,
            "default_recipe": str(meta.get("default_recipe", "washin-washout")),
            "primary_sorter": resolved_sorter,
            "estimated_cache_gib": float(meta.get("total_estimated_cache_gib", 0.0)),
        }

    # Fallback: `target` is itself a `derivatives/` directory
    return {
        "project_dir": target,
        "derivatives_dir": target,
        "sheet_path": target / "experiment_sheet.xlsx",
        "config_path": bundled_config_path("maxwell_pharmacology.yaml"),
        "default_recipe": "washin-washout",
        "primary_sorter": str(sorter_override or state_data.get("active_sorter") or "kilosort4"),
        "estimated_cache_gib": 0.0,
    }


def _resolved_pulses_csv(meta_dir: Path) -> Path | None:
    """Resolve active `pulses.csv` via `protocol_table_manifest.json` so cleared sheets never reuse stale files."""
    manifest_file = meta_dir / "protocol_table_manifest.json"
    if manifest_file.is_file():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        p_val = manifest.get("pulses_csv")
        if not p_val or int(manifest.get("n_pulses", 0)) <= 0:
            return None
        cand = Path(str(p_val))
        return cand if cand.is_file() else None
    fallback = meta_dir / "pulses.csv"
    return fallback if fallback.is_file() else None


def _update_project_state(project_dir: Path, **updates: Any) -> dict[str, Any]:
    state_file = project_dir / STATE_FILENAME
    current = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
    current.update(updates)
    current["updated_at"] = datetime.now(timezone.utc).isoformat()
    state_file.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return current


def _py_env() -> dict[str, str]:
    env = os.environ.copy()
    src_dir = _repo_root() / "src"
    if src_dir.is_dir():
        src = str(src_dir)
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = src if not existing else f"{src}:{existing}"
    return env


def collect_doctor_report(target_dir: Path | None = None) -> dict[str, Any]:
    """Inspect Python packages, PyTorch/CUDA GPU status, sorters, and free disk space."""
    checks: dict[str, Any] = {
        "pipeline_version": __version__,
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "packages": {},
        "cuda_available": False,
        "cuda_device_name": None,
        "installed_sorters": [],
        "disk_check": None,
        "ready_for_qc_and_downstream": True,
        "ready_for_gpu_kilosort": False,
    }
    for pkg in ("numpy", "scipy", "pandas", "pyarrow", "h5py", "sklearn", "spikeinterface", "kilosort", "mountainsort5", "openpyxl"):
        spec = importlib.util.find_spec(pkg)
        checks["packages"][pkg] = bool(spec is not None)

    if not all(checks["packages"][k] for k in ("numpy", "scipy", "pandas", "pyarrow", "h5py", "spikeinterface")):
        checks["ready_for_qc_and_downstream"] = False

    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            checks["packages"]["torch"] = str(torch.__version__)
            checks["cuda_available"] = bool(torch.cuda.is_available())
            if checks["cuda_available"]:
                checks["cuda_device_name"] = str(torch.cuda.get_device_name(0))
        except Exception as exc:
            checks["packages"]["torch"] = f"error: {exc}"
    else:
        checks["packages"]["torch"] = False

    if checks["packages"]["spikeinterface"]:
        try:
            import spikeinterface.sorters as ss

            checks["installed_sorters"] = list(ss.installed_sorters())
        except Exception:
            checks["installed_sorters"] = []

    checks["ready_for_gpu_kilosort"] = bool(
        checks["cuda_available"] and ("kilosort4" in checks["installed_sorters"] or checks["packages"]["kilosort"])
    )

    probe_dir = Path(target_dir).expanduser().resolve() if target_dir else Path.cwd().resolve()
    check_anchor = probe_dir if probe_dir.exists() else probe_dir.parent
    if check_anchor.exists():
        usage = shutil.disk_usage(check_anchor)
        free_gib = usage.free / (1024.0**3)
        est_gib = 0.0
        if (probe_dir / "project.yaml").is_file():
            ctx = resolve_project_context(probe_dir)
            est_gib = ctx["estimated_cache_gib"]
        checks["disk_check"] = {
            "path": str(check_anchor),
            "free_gib": round(free_gib, 2),
            "estimated_prepared_cache_gib": round(est_gib, 2),
            "sufficient_space": bool(free_gib >= max(2.0, est_gib * 1.25)),
        }
    return checks


def inspect_project_status(project_or_deriv: Path, *, sorter_override: str | None = None) -> dict[str, Any]:
    """Summarize recording-by-recording progress across upstream stages, bundle lock, and recipes."""
    ctx = resolve_project_context(project_or_deriv, sorter_override=sorter_override)
    deriv: Path = ctx["derivatives_dir"]
    sorter: str = ctx["primary_sorter"]
    lock_exists = bundle_lock_path(deriv).is_file()
    lock_data = json.loads(bundle_lock_path(deriv).read_text(encoding="utf-8")) if lock_exists else {}

    rec_ids = list_recording_ids(deriv)
    if not rec_ids and (deriv / "metadata" / "recordings.csv").is_file():
        rec_ids = read_table(deriv / "metadata" / "recordings.csv")["recording_id"].astype(str).tolist()

    rows: list[dict[str, Any]] = []
    for rid in rec_ids:
        layout = ProjectLayout(deriv, rid, sorter)
        qc_done = (layout.qc / "qc_summary.json").is_file()
        art_done = (layout.artifacts / "artifact_scan_summary.json").is_file()
        drift_status = None
        if (layout.drift_audit / "drift_audit_summary.json").is_file():
            drift_status = json.loads((layout.drift_audit / "drift_audit_summary.json").read_text(encoding="utf-8")).get("primary_status")
        sort_done = (layout.sorting / "sorting_summary.json").is_file() or (layout.sorting / "sorting").is_dir()
        post_done = (layout.sua / AUTOMATIC_METRICS_NAME).is_file()
        curated_done = (layout.sua / CURATED_METRICS_NAME).is_file()
        feat_done = (layout.features / "sorted_unit_spikes.parquet").is_file()
        rows.append(
            {
                "recording_id": rid,
                "qc_and_mask": "done" if (qc_done and art_done) else ("partial" if qc_done else "pending"),
                "drift_verdict": drift_status or "pending",
                "sorting_and_postprocess": "done" if (sort_done and post_done) else ("sorted" if sort_done else "pending"),
                "manual_review": "applied" if curated_done else ("awaiting_review" if post_done else "pending"),
                "unit_features": "done" if feat_done else "pending",
                "bundle_locked": bool(lock_exists and rid in lock_data.get("recordings", {})),
            }
        )

    completed_recipes: list[str] = []
    if (deriv / "recipes").is_dir():
        completed_recipes = sorted(
            p.name for p in (deriv / "recipes").iterdir() if (p / "recipe_summary.json").is_file()
        )

    return {
        "project_dir": str(ctx["project_dir"]),
        "derivatives_dir": str(deriv),
        "primary_sorter": sorter,
        "bundle_locked": lock_exists,
        "qc_report_html": str(deriv / "qc_report.html") if (deriv / "qc_report.html").is_file() else None,
        "summary_report_html": str(deriv / "summary_report.html") if (deriv / "summary_report.html").is_file() else None,
        "completed_recipes": completed_recipes,
        "recordings": rows,
    }


def register_human_commands(app: typer.Typer) -> None:
    """Attach the 9 streamlined project-level commands to the main `mea` Typer application."""

    @app.command("doctor", rich_help_panel=HUMAN_PANEL)
    def doctor_cmd(
        project_dir: Annotated[Path | None, typer.Option("--dir", "-d", help="Optional project directory to check disk space against.")] = None,
        as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
    ) -> None:
        """Check Python environment, GPU/CUDA, installed sorters, and free disk space."""
        rep = collect_doctor_report(project_dir)
        if as_json:
            typer.echo(json.dumps(rep, indent=2, ensure_ascii=False))
            return
        typer.echo(f"AxonFlow v{rep['pipeline_version']} ({rep['python_executable']})")
        typer.echo(f"  Core QC & Downstream Ready : {'YES' if rep['ready_for_qc_and_downstream'] else 'NO'}")
        typer.echo(f"  CUDA GPU Available         : {rep['cuda_available']}" + (f" ({rep['cuda_device_name']})" if rep["cuda_device_name"] else ""))
        typer.echo(f"  Installed Sorters          : {', '.join(rep['installed_sorters']) or 'none'}")
        if rep["disk_check"]:
            dc = rep["disk_check"]
            typer.echo(
                f"  Disk Free Space            : {dc['free_gib']:.2f} GiB free "
                f"(estimated prepared_ap cache: {dc['estimated_prepared_cache_gib']:.2f} GiB -> "
                f"{'OK' if dc['sufficient_space'] else 'LOW DISK WARNING'})"
            )

    @app.command("init", rich_help_panel=HUMAN_PANEL)
    def init_cmd(
        h5_dir: Annotated[Path, typer.Option("--h5-dir", help="Folder containing MaxOne .h5 / .raw.h5 recordings (or single .h5 file).")],
        out: Annotated[Path, typer.Option("--out", "-o", help="New project folder to create.")],
        template: Annotated[
            str,
            typer.Option("--template", "-t", help="Protocol preset: washin-washout | dose-response | blocker-challenge | cohort-compare"),
        ] = "washin-washout",
        config: Annotated[Path | None, typer.Option("--config", help="Optional custom pipeline YAML.")] = None,
        overwrite: Annotated[bool, typer.Option("--overwrite", help="Overwrite existing experiment_sheet.xlsx.")] = False,
    ) -> None:
        """Scan .h5 recordings and generate a pre-filled Excel `experiment_sheet.xlsx` + `project.yaml`."""
        meta = init_experiment_project(
            h5_dir, out, protocol_template=template, config_path=config, overwrite=overwrite
        )
        _update_project_state(Path(meta["project_dir"]), phase="initialized", n_recordings=meta["n_recordings_discovered"])
        typer.echo(f"Initialized project at {meta['project_dir']}")
        typer.echo(f"  Discovered recordings      : {meta['n_recordings_discovered']}")
        typer.echo(f"  Estimated sorting cache    : {meta['total_estimated_cache_gib']} GiB")
        typer.echo(f"  1) Fill group/phase times in: {meta['sheet_path']} (write 'END' for final stop_time)")
        typer.echo(f"  2) Run pre-sorting QC      : mea precheck {meta['project_dir']}")

    @app.command("precheck", rich_help_panel=HUMAN_PANEL)
    def precheck_cmd(
        project: Annotated[Path, typer.Argument(help="Project folder (containing project.yaml) or derivatives root.")],
        config: Annotated[Path | None, typer.Option("--config", help="Override pipeline YAML.")] = None,
    ) -> None:
        """Compile Excel sheet, run closed-loop QC + drift audit + MUA + eligible LFP, and render `qc_report.html`."""
        ctx = resolve_project_context(project)
        deriv: Path = ctx["derivatives_dir"]
        cfg_path: Path = resolve_config_path(config) if config else ctx["config_path"]
        meta_dir = deriv / "metadata"

        if ctx["sheet_path"].exists():
            compile_info = compile_experiment_sheet(ctx["sheet_path"], meta_dir)
            typer.echo(
                f"Compiled {compile_info['n_recordings']} recordings, {compile_info['n_events']} phase rows, "
                f"{compile_info['n_pulses']} pulses -> {meta_dir}"
            )
        elif not (meta_dir / "recordings.csv").is_file():
            raise typer.BadParameter(f"Neither {ctx['sheet_path']} nor {meta_dir / 'recordings.csv'} exists.")

        recordings_df = read_table(meta_dir / "recordings.csv")
        events_csv = meta_dir / "events.csv"
        pulses_csv = _resolved_pulses_csv(meta_dir)
        env = _py_env()
        cli_base = [sys.executable, "-m", "maxone_mea.cli"]

        for rec in recordings_df.to_dict(orient="records"):
            rid = str(rec["recording_id"])
            h5_file = Path(str(rec["recording_path"]))
            layout = ProjectLayout(deriv, rid, ctx["primary_sorter"], events_csv)

            # 1) Sampled QC
            subprocess.run(
                [*cli_base, "qc", "--recording", str(h5_file), "--events", str(events_csv),
                 "--recording-id", rid, "--config", str(cfg_path), "-o", str(layout.qc)],
                env=env, check=True,
            )
            # 2) Full-recording artifact scan + closed-loop channel demotion + stimulus pulse exemption
            scan_cmd = [
                *cli_base, "scan-artifacts", "--recording", str(h5_file),
                "--channel-qc", str(layout.qc / "channel_qc.parquet"),
                "--events", str(events_csv), "--recording-id", rid,
                "--config", str(cfg_path), "-o", str(layout.artifacts),
            ]
            if pulses_csv is not None:
                scan_cmd += ["--pulses", str(pulses_csv)]
            subprocess.run(scan_cmd, env=env, check=True)

            eff_qc = layout.artifacts / "channel_qc_effective.parquet"
            qc_for_downstream = eff_qc if eff_qc.is_file() else (layout.qc / "channel_qc.parquet")
            bad_parquet = layout.artifacts / "bad_intervals.parquet"

            # 3) Vendor MUA if vendor spikes exist in H5
            has_vendor = False
            try:
                has_vendor = inspect_maxwell_h5(h5_file, hash_mode="none").has_vendor_spikes
            except Exception:
                has_vendor = False
            if has_vendor:
                subprocess.run(
                    [*cli_base, "vendor-mua", "--recording", str(h5_file), "--events", str(events_csv),
                     "--channel-qc", str(qc_for_downstream), "--bad-intervals", str(bad_parquet),
                     "--recording-id", rid, "--config", str(cfg_path), "-o", str(layout.vendor_mua)],
                    env=env, check=True,
                )

            # 4) Longitudinal Drift & Z-Axis Coupling Audit
            drift_cmd = [
                *cli_base, "drift-audit", "--recording", str(h5_file),
                "--channel-qc", str(qc_for_downstream), "--bad-intervals", str(bad_parquet),
                "--events", str(events_csv), "--recording-id", rid,
                "--config", str(cfg_path), "-o", str(layout.drift_audit),
            ]
            vendor_sp = layout.vendor_mua / "vendor_mua_spikes.parquet"
            if vendor_sp.is_file():
                drift_cmd += ["--vendor-spikes", str(vendor_sp)]
            subprocess.run(drift_cmd, env=env, check=True)

            # 5) LFP branch (self-gates on hardware HPF <= 5 Hz)
            subprocess.run(
                [*cli_base, "lfp", "--recording", str(h5_file), "--events", str(events_csv),
                 "--channel-qc", str(qc_for_downstream), "--bad-intervals", str(bad_parquet),
                 "--recording-id", rid, "--config", str(cfg_path), "-o", str(layout.lfp)],
                env=env, check=True,
            )

        qc_html = generate_qc_report_html(deriv)
        _update_project_state(ctx["project_dir"], phase="precheck_complete", qc_report_html=str(qc_html))
        typer.echo(f"Precheck complete! Open QC report: {qc_html}")
        typer.echo(f"Next step (spike sorting + waveform review): mea upstream {ctx['project_dir']}")

    @app.command("upstream", rich_help_panel=HUMAN_PANEL)
    def upstream_cmd(
        project: Annotated[Path, typer.Argument(help="Project folder or derivatives root.")],
        sorter: Annotated[str | None, typer.Option("--sorter", help="Override primary sorter (default from project.yaml).")] = None,
        config: Annotated[Path | None, typer.Option("--config", help="Override pipeline YAML.")] = None,
        dry_run: Annotated[bool, typer.Option("--dry-run", help="Print stage commands without executing.")] = False,
    ) -> None:
        """Run AP preparation, whole-recording spike sorting, postprocessing, and export manual waveform review HTML."""
        valid_sorter = safe_name(sorter, "sorter name") if sorter else None
        ctx = resolve_project_context(project, sorter_override=valid_sorter)
        deriv: Path = ctx["derivatives_dir"]
        cfg_path: Path = resolve_config_path(config) if config else ctx["config_path"]
        used_sorter: str = ctx["primary_sorter"]
        meta_dir = deriv / "metadata"
        if ctx["sheet_path"].exists() and not (meta_dir / "recordings.csv").is_file():
            compile_experiment_sheet(ctx["sheet_path"], meta_dir)

        pulses_csv = _resolved_pulses_csv(meta_dir)
        loaded_cfg = load_config(cfg_path)
        loaded_cfg.setdefault("sorting", {})["primary_sorter"] = used_sorter

        # Reuse precheck's pulse-bound qc + full-recording scan-artifacts when every recording's manifests are current
        recs_df = read_table(meta_dir / "recordings.csv")
        events_df = read_table(meta_dir / "events.csv")
        max_event_stop_by_rec: dict[str, float] = {}
        if not events_df.empty and {"recording_id", "stop_s"} <= set(events_df.columns):
            for rid_key, grp in events_df.groupby(events_df["recording_id"].astype(str), sort=False):
                stops = pd.to_numeric(grp["stop_s"], errors="coerce").dropna()
                if not stops.empty:
                    max_event_stop_by_rec[str(rid_key)] = float(stops.max())

        rec_ids = list(recs_df["recording_id"].astype(str))
        precheck_fresh = True
        for rid in rec_ids:
            lay = ProjectLayout(deriv, rid, used_sorter, meta_dir / "events.csv")
            qc_man = run_manifest_path(lay.qc)
            art_man = run_manifest_path(lay.artifacts)
            scan_sum_path = lay.artifacts / "artifact_scan_summary.json"
            if (
                not (lay.qc / "channel_qc.parquet").is_file()
                or not (lay.artifacts / "bad_intervals.parquet").is_file()
                or not scan_sum_path.is_file()
                or stale_manifest_inputs(qc_man)
                or stale_manifest_config(qc_man, loaded_cfg)
                or stale_manifest_inputs(art_man)
                or stale_manifest_config(art_man, loaded_cfg)
            ):
                precheck_fresh = False
                break
            try:
                scan_sum = json.loads(scan_sum_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                precheck_fresh = False
                break
            if scan_sum.get("full_recording_scanned") is not True:
                precheck_fresh = False
                break
            scan_dur = scan_sum.get("scan_duration_s")
            max_ev_stop = max_event_stop_by_rec.get(rid)
            if (
                scan_dur is not None
                and max_ev_stop is not None
                and float(scan_dur) + 1.0 < float(max_ev_stop)
            ):
                precheck_fresh = False
                break
            if pulses_csv is not None:
                art_fp = (json.loads(art_man.read_text(encoding="utf-8")).get("input_fingerprints") or {})
                if str(pulses_csv.resolve()) not in art_fp:
                    precheck_fresh = False
                    break

        # Inspect existing prepared_ap caches so switching sorters (e.g. failed kilosort4 ->
        # mountainsort5) reuses a compatible AP binary or cleanly rebuilds an incompatible cache
        # without clobbering any other sorter's spikes/* directories.
        wants_native = used_sorter.startswith("kilosort") and bool(
            loaded_cfg.get("preprocessing", {}).get("kilosort_native_preprocessing", True)
        )
        prepared_reusable_all = precheck_fresh and bool(rec_ids)
        non_empty_prepared: list[Path] = []
        aborted_sorting_dirs: list[Path] = []
        for rid in rec_ids:
            lay = ProjectLayout(deriv, rid, used_sorter, meta_dir / "events.csv")
            prep_dir = lay.prepared_ap
            if prep_dir.exists() and any(prep_dir.iterdir()):
                non_empty_prepared.append(prep_dir)
            if (
                lay.sorting.exists()
                and any(lay.sorting.iterdir())
                and not (lay.sorting / "sorting").exists()
                and not run_manifest_path(lay.sorting).is_file()
            ):
                aborted_sorting_dirs.append(lay.sorting)

            if not prepared_reusable_all:
                continue
            bin_path = prep_dir / "recording.dat"
            meta_path = prep_dir / "recording_metadata.json"
            prep_man = run_manifest_path(prep_dir)
            if not (bin_path.is_file() and meta_path.is_file() and prep_man.is_file()):
                prepared_reusable_all = False
                continue
            try:
                prep_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                prep_man_data = json.loads(prep_man.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                prepared_reusable_all = False
                continue
            if bin_path.stat().st_size != int(prep_meta.get("expected_bytes", -1)):
                prepared_reusable_all = False
                continue
            if stale_manifest_inputs(prep_man) or stale_manifest_config(prep_man, loaded_cfg):
                prepared_reusable_all = False
                continue
            if pulses_csv is not None:
                prep_fp = prep_man_data.get("input_fingerprints") or {}
                if str(pulses_csv.resolve()) not in prep_fp:
                    prepared_reusable_all = False
                    continue
            sig_prep = str(prep_meta.get("signal_preprocessing", ""))
            sig_compatible = (sig_prep == "centered_masked_then_sorter_native") or (
                (not wants_native) and sig_prep == "external_ap_filtered_referenced_masked"
            )
            if not sig_compatible:
                prepared_reusable_all = False

        if prepared_reusable_all:
            typer.echo(
                f"Reusing compatible prepared_ap cache for sorter '{used_sorter}' ({len(rec_ids)} recording(s))."
            )
            stages = "sort-prepared,postprocess,export-waveform-review"
        else:
            if non_empty_prepared:
                if dry_run:
                    typer.echo(
                        f"# NOTE: {len(non_empty_prepared)} existing prepared_ap directory(ies) are stale/incompatible "
                        f"with '{used_sorter}' and will be rebuilt on execute (existing spikes/* preserved)."
                    )
                else:
                    typer.echo(
                        f"Rebuilding {len(non_empty_prepared)} stale/incompatible prepared_ap directory(ies) "
                        f"for sorter '{used_sorter}' (preserving all existing spikes/* results)."
                    )
                    for pdir in non_empty_prepared:
                        shutil.rmtree(pdir)
            stages = (
                "prepare,sort-prepared,postprocess,export-waveform-review"
                if precheck_fresh
                else "qc,scan-artifacts,prepare,sort-prepared,postprocess,export-waveform-review"
            )

        if aborted_sorting_dirs and not dry_run:
            for sdir in aborted_sorting_dirs:
                typer.echo(f"Cleaning incomplete previous sorting directory: {sdir}")
                shutil.rmtree(sdir)
        cmd = [
            sys.executable,
            "-m",
            "maxone_mea.bundled_workflows.run_mea_pipeline",
            "--recordings", str(meta_dir / "recordings.csv"),
            "--events", str(meta_dir / "events.csv"),
            "--config", str(cfg_path),
            "--output-root", str(deriv),
            "--sorter", used_sorter,
            "--stages", stages,
        ]
        if pulses_csv is not None:
            cmd.extend(["--pulses", str(pulses_csv)])
        if not dry_run:
            cmd.append("--execute")
        res = subprocess.run(cmd, env=_py_env(), check=False)
        review_html = deriv / "group" / used_sorter / "waveform_review" / "spike_waveform_review.html"
        if res.returncode in {0, 3}:
            if not dry_run:
                proj_yaml = ctx["project_dir"] / "project.yaml"
                if proj_yaml.is_file() and valid_sorter is not None:
                    p_meta = yaml.safe_load(proj_yaml.read_text(encoding="utf-8")) or {}
                    p_meta["primary_sorter"] = used_sorter
                    proj_yaml.write_text(yaml.safe_dump(p_meta, sort_keys=False, allow_unicode=True), encoding="utf-8")
                _update_project_state(
                    ctx["project_dir"],
                    phase="awaiting_manual_review" if res.returncode == 3 else "upstream_complete",
                    active_sorter=used_sorter,
                    waveform_review_html=str(review_html),
                )
                typer.echo(f"Upstream sorting complete ({used_sorter}). Review waveforms in browser: {review_html}")
                typer.echo(f"Then lock bundle with: mea resume {ctx['project_dir']} --review-csv <manual_waveform_review.csv>")
            return
        raise typer.Exit(code=res.returncode)

    @app.command("status", rich_help_panel=HUMAN_PANEL)
    def status_cmd(
        project: Annotated[Path, typer.Argument(help="Project folder or derivatives root.")],
        sorter: Annotated[str | None, typer.Option("--sorter", help="Inspect a specific sorter tree.")] = None,
        as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
    ) -> None:
        """Show per-recording stage status, drift alerts, manual-review state, and completed recipes."""
        st = inspect_project_status(project, sorter_override=sorter)
        if as_json:
            typer.echo(json.dumps(st, indent=2, ensure_ascii=False))
            return
        typer.echo(f"Project     : {st['project_dir']}")
        typer.echo(f"Derivatives : {st['derivatives_dir']} (sorter: {st['primary_sorter']})")
        typer.echo(f"Bundle Lock : {'LOCKED (ready for instant downstream)' if st['bundle_locked'] else 'UNLOCKED'}")
        if st["completed_recipes"]:
            typer.echo(f"Recipes Run : {', '.join(st['completed_recipes'])}")
        if st["recordings"]:
            df = pd.DataFrame(st["recordings"])
            typer.echo("\n" + df.to_string(index=False))

    @app.command("resume", rich_help_panel=HUMAN_PANEL)
    def resume_cmd(
        project: Annotated[Path, typer.Argument(help="Project folder or derivatives root.")],
        review_csv: Annotated[Path | None, typer.Option("--review-csv", exists=True, readable=True, help="CSV exported from spike_waveform_review.html.")] = None,
        sorter: Annotated[str | None, typer.Option("--sorter", help="Override primary sorter.")] = None,
        ignore_manual_curation: Annotated[bool, typer.Option("--ignore-manual-curation", help="Deliberately bypass manual review (recorded in bundle_lock.json).")] = False,
    ) -> None:
        """Apply human waveform curation CSV, extract/refresh unit features, and freeze `bundle_lock.json`."""
        valid_sorter = safe_name(sorter, "sorter name") if sorter else None
        ctx = resolve_project_context(project, sorter_override=valid_sorter)
        deriv: Path = ctx["derivatives_dir"]
        cfg_path: Path = ctx["config_path"]
        used_sorter: str = ctx["primary_sorter"]
        loaded_cfg = load_config(cfg_path)
        loaded_cfg.setdefault("sorting", {})["primary_sorter"] = used_sorter
        env = _py_env()
        cli_base = [sys.executable, "-m", "maxone_mea.cli"]

        if review_csv is not None:
            subprocess.run(
                [*cli_base, "apply-waveform-curation", "--derivatives", str(deriv),
                 "--sorter", used_sorter, "--config", str(cfg_path), "--browser-csv", str(review_csv.resolve())],
                env=env, check=True,
            )

        recordings_df = read_table(deriv / "metadata" / "recordings.csv")
        events_csv = deriv / "metadata" / "events.csv"

        # Ensure sorted_unit_spikes.parquet & unit_condition_features.parquet exist AND match current curation/masks/events
        for rec in recordings_df.to_dict(orient="records"):
            rid = str(rec["recording_id"])
            layout = ProjectLayout(deriv, rid, used_sorter, events_csv)
            stale_reasons = unit_features_stale_reasons(
                layout,
                loaded_cfg,
                ignore_manual_curation=ignore_manual_curation,
            )
            if stale_reasons:
                if not (layout.sorting / "sorting").is_dir():
                    raise typer.BadParameter(
                        f"Recording {rid!r} has stale or missing unit-features ({'; '.join(stale_reasons)}) "
                        f"and {layout.sorting / 'sorting'} is absent, so sorted_unit_spikes.parquet cannot be regenerated."
                    )
                uf_cmd = [
                    *cli_base, "unit-features",
                    "--sorting", str(layout.sorting / "sorting"),
                    "--events", str(events_csv),
                    "--quality-metrics", str(layout.sua / AUTOMATIC_METRICS_NAME),
                    "--recording-id", rid,
                    "--config", str(cfg_path),
                    "-o", str(layout.features),
                ]
                if (layout.artifacts / "bad_intervals.parquet").is_file():
                    uf_cmd += ["--bad-intervals", str(layout.artifacts / "bad_intervals.parquet")]
                if ignore_manual_curation:
                    uf_cmd.append("--ignore-manual-curation")
                subprocess.run(uf_cmd, env=env, check=True)

        bundle = freeze_canonical_bundle(
            deriv,
            recordings_path=deriv / "metadata" / "recordings.csv",
            events_path=events_csv,
            sorter=used_sorter,
            pipeline_config=loaded_cfg,
            ignore_manual_curation=ignore_manual_curation,
        )
        _update_project_state(
            ctx["project_dir"],
            phase="bundle_locked",
            active_sorter=used_sorter,
            n_locked_recordings=len(bundle.recording_ids),
        )
        typer.echo(f"Canonical MEA Bundle locked at {bundle_lock_path(deriv)} ({len(bundle.recording_ids)} recordings).")
        typer.echo(f"Run downstream analysis in seconds: mea analyze {ctx['project_dir']} --recipe {ctx['default_recipe']}")

    @app.command("analyze", rich_help_panel=HUMAN_PANEL)
    def analyze_cmd(
        project: Annotated[Path, typer.Argument(help="Project folder or derivatives root.")],
        recipe: Annotated[str | None, typer.Option("--recipe", "-r", help=f"Standard recipe: {' | '.join(AVAILABLE_RECIPES)}")] = None,
        detrend: Annotated[bool, typer.Option("--detrend/--no-detrend", help="Apply baseline-washout rundown detrending in washin-washout.")] = True,
        submode: Annotated[str, typer.Option("--submode", help="For blocker-challenge: auto | pulse_evoked | chemical_challenge.")] = "auto",
        vehicle_arm: Annotated[str, typer.Option("--vehicle-arm", help="Vehicle control arm name for DiD.")] = "Vehicle",
        min_n: Annotated[int, typer.Option("--min-n", help="Minimum biological replicates N required for hypothesis p-values.")] = 6,
    ) -> None:
        """Run a standard downstream recipe on the hash-locked `CanonicalMEABundle`."""
        ctx = resolve_project_context(project)
        chosen = recipe or ctx["default_recipe"]
        summary = run_standard_recipe(
            ctx["derivatives_dir"],
            chosen,
            detrend=detrend,
            submode=submode,
            vehicle_arm=vehicle_arm,
            minimum_n_for_test=min_n,
        )
        _update_project_state(ctx["project_dir"], last_recipe=chosen, last_recipe_dir=summary["output_dir"])
        typer.echo(
            f"Recipe {chosen!r} complete ({summary['n_inference_units']} {summary['inference_unit_type']}s) -> {summary['output_dir']}"
        )
        typer.echo(f"Generate full HTML report & Methods draft: mea report {ctx['project_dir']}")

    @app.command("report", rich_help_panel=HUMAN_PANEL)
    def report_cmd(
        project: Annotated[Path, typer.Argument(help="Project folder or derivatives root.")],
    ) -> None:
        """Generate `summary_report.html` and auto-filled English `methods_draft.md`."""
        ctx = resolve_project_context(project)
        deriv: Path = ctx["derivatives_dir"]
        if list_recording_ids(deriv) and not (deriv / "qc_report.html").is_file():
            generate_qc_report_html(deriv)
        html_path, methods_path = generate_summary_report_html(deriv)
        _update_project_state(ctx["project_dir"], summary_report_html=str(html_path), methods_draft_md=str(methods_path))
        typer.echo(f"Summary HTML report : {html_path}")
        typer.echo(f"English Methods draft: {methods_path}")

    @app.command("clean", rich_help_panel=HUMAN_PANEL)
    def clean_cmd(
        project: Annotated[Path, typer.Argument(help="Project folder or derivatives root.")],
        apply: Annotated[bool, typer.Option("--apply", help="Actually delete eligible prepared_ap/recording.dat caches.")] = False,
        minimum_gib: Annotated[float, typer.Option("--minimum-gib", help="Minimum size in GiB to include.")] = 0.5,
        force_unlocked: Annotated[bool, typer.Option("--force-unlocked", help="Allow deletion even if bundle_lock.json is absent.")] = False,
    ) -> None:
        """Safely inventory or delete reproducible `prepared_ap/recording.dat` caches after bundle lock."""
        ctx = resolve_project_context(project)
        deriv: Path = ctx["derivatives_dir"].resolve()
        if apply and not force_unlocked and not bundle_lock_path(deriv).is_file():
            raise typer.BadParameter(
                f"Refusing to delete prepared_ap caches before {BUNDLE_LOCK_NAME} is frozen! "
                "Complete `mea resume` first so SUA curation and features are verified, or pass --force-unlocked."
            )
        cmd = [
            sys.executable,
            "-m",
            "maxone_mea.cli_human.cache_cleaner",
            str(deriv),
            "--minimum-gib",
            str(minimum_gib),
        ]
        if apply:
            cmd += ["--apply", "--confirm-root", str(deriv)]
        subprocess.run(cmd, env=_py_env(), check=True)
