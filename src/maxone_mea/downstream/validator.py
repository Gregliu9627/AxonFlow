"""Exit-Contract Validator for AI-Authored & Personalized Downstream MEA Analyses.

Every custom analysis directory produced under `AxonFlow` or `AxonFlow-Agent`
must pass this validator before results are rendered into reports or reported to
researchers:

1. Upstream `CanonicalMEABundle` (`bundle_lock.json`) exists and passes SHA-256 verification.
2. `run_manifest.json` exists in `<output_dir>` and binds the current SHA-256 of `bundle_lock.json`.
3. Zero pseudoreplication: any table carrying inferential `p_value` / `fdr_q_value` /
   test-statistic / significance columns must NOT contain neuron/electrode/pair columns
   (`unit_id`, `channel_id`, `electrode_id`, etc.) or sub-subject slice/recording columns.
4. Protocol-complete recordings & windows + mask-exact exposure & complete rectangular grids:
   - Every recording in `bundle.recording_ids` must be present in per-recording / entity rate tables.
   - Event-level tables must cover every protocol `event_id` in `bundle.events` (and custom sliding-window
     tables must match `declared_windows_by_recording` in `run_manifest.json` while covering every
     protocol `parent_event_id` / `phase` from `bundle.events`), catching whole-phase deletions.
   - Subject-level stage tables must cover all expected biological replicates and declared `expected_analysis_labels`.
   - Paired `.parquet` and `.csv` tables sharing a stem must have identical row counts and columns.
   - Rate tables (`firing_rate_hz` / `burst_rate_per_min`) must carry `valid_duration_s`, emit `NaN`
     when `valid_duration_s <= 0`, and retain all curated units (including `0.0 Hz` silent rows).
5. Non-empty figure files (`figures/*.svg`, `*.png`) paired with non-empty `.csv` source data.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import pandas as pd

from ..core.bundle import bundle_lock_path, load_canonical_bundle
from ..provenance import full_sha256
from .inference import SubjectInferenceEngine
from ._validator_checks import (
    _APPROVED_SUA_TIERS,
    _BOOL_SIGNIF_COL_RE,
    _GRID_ENTITY_COLUMNS,
    _GRID_WINDOW_COLUMNS,
    _INFERENTIAL_COL_RE,
    _P_OR_Q_COL_RE,
    _PSEUDOREPLICATION_ENTITY_COLUMNS,
    _RATE_COL_RE,
    _RATE_COLUMNS,
    _REPLICATE_COUNT_COLUMNS,
    _SPARSE_OBSERVATION_COLUMNS,
    _SUB_SUBJECT_SLICE_COLUMNS,
    _VIABILITY_WORD_RE,
    _WASHOUT_WORD_RE,
    _discover_and_validate_parquet_csv_pairs,
    _discover_unique_tables,
    _inferential_columns,
    _is_graph_edge_table,
    _is_hidden_relpath,
    _is_truthy_claim,
    _issue,
    _populate_bundle_exposure_caches,
    _resolve_and_check_quality_tiers,
    _row_has_inferential_claim,
    _validate_figures_and_source_csvs,
    _validate_model_leakage_audits,
    _validate_single_table,
    _verify_manifest_and_bundle_binding,
    classify_semantic_stage,
)

_classify_semantic_stage = classify_semantic_stage

__all__ = [
    "_APPROVED_SUA_TIERS",
    "_BOOL_SIGNIF_COL_RE",
    "_GRID_ENTITY_COLUMNS",
    "_GRID_WINDOW_COLUMNS",
    "_INFERENTIAL_COL_RE",
    "_P_OR_Q_COL_RE",
    "_PSEUDOREPLICATION_ENTITY_COLUMNS",
    "_RATE_COL_RE",
    "_RATE_COLUMNS",
    "_REPLICATE_COUNT_COLUMNS",
    "_SPARSE_OBSERVATION_COLUMNS",
    "_SUB_SUBJECT_SLICE_COLUMNS",
    "_VIABILITY_WORD_RE",
    "_WASHOUT_WORD_RE",
    "_classify_semantic_stage",
    "_discover_unique_tables",
    "_inferential_columns",
    "_is_graph_edge_table",
    "_is_hidden_relpath",
    "_is_truthy_claim",
    "_issue",
    "_row_has_inferential_claim",
    "classify_semantic_stage",
    "main",
    "validate_custom_analysis_dir",
]


def _validate_cohort_outputs(out, manifest, bundle, issues):
    """Validate locks, aggregate arithmetic and figure populations independently."""
    command = manifest.get("command")
    is_atlas = command == "playbook:publication-figure-atlas"
    is_comparison = command == "downstream:unified-cohort-comparison"
    if not is_atlas and not is_comparison:
        return
    extra = manifest.get("extra") or {}
    config = manifest.get("config") or {}
    lock = out / "comparison_methodology_lock.json"
    if is_comparison:
        if not lock.is_file():
            issues.append(_issue("MISSING_METHODOLOGY_LOCK", lock, "Comparison requires its methodology lock."))
        elif full_sha256(lock) != extra.get("methodology_lock_sha256"):
            issues.append(_issue("METHODOLOGY_LOCK_MISMATCH", lock, "Missing or mismatched methodology SHA-256."))
        else:
            method = json.loads(lock.read_text(encoding="utf-8"))
            spec = method["spec"]
            for field, recorded in (("minimum_n_for_test", "minimum_n_for_test"),
                                    ("between_group_test_family", "between_group_policy"),
                                    ("detrend_method_applied", "detrend_method")):
                if method.get(field) != config.get(recorded):
                    issues.append(_issue("METHODOLOGY_SPEC_MISMATCH", lock, field))
            for field in ("quality_tiers", "entity_reducer", "exclude_duplicate_candidates",
                          "arm_column", "baseline_transform", "vehicle_arm"):
                if spec.get(field) != config.get(field):
                    issues.append(_issue("METHODOLOGY_SPEC_MISMATCH", lock, field))
    digests = extra.get("output_sha256") or {}
    outputs = {p.name for p in out.iterdir() if p.suffix in {".parquet", ".csv"}}
    if set(digests) != outputs:
        issues.append(_issue("OUTPUT_DIGEST_MISMATCH", out, "Incomplete output checksums. Regenerate this analysis."))
    for name, digest in digests.items():
        if Path(name).name != name or not (out / name).is_file() or full_sha256(out / name) != digest:
            issues.append(_issue("OUTPUT_DIGEST_MISMATCH", out, f"Changed or missing output {name}"))
    units = out / ("atlas_unit_event_features.parquet" if is_atlas else "unified_unit_features.parquet")
    summary = out / ("atlas_subject_phase_summary.parquet" if is_atlas else "unified_subject_summary.parquet")
    u = pd.read_parquet(units)
    s = pd.read_parquet(summary)
    from .comparison import network_spike_trains

    tiers = tuple(config["quality_tiers"])
    population = {}
    for rid in bundle.recording_ids:
        if not is_atlas and not (bundle.events["recording_id"].astype(str) == str(rid)).any():
            continue
        trains = bundle.unit_spike_trains(rid, quality_tiers=tiers, clean_only=True)
        expected_trains = network_spike_trains(
            bundle, rid, trains, tiers, exclude_duplicates=config["exclude_duplicate_candidates"]
        )
        population[str(rid)] = sorted(map(str, expected_trains))
    if population != extra.get("network_unit_ids"):
        issues.append(_issue("NETWORK_UNIT_MISMATCH", out, "Network unit IDs disagree with curated units or duplicate policy."))
    arm = config.get("arm_column", "treatment_arm")
    passthrough = (arm,) if arm in bundle.recordings else ()
    engine = SubjectInferenceEngine(bundle.recordings, inference_unit="auto")
    expected = engine.aggregate_to_inference_units(
        u, label_column="phase", reducer=config.get("entity_reducer", "median"),
        passthrough_recording_cols=passthrough,
    )
    keys = ["inference_unit_id", "inference_unit_type", "group", "analysis_label", *passthrough]
    try:
        pd.testing.assert_frame_equal(
            expected.set_index(keys).sort_index(), s[expected.columns].set_index(keys).sort_index(),
            check_dtype=False, check_exact=False, atol=1e-10, rtol=1e-9,
        )
    except (AssertionError, KeyError) as exc:
        issues.append(_issue("SUBJECT_AGGREGATION_MISMATCH", summary, str(exc)[:350]))
    if is_atlas:
        ids = ["recording_id", "unit_id"]
        fig = out / "atlas_waveform_units.parquet"
        actual = pd.read_parquet(fig)[ids].astype(str) if fig.is_file() else pd.DataFrame(columns=ids)
        expected_ids = set()
        for rid, group in u.groupby("recording_id", observed=True):
            kept = set(group["unit_id"].astype(str))
            wf = bundle.waveform_features(str(rid))
            if wf is not None and not wf.empty:
                if "recording_id" in wf:
                    wf = wf.loc[wf["recording_id"].astype(str) == str(rid)]
                kept &= set(wf["unit_id"].astype(str))
            expected_ids.update((str(rid), uid) for uid in kept)
        if actual.duplicated().any() or set(actual.itertuples(index=False, name=None)) != expected_ids:
            issues.append(_issue("ATLAS_UNIT_MISMATCH", fig, "Figure 2 keys differ from the curated waveform population."))


def _validate_phase_collection(out, deriv, manifest, bundle, tiers, issues):
    """Check the parent against each independently validated child, never pool windows."""
    pkpd = manifest["command"] == "playbook:multi-phase-pkpd"
    phase_col, stem, child_stem, child_cmd = (
        ("drug_phase", "multi_phase_subject_pkpd_kinetics", "subject_pkpd_kinetics",
         "playbook:sliding-window-pkpd") if pkpd else
        ("post_phase", "multi_phase_rescue_ranking", "compound_rescue_ranking",
         "playbook:sni-ketamine-rescue-screen")
    )
    extra = manifest["extra"]
    children = extra["phase_runs"]
    phases = manifest["config"]["phases"]
    if not children or list(children) != phases or len(set(children.values())) != len(children):
        raise ValueError("Missing, duplicated or mismatched phase runs")
    from .preflight import drug_phase_coverage

    coverage = drug_phase_coverage(bundle.events) if pkpd else {}
    if pkpd and (set(coverage) != set(children) or any(len(set(v)) != len(v) for v in coverage.values())):
        raise ValueError("Child runs must cover every distinct drug phase exactly once.")
    if {p.name for p in out.iterdir() if p.is_dir() and p.name.startswith("phase_")} != set(children.values()):
        raise ValueError("Phase subdirectories do not match the manifest")
    parts = []
    for phase, folder in children.items():
        child = out / folder
        if not folder.startswith("phase_") or child.resolve().parent != out or child.is_symlink():
            raise ValueError("Invalid phase subdirectory")
        path = child / "run_manifest.json"
        if full_sha256(path) != extra["child_manifest_sha256"][phase]:
            raise ValueError(f"Changed child manifest for {phase}")
        child_manifest = json.loads(path.read_text(encoding="utf-8"))
        if child_manifest["command"] != child_cmd or child_manifest["config"][phase_col] != phase:
            raise ValueError(f"Child analysis does not match {phase}")
        if child_manifest["config"]["quality_tiers"] != manifest["config"]["quality_tiers"]:
            raise ValueError(f"Quality tiers changed for {phase}")
        if pkpd:
            matched = set(coverage[phase])
            declared = child_manifest["extra"]["declared_subset_scope"]["recordings"]
            if set(declared) != matched:
                raise ValueError(f"Incorrect phase coverage for {phase}")
        _, child_issues = validate_custom_analysis_dir(child, deriv, quality_tiers=tiers)
        issues.extend(child_issues)
        part = pd.read_parquet(child / f"{child_stem}.parquet")
        part.insert(0, f"{phase_col}_tested", phase)
        parts.append(part)
    expected = pd.concat(parts, ignore_index=True)
    combined = pd.read_parquet(out / f"{stem}.parquet")
    pd.testing.assert_frame_equal(combined, expected, check_dtype=False)
    # Compare the same canonical CSV encoding so IDs with leading zeros survive.
    if (out / f"{stem}.csv").read_text(encoding="utf-8") != combined.to_csv(index=False, lineterminator="\n"):
        raise ValueError(f"CSV and Parquet disagree in {stem}")


def validate_custom_analysis_dir(
    output_dir: str | Path,
    derivatives_dir: str | Path,
    *,
    quality_tiers: tuple[str, ...] | None = None,
) -> tuple[bool, list[dict[str, str]]]:
    """Validate all scientific exit contracts on `output_dir` against `derivatives_dir`."""
    out = Path(output_dir).expanduser().resolve()
    deriv = Path(derivatives_dir).expanduser().resolve()
    issues: list[dict[str, str]] = []

    if not out.is_dir():
        return False, [_issue("MISSING_OUTPUT_DIR", out, f"Analysis output directory does not exist: {out}")]

    lock_file = bundle_lock_path(deriv)
    try:
        bundle = load_canonical_bundle(deriv, verify_hashes=True)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, json.JSONDecodeError) as exc:
        issues.append(_issue("INVALID_CANONICAL_BUNDLE", lock_file, f"Canonical bundle check failed: {exc}"))
        return False, issues

    manifest_path, manifest, manifest_extra = _verify_manifest_and_bundle_binding(out, lock_file, issues)
    resolved_tiers = _resolve_and_check_quality_tiers(out, manifest_path, manifest, quality_tiers, issues)
    if (manifest or {}).get("command") in {"playbook:multi-phase-pkpd", "playbook:multi-phase-rescue"}:
        try:
            _validate_phase_collection(out, deriv, manifest, bundle, resolved_tiers, issues)
        except (AssertionError, OSError, TypeError, ValueError, KeyError, AttributeError) as exc:
            issues.append(_issue("INVALID_PHASE_COLLECTION", out, str(exc)[:500]))
        return not issues, issues
    ctx = _populate_bundle_exposure_caches(
        out, deriv, lock_file, bundle, manifest_path, manifest, manifest_extra, resolved_tiers, issues
    )
    try:
        _validate_cohort_outputs(out, manifest or {}, bundle, issues)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        issues.append(_issue("INVALID_COHORT_OUTPUT", out, str(exc)))
    _validate_model_leakage_audits(ctx)
    tables, csv_files = _discover_and_validate_parquet_csv_pairs(ctx)
    for tbl_path in tables:
        _validate_single_table(ctx, tbl_path)
    _validate_figures_and_source_csvs(ctx, csv_files)

    return len(issues) == 0, issues


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate scientific & provenance exit contracts on a custom MEA downstream output directory."
    )
    parser.add_argument("output_dir", help="Custom downstream analysis output directory to validate")
    parser.add_argument("--bundle", required=True, help="Path to locked project derivatives/ directory")
    parser.add_argument(
        "--quality-tiers",
        default=None,
        help="Optional comma-separated quality tiers overriding manifest config (default: read from run_manifest.json or SUA_strict,SUA_lenient).",
    )
    parser.add_argument("--json", action="store_true", help="Emit validation report as JSON")
    args = parser.parse_args(argv)

    cli_tiers = (
        tuple(t.strip() for t in str(args.quality_tiers).split(",") if t.strip())
        if args.quality_tiers
        else None
    )
    ok, issues = validate_custom_analysis_dir(
        args.output_dir, args.bundle, quality_tiers=cli_tiers
    )
    payload: dict[str, Any] = {
        "valid": ok,
        "output_dir": str(Path(args.output_dir).expanduser().resolve()),
        "bundle_derivatives": str(Path(args.bundle).expanduser().resolve()),
        "n_issues": len(issues),
        "issues": issues,
    }
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        if ok:
            print(f"[PASS] Custom analysis passed all exit contracts: {payload['output_dir']}")
        else:
            print(f"[FAIL] Custom analysis failed {len(issues)} exit contract(s): {payload['output_dir']}")
            for item in issues:
                print(f"  - [{item['code']}] {item['path']}: {item['message']}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
