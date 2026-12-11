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

from ..core.bundle import bundle_lock_path, load_canonical_bundle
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
    ctx = _populate_bundle_exposure_caches(
        out, deriv, lock_file, bundle, manifest_path, manifest, manifest_extra, resolved_tiers, issues
    )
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
