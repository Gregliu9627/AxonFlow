#!/usr/bin/env python3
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
import re
from typing import Any

import numpy as np
import pandas as pd

from ..contracts import read_table
from ..core.bundle import bundle_lock_path, load_canonical_bundle
from ..provenance import full_sha256, read_run_manifest, stale_manifest_inputs
from .baseline import BaselineAnchor
from .exposure import ExposureClock
from .inference import SubjectInferenceEngine

_P_OR_Q_COL_RE = re.compile(
    r"(?:^|_)(?:p_?val(?:ue)?|p_?raw|p_?unadj|p_?primary|p_?secondary|p_?adj|"
    r"p_?wilcoxon|p_?mannwhitney|p_?mwu|p_?ttest|p_?logit_?ttest|p_?anova|p_?kruskal|p_?ks|"
    r"p_?holm|p_?bonferroni|p_?perm(?:utation)?|"
    r"q_?val(?:ue)?|q_?bh|q_?fdr|fdr(?:_q)?(?:_value)?|padj|pvalue|qvalue|"
    r"wilcoxon_p|mannwhitney_p|mwu_p|ttest_p|anova_p|kruskal_p|ks_p|perm_p|permutation_p|"
    r"t_?stat(?:istic)?|z_?stat(?:istic)?|f_?stat(?:istic)?|chi2(?:_?stat(?:istic)?)?|"
    r"bayes_?factor|bf10|bf01|posterior_?prob(?:ability)?)(?:$|_)",
    flags=re.IGNORECASE,
)
_BOOL_SIGNIF_COL_RE = re.compile(
    r"(?:^|_)(?:is_?significant|significant|reject_?null)(?:$|_)",
    flags=re.IGNORECASE,
)
_INFERENTIAL_COL_RE = re.compile(
    f"(?:{_P_OR_Q_COL_RE.pattern})|(?:{_BOOL_SIGNIF_COL_RE.pattern})",
    flags=re.IGNORECASE,
)
_WASHOUT_WORD_RE = re.compile(r"(?:^|[^a-z])(?:washout|wash|recovery)(?:$|[^a-z])", re.IGNORECASE)
_VIABILITY_WORD_RE = re.compile(r"(?:^|[^a-z])(?:kcl|viability|high_k|high-k|4-ap|4ap)(?:$|[^a-z])", re.IGNORECASE)


def _classify_semantic_stage(role: str, phase: str, condition: str = "") -> str:
    """Role-first semantic stage classifier that never mislabels `drug_washin` as washout."""
    r_low = str(role or "").strip().lower()
    if r_low == "baseline":
        return "baseline"
    if r_low in {"washout", "recovery"}:
        return "washout"
    if r_low in {"viability_positive_control", "challenge_depolarizing"}:
        return "viability"
    if r_low in {"drug", "treatment", "intervention", "pretreatment_blocker", "blocker"}:
        return "treatment"
    txt = f"{str(phase or '').strip().lower()} {str(condition or '').strip().lower()}".strip()
    if txt.startswith("baseline") or txt == "baseline":
        return "baseline"
    if _WASHOUT_WORD_RE.search(txt):
        return "washout"
    if _VIABILITY_WORD_RE.search(txt):
        return "viability"
    return "treatment"


_PSEUDOREPLICATION_ENTITY_COLUMNS = frozenset(
    {
        "unit_id",
        "unit_key",
        "channel_id",
        "electrode_id",
        "spike_index",
    }
)
_SUB_SUBJECT_SLICE_COLUMNS = frozenset(
    {
        "recording_id",
        "experimental_unit_id",
        "slice_id",
    }
)
_SPARSE_OBSERVATION_COLUMNS = frozenset({"burst_id", "pulse_id"})
_REPLICATE_COUNT_COLUMNS = (
    "n_pairs",
    "n_subjects",
    "n_animals",
    "n_donors",
    "n_replicates",
    "n_experimental_units",
    "n_paired_subjects",
    "n_first",
    "n_second",
    "n_vehicle_subjects",
    "n_treatment_subjects",
    "n_reference_subjects",
    "n_comparison_subjects",
    "n_group_a",
    "n_group_b",
    "n_obs",
    "n",
)
_APPROVED_SUA_TIERS = frozenset({"SUA_strict", "SUA_lenient"})
_RATE_COLUMNS = (
    "firing_rate_hz",
    "burst_rate_per_min",
    "population_rate_hz",
    "mua_rate_hz",
    "evoked_rate_hz",
)
_RATE_COL_RE = re.compile(
    r"(?:^|_)(?:firing_|spike_|mua_|population_|evoked_)?rate(?:_per_good_channel)?_hz$",
    re.IGNORECASE,
)
_GRID_ENTITY_COLUMNS = ("unit_id", "channel_id", "electrode_id")
_GRID_WINDOW_COLUMNS = ("event_id", "window_id")


def _issue(code: str, path: Path, message: str) -> dict[str, str]:
    return {"code": code, "path": str(path), "message": message}


def _is_hidden_relpath(path: Path, root: Path) -> bool:
    return any(part.startswith(".") for part in path.relative_to(root).parts)


def _is_graph_edge_table(cols: set[str]) -> bool:
    return {"source", "target"} <= cols


def _inferential_columns(cols: set[str]) -> list[str]:
    return sorted(c for c in cols if _P_OR_Q_COL_RE.search(c) or _BOOL_SIGNIF_COL_RE.search(c))


def _is_truthy_claim(val: object) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if val is None:
        return False
    try:
        if pd.isna(val):
            return False
    except (TypeError, ValueError):
        pass
    if isinstance(val, (int, float, np.integer, np.floating)):
        fval = float(val)
        return np.isfinite(fval) and fval != 0.0
    return str(val).strip().lower() in {"true", "1", "yes"}


def _row_has_inferential_claim(df: pd.DataFrame, inf_cols: list[str]) -> pd.Series:
    """Return a boolean Series marking rows that emit a finite inferential claim."""
    mask = pd.Series(False, index=df.index, dtype=bool)
    for ic in inf_cols:
        col_s = df[ic]
        if _BOOL_SIGNIF_COL_RE.search(ic) and not _P_OR_Q_COL_RE.search(ic):
            mask |= col_s.map(_is_truthy_claim).astype(bool)
        elif pd.api.types.is_bool_dtype(col_s):
            mask |= col_s.fillna(False).astype(bool)
        else:
            mask |= pd.to_numeric(col_s, errors="coerce").notna()
    return mask


def _discover_unique_tables(out_dir: Path) -> tuple[list[Path], list[tuple[Path, Path]]]:
    """Recursively discover `.parquet`/`.csv` tables plus paired stems (excluding hidden paths)."""
    parquet_map = {
        p.relative_to(out_dir).with_suffix(""): p
        for p in sorted(out_dir.rglob("*.parquet"))
        if p.is_file() and not _is_hidden_relpath(p, out_dir)
    }
    csv_map = {
        p.relative_to(out_dir).with_suffix(""): p
        for p in sorted(out_dir.rglob("*.csv"))
        if p.is_file() and not _is_hidden_relpath(p, out_dir)
    }
    stems = sorted(set(parquet_map) | set(csv_map))
    unique = [parquet_map.get(s, csv_map.get(s)) for s in stems]  # type: ignore[misc]
    pairs = [(parquet_map[s], csv_map[s]) for s in stems if s in parquet_map and s in csv_map]
    return unique, pairs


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

    # 1. Verify Canonical MEA Bundle integrity
    lock_file = bundle_lock_path(deriv)
    try:
        bundle = load_canonical_bundle(deriv, verify_hashes=True)
    except (OSError, ValueError, KeyError, RuntimeError, json.JSONDecodeError) as exc:
        issues.append(_issue("INVALID_CANONICAL_BUNDLE", lock_file, f"Canonical bundle check failed: {exc}"))
        return False, issues

    # 2. Verify run_manifest.json binds current bundle_lock.json SHA-256
    manifest_path = out / "run_manifest.json"
    manifest = read_run_manifest(manifest_path)
    manifest_extra: dict[str, Any] = {}
    if manifest is None:
        issues.append(
            _issue("MISSING_RUN_MANIFEST", manifest_path, "Custom analysis is missing run_manifest.json")
        )
    else:
        manifest_extra = dict(manifest.get("extra") or {})
        fingerprints = manifest.get("input_fingerprints")
        lock_key = str(lock_file.resolve())
        matched_lock_key: str | None = None
        if isinstance(fingerprints, dict):
            if lock_key in fingerprints:
                matched_lock_key = lock_key
            else:
                lock_candidates = [k for k in fingerprints if Path(str(k)).name == "bundle_lock.json"]
                if len(lock_candidates) == 1:
                    matched_lock_key = lock_candidates[0]
        if matched_lock_key is None or not isinstance(fingerprints, dict):
            issues.append(
                _issue(
                    "UNBOUND_BUNDLE_LOCK",
                    manifest_path,
                    f"run_manifest.json does not bind bundle_lock.json ({lock_key}) in input_fingerprints",
                )
            )
        else:
            recorded_fp = fingerprints[matched_lock_key]
            actual_sha = full_sha256(lock_file)
            if not isinstance(recorded_fp, dict) or recorded_fp.get("sha256") != actual_sha:
                issues.append(
                    _issue(
                        "STALE_BUNDLE_LOCK_HASH",
                        manifest_path,
                        "bundle_lock.json SHA-256 on disk differs from what run_manifest.json consumed",
                    )
                )
        for prob in stale_manifest_inputs(manifest_path):
            if (
                matched_lock_key is not None
                and matched_lock_key != lock_key
                and str(prob.get("path", "")) == str(matched_lock_key)
                and isinstance(fingerprints, dict)
                and isinstance(fingerprints.get(matched_lock_key), dict)
                and fingerprints[matched_lock_key].get("sha256") == full_sha256(lock_file)
            ):
                continue
            issues.append(
                _issue(
                    "STALE_MANIFEST_INPUT",
                    Path(prob["path"]),
                    prob["reason"],
                )
            )

    # 3. Protocol expectations derived directly from the locked CanonicalMEABundle
    resolved_tiers: tuple[str, ...] = ("SUA_strict", "SUA_lenient")
    if isinstance(manifest, dict):
        cfg_block_qt = manifest.get("config") or {}
        if (
            isinstance(cfg_block_qt, dict)
            and "quality_tiers" in cfg_block_qt
            and cfg_block_qt["quality_tiers"] is not None
        ):
            raw_qt = cfg_block_qt["quality_tiers"]
            cand_tiers = (
                tuple(str(t).strip() for t in raw_qt if str(t).strip())
                if isinstance(raw_qt, (list, tuple))
                else ()
            )
            bad_manifest_tiers = sorted(set(cand_tiers) - _APPROVED_SUA_TIERS)
            if not cand_tiers or bad_manifest_tiers:
                issues.append(
                    _issue(
                        "UNAPPROVED_QUALITY_TIERS",
                        manifest_path,
                        f"run_manifest.json config.quality_tiers={list(cand_tiers)!r} must be a non-empty subset "
                        f"of {sorted(_APPROVED_SUA_TIERS)}.",
                    )
                )
            else:
                resolved_tiers = cand_tiers
    if quality_tiers is not None:
        cli_tiers = tuple(str(t).strip() for t in quality_tiers if str(t).strip())
        bad_cli_tiers = sorted(set(cli_tiers) - _APPROVED_SUA_TIERS)
        if not cli_tiers or bad_cli_tiers:
            issues.append(
                _issue(
                    "UNAPPROVED_QUALITY_TIERS",
                    out,
                    f"Requested quality_tiers={list(cli_tiers)!r} must be a non-empty subset "
                    f"of {sorted(_APPROVED_SUA_TIERS)}.",
                )
            )
            resolved_tiers = ("SUA_strict", "SUA_lenient")
        else:
            resolved_tiers = cli_tiers

    expected_recordings = set(bundle.recording_ids)
    expected_units_by_rec = {
        rec_id: set(bundle.unit_spike_trains(rec_id, quality_tiers=resolved_tiers).keys())
        for rec_id in bundle.recording_ids
    }
    pulse_recordings: set[str] = set()
    lfp_eligible_recordings: set[str] = set()
    clocks_by_rec: dict[str, ExposureClock] = {}
    shared_clocks_by_rec: dict[str, ExposureClock] = {}
    unit_ch_map_by_rec: dict[str, dict[str, str]] = {}
    bad_by_rec: dict[str, pd.DataFrame] = {}
    pulses_by_rec: dict[str, pd.DataFrame | None] = {}
    dur_by_rec: dict[str, float] = {}
    good_ch_by_rec: dict[str, set[str]] = {}
    ch_clock_cache: dict[tuple[str, str], ExposureClock] = {}
    expected_event_valid_dur: dict[tuple[str, str], float] = {}
    expected_event_shared_valid_dur: dict[tuple[str, str], float] = {}
    event_bounds_by_key: dict[tuple[str, str], tuple[float, float]] = {}
    protocol_events_by_rec: dict[str, set[str]] = {}
    protocol_phases_by_rec: dict[str, set[str]] = {}
    ev_table = bundle.events.copy()
    if "phase" not in ev_table.columns:
        ev_table["phase"] = ev_table["condition"]
    for rec_id in bundle.recording_ids:
        sub_ev = ev_table.loc[ev_table["recording_id"].astype(str) == str(rec_id)]
        protocol_events_by_rec[rec_id] = set(sub_ev["event_id"].astype(str))
        protocol_phases_by_rec[rec_id] = set(sub_ev["phase"].astype(str))
        rec_pulses = bundle.pulses(rec_id)
        if rec_pulses is not None and not rec_pulses.empty:
            pulse_recordings.add(rec_id)
        try:
            lfp_df_check = bundle.lfp_band_power(rec_id)
        except (OSError, ValueError, KeyError, RuntimeError):
            lfp_df_check = None
        if lfp_df_check is not None:
            lfp_eligible_recordings.add(rec_id)
        try:
            qc_rec = bundle.channel_qc(rec_id)
            good_ch = (
                tuple(qc_rec.loc[qc_rec["is_good"], "channel_id"].astype(str))
                if not qc_rec.empty and "is_good" in qc_rec.columns
                else None
            )
            rec_dur = float(bundle.recording_duration_s(rec_id))
            rec_bad = bundle.bad_intervals(rec_id)
            dur_by_rec[str(rec_id)] = rec_dur
            bad_by_rec[str(rec_id)] = rec_bad
            pulses_by_rec[str(rec_id)] = rec_pulses
            good_ch_by_rec[str(rec_id)] = set(good_ch) if good_ch is not None else set()
            try:
                unit_ch_map_by_rec[str(rec_id)] = bundle.unit_channel_map(rec_id)
            except (OSError, ValueError, KeyError, RuntimeError, AttributeError):
                unit_ch_map_by_rec[str(rec_id)] = {}
            clk: ExposureClock | None = ExposureClock(
                rec_id,
                rec_dur,
                bad_intervals=rec_bad,
                pulses=rec_pulses,
                retained_channel_ids=good_ch,
            )
            shared_clk: ExposureClock | None = ExposureClock(
                rec_id,
                rec_dur,
                bad_intervals=rec_bad,
                pulses=rec_pulses,
                retained_channel_ids=(),
            )
        except (OSError, ValueError, KeyError, RuntimeError):
            clk = None
            shared_clk = None
        if clk is not None:
            clocks_by_rec[str(rec_id)] = clk
            for ev_r in sub_ev.itertuples(index=False):
                ev_key = (str(rec_id), str(ev_r.event_id))
                s0, s1 = float(ev_r.start_s), float(ev_r.stop_s)
                event_bounds_by_key[ev_key] = (s0, s1)
                expected_event_valid_dur[ev_key] = float(clk.valid_duration(s0, s1))
        if shared_clk is not None:
            shared_clocks_by_rec[str(rec_id)] = shared_clk
            for ev_r in sub_ev.itertuples(index=False):
                expected_event_shared_valid_dur[(str(rec_id), str(ev_r.event_id))] = float(
                    shared_clk.valid_duration(float(ev_r.start_s), float(ev_r.stop_s))
                )

    def _channel_valid_duration(r_id: str, ch_id: str, s0: float, s1: float) -> float | None:
        if r_id not in dur_by_rec:
            return None
        key = (r_id, ch_id)
        c_clk = ch_clock_cache.get(key)
        if c_clk is None:
            c_clk = ExposureClock(
                r_id,
                dur_by_rec[r_id],
                bad_intervals=bad_by_rec.get(r_id),
                pulses=pulses_by_rec.get(r_id),
                retained_channel_ids=(ch_id,),
            )
            ch_clock_cache[key] = c_clk
        return float(c_clk.valid_duration(s0, s1))

    def _vd_tol(ref_vd: float) -> float:
        return max(0.05, 1e-3 * max(float(ref_vd), 1.0))

    declared_sliding_by_rec: dict[str, set[str]] | None = None
    raw_decl = manifest_extra.get("declared_windows_by_recording")
    if isinstance(raw_decl, dict):
        declared_sliding_by_rec = {
            str(k): {str(w) for w in v}
            for k, v in raw_decl.items()
            if isinstance(v, (list, tuple, set))
        }
    expected_analysis_labels: set[str] | None = None
    raw_labels = manifest_extra.get("expected_analysis_labels")
    if isinstance(raw_labels, (list, tuple, set)):
        expected_analysis_labels = {str(x) for x in raw_labels}

    engine_ref = SubjectInferenceEngine(bundle.recordings, inference_unit="auto")
    expected_subjects = set(bundle.recordings[engine_ref.unit_source_column].astype(str).str.strip())
    rec_to_subject = dict(
        zip(
            bundle.recordings["recording_id"].astype(str),
            bundle.recordings[engine_ref.unit_source_column].astype(str).str.strip(),
        )
    )
    nonempty_unit_recordings = {r for r, u in expected_units_by_rec.items() if len(u) > 0}
    nonempty_unit_subjects = {
        rec_to_subject[r] for r in nonempty_unit_recordings if r in rec_to_subject
    }
    zero_unit_subjects = expected_subjects - nonempty_unit_subjects
    raw_decl_pairs_global = manifest_extra.get("expected_subject_stage_pairs")
    declared_pair_subjects = (
        {str(k).strip() for k in raw_decl_pairs_global}
        if isinstance(raw_decl_pairs_global, dict)
        else set()
    )
    subjects_by_group: dict[str, set[str]] = {}
    subjects_by_arm: dict[str, set[str]] = {}
    subjects_by_group_arm: dict[tuple[str, str], set[str]] = {}
    for rec_row in bundle.recordings.itertuples(index=False):
        s_val = str(getattr(rec_row, engine_ref.unit_source_column)).strip()
        g_val = str(getattr(rec_row, "group", "")).strip()
        a_val = str(getattr(rec_row, "treatment_arm", "")).strip()
        if g_val:
            subjects_by_group.setdefault(g_val, set()).add(s_val)
        if a_val:
            subjects_by_arm.setdefault(a_val, set()).add(s_val)
        if g_val and a_val:
            subjects_by_group_arm.setdefault((g_val, a_val), set()).add(s_val)

    protocol_phases_by_subject: dict[str, set[str]] = {s: set() for s in expected_subjects}
    for rec_id, phases in protocol_phases_by_rec.items():
        subj = rec_to_subject.get(rec_id)
        if subj is not None:
            protocol_phases_by_subject.setdefault(subj, set()).update(phases)
    all_proto_phases = set().union(*protocol_phases_by_rec.values()) if protocol_phases_by_rec else set()

    anchor_ref: BaselineAnchor | None = None
    if not ev_table.empty:
        try:
            anchor_ref = BaselineAnchor.from_events(ev_table)
        except ValueError:
            anchor_ref = None
    baseline_ev_keys = (
        set(
            zip(
                anchor_ref.baseline_events["recording_id"].astype(str),
                anchor_ref.baseline_events["event_id"].astype(str),
            )
        )
        if anchor_ref is not None
        else set()
    )
    subject_semantic_caps: dict[str, set[str]] = {s: set() for s in expected_subjects}
    for row in ev_table.itertuples(index=False):
        rec_id = str(row.recording_id)
        subj = rec_to_subject.get(rec_id)
        if subj is None:
            continue
        ev_id = str(row.event_id)
        if (rec_id, ev_id) in baseline_ev_keys:
            subject_semantic_caps[subj].add("baseline")
        else:
            sem = _classify_semantic_stage(
                str(getattr(row, "role", "")),
                str(getattr(row, "phase", "")),
                str(getattr(row, "condition", "")),
            )
            subject_semantic_caps[subj].add(sem)

    rescue_audit_path = out / "disease_rescue_model_audit.json"
    if rescue_audit_path.is_file():
        try:
            audit_payload = json.loads(rescue_audit_path.read_text(encoding="utf-8"))
            if int(audit_payload.get("intervention_rows_in_disease_axis_fit", 0)) != 0:
                issues.append(
                    _issue(
                        "POST_TREATMENT_LEAKAGE_IN_DISEASE_AXIS",
                        rescue_audit_path,
                        f"disease_rescue_model_audit.json reports intervention_rows_in_disease_axis_fit="
                        f"{audit_payload.get('intervention_rows_in_disease_axis_fit')} (must be 0).",
                    )
                )
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            issues.append(
                _issue("UNREADABLE_MODEL_AUDIT", rescue_audit_path, f"Failed reading model audit: {exc}")
            )
    if manifest_extra.get("intervention_rows_in_disease_axis_fit") not in {None, 0}:
        issues.append(
            _issue(
                "POST_TREATMENT_LEAKAGE_IN_DISEASE_AXIS",
                manifest_path,
                f"run_manifest.json reports intervention_rows_in_disease_axis_fit="
                f"{manifest_extra.get('intervention_rows_in_disease_axis_fit')} (must be 0).",
            )
        )

    # 4. Inspect all output tables for pair consistency, pseudoreplication, protocol completeness, and grids
    min_n_required = 6
    if isinstance(manifest, dict):
        cfg_block = manifest.get("config") or {}
        if isinstance(cfg_block, dict) and cfg_block.get("minimum_n_for_test") is not None:
            try:
                min_n_required = max(4, int(cfg_block["minimum_n_for_test"]))
            except (TypeError, ValueError):
                min_n_required = 6

    challenge_events_by_rec: dict[str, set[str]] = {}
    for row in ev_table.itertuples(index=False):
        role_low = str(getattr(row, "role", "")).strip().lower()
        ph_low = str(getattr(row, "phase", "")).strip().lower()
        cond_low = str(getattr(row, "condition", "")).strip().lower()
        txt = f"{ph_low} {cond_low}"
        if role_low in {"challenge_depolarizing", "viability_positive_control"} or _VIABILITY_WORD_RE.search(txt):
            challenge_events_by_rec.setdefault(str(row.recording_id), set()).add(str(row.event_id))

    pulse_subjects = {rec_to_subject[r] for r in pulse_recordings if r in rec_to_subject}
    lfp_eligible_subjects = {rec_to_subject[r] for r in lfp_eligible_recordings if r in rec_to_subject}
    challenge_subjects = {rec_to_subject[r] for r in challenge_events_by_rec if r in rec_to_subject}

    tables, stem_pairs = _discover_unique_tables(out)
    csv_files = sorted(
        p for p in out.rglob("*.csv") if p.is_file() and not _is_hidden_relpath(p, out)
    )
    if not tables:
        issues.append(
            _issue("NO_OUTPUT_TABLES", out, "No .parquet or .csv result tables found in output directory")
        )

    for pq_path, csv_path in stem_pairs:
        try:
            df_pq = read_table(pq_path)
            df_csv = read_table(csv_path)
            if len(df_pq) != len(df_csv) or list(df_pq.columns) != list(df_csv.columns):
                issues.append(
                    _issue(
                        "PARQUET_CSV_MISMATCH",
                        csv_path,
                        f"{pq_path.name} ({len(df_pq)} rows) and {csv_path.name} ({len(df_csv)} rows) are out of sync.",
                    )
                )
        except (OSError, ValueError, KeyError, RuntimeError, pd.errors.ParserError) as exc:
            issues.append(_issue("UNREADABLE_TABLE_PAIR", csv_path, f"Failed comparing Parquet/CSV pair: {exc}"))

    for tbl_path in tables:
        try:
            df = read_table(tbl_path)
        except (OSError, ValueError, KeyError, RuntimeError, pd.errors.ParserError) as exc:
            issues.append(_issue("UNREADABLE_TABLE", tbl_path, f"Failed to read table: {exc}"))
            continue

        cols = set(df.columns)
        is_edge_table = _is_graph_edge_table(cols)
        is_sparse_obs = bool(_SPARSE_OBSERVATION_COLUMNS & cols) or is_edge_table
        is_evoked_table = ({"bin_center_ms", "in_stimulus_blank"} <= cols) or (
            {"n_scheduled_pulses", "n_clean_pulses"} <= cols
        )
        is_challenge_kinetics_table = "challenge_event_id" in cols
        is_lfp_table = ("output_class" in cols) or any(
            c in {"median_psd", "total_band_power"} or c.endswith(("_power", "_relative"))
            for c in cols
        )

        # 4a. Pseudoreplication & underpowered p-value checks on any inferential table
        inf_present = _inferential_columns(cols)
        if inf_present:
            leaked_entities = sorted(
                (_PSEUDOREPLICATION_ENTITY_COLUMNS & cols)
                | ({"source", "target"} if is_edge_table else set())
                | (
                    (_SUB_SUBJECT_SLICE_COLUMNS & cols)
                    if engine_ref.inference_unit_type == "subject"
                    else set()
                )
            )
            if leaked_entities:
                issues.append(
                    _issue(
                        "PSEUDOREPLICATION_VIOLATION",
                        tbl_path,
                        f"Table contains hypothesis-test column(s) {inf_present} alongside sub-subject "
                        f"entity column(s) {leaked_entities}. Aggregate to subject_id / inference_unit_id first.",
                    )
                )
            rep_cols_present = [c for c in _REPLICATE_COUNT_COLUMNS if c in cols]
            for rc in rep_cols_present:
                rc_vals = pd.to_numeric(df[rc], errors="coerce").dropna()
                if not rc_vals.empty and float(rc_vals.max()) > float(len(expected_subjects)):
                    issues.append(
                        _issue(
                            "PSEUDOREPLICATION_VIOLATION",
                            tbl_path,
                            f"Inferential table reports {rc}={int(rc_vals.max())}, exceeding total declared "
                            f"biological replicates ({len(expected_subjects)}) in recordings.csv.",
                        )
                    )
                if not df.empty:
                    single_stratum_rc = rc in {
                        "n_pairs",
                        "n_subjects",
                        "n_animals",
                        "n_donors",
                        "n_replicates",
                        "n_experimental_units",
                        "n_paired_subjects",
                        "n_obs",
                        "n",
                    }
                    is_two_group_row = bool(
                        {"group_a", "group_b"} & cols or {"reference_group", "comparison_group"} & cols
                    )
                    stratum_violations: list[str] = []
                    for _, row_s in df.iterrows():
                        obs_n = pd.to_numeric(pd.Series([row_s[rc]]), errors="coerce").iloc[0]
                        if not np.isfinite(obs_n):
                            continue
                        g_v = str(row_s["group"]).strip() if "group" in cols and pd.notna(row_s["group"]) else ""
                        a_v = (
                            str(row_s["treatment_arm"]).strip()
                            if "treatment_arm" in cols and pd.notna(row_s["treatment_arm"])
                            else ""
                        )
                        v_v = (
                            str(row_s["vehicle_arm"]).strip()
                            if "vehicle_arm" in cols and pd.notna(row_s["vehicle_arm"])
                            else ""
                        )
                        ceil_n: int | None = None
                        ceil_label = ""
                        if rc == "n_treatment_subjects" and a_v:
                            if g_v and (g_v, a_v) in subjects_by_group_arm:
                                ceil_n = len(subjects_by_group_arm[(g_v, a_v)])
                                ceil_label = f"group={g_v},treatment_arm={a_v}"
                            elif a_v in subjects_by_arm:
                                ceil_n = len(subjects_by_arm[a_v])
                                ceil_label = f"treatment_arm={a_v}"
                        elif rc == "n_vehicle_subjects" and v_v:
                            if g_v and (g_v, v_v) in subjects_by_group_arm:
                                ceil_n = len(subjects_by_group_arm[(g_v, v_v)])
                                ceil_label = f"group={g_v},vehicle_arm={v_v}"
                            elif v_v in subjects_by_arm:
                                ceil_n = len(subjects_by_arm[v_v])
                                ceil_label = f"vehicle_arm={v_v}"
                        elif rc in {"n_group_a", "n_first", "n_reference_subjects"} and is_two_group_row:
                            ga_col = "group_a" if "group_a" in cols else ("reference_group" if "reference_group" in cols else None)
                            ga_v = str(row_s[ga_col]).strip() if ga_col and pd.notna(row_s[ga_col]) else ""
                            if ga_v and ga_v in subjects_by_group:
                                ceil_n = len(subjects_by_group[ga_v])
                                ceil_label = f"{ga_col}={ga_v}"
                        elif rc in {"n_group_b", "n_second", "n_comparison_subjects"} and is_two_group_row:
                            gb_col = "group_b" if "group_b" in cols else ("comparison_group" if "comparison_group" in cols else None)
                            gb_v = str(row_s[gb_col]).strip() if gb_col and pd.notna(row_s[gb_col]) else ""
                            if gb_v and gb_v in subjects_by_group:
                                ceil_n = len(subjects_by_group[gb_v])
                                ceil_label = f"{gb_col}={gb_v}"
                        elif single_stratum_rc and "vehicle_arm" not in cols:
                            if g_v and a_v and (g_v, a_v) in subjects_by_group_arm:
                                ceil_n = len(subjects_by_group_arm[(g_v, a_v)])
                                ceil_label = f"group={g_v},treatment_arm={a_v}"
                            elif a_v and a_v in subjects_by_arm:
                                ceil_n = len(subjects_by_arm[a_v])
                                ceil_label = f"treatment_arm={a_v}"
                            elif g_v and not is_two_group_row and g_v in subjects_by_group:
                                ceil_n = len(subjects_by_group[g_v])
                                ceil_label = f"group={g_v}"
                            elif is_two_group_row:
                                ga_col = "group_a" if "group_a" in cols else ("reference_group" if "reference_group" in cols else None)
                                gb_col = "group_b" if "group_b" in cols else ("comparison_group" if "comparison_group" in cols else None)
                                ga_v = str(row_s[ga_col]).strip() if ga_col and pd.notna(row_s[ga_col]) else ""
                                gb_v = str(row_s[gb_col]).strip() if gb_col and pd.notna(row_s[gb_col]) else ""
                                if ga_v in subjects_by_group and gb_v in subjects_by_group:
                                    ceil_n = len(subjects_by_group[ga_v] | subjects_by_group[gb_v])
                                    ceil_label = f"{ga_v}+{gb_v}"
                        if ceil_n is not None and float(obs_n) > float(ceil_n):
                            stratum_violations.append(f"{rc}={int(obs_n)} > {ceil_n} ({ceil_label})")
                    if stratum_violations:
                        issues.append(
                            _issue(
                                "PSEUDOREPLICATION_VIOLATION",
                                tbl_path,
                                f"Inferential table exceeds within-stratum biological replicate count(s): "
                                f"{', '.join(stratum_violations[:5])}.",
                            )
                        )
            # Catch finite inferential claims without replicate counts, all-NaN counts, OR below minimum_n_for_test
            if not df.empty:
                any_finite_inf = _row_has_inferential_claim(df, inf_present)
                if any_finite_inf.any():
                    if not rep_cols_present:
                        issues.append(
                            _issue(
                                "MISSING_REPLICATE_COUNT_ON_INFERENTIAL_TABLE",
                                tbl_path,
                                f"Inferential table reports finite inferential claims ({inf_present}) without any "
                                f"biological replicate count column (e.g. n_pairs, n_subjects).",
                            )
                        )
                    else:
                        finite_rows = df.loc[any_finite_inf]
                        has_any_finite_rc = pd.Series(False, index=finite_rows.index)
                        for rc in rep_cols_present:
                            has_any_finite_rc |= pd.to_numeric(finite_rows[rc], errors="coerce").notna()
                        if (~has_any_finite_rc).any():
                            issues.append(
                                _issue(
                                    "MISSING_REPLICATE_COUNT_ON_INFERENTIAL_TABLE",
                                    tbl_path,
                                    f"Inferential table emits finite inferential claims ({inf_present}) on "
                                    f"{int((~has_any_finite_rc).sum())} row(s) where all replicate count column(s) "
                                    f"{rep_cols_present} are NaN/missing.",
                                )
                            )
                        two_arm_pairs = (
                            ("n_vehicle_subjects", "n_treatment_subjects"),
                            ("n_group_a", "n_group_b"),
                            ("n_first", "n_second"),
                            ("n_reference_subjects", "n_comparison_subjects"),
                        )
                        paired_rc_cols = [
                            c for c in ("n_pairs", "n_paired_subjects") if c in cols
                        ]
                        has_explicit_two_arm_pair = False
                        for col_a, col_b in two_arm_pairs:
                            if col_a in cols and col_b in cols:
                                has_explicit_two_arm_pair = True
                                a_na = pd.to_numeric(finite_rows[col_a], errors="coerce").isna()
                                b_na = pd.to_numeric(finite_rows[col_b], errors="coerce").isna()
                                pair_missing = a_na | b_na
                                if paired_rc_cols:
                                    both_na = a_na & b_na
                                    has_paired_rc = pd.Series(False, index=finite_rows.index)
                                    for pc in paired_rc_cols:
                                        has_paired_rc |= pd.to_numeric(
                                            finite_rows[pc], errors="coerce"
                                        ).notna()
                                    pair_missing = pair_missing & ~(both_na & has_paired_rc)
                                if pair_missing.any():
                                    issues.append(
                                        _issue(
                                            "MISSING_REPLICATE_COUNT_ON_INFERENTIAL_TABLE",
                                            tbl_path,
                                            f"Inferential table emits finite inferential claims ({inf_present}) on "
                                            f"{int(pair_missing.sum())} row(s) where two-arm replicate count pair "
                                            f"({col_a}, {col_b}) has NaN/missing value(s).",
                                        )
                                    )
                        underpowered_cols: list[str] = []
                        for rc in rep_cols_present:
                            sub_rows = finite_rows
                            if rc == "n_paired_subjects" and len(rep_cols_present) > 1:
                                if "test_status" in finite_rows.columns:
                                    status_s = finite_rows["test_status"].astype(str)
                                    is_pure_paired = (
                                        status_s.str.contains(r"wilcoxon|(?:^|[^a-z])paired(?:[^a-z]|$)", case=False, na=False, regex=True)
                                        & ~status_s.str.contains(r"unpaired|partially_paired", case=False, na=False, regex=True)
                                    )
                                    sub_rows = finite_rows.loc[is_pure_paired]
                                else:
                                    sub_rows = finite_rows.loc[
                                        pd.to_numeric(finite_rows[rc], errors="coerce").fillna(0) > 0
                                    ]
                            vals = pd.to_numeric(sub_rows[rc], errors="coerce").dropna()
                            if not vals.empty and float(vals.min()) < float(min_n_required):
                                underpowered_cols.append(f"{rc}={int(vals.min())}")
                        # Also enforce per-group floor when two-group contrasts report only combined `n_obs`/`n`
                        if not has_explicit_two_arm_pair and (
                            {"group_a", "group_b"} <= cols or {"reference_group", "comparison_group"} <= cols
                        ):
                            ga_col = "group_a" if "group_a" in cols else "reference_group"
                            gb_col = "group_b" if "group_b" in cols else "comparison_group"
                            for _, row_f in finite_rows.iterrows():
                                ga_v = str(row_f[ga_col]).strip() if pd.notna(row_f[ga_col]) else ""
                                gb_v = str(row_f[gb_col]).strip() if pd.notna(row_f[gb_col]) else ""
                                if ga_v and gb_v and ga_v != gb_v and ga_v in subjects_by_group and gb_v in subjects_by_group:
                                    min_arm_n = min(len(subjects_by_group[ga_v]), len(subjects_by_group[gb_v]))
                                    if min_arm_n < min_n_required:
                                        underpowered_cols.append(f"min_group_n({ga_v},{gb_v})={min_arm_n}")
                                        break
                        if underpowered_cols:
                            issues.append(
                                _issue(
                                    "UNDERPOWERED_PVALUE_REPORTED",
                                    tbl_path,
                                    f"Inferential table emits finite inferential claims ({inf_present}) with replicate count "
                                    f"below minimum_n_for_test={min_n_required}: {', '.join(underpowered_cols)}.",
                                )
                            )

        # 4b. Subject-level table checks: no duplicate rows + complete subjects & expected stages
        sub_entity_present = bool(_PSEUDOREPLICATION_ENTITY_COLUMNS & cols) or is_edge_table
        if {"inference_unit_id", "analysis_label"} <= cols and not sub_entity_present and not inf_present:
            stratum_candidates = (
                "group",
                "treatment_arm",
                "waveform_cluster",
                "hier_leaf",
                "baseline_activity_cluster",
                "activity_pattern",
                "phenotype",
                "view",
                "band",
                "phase_band",
                "amp_band",
                "distance_bin",
                "stratum",
            )
            extra_keys = [c for c in stratum_candidates if c in cols]
            key_cols = ["inference_unit_id", "analysis_label", *extra_keys]
            if df.duplicated(key_cols).any():
                issues.append(
                    _issue(
                        "DUPLICATE_INFERENCE_ROWS",
                        tbl_path,
                        f"Table has duplicate rows for biological replicate keys {key_cols} (unrolled slices).",
                    )
                )
            obs_subjects = set(df["inference_unit_id"].astype(str))
            if is_challenge_kinetics_table and challenge_subjects:
                exp_subjects_for_tbl = challenge_subjects
            elif is_evoked_table and pulse_subjects:
                exp_subjects_for_tbl = pulse_subjects
            elif is_lfp_table and lfp_eligible_subjects:
                exp_subjects_for_tbl = lfp_eligible_subjects
            else:
                exp_subjects_for_tbl = expected_subjects
                if (
                    nonempty_unit_subjects
                    and zero_unit_subjects
                    and not (zero_unit_subjects & declared_pair_subjects)
                    and (
                        "n_entities_aggregated" in cols
                        or (
                            obs_subjects <= nonempty_unit_subjects
                            and (exp_subjects_for_tbl - obs_subjects) <= zero_unit_subjects
                        )
                    )
                ):
                    exp_subjects_for_tbl = exp_subjects_for_tbl & nonempty_unit_subjects
            missing_subj = sorted(exp_subjects_for_tbl - obs_subjects)
            if missing_subj:
                issues.append(
                    _issue(
                        "MISSING_PROTOCOL_SUBJECTS",
                        tbl_path,
                        f"Subject table dropped biological replicate(s) {missing_subj} declared in recordings.csv.",
                    )
                )
            obs_labels = set(df["analysis_label"].astype(str))
            obs_pairs = set(
                zip(
                    df["inference_unit_id"].astype(str).str.strip(),
                    df["analysis_label"].astype(str).str.strip(),
                )
            )
            if tbl_path.stem not in {"subject_pkpd_kinetics"} and obs_labels != {"washin_pkpd"}:
                if expected_analysis_labels is not None:
                    if obs_labels <= expected_analysis_labels and obs_labels != expected_analysis_labels:
                        missing_labs = sorted(expected_analysis_labels - obs_labels)
                        issues.append(
                            _issue(
                                "MISSING_PROTOCOL_STAGES",
                                tbl_path,
                                f"Subject table is missing declared analysis stage(s) {missing_labs}.",
                            )
                        )
                else:
                    if len(all_proto_phases) >= 2 and obs_labels < all_proto_phases:
                        missing_phases = sorted(all_proto_phases - obs_labels)
                        issues.append(
                            _issue(
                                "MISSING_PROTOCOL_STAGES",
                                tbl_path,
                                f"Subject table dropped protocol phase(s) {missing_phases} from bundle.events.",
                            )
                        )

                target_labels = expected_analysis_labels if expected_analysis_labels is not None else obs_labels
                expected_pairs: set[tuple[str, str]] = set()
                raw_decl_pairs = manifest_extra.get("expected_subject_stage_pairs")
                if isinstance(raw_decl_pairs, dict):
                    for s_key, labs in raw_decl_pairs.items():
                        s_norm = str(s_key).strip()
                        if s_norm in exp_subjects_for_tbl and isinstance(labs, (list, tuple, set)):
                            for lab in labs:
                                expected_pairs.add((s_norm, str(lab).strip()))
                    if all_proto_phases and len(target_labels) >= 2:
                        for subj in exp_subjects_for_tbl:
                            caps = subject_semantic_caps.get(subj, set())
                            subj_decl_sems = {
                                _classify_semantic_stage("", lab)
                                for s_k, lab in expected_pairs
                                if s_k == subj
                            }
                            for req_sem in ("baseline", "treatment"):
                                if req_sem in caps and req_sem not in subj_decl_sems:
                                    matching_targets = [
                                        t for t in target_labels if _classify_semantic_stage("", t) == req_sem
                                    ]
                                    if len(matching_targets) == 1:
                                        expected_pairs.add((subj, matching_targets[0]))
                elif all_proto_phases and obs_labels <= all_proto_phases and target_labels <= all_proto_phases:
                    for subj in exp_subjects_for_tbl:
                        for ph in protocol_phases_by_subject.get(subj, set()):
                            expected_pairs.add((subj, ph))
                elif all_proto_phases and (obs_labels - {"baseline"}) <= all_proto_phases and (target_labels - {"baseline"}) <= all_proto_phases:
                    for subj in exp_subjects_for_tbl:
                        if "baseline" in target_labels and "baseline" in subject_semantic_caps.get(subj, set()):
                            expected_pairs.add((subj, "baseline"))
                        for ph in protocol_phases_by_subject.get(subj, set()):
                            if ph in target_labels:
                                expected_pairs.add((subj, ph))
                elif len(target_labels) >= 2:
                    for subj in exp_subjects_for_tbl:
                        caps = subject_semantic_caps.get(subj, set())
                        for lab in target_labels:
                            sem = _classify_semantic_stage("", lab)
                            if sem in caps:
                                expected_pairs.add((subj, lab))

                missing_pairs = sorted(expected_pairs - obs_pairs)
                if missing_pairs:
                    preview = ", ".join(f"({subj}, {lbl})" for subj, lbl in missing_pairs[:8])
                    suffix = f" (+{len(missing_pairs) - 8} more)" if len(missing_pairs) > 8 else ""
                    issues.append(
                        _issue(
                            "MISSING_SUBJECT_STAGE_PAIRS",
                            tbl_path,
                            f"Subject table is missing {len(missing_pairs)} expected (inference_unit_id, analysis_label) "
                            f"pair(s): {preview}{suffix}.",
                        )
                    )

        # 4c. Recording-level completeness on any non-sparse table carrying `recording_id`
        if "recording_id" in cols and not is_sparse_obs and not inf_present:
            obs_recs = set(df["recording_id"].astype(str))
            if is_challenge_kinetics_table and challenge_events_by_rec:
                exp_recs_for_tbl = set(challenge_events_by_rec.keys())
            elif is_evoked_table and pulse_recordings:
                exp_recs_for_tbl = pulse_recordings
            elif is_lfp_table and lfp_eligible_recordings:
                exp_recs_for_tbl = lfp_eligible_recordings
            else:
                exp_recs_for_tbl = expected_recordings
            if "unit_id" in cols and nonempty_unit_recordings:
                exp_recs_for_tbl = exp_recs_for_tbl & nonempty_unit_recordings
            missing_recs = sorted(exp_recs_for_tbl - obs_recs)
            if missing_recs:
                issues.append(
                    _issue(
                        "MISSING_PROTOCOL_RECORDINGS",
                        tbl_path,
                        f"Table is missing recording(s) {missing_recs} from bundle_lock.json.",
                    )
                )

        # 4d. Protocol window completeness on any non-sparse `(recording_id, event_id/window_id)` table
        win_cols = [c for c in _GRID_WINDOW_COLUMNS if c in cols]
        if "recording_id" in cols and win_cols and not is_sparse_obs and not inf_present and not is_evoked_table:
            win_col = win_cols[0]
            is_sliding_table = ("parent_event_id" in cols) or ("bin_rank" in cols) or (win_col == "window_id")
            for rec_id, rec_grp in df.groupby(df["recording_id"].astype(str), sort=False):
                if rec_id not in expected_recordings:
                    continue
                obs_windows = set(rec_grp[win_col].astype(str))
                if is_challenge_kinetics_table:
                    if declared_sliding_by_rec is not None and rec_id in declared_sliding_by_rec:
                        missing_sw = sorted(declared_sliding_by_rec[rec_id] - obs_windows)
                        if missing_sw:
                            issues.append(
                                _issue(
                                    "MISSING_DECLARED_WINDOWS",
                                    tbl_path,
                                    f"Recording {rec_id!r} is missing {len(missing_sw)} declared challenge window(s): {missing_sw[:5]}",
                                )
                            )
                    expected_ch_evs = challenge_events_by_rec.get(rec_id, set())
                    if expected_ch_evs:
                        obs_ch_evs = set(rec_grp["challenge_event_id"].astype(str))
                        missing_ch = sorted(expected_ch_evs - obs_ch_evs)
                        if missing_ch:
                            issues.append(
                                _issue(
                                    "MISSING_PROTOCOL_WINDOWS",
                                    tbl_path,
                                    f"Recording {rec_id!r} dropped challenge event_id(s) {missing_ch} in challenge kinetics table.",
                                )
                            )
                elif is_sliding_table:
                    if declared_sliding_by_rec is None or rec_id not in declared_sliding_by_rec:
                        issues.append(
                            _issue(
                                "UNDECLARED_SLIDING_WINDOWS",
                                tbl_path,
                                f"Sliding-window table {tbl_path.name} has no declared_windows_by_recording[{rec_id!r}] in run_manifest.json.",
                            )
                        )
                    else:
                        missing_sw = sorted(declared_sliding_by_rec[rec_id] - obs_windows)
                        if missing_sw:
                            issues.append(
                                _issue(
                                    "MISSING_DECLARED_WINDOWS",
                                    tbl_path,
                                    f"Recording {rec_id!r} is missing {len(missing_sw)} declared sliding window(s): {missing_sw[:5]}",
                                )
                            )
                    if "parent_event_id" in cols:
                        obs_parents = set(rec_grp["parent_event_id"].astype(str))
                        missing_parents = sorted(protocol_events_by_rec[rec_id] - obs_parents)
                        if missing_parents:
                            issues.append(
                                _issue(
                                    "MISSING_PROTOCOL_WINDOWS",
                                    tbl_path,
                                    f"Recording {rec_id!r} dropped protocol phase event_id(s) {missing_parents} in sliding-window table.",
                                )
                            )
                    ent_key = [c for c in _GRID_ENTITY_COLUMNS if c in cols][:1]
                    if "bin_rank" in cols:
                        dup_bin_mask = rec_grp.duplicated([*ent_key, "bin_rank"])
                        if dup_bin_mask.any():
                            dup_bins = sorted(rec_grp.loc[dup_bin_mask, "bin_rank"].astype(str).unique().tolist())
                            issues.append(
                                _issue(
                                    "DUPLICATE_STAGE_WINDOW_BIN",
                                    tbl_path,
                                    f"Recording {rec_id!r} has duplicate stage window bin_rank value(s) "
                                    f"{dup_bins[:8]} within the same {'entity' if ent_key else 'recording'}.",
                                )
                            )
                    if {"pkpd_epoch", "epoch_bin_index"} <= cols:
                        finite_idx = rec_grp.loc[pd.to_numeric(rec_grp["epoch_bin_index"], errors="coerce").notna()]
                        if not finite_idx.empty:
                            dup_ep_mask = finite_idx.duplicated([*ent_key, "pkpd_epoch", "epoch_bin_index"])
                            if dup_ep_mask.any():
                                dup_pairs = sorted(
                                    {
                                        f"{ep}:{idx}"
                                        for ep, idx in zip(
                                            finite_idx.loc[dup_ep_mask, "pkpd_epoch"].astype(str),
                                            finite_idx.loc[dup_ep_mask, "epoch_bin_index"].astype(str),
                                        )
                                    }
                                )
                                issues.append(
                                    _issue(
                                        "DUPLICATE_STAGE_WINDOW_BIN",
                                        tbl_path,
                                        f"Recording {rec_id!r} has duplicate (pkpd_epoch, epoch_bin_index) value(s) "
                                        f"{dup_pairs[:8]} within the same {'entity' if ent_key else 'recording'}.",
                                    )
                                )
                else:
                    expected_evs = protocol_events_by_rec[rec_id]
                    missing_evs = sorted(expected_evs - obs_windows)
                    if missing_evs:
                        issues.append(
                            _issue(
                                "MISSING_PROTOCOL_WINDOWS",
                                tbl_path,
                                f"Recording {rec_id!r} is missing locked protocol event_id(s) {missing_evs} from bundle.events.",
                            )
                        )

        # 4e. Event- and sliding-window ExposureClock valid_duration_s checks (tightened tolerance + unit-channel exact)
        is_sliding_like = ("parent_event_id" in cols) or ("bin_rank" in cols) or ("window_id" in cols)
        is_channel_local = ("channel_id" in cols) or ("electrode_id" in cols)
        has_unit_id = "unit_id" in cols
        if (
            {"recording_id", "event_id", "valid_duration_s"} <= cols
            and not is_sliding_like
            and not is_evoked_table
            and not is_challenge_kinetics_table
            and not is_sparse_obs
            and not inf_present
            and expected_event_valid_dur
        ):
            v_num = pd.to_numeric(df["valid_duration_s"], errors="coerce")
            ch_series = (
                df["channel_id"].astype(str)
                if "channel_id" in cols
                else (df["electrode_id"].astype(str) if "electrode_id" in cols else None)
            )
            u_series = df["unit_id"].astype(str) if has_unit_id else None
            n_unmasked = 0
            for idx_i, (r_id_val, e_id_val, obs_vd) in enumerate(
                zip(df["recording_id"].astype(str), df["event_id"].astype(str), v_num)
            ):
                exp_vd = expected_event_valid_dur.get((r_id_val, e_id_val))
                if exp_vd is None or not np.isfinite(obs_vd):
                    continue
                tol = _vd_tol(exp_vd)
                obs_f = float(obs_vd)
                if is_channel_local:
                    exp_shared = expected_event_shared_valid_dur.get((r_id_val, e_id_val), exp_vd)
                    tol_hi = _vd_tol(exp_shared)
                    if (
                        "channel_id" in cols
                        and ch_series is not None
                        and ch_series.iloc[idx_i] in good_ch_by_rec.get(r_id_val, set())
                        and (r_id_val, e_id_val) in event_bounds_by_key
                    ):
                        s0, s1 = event_bounds_by_key[(r_id_val, e_id_val)]
                        exp_ch = _channel_valid_duration(r_id_val, ch_series.iloc[idx_i], s0, s1)
                        tol_ch = _vd_tol(exp_ch) if exp_ch is not None else tol
                        mismatch = (
                            abs(obs_f - exp_vd) > tol
                            and (exp_ch is None or abs(obs_f - exp_ch) > tol_ch)
                        )
                    else:
                        mismatch = (obs_f < exp_vd - tol) or (obs_f > exp_shared + tol_hi)
                elif has_unit_id and u_series is not None:
                    if abs(obs_f - exp_vd) <= tol:
                        mismatch = False
                    else:
                        ch_mapped = unit_ch_map_by_rec.get(r_id_val, {}).get(u_series.iloc[idx_i])
                        if ch_mapped is not None and (r_id_val, e_id_val) in event_bounds_by_key:
                            s0, s1 = event_bounds_by_key[(r_id_val, e_id_val)]
                            exp_ch = _channel_valid_duration(r_id_val, ch_mapped, s0, s1)
                            mismatch = exp_ch is None or abs(obs_f - exp_ch) > _vd_tol(exp_ch)
                        else:
                            mismatch = True
                else:
                    mismatch = abs(obs_f - exp_vd) > tol
                if mismatch:
                    n_unmasked += 1
            if n_unmasked > 0:
                issues.append(
                    _issue(
                        "UNMASKED_VALID_DURATION_DENOMINATOR",
                        tbl_path,
                        f"{n_unmasked} row(s) report valid_duration_s inconsistent with the mask-exact ExposureClock "
                        "clean duration (possible unmasked stop_s - start_s or over-masked demoted-channel denominator).",
                    )
                )
        elif (
            is_sliding_like
            and {"recording_id", "start_s", "stop_s", "valid_duration_s"} <= cols
            and not is_evoked_table
            and not is_sparse_obs
            and not inf_present
            and clocks_by_rec
        ):
            dedup_cols = ["recording_id", "start_s", "stop_s", "valid_duration_s"]
            if "channel_id" in cols:
                dedup_cols.append("channel_id")
            elif has_unit_id:
                dedup_cols.append("unit_id")
            dedup_wins = df[dedup_cols].drop_duplicates()
            n_unmasked_sw = 0
            for w_row in dedup_wins.itertuples(index=False):
                r_id_val = str(w_row.recording_id)
                clk = clocks_by_rec.get(r_id_val)
                if clk is None:
                    continue
                s0 = float(w_row.start_s)
                s1 = float(w_row.stop_s)
                obs_vd = float(w_row.valid_duration_s)
                if not (np.isfinite(s0) and np.isfinite(s1) and np.isfinite(obs_vd)):
                    continue
                exp_vd = float(clk.valid_duration(s0, s1))
                tol = _vd_tol(exp_vd)
                if is_channel_local:
                    s_clk = shared_clocks_by_rec.get(r_id_val)
                    exp_shared = float(s_clk.valid_duration(s0, s1)) if s_clk is not None else exp_vd
                    tol_hi = _vd_tol(exp_shared)
                    if "channel_id" in cols and str(w_row.channel_id) in good_ch_by_rec.get(r_id_val, set()):
                        exp_ch = _channel_valid_duration(r_id_val, str(w_row.channel_id), s0, s1)
                        mismatch = (
                            abs(obs_vd - exp_vd) > tol
                            and (exp_ch is None or abs(obs_vd - exp_ch) > _vd_tol(exp_ch))
                        )
                    else:
                        mismatch = (obs_vd < exp_vd - tol) or (obs_vd > exp_shared + tol_hi)
                elif has_unit_id:
                    if abs(obs_vd - exp_vd) <= tol:
                        mismatch = False
                    else:
                        ch_mapped = unit_ch_map_by_rec.get(r_id_val, {}).get(str(w_row.unit_id))
                        if ch_mapped is not None:
                            exp_ch = _channel_valid_duration(r_id_val, ch_mapped, s0, s1)
                            mismatch = exp_ch is None or abs(obs_vd - exp_ch) > _vd_tol(exp_ch)
                        else:
                            mismatch = True
                else:
                    mismatch = abs(obs_vd - exp_vd) > tol
                if mismatch:
                    n_unmasked_sw += 1
            if n_unmasked_sw > 0:
                issues.append(
                    _issue(
                        "UNMASKED_VALID_DURATION_DENOMINATOR",
                        tbl_path,
                        f"{n_unmasked_sw} sliding window(s) report valid_duration_s inconsistent with ExposureClock "
                        "mask-exact clean duration for [start_s, stop_s].",
                    )
                )

        # 4e2. Check baseline `_within_entity_scaled <= 1.0 + 1e-6` on non-sliding event tables
        scaled_cols = [c for c in cols if c.endswith("_within_entity_scaled")]
        if (
            scaled_cols
            and {"recording_id", "event_id"} <= cols
            and not is_sliding_like
            and not is_sparse_obs
            and not inf_present
            and baseline_ev_keys
        ):
            is_base_row = pd.Series(
                [
                    (str(r), str(e)) in baseline_ev_keys
                    for r, e in zip(df["recording_id"], df["event_id"])
                ],
                index=df.index,
            )
            if is_base_row.any():
                for sc in scaled_cols:
                    b_vals = pd.to_numeric(df.loc[is_base_row, sc], errors="coerce").dropna()
                    if not b_vals.empty and float(b_vals.max()) > 1.0 + 1e-6:
                        issues.append(
                            _issue(
                                "BASELINE_SCALING_POST_LEAKAGE",
                                tbl_path,
                                f"Column {sc!r} exceeds 1.0 on verified baseline rows (max={float(b_vals.max()):.4f}); "
                                "within-entity scaling denominator must be fitted strictly on baseline rows.",
                            )
                        )

        # 4f. Entity x Window rate table invariants + decoupled rectangular grid & curated roster checks
        rate_cols = sorted(c for c in cols if c in _RATE_COLUMNS or _RATE_COL_RE.search(c))
        ent_cols = [c for c in _GRID_ENTITY_COLUMNS if c in cols]
        if (
            "recording_id" in cols
            and rate_cols
            and ent_cols
            and win_cols
            and not is_evoked_table
            and not is_sparse_obs
            and not inf_present
        ):
            ent_col = ent_cols[0]
            win_col = win_cols[0]
            if "valid_duration_s" not in cols:
                issues.append(
                    _issue(
                        "MISSING_VALID_DURATION",
                        tbl_path,
                        f"Rate table has {rate_cols} at ({ent_col}, {win_col}) granularity without 'valid_duration_s'.",
                    )
                )
            else:
                val_dur = pd.to_numeric(df["valid_duration_s"], errors="coerce")
                zero_dur = val_dur <= 0.0
                for rc in rate_cols:
                    r_vals = pd.to_numeric(df[rc], errors="coerce")
                    if (zero_dur & r_vals.notna()).any():
                        issues.append(
                            _issue(
                                "FAKE_ZERO_RATE_ON_UNOBSERVED_WINDOW",
                                tbl_path,
                                f"Column {rc!r} reports finite values where valid_duration_s <= 0 (must be NaN).",
                            )
                        )
                is_unaggregated_unit_rate = (
                    "firing_rate_hz" in cols
                    and "n_entities_aggregated" not in cols
                    and "inference_unit_id" not in cols
                )
                if is_unaggregated_unit_rate and "n_spikes" not in cols:
                    issues.append(
                        _issue(
                            "MISSING_SPIKE_COUNTS_FOR_RATE_AUDIT",
                            tbl_path,
                            f"Unaggregated entity-window firing_rate_hz table at ({ent_col}, {win_col}) "
                            "granularity must retain 'n_spikes' for arithmetic verification.",
                        )
                    )
                if is_unaggregated_unit_rate and {"n_spikes", "valid_duration_s", "firing_rate_hz"} <= cols:
                    n_sp = pd.to_numeric(df["n_spikes"], errors="coerce").to_numpy(float)
                    v_dur = val_dur.to_numpy(float)
                    fr = pd.to_numeric(df["firing_rate_hz"], errors="coerce").to_numpy(float)
                    check_mask = np.isfinite(n_sp) & np.isfinite(v_dur) & (v_dur > 0.0) & np.isfinite(fr)
                    if np.any(check_mask):
                        expected_fr = n_sp[check_mask] / v_dur[check_mask]
                        bad_arith = ~np.isclose(fr[check_mask], expected_fr, rtol=1e-2, atol=1e-4)
                        if np.any(bad_arith):
                            n_bad = int(np.count_nonzero(bad_arith))
                            issues.append(
                                _issue(
                                    "FIRING_RATE_ARITHMETIC_MISMATCH",
                                    tbl_path,
                                    f"{n_bad} row(s) violate firing_rate_hz == n_spikes / valid_duration_s "
                                    "(possible unmasked duration denominator or stale rate calculation).",
                                )
                            )

        if (
            "recording_id" in cols
            and ent_cols
            and win_cols
            and not is_evoked_table
            and not is_sparse_obs
            and not inf_present
        ):
            ent_col = ent_cols[0]
            win_col = win_cols[0]
            for rec_id, rec_grp in df.groupby(df["recording_id"].astype(str), sort=False):
                obs_entities = set(rec_grp[ent_col].astype(str))
                obs_windows = set(rec_grp[win_col].astype(str))
                expected_n = len(obs_entities) * len(obs_windows)
                if len(rec_grp) != expected_n or rec_grp.duplicated([ent_col, win_col]).any():
                    issues.append(
                        _issue(
                            "INCOMPLETE_ENTITY_WINDOW_GRID",
                            tbl_path,
                            f"Recording {rec_id!r} has {len(rec_grp)} rows for {len(obs_entities)} {ent_col}(s) x "
                            f"{len(obs_windows)} {win_col}(s) (expected rectangular {expected_n} rows; "
                            "silent 0-Hz windows must not be dropped).",
                        )
                    )
                if ent_col == "unit_id" and rec_id in expected_units_by_rec:
                    expected_roster = expected_units_by_rec[rec_id]
                    missing_units = sorted(expected_roster - obs_entities)
                    if missing_units:
                        issues.append(
                            _issue(
                                "SILENT_UNITS_DROPPED",
                                tbl_path,
                                f"Recording {rec_id!r} dropped curated unit(s) {missing_units[:10]} from {tbl_path.name} "
                                "(active-only filtering biases population rates upward).",
                            )
                        )

        if "recording_id" in cols and "unit_id" in cols and not is_sparse_obs and not inf_present:
            for rec_id, rec_grp in df.groupby(df["recording_id"].astype(str), sort=False):
                if rec_id not in expected_units_by_rec:
                    continue
                obs_units = set(rec_grp["unit_id"].astype(str))
                extra_units = sorted(obs_units - expected_units_by_rec[rec_id])
                if extra_units:
                    issues.append(
                        _issue(
                            "UNCURATED_OR_EXCLUDED_UNITS_PRESENT",
                            tbl_path,
                            f"Recording {rec_id!r} includes non-curated/excluded unit(s) {extra_units[:10]} "
                            f"outside approved tiers {list(resolved_tiers)} in {tbl_path.name}.",
                        )
                    )

    # 5. Check figure files (recursively across output_dir) and paired CSV source data
    fig_files = sorted(
        p
        for p in out.rglob("*")
        if p.is_file()
        and not _is_hidden_relpath(p, out)
        and p.suffix.lower() in {".svg", ".png", ".pdf"}
    )
    for fig_path in fig_files:
        if fig_path.stat().st_size == 0:
            issues.append(_issue("EMPTY_FIGURE_FILE", fig_path, f"Figure file is empty (0 bytes): {fig_path.name}"))

    if fig_files:
        nonempty_csvs: list[Path] = []
        for p in csv_files:
            if p.stat().st_size == 0:
                continue
            try:
                row_count = len(read_table(p))
            except (OSError, ValueError, KeyError, RuntimeError, pd.errors.ParserError):
                row_count = 0
            if row_count >= 1:
                nonempty_csvs.append(p)
        if not nonempty_csvs:
            issues.append(
                _issue(
                    "MISSING_SOURCE_DATA_CSV",
                    out,
                    "Figures were generated in figures/, but no .csv source-data table with >= 1 data row exists alongside them.",
                )
            )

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
