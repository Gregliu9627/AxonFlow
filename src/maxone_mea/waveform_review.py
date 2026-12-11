"""Human-in-the-loop spike waveform review.

Two stages joined by a frozen index table:

1. ``export`` renders every candidate unit's mean waveform (with a 10-90%
   spread band) into one self-contained HTML page. Waveforms travel as compact
   JSON and are drawn as inline SVG in the browser, which keeps a page of
   several hundred units around a megabyte instead of the tens of megabytes a
   rendered-image-per-unit page would need.
2. ``apply`` turns the reviewer's marks into a curated quality-metrics table.

The review semantics are deliberately fail-open: **an unmarked unit passes**.
Marking a unit means "delete this one", so an interrupted review can only ever
retain units, never silently discard them.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


MANUAL_EXCLUDED_TIER = "manual_excluded_waveform"
MANUAL_REVIEW_REASON = "manual spike waveform review: delete"
DECISION_DELETE = "delete"
DECISION_PASS = "pass"
PRIMARY_TIERS = ("SUA_strict", "SUA_lenient")
_TIER_RANK = {"SUA_lenient": 0, "SUA_strict": 1}
# Column binding a review/curation table to the exact automatic quality-metrics
# table (by content hash) it was generated from.  Unit ids are arbitrary sorter
# integers: after a re-sort the same ids name different neurons, so a curated
# table must never be applied across postprocessing runs.
SOURCE_METRICS_HASH_COLUMN = "source_metrics_sha256"
# One row per exported recording (its metrics hash and reviewable-unit count),
# including recordings with nothing to review, which contribute no index rows.
REVIEW_RECORDINGS_NAME = "waveform_review_recordings.csv"


def metrics_file_sha256(path: str | Path) -> str:
    """Content hash of a quality-metrics parquet file."""
    from .provenance import full_sha256

    return full_sha256(Path(path))


def recorded_source_metrics_hash(
    index: pd.DataFrame, recording_id: str
) -> str | None:
    """The metrics-table hash the review index recorded for one recording.

    ``None`` means no binding exists: a legacy index without the column, or a
    recording that contributed no rows to the export.
    """
    if SOURCE_METRICS_HASH_COLUMN not in index.columns:
        return None
    rows = index.loc[
        index["recording_id"].astype(str) == str(recording_id),
        SOURCE_METRICS_HASH_COLUMN,
    ].dropna()
    if rows.empty:
        return None
    values = sorted(set(rows.astype(str).str.strip()))
    if len(values) != 1:
        raise ValueError(
            f"review index carries conflicting {SOURCE_METRICS_HASH_COLUMN} values "
            f"for recording {recording_id!r}: {values}"
        )
    return values[0]


def check_curation_source_metrics(
    index: pd.DataFrame,
    recording_id: str,
    metrics_path: str | Path,
    *,
    allow_stale_metrics: bool = False,
) -> dict[str, Any]:
    """Bind an apply run to the metrics table the review was exported from.

    Returns an audit record with the current and recorded hashes.  A mismatch
    (or a review index that never recorded a hash for this recording) aborts
    unless ``allow_stale_metrics`` explicitly overrides, in which case
    ``stale_metrics_override`` is True in the returned record.
    """
    current = metrics_file_sha256(metrics_path)
    recorded = recorded_source_metrics_hash(index, recording_id)
    audit: dict[str, Any] = {
        "recording_id": str(recording_id),
        "current_metrics_sha256": current,
        "recorded_metrics_sha256": recorded,
        "stale_metrics_override": False,
    }
    if recorded == current:
        return audit
    if recorded is None:
        message = (
            f"the review index records no {SOURCE_METRICS_HASH_COLUMN} for "
            f"recording {recording_id!r} (legacy export, or the recording was "
            "not part of the export); the review cannot be bound to "
            f"{metrics_path}. Re-export the review with the current pipeline "
            "or pass --allow-stale-metrics to override deliberately."
        )
    else:
        message = (
            f"the review was generated from a different postprocessing run: "
            f"recording {recording_id!r} was exported from a quality-metrics "
            f"table with sha256 {recorded[:16]}…, but {metrics_path} now hashes "
            f"to {current[:16]}…. After a re-sort the same unit ids name "
            "different neurons, so applying this review would curate the wrong "
            "units. Re-export the review (export-waveform-review) and redo the "
            "marks, or pass --allow-stale-metrics to override deliberately."
        )
    if not allow_stale_metrics:
        raise ValueError(message)
    audit["stale_metrics_override"] = True
    audit["stale_metrics_reason"] = (
        "missing_recorded_hash" if recorded is None else "hash_mismatch"
    )
    return audit


def verify_manual_curation_freshness(
    curated_path: str | Path, automatic_path: str | Path
) -> None:
    """Refuse a curated table that does not bind to the current automatic table.

    The curated table must carry a constant ``source_metrics_sha256`` column
    equal to the hash of the automatic ``unit_quality_metrics.parquet`` it was
    curated from.  A curated table WITHOUT the column is legacy and fails
    closed: after a re-sort a stale curated table applied by reused unit ids
    would silently select different neurons.
    """
    import pyarrow.parquet as pq

    curated_path = Path(curated_path)
    automatic_path = Path(automatic_path)
    schema_names = pq.ParquetFile(curated_path).schema_arrow.names
    if SOURCE_METRICS_HASH_COLUMN not in schema_names:
        raise ValueError(
            f"{curated_path} carries no {SOURCE_METRICS_HASH_COLUMN} column, so "
            "it cannot be verified against the current automatic quality "
            "metrics (legacy curation, or the postprocessing run changed). "
            "Re-run apply-waveform-curation to regenerate it (set "
            "MEA_IGNORE_MANUAL_CURATION to fall back to the automatic tiers "
            "where the caller supports it)."
        )
    stored_values = (
        pd.read_parquet(curated_path, columns=[SOURCE_METRICS_HASH_COLUMN])[
            SOURCE_METRICS_HASH_COLUMN
        ]
        .dropna()
        .astype(str)
        .str.strip()
    )
    stored = sorted(set(stored_values))
    if not stored and pq.ParquetFile(automatic_path).metadata.num_rows == 0:
        # A recording the sorter found no unit in: there is no row to carry
        # the hash and nothing a stale review could mislabel.
        return
    if len(stored) != 1:
        raise ValueError(
            f"{curated_path} carries conflicting {SOURCE_METRICS_HASH_COLUMN} "
            f"values: {stored}"
        )
    current = metrics_file_sha256(automatic_path)
    if stored[0] != current:
        raise ValueError(
            f"manual curation is stale: {curated_path} was applied to an "
            f"automatic quality-metrics table with sha256 {stored[0][:16]}…, "
            f"but {automatic_path} now hashes to {current[:16]}…. The "
            "sorting/postprocessing was regenerated after the review, so the "
            "curated unit ids may name different neurons. Re-run "
            "export-waveform-review and apply-waveform-curation (or set "
            "MEA_IGNORE_MANUAL_CURATION to fall back to the automatic tiers "
            "where the caller supports it)."
        )


IGNORE_MANUAL_CURATION_ENV = "MEA_IGNORE_MANUAL_CURATION"


def manual_curation_ignored() -> bool:
    """Whether the caller's environment opts out of the curated table."""
    import os

    return bool(os.environ.get(IGNORE_MANUAL_CURATION_ENV))


MANUAL_REVIEW_REQUIRED = (
    "manual SUA review is required before this stage, and {curated} does not "
    "exist. Run the export-waveform-review stage, open "
    "spike_waveform_review.html, look at every unit (a click marks a unit "
    "excluded; an untouched unit is retained), download the CSV and run "
    "apply-waveform-curation. Pass --ignore-manual-curation only to bypass the "
    "review deliberately; the bypass is recorded in the run manifest."
)


def resolve_quality_metrics(
    path: str | Path,
    *,
    ignore_manual_curation: bool = False,
    require_review: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Shared manual-review gate: pick the quality table a consumer must use.

    ``path`` is the automatic ``unit_quality_metrics.parquet`` or its curated
    sibling. The decision is taken when the consumer RUNS, never when a driver
    plans its commands: a postprocess that executes between planning and
    consumption would otherwise leave a curated table bound to unit ids that
    now name different neurons.

    - a curated sibling exists and is bound to the current automatic table:
      the curated table is returned;
    - a curated sibling exists but is stale or unhashed: ``ValueError``;
    - no curated sibling: ``ValueError`` — the manual review is mandatory, an
      automatic tier is only a metrics screen (``require_review=False`` returns
      the automatic table instead, for callers outside the SUA workflow);
    - ``ignore_manual_curation``: the automatic table is returned and the
      audit records that the review was deliberately bypassed.

    A table with any other file name is returned unchanged (a caller-supplied
    table has no sibling convention to verify).
    """
    from .paths import AUTOMATIC_METRICS_NAME, CURATED_METRICS_NAME

    path = Path(path)
    audit: dict[str, Any] = {
        "requested_quality_metrics": str(path),
        "manual_curation_applied": False,
        "manual_curation_ignored": False,
        "manual_review_required": bool(require_review),
        "source_metrics_sha256": None,
    }
    if path.name not in {AUTOMATIC_METRICS_NAME, CURATED_METRICS_NAME}:
        audit["resolved_quality_metrics"] = str(path)
        return path, audit
    automatic = path.with_name(AUTOMATIC_METRICS_NAME)
    curated = path.with_name(CURATED_METRICS_NAME)
    if not curated.exists():
        if not automatic.exists():
            raise ValueError(f"{automatic} not found")
        if require_review and not ignore_manual_curation:
            raise ValueError(MANUAL_REVIEW_REQUIRED.format(curated=curated))
        audit["manual_curation_ignored"] = bool(ignore_manual_curation)
        audit["resolved_quality_metrics"] = str(automatic)
        return automatic, audit
    if ignore_manual_curation:
        if not automatic.exists():
            raise ValueError(
                f"{automatic} not found; cannot ignore the manual curation "
                "without the automatic table"
            )
        audit["manual_curation_ignored"] = True
        audit["resolved_quality_metrics"] = str(automatic)
        return automatic, audit
    if not automatic.exists():
        raise ValueError(
            f"{curated} exists but {automatic} does not, so the curation cannot "
            "be verified against the postprocessing run it was applied to"
        )
    verify_manual_curation_freshness(curated, automatic)
    audit["manual_curation_applied"] = True
    audit["source_metrics_sha256"] = metrics_file_sha256(automatic)
    audit["resolved_quality_metrics"] = str(curated)
    return curated, audit


def require_bound_manual_decisions(sua_dirs: Iterable[str | Path]) -> list[str]:
    """Bind a decisions CSV to the current postprocessing of every recording.

    ``manual_waveform_decisions.csv`` is keyed on sorter unit ids and carries
    no hash of its own. Its binding is the curated table that
    ``apply-waveform-curation`` wrote beside each automatic table: a consumer
    that applies the decisions directly must find that table for every
    recording it pools and find it fresh, otherwise the decisions would drop
    whatever units the reused ids name after a re-sort.

    Returns the verified automatic-table hashes (one per directory).
    """
    from .paths import AUTOMATIC_METRICS_NAME, CURATED_METRICS_NAME

    hashes: list[str] = []
    for sua_dir in sua_dirs:
        sua_dir = Path(sua_dir)
        automatic = sua_dir / AUTOMATIC_METRICS_NAME
        curated = sua_dir / CURATED_METRICS_NAME
        if not curated.exists() or not automatic.exists():
            raise ValueError(
                f"manual decisions cannot be bound to {sua_dir}: "
                f"{CURATED_METRICS_NAME} and {AUTOMATIC_METRICS_NAME} must both "
                "exist there. Run apply-waveform-curation for every recording "
                "in the shared model before passing --manual-decisions."
            )
        verify_manual_curation_freshness(curated, automatic)
        hashes.append(metrics_file_sha256(automatic))
    return hashes


def applied_review_exclusions(sua_dirs: Iterable[str | Path]) -> tuple[set[str], set[str]]:
    """``(excluded unit keys, recording ids)`` of the applied reviews in ``sua_dirs``.

    Read from the curated tables, which are the verified record of what the
    reviewer decided for the current postprocessing run.
    """
    from .paths import CURATED_METRICS_NAME

    excluded: set[str] = set()
    recordings: set[str] = set()
    for sua_dir in sua_dirs:
        curated = pd.read_parquet(
            Path(sua_dir) / CURATED_METRICS_NAME,
            columns=["recording_id", "unit_id", "manual_waveform_exclude"],
        )
        recordings.update(curated["recording_id"].astype(str))
        rows = curated.loc[curated["manual_waveform_exclude"].astype(bool)]
        excluded.update(
            unit_key(recording_id, unit)
            for recording_id, unit in zip(rows["recording_id"], rows["unit_id"])
        )
    return excluded, recordings


def require_decisions_match_applied_review(
    decisions: pd.DataFrame, sua_dirs: Iterable[str | Path]
) -> set[str]:
    """Refuse a decisions CSV that disagrees with the review that was applied.

    The curated tables are hash-bound to the current quality metrics; a CSV is
    just a file somebody passed. If the two name different excluded units for
    the recordings being pooled, the CSV is another review (an earlier
    attempt, an edited copy) and applying it would put units into the shared
    model that every other stage dropped. Returns the verified excluded keys.
    """
    excluded, recordings = applied_review_exclusions(sua_dirs)
    required = {"unit_key", "manual_decision"}
    if not required.issubset(decisions.columns):
        raise ValueError(
            f"manual decisions table lacks {sorted(required - set(decisions.columns))}"
        )
    keys = decisions["unit_key"].astype(str)
    in_scope = keys.str.split("|", n=1).str[0].isin(recordings)
    deleted = set(
        keys[in_scope & decisions["manual_decision"].astype(str).eq(DECISION_DELETE)]
    )
    if deleted != excluded:
        only_csv = sorted(deleted - excluded)
        only_applied = sorted(excluded - deleted)
        raise ValueError(
            "the manual decisions CSV does not match the review that was applied "
            f"(excluded only in the CSV: {only_csv[:10]}; excluded only in the "
            f"applied review: {only_applied[:10]}). Pass the "
            "manual_waveform_decisions.csv written by the same "
            "apply-waveform-curation run, or apply the review again."
        )
    return excluded


def unit_key(recording_id: object, unit_id: object) -> str:
    """Stable cross-regeneration key. Review numbers are not stable; this is."""
    return f"{recording_id}|{unit_id}"


# --------------------------------------------------------------------------- #
# Waveform payload
# --------------------------------------------------------------------------- #
def snippet_summary(
    spike_waveforms: np.ndarray,
    *,
    quantile_low: float = 0.10,
    quantile_high: float = 0.90,
) -> dict[str, Any]:
    """Reduce a unit's main-channel spike snippets to a mean and a spread band.

    ``spike_waveforms`` is ``(n_spikes, n_samples)``. Rows containing non-finite
    samples are dropped rather than allowed to poison the mean.
    """
    waveforms = np.asarray(spike_waveforms, dtype=float)
    if waveforms.ndim != 2 or waveforms.size == 0:
        raise ValueError("spike_waveforms must be a non-empty (n_spikes, n_samples) array")
    finite = np.isfinite(waveforms).all(axis=1)
    waveforms = waveforms[finite]
    if len(waveforms) == 0:
        raise ValueError("no finite spike waveforms remain")
    return {
        "n_waveforms": int(len(waveforms)),
        "mean": np.mean(waveforms, axis=0),
        "low": np.quantile(waveforms, quantile_low, axis=0),
        "high": np.quantile(waveforms, quantile_high, axis=0),
    }


def baseline_scale(mean_waveform: np.ndarray, time_ms: np.ndarray) -> float:
    """Amplitude scale for the zoomed view that judges baseline and tail noise."""
    mean_waveform = np.asarray(mean_waveform, dtype=float)
    time_ms = np.asarray(time_ms, dtype=float)
    tail = np.abs(time_ms) > 0.35
    tail_amplitude = float(np.max(np.abs(mean_waveform[tail]))) if tail.any() else 0.0
    return max(tail_amplitude * 1.5, float(np.ptp(mean_waveform)) * 0.025, 1e-6)


def load_unit_snippets(
    analyzer_dir: str,
    *,
    max_spikes_per_unit: int = 500,
    unit_ids: Iterable[str] | None = None,
    analyzer: Any | None = None,
) -> dict[str, np.ndarray]:
    """Read each unit's main-channel spike snippets from a SortingAnalyzer.

    The only function in this module that touches SpikeInterface, so every other
    piece stays importable and testable without the sorting stack.
    """
    if analyzer is None:
        import spikeinterface as si

        analyzer = si.load_sorting_analyzer(analyzer_dir, load_extensions=True)
    waveforms_extension = analyzer.get_extension("waveforms")
    if waveforms_extension is None:
        raise ValueError(
            f"{analyzer_dir} has no 'waveforms' extension; recompute it before exporting a review"
        )
    templates = analyzer.get_extension("templates").get_data()
    sparsity = analyzer.sparsity
    channel_ids = np.asarray(analyzer.channel_ids)
    channel_index_by_str = {str(ch): idx for idx, ch in enumerate(channel_ids)}
    requested_ids = {str(u) for u in unit_ids} if unit_ids is not None else None

    snippets: dict[str, np.ndarray] = {}
    for unit_index, unit_id in enumerate(analyzer.unit_ids):
        if requested_ids is not None and str(unit_id) not in requested_ids:
            continue
        template = np.asarray(templates[unit_index], dtype=float)
        if sparsity is None:
            main_index = int(np.argmax(np.ptp(np.nan_to_num(template, nan=0.0), axis=0)))
            sparse_channel_index = main_index
        else:
            sparse_ids = [str(item) for item in sparsity.unit_id_to_channel_ids[unit_id]]
            sparse_dense_indices = [
                channel_index_by_str[cid] for cid in sparse_ids if cid in channel_index_by_str
            ]
            if not sparse_dense_indices:
                raise ValueError(
                    f"unit {unit_id}: sparse channel set {sparse_ids} shares no channels with analyzer"
                )
            ptp_sparse = np.ptp(np.nan_to_num(template[:, sparse_dense_indices], nan=0.0), axis=0)
            best_pos = int(np.argmax(ptp_sparse))
            main_index = sparse_dense_indices[best_pos]
            main_channel_id = str(channel_ids[main_index])
            if main_channel_id not in sparse_ids:
                raise ValueError(
                    f"unit {unit_id}: main channel {main_channel_id} is outside its sparse "
                    f"channel set {sparse_ids}"
                )
            sparse_channel_index = sparse_ids.index(main_channel_id)
        unit_waveforms = np.asarray(
            waveforms_extension.get_waveforms_one_unit(unit_id), dtype=float
        )
        selected = unit_waveforms[:, :, sparse_channel_index]
        if len(selected) > max_spikes_per_unit:
            idx = np.linspace(0, len(selected) - 1, int(max_spikes_per_unit), dtype=int)
            selected = selected[idx]
        # Fall back to single-row main-channel template if 0 finite raw snippets exist
        # (e.g. every spike landed near a recording boundary).
        if selected.ndim != 2 or selected.shape[0] == 0 or not np.isfinite(selected).all(axis=1).any():
            selected = template[:, main_index][None, :]
        snippets[str(unit_id)] = selected
    return snippets


def load_unit_footprints(
    analyzer_dir: str,
    *,
    max_channels: int = 16,
    min_rel_amp: float = 0.08,
    unit_ids: Iterable[str] | None = None,
    analyzer: Any | None = None,
) -> dict[str, list[list[float]]]:
    """Extract normalized 2D spatial footprint tuples ``[x_um, y_um, rel_ptp]`` per unit."""
    if analyzer is None:
        import spikeinterface as si

        analyzer = si.load_sorting_analyzer(analyzer_dir, load_extensions=True)
    tpl_ext = analyzer.get_extension("templates")
    if tpl_ext is None:
        return {}
    try:
        locs = np.asarray(analyzer.get_channel_locations(), dtype=float)
    except Exception:
        return {}
    if locs.ndim != 2 or locs.shape[1] < 2:
        return {}
    templates = np.asarray(tpl_ext.get_data(), dtype=float)
    requested_ids = {str(u) for u in unit_ids} if unit_ids is not None else None
    footprints: dict[str, list[list[float]]] = {}
    for unit_index, unit_id in enumerate(analyzer.unit_ids):
        if requested_ids is not None and str(unit_id) not in requested_ids:
            continue
        tpl = templates[unit_index]
        if tpl.ndim != 2 or tpl.shape[1] != locs.shape[0]:
            continue
        ptp = np.ptp(np.nan_to_num(tpl, nan=0.0), axis=0)
        max_ptp = float(np.max(ptp)) if ptp.size else 0.0
        if not np.isfinite(max_ptp) or max_ptp <= 0.0:
            continue
        rel = ptp / max_ptp
        order = np.argsort(rel)[::-1]
        pts: list[list[float]] = []
        for ch_idx in order:
            amp = float(rel[ch_idx])
            if amp < float(min_rel_amp) and len(pts) >= 1:
                break
            x, y = float(locs[ch_idx, 0]), float(locs[ch_idx, 1])
            if np.isfinite(x) and np.isfinite(y):
                pts.append([round(x, 1), round(y, 1), round(amp, 3)])
            if len(pts) >= int(max_channels):
                break
        if pts:
            footprints[str(unit_id)] = pts
    return footprints


# --------------------------------------------------------------------------- #
# Review cohort
# --------------------------------------------------------------------------- #
def build_review_units(
    quality_metrics: pd.DataFrame,
    waveform_features: pd.DataFrame,
    channel_qc: pd.DataFrame | None = None,
    *,
    primary_tiers: Iterable[str] = PRIMARY_TIERS,
    all_units: bool = False,
    duplicate_pairs: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Join the per-unit tables the reviewer needs to judge a waveform."""
    quality = quality_metrics.copy()
    features = waveform_features.copy()
    for table in (quality, features):
        table["unit_id"] = table["unit_id"].astype(str)
        table["recording_id"] = table["recording_id"].astype(str)
    merged = quality.merge(
        features,
        on=["recording_id", "unit_id"],
        how="inner",
        validate="one_to_one",
        suffixes=("", "_waveform"),
    )
    if not all_units:
        tiers = list(primary_tiers)
        keep_tier = merged["quality_tier"].isin(tiers)
        if "quality_tier_enhanced" in merged.columns:
            keep_tier = keep_tier | merged["quality_tier_enhanced"].isin(tiers)
        merged = merged.loc[keep_tier]
    if channel_qc is not None and not channel_qc.empty:
        qc = channel_qc.copy()
        qc["channel_id"] = qc["channel_id"].astype(str)
        merged["main_channel_id"] = merged["main_channel_id"].astype(str)
        if "recording_id" in qc.columns:
            qc["recording_id"] = qc["recording_id"].astype(str)
            keep = [c for c in ("recording_id", "channel_id", "electrode_id", "is_good") if c in qc.columns]
            qc_sub = qc[keep].drop_duplicates(["recording_id", "channel_id"])
            merged = merged.merge(
                qc_sub.rename(
                    columns={
                        "channel_id": "main_channel_id",
                        "electrode_id": "main_electrode_id",
                        "is_good": "main_channel_is_good",
                    }
                ),
                on=["recording_id", "main_channel_id"],
                how="left",
            )
        else:
            keep = [c for c in ("channel_id", "electrode_id", "is_good") if c in qc.columns]
            qc_sub = qc[keep].drop_duplicates(["channel_id"])
            merged = merged.merge(
                qc_sub.rename(
                    columns={
                        "channel_id": "main_channel_id",
                        "electrode_id": "main_electrode_id",
                        "is_good": "main_channel_is_good",
                    }
                ),
                on="main_channel_id",
                how="left",
            )
    merged["unit_key"] = [
        unit_key(recording_id, unit)
        for recording_id, unit in zip(merged["recording_id"], merged["unit_id"])
    ]
    partners_map_scoped: dict[tuple[str, str], list[str]] = {}
    partners_map_flat: dict[str, list[str]] = {}
    if (
        duplicate_pairs is not None
        and not duplicate_pairs.empty
        and {"unit_id_a", "unit_id_b"}.issubset(duplicate_pairs.columns)
    ):
        dup_rows = duplicate_pairs
        if "duplicate_candidate" in dup_rows.columns:
            dup_rows = dup_rows.loc[dup_rows["duplicate_candidate"].fillna(False).astype(bool)]
        has_dup_rec = "recording_id" in dup_rows.columns
        for row in dup_rows.itertuples(index=False):
            ua = str(row.unit_id_a)
            ub = str(row.unit_id_b)
            if has_dup_rec:
                rid = str(row.recording_id)
                partners_map_scoped.setdefault((rid, ua), []).append(ub)
                partners_map_scoped.setdefault((rid, ub), []).append(ua)
            else:
                partners_map_flat.setdefault(ua, []).append(ub)
                partners_map_flat.setdefault(ub, []).append(ua)
    merged["duplicate_partner_unit_ids"] = [
        ",".join(
            sorted(
                set(
                    partners_map_scoped.get((str(rid), str(uid)), ())
                    if partners_map_scoped
                    else partners_map_flat.get(str(uid), ())
                )
            )
        )
        for rid, uid in zip(merged["recording_id"], merged["unit_id"])
    ]
    return merged.reset_index(drop=True)


def triage_sort(units: pd.DataFrame) -> pd.DataFrame:
    """Order the review so the most suspicious units are seen first.

    Duplicate candidates, then units whose automatic waveform metrics failed,
    then the lenient tier before the strict one, then ascending SNR. Numbering
    follows this order, so ``no`` is only meaningful for one generated page.
    """
    table = units.copy()
    duplicate = (
        table["duplicate_candidate_exclude"].fillna(False).astype(bool)
        if "duplicate_candidate_exclude" in table
        else pd.Series(False, index=table.index)
    )
    waveform_valid = (
        table["waveform_valid"].fillna(False).astype(bool)
        if "waveform_valid" in table
        else pd.Series(True, index=table.index)
    )
    if "snr_valid_noise" in table and "snr" in table:
        snr = pd.to_numeric(table["snr_valid_noise"], errors="coerce").combine_first(
            pd.to_numeric(table["snr"], errors="coerce")
        ).fillna(np.inf)
    elif "snr_valid_noise" in table:
        snr = pd.to_numeric(table["snr_valid_noise"], errors="coerce").fillna(np.inf)
    elif "snr" in table:
        snr = pd.to_numeric(table["snr"], errors="coerce").fillna(np.inf)
    else:
        snr = pd.Series(np.inf, index=table.index)
    table = table.assign(
        _duplicate_first=(~duplicate).astype(int),
        _invalid_first=waveform_valid.astype(int),
        _tier_rank=table["quality_tier"].map(_TIER_RANK).fillna(len(_TIER_RANK)).astype(int),
        _snr=snr,
    ).sort_values(
        ["_duplicate_first", "_invalid_first", "_tier_rank", "_snr", "recording_id", "unit_id"],
        kind="mergesort",
    )
    table = table.drop(columns=["_duplicate_first", "_invalid_first", "_tier_rank", "_snr"])
    table.insert(0, "no", np.arange(1, len(table) + 1))
    return table.reset_index(drop=True)


REVIEW_INDEX_COLUMNS = [
    "no",
    "unit_key",
    "recording_id",
    "unit_id",
    "quality_tier",
    "quality_tier_enhanced",
    "main_channel_id",
    "main_electrode_id",
    "snr",
    "firing_rate",
    "num_spikes",
    "presence_ratio",
    "isi_violations_ratio",
    "duplicate_candidate_exclude",
    "duplicate_partner_unit_ids",
    "waveform_valid",
    "n_review_waveforms",
    "manual_decision",
]


def build_review_index(units: pd.DataFrame) -> pd.DataFrame:
    """Freeze the number-to-unit mapping the browser and apply step share."""
    index = pd.DataFrame({column: pd.NA for column in REVIEW_INDEX_COLUMNS}, index=units.index)
    for column in REVIEW_INDEX_COLUMNS:
        if column in units:
            index[column] = units[column].to_numpy()
    # Reserved for a reviewer who prefers editing the CSV directly.
    index["manual_decision"] = ""
    return index


def build_units_payload(
    units: pd.DataFrame,
    snippets: dict[str, dict[str, Any]],
    *,
    time_ms: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Assemble the compact per-unit records embedded in the page."""
    payload: list[dict[str, Any]] = []
    for row in units.itertuples(index=False):
        key = str(row.unit_key)
        summary = snippets[key]
        times = np.asarray(time_ms[key], dtype=float)
        mean = np.asarray(summary["mean"], dtype=float)
        def _first_finite(*attr_names: str):
            for attr in attr_names:
                val = getattr(row, attr, None)
                if val is not None and not pd.isna(val):
                    try:
                        if np.isfinite(float(val)):
                            return val
                    except (TypeError, ValueError):
                        pass
            return None

        payload.append(
            {
                "no": int(row.no),
                "key": key,
                "rec": str(row.recording_id),
                "uid": str(row.unit_id),
                "ch": str(getattr(row, "main_channel_id", "")),
                "electrode": None if pd.isna(getattr(row, "main_electrode_id", None)) else str(row.main_electrode_id),
                "tier": str(row.quality_tier),
                "dup": bool(getattr(row, "duplicate_candidate_exclude", False) or False),
                "dup_partners": str(getattr(row, "duplicate_partner_unit_ids", "") or ""),
                "wfok": bool(getattr(row, "waveform_valid", True)),
                "snr": _round_or_none(_first_finite("snr_valid_noise", "snr"), 2),
                "snr_basis": (
                    "valid-time"
                    if _first_finite("snr_valid_noise") is not None
                    else "full-duration"
                ),
                "rate": _round_or_none(_first_finite("firing_rate_valid_time", "firing_rate"), 3),
                "pres": _round_or_none(_first_finite("presence_ratio_reference_span", "presence_ratio_valid_time", "presence_ratio"), 3),
                "isi": _round_or_none(_first_finite("isi_violations_ratio_valid_time", "isi_violations_ratio"), 4),
                "spread": _round_or_none(getattr(row, "spatial_spread_um", None), 1),
                "fp_ch": _round_or_none(getattr(row, "footprint_channel_count_20pct", None), 0),
                "fp": summary.get("footprint") if isinstance(summary.get("footprint"), list) else None,
                "n": int(getattr(row, "num_spikes", 0) or 0),
                "nw": int(summary["n_waveforms"]),
                "ttp": _round_or_none(getattr(row, "trough_to_peak_ms_upsampled", None), 3),
                "base": round(float(baseline_scale(mean, times)), 4),
                "t": [round(float(value), 3) for value in times],
                "m": [round(float(value), 2) for value in mean],
                "lo": [round(float(value), 2) for value in np.asarray(summary["low"], dtype=float)],
                "hi": [round(float(value), 2) for value in np.asarray(summary["high"], dtype=float)],
            }
        )
    return payload


def _round_or_none(value: object, digits: int) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return round(number, digits) if np.isfinite(number) else None


# --------------------------------------------------------------------------- #
# Decisions
# --------------------------------------------------------------------------- #
def _validate_index(index: pd.DataFrame) -> pd.DataFrame:
    index = index.copy()
    index["no"] = index["no"].astype(int)
    index["unit_key"] = index["unit_key"].astype(str)
    if index["no"].duplicated().any():
        raise ValueError("review index has duplicate review numbers")
    if index["unit_key"].duplicated().any():
        raise ValueError("review index has duplicate unit keys")
    return index


def parse_numbers_file(
    text: str,
    index: pd.DataFrame,
    *,
    expected_fingerprint: str | None = None,
    provided_fingerprint: str | None = None,
) -> pd.DataFrame:
    """Read the copy-paste number list produced by the page.

    Parsing is strict: the file must contain only review numbers separated by
    commas, whitespace, or newlines.  Any other token — prose ("removed 3 bad
    units"), ranges ("5-9"), stray punctuation — aborts, because extracting
    digit runs from free text would silently delete the wrong units.  An
    unknown or repeated number likewise means the list and the index disagree.
    When the index carries a page fingerprint the caller must supply the
    fingerprint printed on the page the numbers were copied from — review
    numbers are only meaningful for one generated page.
    """
    index = _validate_index(index)
    if expected_fingerprint:
        if not provided_fingerprint:
            raise ValueError(
                "this review index carries a page fingerprint; pass the fingerprint "
                "printed on the review page (--review-fingerprint) so numbers copied "
                "from a stale page cannot be applied to a regenerated index"
            )
        if str(provided_fingerprint).strip() != str(expected_fingerprint):
            raise ValueError(
                f"review-page fingerprint mismatch: numbers were copied from page "
                f"{provided_fingerprint!r} but the index belongs to page "
                f"{expected_fingerprint!r}; the page was regenerated and every "
                "review number was renumbered"
            )
    text = text.lstrip("\ufeff")
    tokens = [token for token in re.split(r"[\s,]+", text) if token]
    invalid = [token for token in tokens if not re.fullmatch(r"\d+", token)]
    if invalid:
        raise ValueError(
            f"the drop list contains non-integer tokens: {invalid[:10]}; only "
            "review numbers separated by commas/whitespace/newlines are "
            "accepted (ranges like '5-9' are not). Use the CSV exported from "
            "the review page (--browser-csv) for anything richer."
        )
    numbers = [int(token) for token in tokens]
    if len(numbers) != len(set(numbers)):
        duplicated = sorted({value for value in numbers if numbers.count(value) > 1})
        raise ValueError(f"the drop list repeats review numbers: {duplicated}")
    known = set(index["no"].tolist())
    unknown = sorted(set(numbers) - known)
    if unknown:
        raise ValueError(
            f"the drop list references review numbers not in the index: {unknown}; "
            "the index was probably regenerated after the review"
        )
    return _decisions_from_keys(
        index, set(index.loc[index["no"].isin(numbers), "unit_key"]), "numbers_file"
    )


def parse_browser_csv(
    text: str,
    index: pd.DataFrame,
    *,
    expected_fingerprint: str | None = None,
) -> pd.DataFrame:
    """Read the CSV exported by the page, keyed on ``unit_key``.

    ``unit_key`` is only stable for one sorting: unit ids are arbitrary sorter
    integers, so decisions exported from a page built on an older sorting must
    not be applied after re-sorting. When the index carries a fingerprint the
    CSV must carry the same one.
    """
    from io import StringIO

    index = _validate_index(index)
    table = pd.read_csv(StringIO(text.lstrip("\ufeff")), dtype=str, keep_default_na=False)
    if "unit_key" not in table or "manual_decision" not in table:
        raise ValueError("the review CSV needs unit_key and manual_decision columns")
    if expected_fingerprint:
        if "review_fingerprint" not in table:
            raise ValueError(
                "this review index carries a page fingerprint but the CSV has no "
                "review_fingerprint column; re-export the decisions from the "
                "current review page"
            )
        csv_fingerprints = set(table["review_fingerprint"].astype(str).str.strip())
        if csv_fingerprints != {str(expected_fingerprint)}:
            raise ValueError(
                f"review-page fingerprint mismatch: the CSV came from page(s) "
                f"{sorted(csv_fingerprints)} but the index belongs to page "
                f"{expected_fingerprint!r}; decisions from another export (for "
                "example an older sorting) must not be applied here"
            )
    table["unit_key"] = table["unit_key"].astype(str)
    if table["unit_key"].duplicated().any():
        duplicated = sorted(table.loc[table["unit_key"].duplicated(), "unit_key"])
        raise ValueError(f"the review CSV repeats unit keys: {duplicated}")
    unknown = sorted(set(table["unit_key"]) - set(index["unit_key"]))
    if unknown:
        raise ValueError(f"the review CSV references unit keys not in the index: {unknown}")
    missing = sorted(set(index["unit_key"]) - set(table["unit_key"]))
    if missing:
        raise ValueError(f"incomplete review CSV: missing {len(missing)} unit(s), including {missing[:5]}")
    decisions = table["manual_decision"].astype(str).str.strip().str.lower()
    unexpected = sorted(set(decisions) - {DECISION_DELETE, DECISION_PASS})
    if unexpected:
        raise ValueError(
            f"unrecognized manual_decision values: {unexpected}; "
            f"expected {DECISION_DELETE!r} or {DECISION_PASS!r}"
        )
    return _decisions_from_keys(
        index, set(table.loc[decisions.eq(DECISION_DELETE), "unit_key"]), "browser_csv"
    )


def _decisions_from_keys(
    index: pd.DataFrame, delete_keys: set[str], source: str
) -> pd.DataFrame:
    decisions = index.drop(columns=["manual_decision"], errors="ignore").copy()
    # Unmarked means reviewed and kept: the reviewer only ever marks deletions.
    decisions["manual_decision"] = np.where(
        decisions["unit_key"].isin(delete_keys), DECISION_DELETE, DECISION_PASS
    )
    decisions["decision_source"] = source
    decisions["decision_basis"] = "manual spike waveform review"
    return decisions


def curate_quality_metrics(
    metrics: pd.DataFrame,
    decisions: pd.DataFrame,
    *,
    primary_tiers: Iterable[str] = PRIMARY_TIERS,
) -> pd.DataFrame:
    """Apply the review to one recording's quality metrics, non-destructively.

    The automated tiers are frozen into ``automated_*`` columns before the
    reviewed tiers are rewritten, so the automatic decision stays auditable and
    the manual step can be recomputed from scratch.
    """
    curated = metrics.copy()
    curated["unit_id"] = curated["unit_id"].astype(str)
    curated["recording_id"] = curated["recording_id"].astype(str)
    tier_columns = [c for c in ("quality_tier", "quality_tier_enhanced") if c in curated]
    if "quality_tier" not in tier_columns:
        raise ValueError("quality metrics must include quality_tier")
    for column in tier_columns:
        curated.insert(
            curated.columns.get_loc(column) + 1,
            f"automated_{column}",
            curated[column].copy(),
        )

    keyed = decisions.copy()
    keyed["unit_key"] = keyed["unit_key"].astype(str)
    decision_by_key = dict(zip(keyed["unit_key"], keyed["manual_decision"]))
    number_by_key = dict(zip(keyed["unit_key"], keyed.get("no", pd.Series(dtype=int))))
    keys = [
        unit_key(recording_id, unit)
        for recording_id, unit in zip(curated["recording_id"], curated["unit_id"])
    ]
    curated["manual_review_no"] = [number_by_key.get(key, pd.NA) for key in keys]
    curated["manual_waveform_decision"] = [
        decision_by_key.get(key, "not_reviewed") for key in keys
    ]
    curated["manual_waveform_reviewed"] = [key in decision_by_key for key in keys]
    curated["manual_waveform_exclude"] = (
        curated["manual_waveform_decision"].eq(DECISION_DELETE).to_numpy()
    )

    automated_primary = curated["automated_quality_tier"].isin(list(primary_tiers))
    if "automated_quality_tier_enhanced" in curated:
        automated_primary |= curated["automated_quality_tier_enhanced"].isin(list(primary_tiers))
    curated["include_in_primary_sua_manual"] = (
        automated_primary & ~curated["manual_waveform_exclude"]
    )

    excluded = curated["manual_waveform_exclude"].to_numpy()
    for column in tier_columns:
        curated.loc[excluded, column] = MANUAL_EXCLUDED_TIER
        reason_column = f"{column}_reason"
        if reason_column in curated:
            curated.loc[excluded, reason_column] = (
                curated.loc[excluded, reason_column].fillna("").astype(str)
                + f"; {MANUAL_REVIEW_REASON}"
            ).str.lstrip("; ")
    for pass_col in ("passes_sua_strict", "passes_sua_lenient"):
        if pass_col in curated.columns:
            auto_pass_col = f"automated_{pass_col}"
            if auto_pass_col not in curated.columns:
                curated[auto_pass_col] = curated[pass_col]
            curated.loc[excluded, pass_col] = False
    return curated


def apply_manual_exclusions(
    table: pd.DataFrame,
    decisions: pd.DataFrame,
    *,
    recording_column: str = "recording_id",
    unit_column: str = "unit_id",
) -> pd.DataFrame:
    """Drop manually deleted units from any per-unit table."""
    delete_keys = set(
        decisions.loc[decisions["manual_decision"].eq(DECISION_DELETE), "unit_key"].astype(str)
    )
    if not delete_keys:
        return table.copy()
    keys = [
        unit_key(recording_id, unit)
        for recording_id, unit in zip(table[recording_column], table[unit_column])
    ]
    return table.loc[[key not in delete_keys for key in keys]].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def payload_fingerprint(payload: list[dict[str, Any]]) -> str:
    """Content fingerprint of one exported review page.

    Unit ids are arbitrary sorter integers, so ``recording_id|unit_id`` alone
    is NOT stable across re-sorting: after a new sort, unit 5 is a different
    neuron. Every page therefore carries a fingerprint of its exact payload;
    the browser storage namespace, the exported CSV, and the apply-side
    validation are all keyed on it so decisions from one page can never be
    applied to a different sorting's units.
    """
    import hashlib

    canonical = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def render_review_html(
    payload: list[dict[str, Any]],
    *,
    title: str = "Spike waveform manual review",
    storage_key: str | None = None,
    review_fingerprint: str | None = None,
) -> str:
    """Render the standalone review page around an embedded unit payload."""
    fingerprint = review_fingerprint or payload_fingerprint(payload)
    if storage_key is None:
        # Namespacing the browser storage by content means a re-sorted or
        # re-exported page never silently preloads marks made on other units.
        storage_key = f"maxone_mea_waveform_review_{fingerprint}"
    import html as _html

    def _safe_script_json(obj: Any) -> str:
        return (
            json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
            .replace("</", "<\\/")
            .replace("<!--", "<\\!--")
        )

    return (
        _HTML_TEMPLATE.replace("__TITLE__", _html.escape(str(title)))
        .replace("__STORAGE_KEY__", _safe_script_json(storage_key))
        .replace("__FINGERPRINT__", _safe_script_json(fingerprint))
        .replace("__N__", str(len(payload)))
        .replace("__UNITS_JSON__", _safe_script_json(payload))
    )


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; font: 13px/1.45 -apple-system, "Segoe UI", "Helvetica Neue", Arial,
       "PingFang SC", "Microsoft YaHei", sans-serif; color: #1c2024; background: #f4f5f7; }
header { position: sticky; top: 0; z-index: 5; background: #fff; border-bottom: 1px solid #d8dce1;
         padding: 10px 14px; box-shadow: 0 1px 4px rgba(0,0,0,.05); }
h1 { margin: 0 0 8px; font-size: 15px; font-weight: 600; }
.legend { font-size: 12px; color: #4a5560; margin: 0 0 8px; }
.legend b { color: #b4232a; }
.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.controls label { font-size: 12px; color: #4a5560; display: flex; gap: 4px; align-items: center; }
select, input[type=search] { font: inherit; padding: 3px 6px; border: 1px solid #c3c9d0;
                             border-radius: 4px; background: #fff; }
button { font: inherit; padding: 4px 10px; border: 1px solid #c3c9d0; border-radius: 4px;
         background: #fff; cursor: pointer; }
button:hover { background: #eef1f4; }
button.primary { background: #1f6feb; border-color: #1f6feb; color: #fff; }
button.primary:hover { background: #1a5fd0; }
.counts { margin-left: auto; font-size: 12px; color: #4a5560; }
.counts b { color: #b4232a; font-size: 14px; }
#grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(268px, 1fr));
        gap: 10px; padding: 12px 14px 24px; }
.card { background: #fff; border: 1px solid #d8dce1; border-radius: 6px; padding: 7px 8px 5px;
        cursor: pointer; user-select: none; transition: border-color .08s, box-shadow .08s; }
.card:hover { border-color: #9aa4af; }
.card.marked { border-color: #b4232a; box-shadow: inset 0 0 0 2px #b4232a; background: #fff6f6; }
.card.marked .mark::after { content: "DELETE"; }
.head { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; font-size: 11px; }
.no { font-weight: 700; color: #1f6feb; }
.mark { margin-left: auto; font-size: 10px; font-weight: 700; color: #b4232a; }
.pill { font-size: 10px; padding: 0 5px; border-radius: 8px; line-height: 15px; }
.t-strict { background: #dff3e4; color: #1a6b33; }
.t-lenient { background: #fdf0d5; color: #8a5b00; }
.t-other { background: #eceff2; color: #5a636c; }
.p-dup { background: #fbe0e1; color: #b4232a; }
.p-wf { background: #ece2f7; color: #6b3fa0; }
.metrics { font-size: 10px; color: #5a636c; margin: 3px 0 1px; }
svg { display: block; width: 100%; height: auto; }
.axis { font-size: 9px; fill: #8a939c; }
.foot { font-size: 9px; color: #8a939c; display: flex; justify-content: space-between; }
.empty { padding: 30px; text-align: center; color: #8a939c; }
#out { width: 100%; height: 54px; font: 11px/1.4 ui-monospace, SFMono-Regular, Menlo, monospace;
       margin-top: 6px; border: 1px solid #c3c9d0; border-radius: 4px; padding: 4px 6px; }
</style>
</head>
<body>
<header>
  <h1>__TITLE__</h1>
  <p class="legend">Click a card to mark as <b>DELETE</b>; click again to unmark. <b>Unmarked units pass curation by default</b> — no per-unit confirmation is required. Marks are saved automatically in this browser (scoped to this page). Page fingerprint <code id="fp"></code> — pass this value via <code>apply-waveform-curation --review-fingerprint</code> when using the &ldquo;Copy numbers&rdquo; workflow.</p>
  <div class="controls">
    <label>View
      <select id="view">
        <option value="full">Full scale + 10–90% envelope</option>
        <option value="base">Zoom baseline / tail</option>
      </select>
    </label>
    <label>recording <select id="rec"><option value="">All</option></select></label>
    <label>tier <select id="tier"><option value="">All</option></select></label>
    <label>State
      <select id="state">
        <option value="">All</option>
        <option value="marked">Marked only</option>
        <option value="unmarked">Unmarked only</option>
      </select>
    </label>
    <input type="search" id="q" placeholder="Search # / recording / unit / channel" size="26">
    <button id="mark-dups">Mark all duplicate candidates</button>
    <button id="clear">Clear marks</button>
    <button id="copy">Copy numbers</button>
    <button id="csv" class="primary">Download review CSV</button>
    <span class="counts">Marked <b id="nmark">0</b> / __N__ · Showing <span id="nshow">0</span></span>
  </div>
  <div id="dup-warn" style="display:none;margin-top:6px;padding:6px 10px;border-radius:4px;background:#fff1f2;border:1px solid #fda4af;color:#9f1239;font-size:12px;"></div>
  <textarea id="out" readonly placeholder="Marked unit numbers to delete will appear here"></textarea>
</header>
<div id="grid"></div>
<script>
const UNITS = __UNITS_JSON__;
const STORAGE_KEY = __STORAGE_KEY__;
const FINGERPRINT = __FINGERPRINT__;
const grid = document.getElementById("grid");
const marked = new Set();

try {
  const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
  if (Array.isArray(saved)) saved.forEach(k => marked.add(k));
} catch (e) { /* corrupted state is not worth failing the page over */ }

function esc(value) {
  return String(value == null ? "" : value).replace(/[&<>"]/g,
    c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}
function num(value, digits) { return value == null ? "–" : Number(value).toFixed(digits); }

const W = 255, H = 118, PADX = 4, PADY = 6;
function project(unit, scale) {
  const t = unit.t, n = t.length;
  const t0 = t[0], t1 = t[n - 1];
  const sx = i => PADX + (t[i] - t0) / (t1 - t0) * (W - 2 * PADX);
  const sy = v => {
    const clamped = Math.max(-scale, Math.min(scale, v));
    return PADY + (scale - clamped) / (2 * scale) * (H - 2 * PADY);
  };
  return { sx, sy, n };
}
function linePath(unit, values, scale) {
  const { sx, sy, n } = project(unit, scale);
  let d = "";
  for (let i = 0; i < n; i++) d += (i ? "L" : "M") + sx(i).toFixed(1) + " " + sy(values[i]).toFixed(1);
  return d;
}
function bandPath(unit, scale) {
  const { sx, sy, n } = project(unit, scale);
  let d = "";
  for (let i = 0; i < n; i++) d += (i ? "L" : "M") + sx(i).toFixed(1) + " " + sy(unit.hi[i]).toFixed(1);
  for (let i = n - 1; i >= 0; i--) d += "L" + sx(i).toFixed(1) + " " + sy(unit.lo[i]).toFixed(1);
  return d + "Z";
}
function scaleFor(unit) {
  if (document.getElementById("view").value === "base") return unit.base;
  let peak = 1e-9;
  for (let i = 0; i < unit.t.length; i++) {
    peak = Math.max(peak, Math.abs(unit.lo[i]), Math.abs(unit.hi[i]), Math.abs(unit.m[i]));
  }
  return peak * 1.05;
}
function tierClass(tier) {
  if (tier === "SUA_strict") return "t-strict";
  if (tier === "SUA_lenient") return "t-lenient";
  return "t-other";
}

function footprintSvg(unit) {
  if (!Array.isArray(unit.fp) || unit.fp.length === 0) return "";
  const pts = unit.fp.filter(p => Array.isArray(p) && p.length >= 3);
  if (!pts.length) return "";
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of pts) {
    if (p[0] < minX) minX = p[0]; if (p[0] > maxX) maxX = p[0];
    if (p[1] < minY) minY = p[1]; if (p[1] > maxY) maxY = p[1];
  }
  const span = Math.max(maxX - minX, maxY - minY, 35);
  const cx = 0.5 * (minX + maxX), cy = 0.5 * (minY + maxY);
  const S = 56, P = 7;
  const circles = pts.map(p => {
    const x = P + ((p[0] - cx) / span + 0.5) * (S - 2 * P);
    const y = P + (0.5 - (p[1] - cy) / span) * (S - 2 * P);
    const amp = Math.max(0.08, Math.min(1.0, Number(p[2]) || 0.1));
    const r = (1.5 + 3.8 * amp).toFixed(1);
    const fill = amp >= 0.85 ? "#b4232a" : "#1f6feb";
    return '<circle cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="' + r + '" fill="' + fill + '" opacity="' + (0.25 + 0.75 * amp).toFixed(2) + '"/>';
  }).join("");
  return '<svg viewBox="0 0 ' + S + ' ' + S + '" style="width:56px;height:56px;flex:0 0 56px;border:1px solid #e2e6ea;border-radius:4px;background:#fafbfc" title="2D spatial footprint">' + circles + '</svg>';
}

function cardHtml(unit) {
  const scale = scaleFor(unit);
  const zero = PADY + (H - 2 * PADY) / 2;
  const snrBasis = unit.snr_basis === "valid-time" ? " (valid-time)" : "";
  const fpHtml = footprintSvg(unit);
  const spreadTxt = unit.spread != null ? (" · spread " + num(unit.spread, 1) + " µm") : "";
  return '<article class="card' + (marked.has(unit.key) ? " marked" : "") + '" data-key="' +
    esc(unit.key) + '">' +
    '<div class="head"><span class="no">#' + unit.no + '</span>' +
      '<span>' + esc(unit.rec) + '</span><span>u' + esc(unit.uid) + '</span>' +
      '<span>ch' + esc(unit.ch) + '</span>' +
      (unit.electrode == null ? '' : '<span>electrode ' + esc(unit.electrode) + '</span>') +
      '<span class="pill ' + tierClass(unit.tier) + '">' + esc(unit.tier) + '</span>' +
      (unit.dup ? '<span class="pill p-dup"' + (unit.dup_partners ? ' title="duplicate of u' + esc(unit.dup_partners.replace(/,/g, ", u")) + '"' : '') + '>duplicate' + (unit.dup_partners ? ' (u' + esc(unit.dup_partners) + ')' : '') + '</span>' : '') +
      (unit.wfok ? '' : '<span class="pill p-wf">metric invalid</span>') +
      '<span class="mark"></span></div>' +
    '<div class="metrics">SNR ' + num(unit.snr, 2) + snrBasis + ' · ' + num(unit.rate, 2) + ' Hz · presence ' +
      num(unit.pres, 2) + ' · ISI ' + num(unit.isi, 3) + ' · ' + unit.n + ' spikes' + spreadTxt + '</div>' +
    '<div style="display:flex;gap:6px;align-items:center">' +
    '<svg viewBox="0 0 ' + W + ' ' + H + '" preserveAspectRatio="none">' +
      '<line x1="0" y1="' + zero + '" x2="' + W + '" y2="' + zero + '" stroke="#e2e6ea"/>' +
      '<path d="' + bandPath(unit, scale) + '" fill="#1f6feb" opacity=".16"/>' +
      '<path d="' + linePath(unit, unit.m, scale) + '" fill="none" stroke="#12325c" stroke-width="1.3"/>' +
    '</svg>' + fpHtml + '</div>' +
    '<div class="foot"><span>' + unit.t[0].toFixed(2) + ' → ' +
      unit.t[unit.t.length - 1].toFixed(2) + ' ms</span>' +
      '<span>ttp ' + num(unit.ttp, 2) + ' ms · n=' + unit.nw + '</span></div>' +
    '</article>';
}

function visible() {
  const rec = document.getElementById("rec").value;
  const tier = document.getElementById("tier").value;
  const state = document.getElementById("state").value;
  const query = document.getElementById("q").value.trim().toLowerCase();
  return UNITS.filter(unit => {
    if (rec && unit.rec !== rec) return false;
    if (tier && unit.tier !== tier) return false;
    if (state === "marked" && !marked.has(unit.key)) return false;
    if (state === "unmarked" && marked.has(unit.key)) return false;
    if (query) {
      const hay = (unit.no + " " + unit.rec + " " + unit.uid + " " + unit.ch).toLowerCase();
      if (hay.indexOf(query) < 0) return false;
    }
    return true;
  });
}

function render() {
  const shown = visible();
  grid.innerHTML = shown.length
    ? shown.map(cardHtml).join("")
    : '<div class="empty">No units match the current filters</div>';
  document.getElementById("nshow").textContent = shown.length;
  document.getElementById("nmark").textContent = marked.size;
  const unmarkedDups = UNITS.filter(u => u.dup && !marked.has(u.key));
  const dupWarn = document.getElementById("dup-warn");
  if (dupWarn) {
    if (unmarkedDups.length > 0) {
      dupWarn.style.display = "block";
      dupWarn.textContent = "⚠️ " + unmarkedDups.length + " duplicate candidate unit(s) (duplicate_candidate_exclude) remain unmarked; exporting as-is will double-count split units downstream. Click \"Mark all duplicate candidates\" above to exclude them.";
    } else {
      dupWarn.style.display = "none";
    }
  }
  const numbers = UNITS.filter(u => marked.has(u.key)).map(u => u.no).sort((a, b) => a - b);
  document.getElementById("out").value = numbers.join(", ");
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify([...marked])); } catch (e) {}
}

grid.addEventListener("click", event => {
  const card = event.target.closest(".card");
  if (!card) return;
  const key = card.dataset.key;
  if (marked.has(key)) marked.delete(key); else marked.add(key);
  render();
});
["view", "rec", "tier", "state"].forEach(id =>
  document.getElementById(id).addEventListener("change", render));
document.getElementById("q").addEventListener("input", render);
document.getElementById("mark-dups").addEventListener("click", () => {
  UNITS.filter(u => u.dup).forEach(u => marked.add(u.key));
  render();
});
document.getElementById("clear").addEventListener("click", () => {
  if (marked.size && confirm("Clear all " + marked.size + " mark(s)?")) { marked.clear(); render(); }
});
document.getElementById("copy").addEventListener("click", () => {
  const out = document.getElementById("out");
  out.removeAttribute("readonly"); out.select();
  try { document.execCommand("copy"); } catch (e) {}
  out.setAttribute("readonly", "readonly");
});
document.getElementById("csv").addEventListener("click", () => {
  const csvCell = v => {
    const s = String(v == null ? "" : v);
    return /[",\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  };
  const header = "unit_key,no,recording_id,unit_id,manual_decision,review_fingerprint\n";
  const body = UNITS.map(u => [u.key, u.no, u.rec, u.uid,
    marked.has(u.key) ? "delete" : "pass", FINGERPRINT].map(csvCell).join(",")).join("\n");
  const blob = new Blob(["﻿" + header + body + "\n"], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url; link.download = "manual_waveform_review.csv";
  document.body.appendChild(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

(function initFilters() {
  const fill = (id, values) => {
    const select = document.getElementById(id);
    [...new Set(values)].sort().forEach(value => {
      const option = document.createElement("option");
      option.value = value; option.textContent = value;
      select.appendChild(option);
    });
  };
  fill("rec", UNITS.map(u => u.rec));
  fill("tier", UNITS.map(u => u.tier));
})();
document.getElementById("fp").textContent = FINGERPRINT;
render();
</script>
</body>
</html>
"""
