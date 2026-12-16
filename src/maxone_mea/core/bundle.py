"""Canonical MEA Bundle: immutable, hash-locked handoff from Upstream to Downstream.

Once upstream signal processing, spike sorting, and mandatory human waveform
curation finish, ``freeze_canonical_bundle`` verifies every contract and writes
``derivatives/bundle_lock.json``. Downstream recipes (Repo A) and custom AI
playbooks (Repo C) load ONLY this locked bundle — running in seconds on CPU
without touching raw multi-hundred-GB H5 or binary sorting caches.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import pandas as pd

from .. import __version__
from ..contracts import read_table, validate_analysis_contracts
from ..intervals import normalize_id_series
from ..paths import (
    AUTOMATIC_METRICS_NAME,
    EFFECTIVE_CHANNEL_QC_NAME,
    ProjectLayout,
    detect_sorter,
    require_current_layout,
    run_manifest_path,
)
from ..provenance import (
    full_sha256,
    input_fingerprint,
    pipeline_git_commit,
    read_run_manifest,
    stale_manifest_config,
    stale_manifest_inputs,
)
from ..waveform_review import resolve_quality_metrics

BUNDLE_LOCK_NAME = "bundle_lock.json"


def bundle_lock_path(derivatives: str | Path) -> Path:
    return Path(derivatives).expanduser().resolve() / BUNDLE_LOCK_NAME


@dataclass(frozen=True)
class RecordingBundleEntry:
    recording_id: str
    sorter: str
    n_good_channels: int
    n_curated_sua_units: int
    manual_review_applied: bool
    lfp_eligible: bool
    drift_primary_status: str | None
    n_stim_pulses: int
    artifacts: dict[str, dict[str, Any]]


class CanonicalMEABundle:
    """Read-only, hash-verified interface to frozen upstream MEA data products."""

    def __init__(self, derivatives: Path, lock_payload: dict[str, Any]) -> None:
        self.derivatives = Path(derivatives).resolve()
        self.lock_payload = lock_payload
        self.sorter: str = str(lock_payload["sorter"])
        rec_path = self._resolve_confined(
            str(lock_payload["metadata"]["recordings"]["relpath"]),
            "metadata/recordings.csv",
        )
        ev_path = self._resolve_confined(
            str(lock_payload["metadata"]["events"]["relpath"]),
            "metadata/events.csv",
        )
        self.recordings: pd.DataFrame = read_table(rec_path)
        self.events: pd.DataFrame = read_table(ev_path)
        for df_tbl in (self.recordings, self.events):
            for id_col in ("recording_id", "event_id", "subject_id", "experimental_unit_id", "phase"):
                if id_col in df_tbl.columns:
                    col_s = df_tbl[id_col]
                    df_tbl[id_col] = col_s.where(col_s.isna(), normalize_id_series(col_s))
        self._entries: dict[str, dict[str, Any]] = {
            str(rec_id): dict(info) for rec_id, info in lock_payload["recordings"].items()
        }

    def _resolve_confined(self, relpath: str, label: str) -> Path:
        target = (self.derivatives / str(relpath)).resolve()
        if not target.is_relative_to(self.derivatives):
            raise RuntimeError(
                f"Canonical MEA Bundle security failure: {label} relpath {relpath!r} "
                f"escapes bundle root {self.derivatives}"
            )
        return target

    @property
    def recording_ids(self) -> list[str]:
        return list(self._entries.keys())

    def entry(self, recording_id: str) -> dict[str, Any]:
        key = str(recording_id)
        if key not in self._entries:
            raise KeyError(f"Recording {recording_id!r} is not in bundle_lock.json (present: {self.recording_ids})")
        return self._entries[key]

    def _artifact_path(self, recording_id: str, artifact_key: str) -> Path | None:
        artifacts = self.entry(recording_id).get("artifacts", {})
        rec = artifacts.get(artifact_key)
        if not rec:
            return None
        return self._resolve_confined(str(rec["relpath"]), f"{recording_id}:{artifact_key}")

    def channel_qc(self, recording_id: str) -> pd.DataFrame:
        path = self._artifact_path(recording_id, "channel_qc")
        if path is None or not path.is_file():
            raise FileNotFoundError(f"channel_qc artifact missing for {recording_id!r}")
        return read_table(path)

    def bad_intervals(self, recording_id: str) -> pd.DataFrame:
        path = self._artifact_path(recording_id, "bad_intervals")
        if path is None or not path.is_file():
            raise FileNotFoundError(
                f"bad_intervals artifact missing for {recording_id!r}; refusing to assume zero artifacts."
            )
        return read_table(path)

    def waveform_features(self, recording_id: str) -> pd.DataFrame | None:
        path = self._artifact_path(recording_id, "waveform_features")
        if path is None or not path.is_file():
            return None
        return read_table(path)

    def pulses(self, recording_id: str) -> pd.DataFrame:
        path = self._artifact_path(recording_id, "stim_pulses")
        if path is None or not path.is_file():
            return pd.DataFrame(
                columns=[
                    "recording_id",
                    "pulse_id",
                    "train_id",
                    "stim_type",
                    "pulse_time_s",
                    "blank_before_ms",
                    "blank_after_ms",
                    "source",
                ]
            )
        return read_table(path)

    def curated_units(
        self,
        recording_id: str,
        *,
        quality_tiers: tuple[str, ...] = ("SUA_strict", "SUA_lenient"),
    ) -> pd.DataFrame:
        path = self._artifact_path(recording_id, "quality_metrics")
        if path is None or not path.is_file():
            raise FileNotFoundError(f"curated quality_metrics missing for {recording_id!r}")
        metrics = read_table(path)
        metrics["unit_id"] = metrics["unit_id"].astype(str)
        if quality_tiers:
            tier_set = set(quality_tiers)
            mask = (
                metrics["quality_tier"].isin(tier_set)
                if "quality_tier" in metrics.columns
                else pd.Series(False, index=metrics.index)
            )
            if "quality_tier_enhanced" in metrics.columns:
                mask |= metrics["quality_tier_enhanced"].isin(tier_set)
            metrics = metrics.loc[mask].copy()
        return metrics.reset_index(drop=True)

    @staticmethod
    def _normalize_channel_id(value: Any) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            fval = float(value)
            if np.isfinite(fval) and fval.is_integer():
                return str(int(fval))
        text = str(value).strip()
        if text.endswith(".0"):
            stem = text[:-2]
            if stem.lstrip("-").isdigit():
                return stem
        return text

    def unit_channel_map(self, recording_id: str) -> dict[str, str]:
        """Return `{unit_id: main_channel_id}` when waveform or quality metrics provide it."""
        mapping: dict[str, str] = {}
        wf = self.waveform_features(recording_id)
        if wf is not None and not wf.empty and {"unit_id", "main_channel_id"}.issubset(wf.columns):
            for uid, ch in zip(wf["unit_id"].astype(str), wf["main_channel_id"], strict=True):
                norm = self._normalize_channel_id(ch)
                if norm:
                    mapping[uid] = norm
            if mapping:
                return mapping
        qm_path = self._artifact_path(recording_id, "quality_metrics")
        if qm_path is not None and qm_path.is_file():
            qm = read_table(qm_path)
            for ch_col in ("main_channel_id", "extremum_channel_id", "channel_id"):
                if {"unit_id", ch_col}.issubset(qm.columns):
                    for uid, ch in zip(qm["unit_id"].astype(str), qm[ch_col], strict=True):
                        norm = self._normalize_channel_id(ch)
                        if norm:
                            mapping[uid] = norm
                    if mapping:
                        return mapping
        return mapping

    def _filter_trains_clean_only(
        self,
        recording_id: str,
        trains: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        from ..downstream.exposure import ExposureClock
        from ..intervals import mask_times_to_intervals

        cqc = self.channel_qc(recording_id)
        good_ch = (
            cqc.loc[cqc["is_good"].astype(bool), "channel_id"].astype(str).tolist()
            if cqc is not None and not cqc.empty and {"channel_id", "is_good"}.issubset(cqc.columns)
            else None
        )
        clock = ExposureClock(
            recording_id,
            self.recording_duration_s(recording_id),
            bad_intervals=self.bad_intervals(recording_id),
            pulses=self.pulses(recording_id),
            retained_channel_ids=good_ch,
        )
        ch_map = self.unit_channel_map(recording_id)
        shared_spans: list[tuple[float, float]] | None = None
        ch_spans_cache: dict[str, list[tuple[float, float]]] = {}
        filtered: dict[str, np.ndarray] = {}
        for uid, arr in trains.items():
            if len(arr) == 0:
                filtered[uid] = arr
                continue
            ch_id = ch_map.get(str(uid))
            if ch_id:
                if ch_id not in ch_spans_cache:
                    ch_spans_cache[ch_id] = clock.clean_spans_for_channel(
                        0.0, clock.total_duration_s, ch_id
                    )
                spans = ch_spans_cache[ch_id]
            else:
                if shared_spans is None:
                    shared_spans = clock.clean_spans(0.0, clock.total_duration_s)
                spans = shared_spans
            filtered[uid] = arr[mask_times_to_intervals(arr, spans)]
        return filtered

    def unit_spike_trains(
        self,
        recording_id: str,
        *,
        quality_tiers: tuple[str, ...] = ("SUA_strict", "SUA_lenient"),
        clean_only: bool = False,
    ) -> dict[str, np.ndarray]:
        """Return spike timestamps (seconds) for every curated unit, including 0-spike units.

        When ``clean_only=True``, spikes falling inside bad/stimulus-blanked intervals are
        filtered out immediately so ad-hoc scripts cannot accidentally count artifact spikes.
        """
        units = self.curated_units(recording_id, quality_tiers=quality_tiers)
        roster = units["unit_id"].astype(str).tolist()
        trains: dict[str, np.ndarray] = {uid: np.empty(0, dtype=float) for uid in roster}
        if not roster:
            return trains

        spikes_path = self._artifact_path(recording_id, "sorted_unit_spikes")
        if spikes_path is not None and spikes_path.is_file():
            sp = read_table(spikes_path)
            sp["unit_id"] = sp["unit_id"].astype(str)
            sp = sp.loc[sp["unit_id"].isin(set(roster))]
            if clean_only and "time_is_good" in sp.columns:
                sp = sp.loc[sp["time_is_good"].fillna(False).astype(bool)]
            for uid, grp in sp.groupby("unit_id", sort=False):
                trains[str(uid)] = np.sort(grp["time_s"].to_numpy(float))
            if clean_only and "time_is_good" not in sp.columns:
                trains = self._filter_trains_clean_only(recording_id, trains)
            return trains

        sorting_path = self._artifact_path(recording_id, "sorting")
        if sorting_path is not None and sorting_path.exists():
            from ..sorting import extract_spike_frames_by_unit, load_saved_sorting

            sorting = load_saved_sorting(sorting_path)
            fs = float(sorting.sampling_frequency)
            frames_by_uid = extract_spike_frames_by_unit(sorting, wanted_unit_ids=roster)
            for uid in roster:
                frames = frames_by_uid.get(uid)
                if frames is not None and len(frames) > 0:
                    trains[uid] = frames.astype(float) / fs
            if clean_only:
                trains = self._filter_trains_clean_only(recording_id, trains)
            return trains

        raise FileNotFoundError(
            f"Neither sorted_unit_spikes.parquet nor sorting extractor is available for {recording_id!r}"
        )

    def recording_duration_s(self, recording_id: str) -> float:
        info = self.entry(recording_id)
        if info.get("duration_s") is not None:
            return float(info["duration_s"])
        ev = self.events.loc[self.events["recording_id"].astype(str) == str(recording_id)]
        return float(ev["stop_s"].max())

    def lfp_band_power(self, recording_id: str) -> pd.DataFrame | None:
        if not bool(self.entry(recording_id).get("lfp_eligible", False)):
            return None
        path = self._artifact_path(recording_id, "lfp_channel_band_power")
        if path is None or not path.is_file():
            return None
        df = read_table(path)
        if "output_class" in df.columns and (df["output_class"] != "standard_lfp").any():
            raise ValueError(
                f"Refusing non-standard LFP product ({df['output_class'].unique().tolist()}) for {recording_id!r}"
            )
        return df

    def drift_summary(self, recording_id: str) -> dict[str, Any] | None:
        path = self._artifact_path(recording_id, "drift_summary")
        if path is None or not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))


def _record_file_entry(root: Path, path: Path) -> dict[str, Any]:
    root_resolved = root.resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise RuntimeError(
            f"Canonical MEA Bundle security failure: artifact {path} resolves outside bundle root {root_resolved}"
        )
    rel = resolved.relative_to(root_resolved)
    if resolved.is_file():
        return {
            "relpath": rel.as_posix(),
            "kind": "file",
            "size_bytes": int(resolved.stat().st_size),
            "sha256": full_sha256(resolved),
        }
    # Directory fingerprint (e.g. saved SpikeInterface sorting folder)
    files = sorted(p for p in resolved.rglob("*") if p.is_file())
    for p in files:
        if not p.resolve().is_relative_to(root_resolved):
            raise RuntimeError(
                f"Canonical MEA Bundle security failure: directory member {p} escapes bundle root {root_resolved}"
            )
    parts = [f"{p.relative_to(resolved).as_posix()}:{full_sha256(p)}" for p in files]
    import hashlib

    digest = hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()
    return {
        "relpath": rel.as_posix(),
        "kind": "directory",
        "n_files": len(files),
        "tree_sha256": digest,
    }


def _verify_file_entry(root: Path, entry: dict[str, Any], label: str) -> None:
    root_resolved = root.resolve()
    target = (root_resolved / str(entry["relpath"])).resolve()
    if not target.is_relative_to(root_resolved):
        raise RuntimeError(
            f"Canonical MEA Bundle security failure: {label} relpath {entry['relpath']!r} "
            f"escapes bundle root {root_resolved}"
        )
    if not target.exists():
        raise RuntimeError(f"Canonical MEA Bundle integrity failure: missing {label} at {target}")
    if entry["kind"] == "file":
        actual = full_sha256(target)
        if actual != entry["sha256"]:
            raise RuntimeError(
                f"Canonical MEA Bundle hash mismatch for {label} ({target}): "
                f"expected {entry['sha256'][:16]}…, found {actual[:16]}…. "
                "Upstream data changed after locking; re-freeze or inspect provenance."
            )
    elif entry["kind"] == "directory":
        recomputed = _record_file_entry(root, target)
        if recomputed["tree_sha256"] != entry["tree_sha256"]:
            raise RuntimeError(
                f"Canonical MEA Bundle directory hash mismatch for {label} ({target})."
            )


def unit_features_stale_reasons(
    layout: ProjectLayout,
    pipeline_config: dict[str, Any] | None = None,
    *,
    ignore_manual_curation: bool = False,
    quality_tiers: tuple[str, ...] = ("SUA_strict", "SUA_lenient"),
) -> list[str]:
    """Return every reason `features/sorted_unit_spikes.parquet` is missing or out of date."""
    reasons: list[str] = []
    spikes_path = layout.features / "sorted_unit_spikes.parquet"
    cond_feat_path = layout.features / "unit_condition_features.parquet"
    if not spikes_path.is_file():
        return ["missing features/sorted_unit_spikes.parquet"]

    resolved_metrics_path, _ = resolve_quality_metrics(
        layout.sua / AUTOMATIC_METRICS_NAME,
        ignore_manual_curation=ignore_manual_curation,
        require_review=True,
    )
    metrics_df = read_table(resolved_metrics_path)
    tier_set = set(quality_tiers)
    tier_mask = (
        metrics_df["quality_tier"].isin(tier_set)
        if "quality_tier" in metrics_df.columns
        else pd.Series(False, index=metrics_df.index)
    )
    if "quality_tier_enhanced" in metrics_df.columns:
        tier_mask |= metrics_df["quality_tier_enhanced"].isin(tier_set)
    expected_units = set(metrics_df.loc[tier_mask, "unit_id"].astype(str))

    feat_manifest_path = run_manifest_path(layout.features)
    feat_manifest = read_run_manifest(feat_manifest_path)
    sorting_dir = layout.sorting / "sorting"
    bad_path = layout.artifacts / "bad_intervals.parquet"
    verified_spike_evidence = False

    if feat_manifest is None:
        if sorting_dir.is_dir():
            reasons.append("missing features/run_manifest.json alongside sorting extractor")
    else:
        if feat_manifest.get("command") != "unit-features":
            reasons.append(f"features/run_manifest.json came from {feat_manifest.get('command')!r}, not 'unit-features'")
        for prob in stale_manifest_inputs(feat_manifest_path):
            reasons.append(f"stale input {prob['path']}: {prob['reason']}")
        if pipeline_config is not None:
            for prob in stale_manifest_config(feat_manifest_path, pipeline_config):
                reasons.append(prob["reason"])
        recorded_fp = feat_manifest.get("input_fingerprints") or {}
        required_bindings: list[tuple[str, Path]] = [("quality_metrics", resolved_metrics_path)]
        if layout.events is not None and Path(layout.events).is_file():
            required_bindings.append(("events", Path(layout.events)))
        if bad_path.is_file():
            required_bindings.append(("bad_intervals", bad_path))
        for pulse_cand in (layout.pulses / "stim_pulses.parquet", layout.artifacts / "stim_pulses.parquet"):
            if pulse_cand.is_file():
                required_bindings.append(("stim_pulses", pulse_cand))
                break
        if sorting_dir.is_dir():
            required_bindings.append(("sorting", sorting_dir))
        manifest_inputs_ok = True
        for role_name, req_path in required_bindings:
            key = str(req_path.resolve())
            if key not in recorded_fp:
                reasons.append(f"unit-features manifest does not bind current {role_name} ({req_path.name})")
                manifest_inputs_ok = False
            elif recorded_fp[key] != input_fingerprint(req_path):
                reasons.append(f"unit-features manifest fingerprint mismatch for {role_name} ({req_path.name})")
                manifest_inputs_ok = False
        extra_m = feat_manifest.get("extra") or {}
        out_fp = extra_m.get("output_fingerprints")
        if isinstance(out_fp, dict) and "sorted_unit_spikes.parquet" in out_fp:
            if out_fp["sorted_unit_spikes.parquet"] != input_fingerprint(spikes_path):
                reasons.append("sorted_unit_spikes.parquet content differs from features/run_manifest.json output_fingerprints")
            elif manifest_inputs_ok:
                verified_spike_evidence = True
        unit_counts_m = extra_m.get("unit_spike_counts")
        if isinstance(unit_counts_m, dict):
            spikes_df_m = read_table(spikes_path)
            obs_counts_m = (
                spikes_df_m.groupby(spikes_df_m["unit_id"].astype(str)).size().to_dict()
                if not spikes_df_m.empty and "unit_id" in spikes_df_m.columns
                else {}
            )
            counts_match = True
            for uid in sorted(expected_units):
                if uid not in unit_counts_m:
                    reasons.append(f"curated unit {uid!r} absent from features/run_manifest.json unit_spike_counts")
                    counts_match = False
                    break
                if int(obs_counts_m.get(uid, 0)) != int(unit_counts_m[uid]):
                    reasons.append(
                        f"unit {uid!r} has {int(obs_counts_m.get(uid, 0))} spikes in sorted_unit_spikes.parquet "
                        f"vs {int(unit_counts_m[uid])} recorded in features/run_manifest.json"
                    )
                    counts_match = False
                    break
            if counts_match and manifest_inputs_ok:
                verified_spike_evidence = True

    if cond_feat_path.is_file():
        cond_df = read_table(cond_feat_path)
        obs_units = set(cond_df["unit_id"].astype(str)) if "unit_id" in cond_df.columns else set()
        missing_curated = sorted(expected_units - obs_units)
        if missing_curated:
            reasons.append(
                f"curated SUA unit(s) {missing_curated[:10]} are missing from unit_condition_features.parquet (stale spike cache after re-curation)"
            )

    spikes_df = read_table(spikes_path)
    obs_counts = (
        spikes_df.groupby(spikes_df["unit_id"].astype(str)).size().to_dict()
        if not spikes_df.empty and "unit_id" in spikes_df.columns
        else {}
    )

    if sorting_dir.is_dir():
        verified_spike_evidence = True
        if expected_units:
            from ..sorting import load_saved_sorting

            sorting = load_saved_sorting(sorting_dir)
            avail = {str(u): u for u in sorting.unit_ids}
            for uid in sorted(expected_units):
                if uid in avail:
                    true_count = int(len(sorting.get_unit_spike_train(unit_id=avail[uid], segment_index=0)))
                    cached_count = int(obs_counts.get(uid, 0))
                    if cached_count != true_count:
                        reasons.append(
                            f"unit {uid!r} has {cached_count} spikes in sorted_unit_spikes.parquet vs {true_count} in sorting extractor"
                        )
                        break

    # Check explicit per-unit `num_spikes` bound inside curated quality_metrics (works even when sorting/ is archived!)
    if expected_units and "num_spikes" in metrics_df.columns:
        curated_sub = metrics_df.loc[tier_mask].copy()
        num_spikes_col = pd.to_numeric(curated_sub["num_spikes"], errors="coerce")
        if num_spikes_col.notna().all():
            verified_spike_evidence = True
            for uid_val, exp_cnt in zip(curated_sub["unit_id"].astype(str), num_spikes_col.astype(int)):
                obs_cnt = int(obs_counts.get(uid_val, 0))
                if obs_cnt != int(exp_cnt):
                    reasons.append(
                        f"unit {uid_val!r} has {obs_cnt} spikes in sorted_unit_spikes.parquet vs {int(exp_cnt)} "
                        "bound in curated quality_metrics.num_spikes"
                    )
                    break

    if expected_units and not verified_spike_evidence:
        reasons.append(
            "archived sorted_unit_spikes.parquet lacks per-unit spike verification evidence "
            "(provide sorting/sorting, features/run_manifest.json with output_fingerprints/unit_spike_counts, "
            "or a complete num_spikes column in curated quality_metrics)"
        )

    return reasons


def _require_reviewed_events(events: pd.DataFrame) -> None:
    """Allow legacy externally reviewed protocols, never implicit Excel confirmation."""
    source = events.get("source", pd.Series("", index=events.index)).fillna("").astype(str)
    sheet = source.str.startswith("experiment_sheet:")
    if "phase_source" in events:
        sheet |= events["phase_source"].notna()
    status = events.get("confirm_status", pd.Series("", index=events.index)).fillna("").astype(str).str.strip().str.lower()
    # External protocols sometimes include both the origin of a correction
    # and a pending confirmation in the same status, separated by underscores.
    unresolved = status.str.contains(
        r"(?:^|[^a-z0-9])(?:pending|draft|unconfirmed|not[\W_]+confirmed)(?:$|[^a-z0-9])",
        na=False,
    )
    pending = (sheet & status.ne("confirmed")) | unresolved
    # Earlier compilers stamped unedited sample protocols as confirmed.
    legacy = sheet & ("phase_source" not in events)
    pending |= legacy & events["condition"].astype(str).isin(["DRUG", "INHIBITOR"])
    if pending.any():
        examples = ", ".join(status[pending].replace("", "(blank)").unique()[:3])
        raise ValueError(
            f"Cannot freeze {int(pending.sum())} unconfirmed phase(s). Review subject IDs, "
            f"baseline/settling, timing, compound and concentration. Status values include {examples}. "
            "Set Phases.confirm_status to confirmed for each reviewed workbook row, or resolve "
            "the outstanding confirmations in the source event table. Rerun mea precheck."
        )


def freeze_canonical_bundle(
    derivatives: str | Path,
    recordings_path: str | Path | None = None,
    events_path: str | Path | None = None,
    *,
    sorter: str | None = None,
    pipeline_config: dict[str, Any] | None = None,
    quality_tiers: tuple[str, ...] = ("SUA_strict", "SUA_lenient"),
    ignore_manual_curation: bool = False,
) -> CanonicalMEABundle:
    """Validate upstream outputs, enforce the human waveform review gate, and write `bundle_lock.json`."""
    root = Path(derivatives).expanduser().resolve()
    require_current_layout(root)

    meta_dir = root / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    rec_src = Path(recordings_path).expanduser().resolve() if recordings_path else (meta_dir / "recordings.csv")
    ev_src = Path(events_path).expanduser().resolve() if events_path else (meta_dir / "events.csv")
    if not rec_src.is_file() or not ev_src.is_file():
        raise FileNotFoundError(f"recordings.csv and events.csv are required to freeze bundle (checked {rec_src}, {ev_src})")

    raw_events = read_table(ev_src)
    _require_reviewed_events(raw_events)
    recordings_df, events_df, issues, report = validate_analysis_contracts(
        read_table(rec_src), raw_events, require_source_files=False
    )
    if not report["valid"]:
        raise ValueError("Cannot freeze bundle with invalid contracts: " + "; ".join(issues["message"]))

    # Defer writing canonical metadata snapshots until AFTER all per-recording validations pass
    # so a failed freeze never mutates derivatives/metadata/.
    canon_rec = meta_dir / "recordings.csv"
    canon_ev = meta_dir / "events.csv"
    validation_ev_path = canon_ev if ev_src == canon_ev.resolve() else ev_src

    rec_ids = recordings_df["recording_id"].astype(str).tolist()
    if sorter is None:
        detected_sorters = {rec_id: detect_sorter(root, rec_id) for rec_id in rec_ids}
        distinct_sorters = sorted(set(detected_sorters.values()))
        if len(distinct_sorters) > 1:
            raise ValueError(
                "Inconsistent spike sorters detected across cohort recordings "
                f"({detected_sorters}); all recordings in a Canonical MEA Bundle must "
                "share one sorter or pass explicit --sorter."
            )
        resolved_sorter = distinct_sorters[0]
    else:
        resolved_sorter = sorter

    rec_entries: dict[str, dict[str, Any]] = {}
    for rec_id in rec_ids:
        layout = ProjectLayout(root, rec_id, resolved_sorter, validation_ev_path)
        for stage_name, stage_dir in (
            ("qc", layout.qc),
            ("artifacts", layout.artifacts),
            ("sua", layout.sua),
            ("lfp", layout.lfp),
            ("drift_audit", layout.drift_audit),
        ):
            m_path = run_manifest_path(stage_dir)
            if m_path.is_file():
                stale_in = stale_manifest_inputs(m_path)
                stale_cfg = (
                    stale_manifest_config(m_path, pipeline_config)
                    if pipeline_config is not None
                    else []
                )
                if stale_in or stale_cfg:
                    details = [f"{p['path']}: {p['reason']}" for p in stale_in] + [
                        p["reason"] for p in stale_cfg
                    ]
                    raise ValueError(
                        f"Cannot freeze bundle for recording {rec_id!r}: upstream stage "
                        f"{stage_name!r} has stale manifest provenance ({'; '.join(details[:5])})."
                    )
        artifacts_map: dict[str, dict[str, Any]] = {}

        eff_qc_path = layout.artifacts / EFFECTIVE_CHANNEL_QC_NAME
        raw_qc_path = layout.qc / "channel_qc.parquet"
        qc_path = eff_qc_path if eff_qc_path.is_file() else raw_qc_path
        if not qc_path.is_file():
            raise FileNotFoundError(f"Missing channel QC for recording {rec_id!r} at {qc_path}")
        artifacts_map["channel_qc"] = _record_file_entry(root, qc_path)
        qc_df = read_table(qc_path)
        n_good_ch = int(qc_df["is_good"].sum())

        bad_path = layout.artifacts / "bad_intervals.parquet"
        scan_summary_path = layout.artifacts / "artifact_scan_summary.json"
        if not bad_path.is_file():
            raise FileNotFoundError(
                f"Missing required artifact mask for recording {rec_id!r} at {bad_path}. "
                "Zero artifacts must be represented by a 0-row bad_intervals.parquet from scan-artifacts."
            )
        if not scan_summary_path.is_file():
            raise FileNotFoundError(
                f"Missing required artifact scan summary for recording {rec_id!r} at {scan_summary_path}."
            )
        bad_df_check = read_table(bad_path)
        if not {"recording_id", "start_s", "stop_s"} <= set(bad_df_check.columns):
            raise ValueError(
                f"Invalid bad_intervals.parquet schema for recording {rec_id!r}: {list(bad_df_check.columns)}"
            )
        scan_summary = json.loads(scan_summary_path.read_text(encoding="utf-8"))
        if scan_summary.get("full_recording_scanned") is not True:
            raise ValueError(
                f"Cannot freeze bundle for recording {rec_id!r}: artifact scan is partial or unverified "
                f"(full_recording_scanned={scan_summary.get('full_recording_scanned')!r}). "
                "Re-run full-recording `scan-artifacts` without --max-duration-s."
            )
        rec_ev_sub = events_df.loc[events_df["recording_id"].astype(str) == str(rec_id)]
        expected_ev_stop = float(rec_ev_sub["stop_s"].max()) if not rec_ev_sub.empty else 0.0
        scan_dur_val = scan_summary.get("scan_duration_s")
        rec_dur_val = scan_summary.get("recording_duration_s")
        if scan_dur_val is not None:
            scan_dur_f = float(scan_dur_val)
            if rec_dur_val is not None and scan_dur_f < float(rec_dur_val) - 0.5:
                raise ValueError(
                    f"Cannot freeze bundle for recording {rec_id!r}: scan_duration_s ({scan_dur_f:.2f}s) "
                    f"is shorter than recording_duration_s ({float(rec_dur_val):.2f}s)."
                )
            if expected_ev_stop > 0.0 and scan_dur_f < expected_ev_stop - 1.0:
                raise ValueError(
                    f"Cannot freeze bundle for recording {rec_id!r}: scan_duration_s ({scan_dur_f:.2f}s) "
                    f"does not cover declared events up to {expected_ev_stop:.2f}s."
                )
        artifacts_map["bad_intervals"] = _record_file_entry(root, bad_path)
        artifacts_map["artifact_scan_summary"] = _record_file_entry(root, scan_summary_path)

        # Enforce mandatory hash-bound human SUA review gate unless explicitly overridden
        resolved_metrics_path, review_info = resolve_quality_metrics(
            layout.sua / AUTOMATIC_METRICS_NAME,
            ignore_manual_curation=ignore_manual_curation,
            require_review=True,
        )
        artifacts_map["quality_metrics"] = _record_file_entry(root, resolved_metrics_path)
        metrics_df = read_table(resolved_metrics_path)
        tier_set = set(quality_tiers)
        tier_mask = (
            metrics_df["quality_tier"].isin(tier_set)
            if "quality_tier" in metrics_df.columns
            else pd.Series(False, index=metrics_df.index)
        )
        if "quality_tier_enhanced" in metrics_df.columns:
            tier_mask |= metrics_df["quality_tier_enhanced"].isin(tier_set)
        n_sua = int(tier_mask.sum())

        if (layout.features / "sorted_unit_spikes.parquet").is_file():
            stale_uf = unit_features_stale_reasons(
                layout,
                pipeline_config,
                ignore_manual_curation=ignore_manual_curation,
                quality_tiers=quality_tiers,
            )
            if stale_uf:
                raise ValueError(
                    f"Cannot freeze bundle for recording {rec_id!r}: unverified or stale sorted_unit_spikes.parquet "
                    f"({'; '.join(stale_uf)}). Rerun `unit-features` or `mea resume`."
                )

        for optional_key, candidate_path in (
            ("waveform_features", layout.sua / "unit_waveform_features.parquet"),
            ("template_waveforms", layout.sua / "unit_template_waveforms.parquet"),
            ("sorted_unit_spikes", layout.features / "sorted_unit_spikes.parquet"),
            ("unit_condition_features", layout.features / "unit_condition_features.parquet"),
            ("vendor_mua_rates", layout.vendor_mua / "vendor_mua_condition_rates.parquet"),
            ("network_summary", layout.network / "network_condition_summary.parquet"),
            ("drift_audit", layout.drift_audit / "recording_drift_audit.parquet"),
            ("drift_summary", layout.drift_audit / "drift_audit_summary.json"),
        ):
            if candidate_path.is_file():
                artifacts_map[optional_key] = _record_file_entry(root, candidate_path)

        sorting_folder = layout.sorting / "sorting"
        if sorting_folder.is_dir():
            artifacts_map["sorting"] = _record_file_entry(root, sorting_folder)

        if "sorted_unit_spikes" not in artifacts_map and "sorting" not in artifacts_map:
            raise FileNotFoundError(
                f"Recording {rec_id!r} has neither features/sorted_unit_spikes.parquet nor sorting/sorting/"
            )

        pulse_candidates = [layout.pulses / "stim_pulses.parquet", layout.artifacts / "stim_pulses.parquet"]
        proto_manifest_file = meta_dir / "protocol_table_manifest.json"
        zero_pulse_protocol = False
        if proto_manifest_file.is_file():
            proto_meta = json.loads(proto_manifest_file.read_text(encoding="utf-8"))
            zero_pulse_protocol = int(proto_meta.get("n_pulses", 0)) == 0 and not proto_meta.get("pulses_csv")
        n_pulses = 0
        for p_path in pulse_candidates:
            if p_path.is_file():
                if zero_pulse_protocol:
                    raise ValueError(
                        f"Recording {rec_id!r} still has stale {p_path} on disk, but protocol_table_manifest.json "
                        "declares 0 pulses. Re-run `mea precheck` to refresh artifact scan without stale pulses."
                    )
                artifacts_map["stim_pulses"] = _record_file_entry(root, p_path)
                n_pulses = len(read_table(p_path))
                break

        lfp_eligible = False
        lfp_elig_path = layout.lfp / "lfp_eligibility.json"
        lfp_power_path = layout.lfp / "lfp_channel_band_power.parquet"
        if lfp_elig_path.is_file():
            elig_payload = json.loads(lfp_elig_path.read_text(encoding="utf-8"))
            lfp_eligible = bool(elig_payload.get("eligible", False))
        if lfp_eligible and lfp_power_path.is_file():
            artifacts_map["lfp_channel_band_power"] = _record_file_entry(root, lfp_power_path)

        drift_status = None
        if "drift_summary" in artifacts_map:
            d_payload = json.loads((root / artifacts_map["drift_summary"]["relpath"]).read_text(encoding="utf-8"))
            drift_status = d_payload.get("primary_status")

        duration_s: float | None = None
        sort_sum_path = layout.sorting / "sorting_summary.json"
        qc_sum_path = layout.qc / "qc_summary.json"
        if sort_sum_path.is_file():
            duration_s = json.loads(sort_sum_path.read_text(encoding="utf-8")).get("duration_s")
        elif qc_sum_path.is_file():
            duration_s = json.loads(qc_sum_path.read_text(encoding="utf-8")).get("duration_s")
        if duration_s is None and "total_duration_s" in metrics_df.columns and not metrics_df.empty:
            duration_s = float(metrics_df["total_duration_s"].iloc[0])

        rec_entries[rec_id] = {
            "recording_id": rec_id,
            "sorter": resolved_sorter,
            "duration_s": float(duration_s) if duration_s is not None else None,
            "n_good_channels": n_good_ch,
            "n_curated_sua_units": n_sua,
            "manual_review_applied": bool(review_info.get("manual_curation_applied", False)),
            "review_stale_metrics_override": (
                bool(metrics_df["review_stale_metrics_override"].any())
                if "review_stale_metrics_override" in metrics_df and not metrics_df.empty
                and metrics_df["review_stale_metrics_override"].notna().all()
                else None
            ),
            "manual_review_bypassed": bool(ignore_manual_curation),
            "lfp_eligible": lfp_eligible,
            "drift_primary_status": drift_status,
            "n_stim_pulses": n_pulses,
            "artifacts": artifacts_map,
        }

    # All validations passed: commit canonical metadata snapshots and atomic bundle_lock.json
    def _atomic_write_csv(df_out: pd.DataFrame, target_path: Path) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        fd_c, tmp_c = tempfile.mkstemp(prefix=f".{target_path.name}.", dir=str(target_path.parent))
        try:
            with os.fdopen(fd_c, "w", encoding="utf-8", newline="") as fh_c:
                df_out.to_csv(fh_c, index=False)
                fh_c.flush()
                os.fsync(fh_c.fileno())
            os.replace(tmp_c, target_path)
        except BaseException:
            try:
                os.unlink(tmp_c)
            except OSError:
                pass
            raise

    if rec_src != canon_rec.resolve():
        _atomic_write_csv(recordings_df, canon_rec)
    if ev_src != canon_ev.resolve():
        _atomic_write_csv(events_df, canon_ev)

    payload = {
        "schema_version": "2.0",
        "pipeline_version": __version__,
        "git_commit": pipeline_git_commit(),
        "locked_at": datetime.now(timezone.utc).isoformat(),
        "sorter": resolved_sorter,
        "quality_tiers_default": list(quality_tiers),
        "manual_curation_bypassed": bool(ignore_manual_curation),
        "metadata": {
            "recordings": _record_file_entry(root, canon_rec),
            "events": _record_file_entry(root, canon_ev),
        },
        "recordings": rec_entries,
    }
    lock_file = bundle_lock_path(root)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{BUNDLE_LOCK_NAME}.", dir=str(root))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, lock_file)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return CanonicalMEABundle(root, payload)


def load_canonical_bundle(
    derivatives: str | Path,
    *,
    verify_hashes: bool = True,
) -> CanonicalMEABundle:
    """Load a frozen Canonical MEA Bundle and verify SHA-256 integrity of every artifact."""
    root = Path(derivatives).expanduser().resolve()
    lock_file = bundle_lock_path(root)
    if not lock_file.is_file():
        raise FileNotFoundError(
            f"No {BUNDLE_LOCK_NAME} found in {root}. Complete upstream processing and manual "
            "waveform review first to freeze the Canonical MEA Bundle."
        )
    payload = json.loads(lock_file.read_text(encoding="utf-8"))
    if verify_hashes:
        _verify_file_entry(root, payload["metadata"]["recordings"], "metadata/recordings.csv")
        _verify_file_entry(root, payload["metadata"]["events"], "metadata/events.csv")
        for rec_id, rec_entry in payload.get("recordings", {}).items():
            for art_key, art_entry in rec_entry.get("artifacts", {}).items():
                _verify_file_entry(root, art_entry, f"{rec_id}:{art_key}")
    return CanonicalMEABundle(root, payload)
