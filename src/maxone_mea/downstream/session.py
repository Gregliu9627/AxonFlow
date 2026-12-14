"""First-pass-valid output session helper for custom user & AI-authored MEA analyses.

Eliminates repeated manifest/validator debugging loops by automatically:
1. Writing synced `.parquet` + `.csv` table pairs;
2. Tracking `declared_windows_by_recording` for sliding-window tables;
3. Tracking `expected_table_analysis_labels` and `expected_subject_stage_pairs` for subject tables;
4. Recording explicit `declared_subset_scope` (with mandatory scientific rationale) when analyzing
   a targeted subset of recordings, subjects, or experimental phases;
5. Binding `run_manifest.json` to `bundle_lock.json` SHA-256 and verifying `validate_custom_analysis_dir`
   on finalization.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any

import pandas as pd

from ..core.bundle import CanonicalMEABundle, bundle_lock_path, load_canonical_bundle
from ..provenance import write_run_manifest
from .validator import validate_custom_analysis_dir


class CustomAnalysisSession:
    """Guardrailed output writer & validator for bespoke downstream scripts."""

    def __init__(
        self,
        bundle_or_derivatives: CanonicalMEABundle | str | Path,
        output_dir: str | Path,
        *,
        command: str = "custom:downstream",
        quality_tiers: Sequence[str] = ("SUA_strict", "SUA_lenient"),
        minimum_n_for_test: int = 6,
        arm_column: str = "treatment_arm",
        config: dict[str, Any] | None = None,
    ) -> None:
        self.bundle: CanonicalMEABundle = (
            bundle_or_derivatives
            if isinstance(bundle_or_derivatives, CanonicalMEABundle)
            else load_canonical_bundle(bundle_or_derivatives, verify_hashes=True)
        )
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir = self.output_dir / "figures"
        self.command = str(command)
        self.quality_tiers = tuple(str(t) for t in quality_tiers)
        self.minimum_n_for_test = max(4, int(minimum_n_for_test))
        self.arm_column = str(arm_column)
        self._config: dict[str, Any] = {
            "quality_tiers": list(self.quality_tiers),
            "minimum_n_for_test": self.minimum_n_for_test,
            "arm_column": self.arm_column,
            **(dict(config) if config else {}),
        }
        self._extra: dict[str, Any] = {}
        self._declared_windows: dict[str, set[str]] = {}
        self._table_labels: dict[str, list[str]] = {}
        self._subject_pairs: dict[str, set[str]] = {}
        self._figures: list[str] = []
        self._subset_scope: dict[str, Any] | None = None

    def declare_subset_scope(
        self,
        *,
        rationale: str,
        recordings: Sequence[str] | None = None,
        subjects: Sequence[str] | None = None,
        events_by_recording: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        """Explicitly declare an intentional subset of recordings, subjects, or events with rationale."""
        clean_reason = str(rationale or "").strip()
        if not clean_reason:
            raise ValueError("declare_subset_scope requires a non-empty scientific rationale.")
        scope: dict[str, Any] = {"rationale": clean_reason}
        if recordings is not None:
            scope["recordings"] = sorted({str(r).strip() for r in recordings if str(r).strip()})
        if subjects is not None:
            scope["subjects"] = sorted({str(s).strip() for s in subjects if str(s).strip()})
        if events_by_recording is not None:
            scope["events_by_recording"] = {
                str(k).strip(): sorted({str(e).strip() for e in v if str(e).strip()})
                for k, v in events_by_recording.items()
            }
        self._subset_scope = scope

    def register_figures(self, paths: Sequence[str | Path]) -> None:
        for p in paths:
            self._figures.append(str(p))

    def write_json(self, filename: str, payload: dict[str, Any]) -> Path:
        target = self.output_dir / filename
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return target

    def write_markdown(self, filename: str, text: str) -> Path:
        target = self.output_dir / filename
        target.write_text(text, encoding="utf-8")
        return target

    def write_table(
        self,
        stem: str,
        df: pd.DataFrame,
        *,
        write_parquet: bool = True,
        write_csv: bool = True,
    ) -> tuple[Path | None, Path | None]:
        """Write synced `.parquet` + `.csv` table pair and auto-register sliding/subject manifest keys."""
        pq_path = (self.output_dir / f"{stem}.parquet") if write_parquet else None
        csv_path = (self.output_dir / f"{stem}.csv") if write_csv else None
        if pq_path is not None:
            df.to_parquet(pq_path, index=False)
        if csv_path is not None:
            df.to_csv(csv_path, index=False)

        cols = set(df.columns)
        if not df.empty and {"recording_id", "window_id"} <= cols:
            for r_id, grp in df.groupby(df["recording_id"].astype(str), sort=False):
                self._declared_windows.setdefault(str(r_id), set()).update(grp["window_id"].astype(str))
        if not df.empty and {"inference_unit_id", "analysis_label"} <= cols:
            labels = sorted(set(df["analysis_label"].astype(str)))
            self._table_labels[stem] = labels
            for subj, s_grp in df.groupby(df["inference_unit_id"].astype(str), sort=False):
                self._subject_pairs.setdefault(str(subj), set()).update(s_grp["analysis_label"].astype(str))
        return pq_path, csv_path

    def set_extra(self, **kwargs: Any) -> None:
        self._extra.update(kwargs)

    def finalize(self, *, validate: bool = True, strict: bool = True) -> tuple[bool, list[dict[str, str]]]:
        """Write `run_manifest.json` bound to `bundle_lock.json` and run exit validation."""
        extra: dict[str, Any] = dict(self._extra)
        if self._declared_windows:
            extra["declared_windows_by_recording"] = {
                k: sorted(v) for k, v in sorted(self._declared_windows.items())
            }
        if self._table_labels:
            extra["expected_table_analysis_labels"] = dict(self._table_labels)
            all_labs = sorted({lab for vals in self._table_labels.values() for lab in vals})
            extra.setdefault("expected_analysis_labels", all_labs)
        if self._subject_pairs:
            extra.setdefault(
                "expected_subject_stage_pairs",
                {k: sorted(v) for k, v in sorted(self._subject_pairs.items())},
            )
        if self._subset_scope is not None:
            extra["declared_subset_scope"] = self._subset_scope
        if self._figures:
            extra["figures"] = list(dict.fromkeys(self._figures))

        write_run_manifest(
            self.output_dir / "run_manifest.json",
            command=self.command,
            inputs=[bundle_lock_path(self.bundle.derivatives)],
            config=self._config,
            extra=extra,
        )
        if not validate:
            return True, []
        ok, issues = validate_custom_analysis_dir(
            self.output_dir,
            self.bundle.derivatives,
            quality_tiers=self.quality_tiers,
        )
        if strict and not ok:
            summary = "; ".join(f"[{i['code']}] {i['message']}" for i in issues[:5])
            raise ValueError(
                f"CustomAnalysisSession validation failed with {len(issues)} issue(s): {summary}"
            )
        return ok, issues

    def __enter__(self) -> CustomAnalysisSession:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None and not (self.output_dir / "run_manifest.json").is_file():
            self.finalize(validate=True, strict=True)


__all__ = ["CustomAnalysisSession"]
