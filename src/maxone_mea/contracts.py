from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


RECORDING_REQUIRED = ("recording_id", "recording_path", "experimental_unit_id")
EVENT_REQUIRED = ("recording_id", "event_id", "start_s", "stop_s", "condition")


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    # CSV type inference turns IDs such as 001 into 1. Converters also
    # preserve literal identifiers such as NA while other columns retain NA handling.
    ids = ("recording_id", "event_id", "subject_id", "experimental_unit_id", "unit_id", "unit_key")
    table = pd.read_csv(path, dtype=dict.fromkeys(ids, str))
    # On pandas 3 even a converter maps literal "NA" to a missing value.
    # Re-read only affected ID columns; keep normal NA/numeric inference for measurements.
    ambiguous = [key for key in ids if key in table and table[key].isna().any()]
    if ambiguous:
        table[ambiguous] = pd.read_csv(path, usecols=ambiguous, dtype=str, keep_default_na=False)[ambiguous]
    for key in ids:
        if key in table:
            table[key] = table[key].str.strip()
    return table


def _missing_columns(table: pd.DataFrame, required: tuple[str, ...]) -> list[str]:
    return [column for column in required if column not in table.columns]


def validate_analysis_contracts(
    recordings: pd.DataFrame,
    events: pd.DataFrame,
    *,
    base_dir: str | Path | None = None,
    require_source_files: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Validate platform-neutral recording and event tables.

    The experimental unit is mandatory because treating electrodes, units or
    repeated recordings as independent biological replicates is a major source
    of false precision in MEA studies.
    """
    recordings = recordings.copy()
    events = events.copy()
    if "recording_path" not in recordings and "file_path" in recordings:
        recordings = recordings.rename(columns={"file_path": "recording_path"})
    issues: list[dict[str, str]] = []

    missing_recording = _missing_columns(recordings, RECORDING_REQUIRED)
    missing_event = _missing_columns(events, EVENT_REQUIRED)
    for column in missing_recording:
        issues.append({"severity": "error", "scope": "recordings", "message": f"missing column: {column}"})
    for column in missing_event:
        issues.append({"severity": "error", "scope": "events", "message": f"missing column: {column}"})
    if missing_recording or missing_event:
        report = {"valid": False, "n_errors": len(issues), "n_warnings": 0}
        return recordings, events, pd.DataFrame(issues), report

    for column in ("recording_id", "recording_path", "experimental_unit_id"):
        recordings[column] = recordings[column].astype("string").str.strip()
    for column in ("recording_id", "event_id", "condition"):
        events[column] = events[column].astype("string").str.strip()
    if "phase" not in events:
        events["phase"] = events["condition"]
    else:
        events["phase"] = events["phase"].astype("string").str.strip()

    if recordings.empty:
        issues.append({"severity": "error", "scope": "recordings", "message": "no recordings"})
    for table, scope, columns in ((recordings, "recordings", ("recording_id", "recording_path")),
                                  (events, "events", ("recording_id", "event_id", "condition", "phase"))):
        for column in columns:
            if (table[column].isna() | table[column].eq("")).any():
                issues.append({"severity": "error", "scope": scope, "message": f"empty {column}"})
    if recordings["recording_id"].duplicated().any():
        duplicate = sorted(recordings.loc[recordings["recording_id"].duplicated(False), "recording_id"].unique())
        issues.append({"severity": "error", "scope": "recordings", "message": f"duplicate recording_id: {duplicate}"})
    empty_units = recordings["experimental_unit_id"].isna() | recordings["experimental_unit_id"].eq("")
    if empty_units.any():
        issues.append({"severity": "error", "scope": "recordings", "message": "experimental_unit_id is empty"})

    root = Path(base_dir).resolve() if base_dir is not None else Path.cwd()
    resolved_paths: list[str] = []
    for item in recordings["recording_path"]:
        source = Path(str(item)).expanduser()
        source = source if source.is_absolute() else root / source
        resolved_paths.append(str(source.resolve()))
        if require_source_files and not source.exists():
            issues.append({"severity": "error", "scope": "recordings", "message": f"recording_path does not exist: {source}"})
    recordings["recording_path"] = resolved_paths

    event_key_duplicate = events.duplicated(["recording_id", "event_id"], keep=False)
    if event_key_duplicate.any():
        keys = events.loc[event_key_duplicate, ["recording_id", "event_id"]].drop_duplicates()
        issues.append({"severity": "error", "scope": "events", "message": f"duplicate recording/event keys: {keys.to_dict(orient='records')}"})
    phase_key_duplicate = events.duplicated(["recording_id", "phase"], keep=False)
    if phase_key_duplicate.any():
        keys = events.loc[phase_key_duplicate, ["recording_id", "phase"]].drop_duplicates()
        issues.append(
            {
                "severity": "error",
                "scope": "events",
                "message": (
                    f"duplicate recording/phase keys: {keys.to_dict(orient='records')}; "
                    "phase labels must be unique per recording (downstream phase bounds "
                    "would silently span interleaved epochs) — disambiguate repeated "
                    "applications, e.g. drug_DRUG_2"
                ),
            }
        )
    event_recordings = set(events["recording_id"].dropna())
    recording_ids = set(recordings["recording_id"].dropna())
    unknown = sorted(event_recordings - recording_ids)
    if unknown:
        issues.append({"severity": "error", "scope": "events", "message": f"unknown recording_id values: {unknown}"})
    without_events = sorted(recording_ids - event_recordings)
    if without_events:
        issues.append({"severity": "error", "scope": "events", "message": f"recordings without events: {without_events}"})

    for column in ("start_s", "stop_s"):
        events[column] = pd.to_numeric(events[column], errors="coerce")
    invalid_times = (
        ~np.isfinite(events["start_s"])
        | ~np.isfinite(events["stop_s"])
        | (events["start_s"] < 0)
        | (events["stop_s"] <= events["start_s"])
    )
    if invalid_times.any():
        keys = events.loc[invalid_times, ["recording_id", "event_id"]].to_dict(orient="records")
        issues.append({"severity": "error", "scope": "events", "message": f"invalid event intervals: {keys}"})
    for recording_id, group in events.loc[~invalid_times].groupby("recording_id", observed=True):
        ordered = group.sort_values(["start_s", "stop_s"])
        overlap = ordered["start_s"].to_numpy(float)[1:] < ordered["stop_s"].to_numpy(float)[:-1]
        if np.any(overlap):
            issues.append({"severity": "error", "scope": f"events:{recording_id}", "message": "event intervals overlap"})

    if "subject_id" not in recordings:
        recordings["subject_id"] = recordings["experimental_unit_id"]
        issues.append({"severity": "warning", "scope": "recordings", "message": "subject_id absent; copied from experimental_unit_id"})
    else:
        recordings["subject_id"] = recordings["subject_id"].astype("string").str.strip()
        missing_subject = recordings["subject_id"].isna() | recordings["subject_id"].eq("")
        if missing_subject.any():
            recordings.loc[missing_subject, "subject_id"] = recordings.loc[
                missing_subject, "experimental_unit_id"
            ]
            issues.append(
                {
                    "severity": "warning",
                    "scope": "recordings",
                    "message": "empty subject_id values copied from experimental_unit_id",
                }
            )
    if "group" not in recordings:
        recordings["group"] = "all"
        issues.append({"severity": "warning", "scope": "recordings", "message": "group absent; assigned 'all'"})
    else:
        recordings["group"] = recordings["group"].astype("string").str.strip()
        missing_group = recordings["group"].isna() | recordings["group"].eq("")
        if missing_group.any():
            recordings.loc[missing_group, "group"] = "all"
            issues.append(
                {
                    "severity": "warning",
                    "scope": "recordings",
                    "message": "empty group values assigned 'all'",
                }
            )
    for unit_id, group in recordings.groupby("experimental_unit_id", observed=True):
        if group["subject_id"].nunique(dropna=False) != 1:
            issues.append(
                {
                    "severity": "error",
                    "scope": f"experimental_unit:{unit_id}",
                    "message": "one experimental_unit_id maps to multiple subject_id values",
                }
            )
        if group["group"].nunique(dropna=False) != 1:
            issues.append(
                {
                    "severity": "error",
                    "scope": f"experimental_unit:{unit_id}",
                    "message": "one experimental_unit_id maps to multiple group values",
                }
            )
    for subject_id, group in recordings.groupby("subject_id", observed=True):
        if group["group"].nunique(dropna=False) != 1:
            issues.append(
                {
                    "severity": "error",
                    "scope": f"subject:{subject_id}",
                    "message": "one subject_id maps to multiple group values",
                }
            )
    subjects_with_multiple_experimental_units = int(
        (
            recordings.groupby("subject_id", observed=True)["experimental_unit_id"]
            .nunique()
            > 1
        ).sum()
    )
    if subjects_with_multiple_experimental_units:
        issues.append(
            {
                "severity": "warning",
                "scope": "recordings",
                "message": (
                    f"{subjects_with_multiple_experimental_units} subject(s) contribute multiple "
                    "experimental units; group inference should aggregate to subject_id"
                ),
            }
        )

    issues_table = pd.DataFrame(issues, columns=["severity", "scope", "message"])
    n_errors = int((issues_table["severity"] == "error").sum()) if len(issues_table) else 0
    n_warnings = int((issues_table["severity"] == "warning").sum()) if len(issues_table) else 0
    report = {
        "valid": n_errors == 0,
        "n_errors": n_errors,
        "n_warnings": n_warnings,
        "n_recordings": len(recordings),
        "n_experimental_units": int(recordings["experimental_unit_id"].nunique()),
        "n_subjects": int(recordings["subject_id"].nunique()),
        "n_subjects_with_multiple_experimental_units": (
            subjects_with_multiple_experimental_units
        ),
        "n_events": len(events),
        "replicate_warning": "Inferential replication uses experimental_unit_id, never electrodes or sorted units.",
    }
    return recordings, events, issues_table, report
