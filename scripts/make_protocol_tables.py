#!/usr/bin/env python3
"""Create reviewed recordings.csv and events.csv tables from a YAML protocol."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

import h5py
import pandas as pd
import yaml


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from maxone_mea.contracts import validate_analysis_contracts
from maxone_mea.io import _discover_maxwell_datastore, inspect_maxwell_h5, split_recording_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("protocol", type=Path, nargs="+", help="One reviewed YAML per recording")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing protocol tables")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--allow-duration-mismatch",
        action="store_true",
        help="Write tables even when the last phase does not match the H5 duration.",
    )
    return parser.parse_args()


def recording_duration_s(path: str | Path) -> float:
    parts = split_recording_paths(path)
    joined = ";".join(str(p) for p in parts)
    try:
        return float(inspect_maxwell_h5(joined, hash_mode="none").duration_s)
    except Exception:
        total_frames = 0
        sampling = 0.0
        for part in parts:
            with h5py.File(part, "r") as handle:
                base = _discover_maxwell_datastore(handle)
                raw = handle[f"{base}/groups/routed/raw"]
                sampling = float(handle[f"{base}/settings/sampling"][0])
                total_frames += int(raw.shape[1])
        return total_frames / sampling


def protocol_rows(protocol: Path, allow_duration_mismatch: bool):
    text = protocol.read_text(encoding="utf-8")
    payload = yaml.safe_load(text)
    literals = yaml.load(text, Loader=yaml.BaseLoader)
    recording = dict(payload["recording"])
    for key in ("recording_id", "experimental_unit_id", "subject_id", "slice_id"):
        if key in recording:
            recording[key] = literals["recording"][key]
    phases = list(payload["phases"])

    required_recording = {"recording_id", "recording_path", "experimental_unit_id"}
    missing = required_recording - set(recording)
    if missing:
        raise SystemExit(f"recording is missing fields: {sorted(missing)}")
    source_parts = split_recording_paths(str(recording["recording_path"]), base_dir=protocol.parent)
    missing_sources = [p for p in source_parts if not p.is_file()]
    if missing_sources:
        raise SystemExit(f"recording_path does not exist: {missing_sources[0]}")
    source = ";".join(str(p) for p in source_parts)
    if not phases:
        raise SystemExit("phases must contain at least one interval")

    duration_s = recording_duration_s(source)
    normalized: list[dict] = []
    previous_stop = 0.0
    for index, raw_phase in enumerate(phases, start=1):
        phase = dict(raw_phase)
        start_s = float(phase["start_s"])
        stop_s = float(phase["stop_s"])
        if not all(map(math.isfinite, (start_s, stop_s))):
            raise SystemExit(f"phase {index} has non-finite times")
        if abs(start_s - previous_stop) > 1e-6:
            raise SystemExit(
                f"phase {index} is not contiguous: expected start_s={previous_stop}, got {start_s}"
            )
        if stop_s <= start_s:
            raise SystemExit(f"phase {index} has stop_s <= start_s")
        previous_stop = stop_s
        normalized.append(
            {
                "recording_id": recording["recording_id"],
                "animal_id": recording.get("subject_id", recording["experimental_unit_id"]),
                "slice_id": recording.get("slice_id", recording["experimental_unit_id"]),
                "experimental_unit": recording.get("experimental_unit_type", "slice"),
                "event_id": literals["phases"][index - 1].get("event_id", f"condition_{index:02d}"),
                "event_class": "condition",
                "condition": str(phase["condition"]),
                "phase": str(phase.get("phase", phase["condition"])),
                "previous_drug": phase.get("previous_drug"),
                "concentration_nM": phase.get("concentration_nM"),
                "source_label": phase.get("source_label", phase["condition"]),
                "start_s": start_s,
                "stop_s": stop_s,
                "source": f"reviewed_protocol:{protocol.resolve()}",
                "semantics": "explicit_half_open_intervals_seconds",
                "confirm_status": recording.get("confirm_status", "confirmed"),
                "uncertainty_s": phase.get("uncertainty_s"),
                "notes": phase.get("notes", ""),
            }
        )

    mismatch_s = abs(previous_stop - duration_s)
    tolerance_s = float(payload.get("duration_tolerance_s", 1.0))
    if not math.isfinite(tolerance_s) or tolerance_s < 0:
        raise SystemExit("duration_tolerance_s must be a nonnegative finite number")
    if mismatch_s > tolerance_s and not allow_duration_mismatch:
        raise SystemExit(
            f"last phase ends at {previous_stop:.6f}s but H5 duration is "
            f"{duration_s:.6f}s (difference {mismatch_s:.6f}s)"
        )

    recording_row = {
        "recording_id": recording["recording_id"],
        "recording_path": str(source),
        "experimental_unit_id": recording["experimental_unit_id"],
        "subject_id": recording.get("subject_id", recording["experimental_unit_id"]),
        "group": recording.get("group", "all"),
    }
    summary = {
        "recording_id": recording["recording_id"],
        "recording_path": str(source),
        "duration_s": duration_s,
        "protocol_stop_s": previous_stop,
        "duration_difference_s": mismatch_s,
        "n_phases": len(normalized),
    }
    return recording_row, normalized, summary


def main() -> int:
    args = parse_args()
    records, events, summaries = [], [], []
    for protocol in args.protocol:
        rec, rows, info = protocol_rows(protocol.resolve(), args.allow_duration_mismatch)
        records.append(rec)
        events.extend(rows)
        summaries.append(info)
    if len({r["recording_id"] for r in records}) != len(records):
        raise SystemExit("Duplicate recording_id across protocol files")

    recordings_table, events_table = pd.DataFrame(records), pd.DataFrame(events)
    _, _, issues, report = validate_analysis_contracts(recordings_table, events_table)
    if not report["valid"]:
        raise SystemExit(issues.to_string(index=False))
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(summaries[0]) if len(records) == 1 else {"recordings": summaries}
    summary.update(recordings_csv=str(output / "recordings.csv"), events_csv=str(output / "events.csv"))
    lock = output / ".protocol_tables.lock"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError:
        raise SystemExit(f"Another protocol export is in progress: {lock}")
    try:
        with TemporaryDirectory(dir=output) as temp:
            stage = Path(temp)
            recordings_table.to_csv(stage / "recordings.csv", index=False)
            events_table.to_csv(stage / "events.csv", index=False)
            (stage / "protocol_table_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
            names = ("recordings.csv", "events.csv", "protocol_table_manifest.json")
            existing = [name for name in names if (output / name).exists()]
            if existing and not args.overwrite:
                raise SystemExit("Protocol tables exist. Supply every protocol together in a new directory or use --overwrite.")
            backup = stage / "previous"
            backup.mkdir()
            for name in existing:
                shutil.copy2(output / name, backup / name)
            published = []
            try:
                for name in names:  # publish the manifest after both staged tables
                    (stage / name).replace(output / name)
                    published.append(name)
            except BaseException:
                for name in reversed(published):
                    if name in existing:
                        (backup / name).replace(output / name)
                    else:
                        (output / name).unlink()
                raise
    finally:
        lock.unlink()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
