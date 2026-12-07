from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd


TOKEN_RE = re.compile(r"[A-Za-z]+|\d+(?:\.\d+)?")


def _candidate_event_source(
    h5_path: Path,
    aliases: dict[str, str],
    prefer_png: bool,
    duration_s: float,
) -> Path:
    if not prefer_png:
        return h5_path
    prefix = h5_path.stem[:13]
    candidates = list(h5_path.parent.glob(f"{prefix}*.png"))
    if not candidates:
        return h5_path

    known = {key.upper() for key in aliases}

    def score(path: Path) -> tuple[float, int, int]:
        tokens = TOKEN_RE.findall(path.stem.upper())
        try:
            start_index = next(index for index, token in enumerate(tokens) if token in known)
        except StopIteration:
            return (-float("inf"), 0, 0)
        tail = tokens[start_index:]
        numeric = [float(token) for token in tail if _is_number(token)]
        endpoint_s = numeric[-1] * 60.0 if numeric else float("inf")
        # Endpoint agreement outranks the number of recognized labels. This
        # avoids borrowing a longer PNG annotation from an H5 that ended early.
        return (-abs(endpoint_s - duration_s), sum(token in known for token in tail), len(tail))

    best = max(candidates, key=score)
    return best if score(best) > score(h5_path) else h5_path


def parse_filename_events(
    h5_path: str | Path,
    duration_s: float,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, list[str]]:
    """Parse the confirmed initial-condition/transition-minute filename scheme.

    The first label is present from time zero. A label's following minute ends
    that interval and starts the next label; the final minute is the intended
    recording endpoint. Thus ``VEH_18_DRUG_37_VEH_60`` means VEH from 0--18,
    DRUG from 18--37, and VEH washout from 37--60 minutes.
    """
    h5_path = Path(h5_path)
    semantics = config.get("filename_semantics")
    if semantics != "initial_condition_transition_minutes":
        raise ValueError("filename_semantics must be initial_condition_transition_minutes")
    aliases = {str(k).upper(): str(v).upper() for k, v in config["condition_aliases"].items()}
    concentrations = {
        str(k).upper(): float(v)
        for k, v in config.get("condition_concentrations_nM", {}).items()
    }
    confirm_status = str(config.get("confirm_status", "draft"))
    experimental_unit = str(config.get("experimental_unit", "recording"))
    animal_id = h5_path.stem if config.get("one_recording_per_animal", False) else None
    source = _candidate_event_source(
        h5_path,
        aliases,
        bool(config.get("prefer_matching_png_name", True)),
        duration_s,
    )
    tokens = TOKEN_RE.findall(source.stem.upper())
    warnings: list[str] = []
    try:
        start_index = next(index for index, token in enumerate(tokens) if token in aliases)
    except StopIteration as exc:
        raise ValueError(f"No configured condition token found in {source.name}") from exc

    rows: list[dict[str, Any]] = []
    cursor_s = 0.0
    index = start_index
    event_index = 0
    last_drug: str | None = None
    phase_counts: dict[str, int] = {}
    renamed_phases: list[str] = []

    def _unique_phase(label: str) -> str:
        # Repeated applications (e.g. VEH_18_DRUG_37_VEH_60_DRUG_80_VEH_100)
        # would otherwise emit the same phase label twice, and downstream
        # min/max phase bounds would silently span the interleaved epochs.
        # Disambiguate deterministically by occurrence index; the first
        # occurrence keeps its name so single-application protocols are
        # byte-identical.
        count = phase_counts.get(label, 0) + 1
        phase_counts[label] = count
        if count == 1:
            return label
        renamed = f"{label}_{count}"
        renamed_phases.append(renamed)
        return renamed

    while index < len(tokens):
        token = tokens[index]
        if token in aliases:
            condition = aliases[token]
            if index + 1 >= len(tokens) or not _is_number(tokens[index + 1]):
                warnings.append(f"Condition {token} lacks an end minute")
                index += 1
                continue
            end_s = float(tokens[index + 1]) * 60.0
            source_label = token
            index += 2
        elif _is_number(token):
            condition = "UNLABELED"
            end_s = float(token) * 60.0
            source_label = "MISSING_CONDITION"
            warnings.append(f"Unlabeled terminal interval ending at {token} min")
            index += 1
        else:
            index += 1
            continue

        if end_s <= cursor_s:
            warnings.append(f"Non-increasing endpoint {end_s / 60:g} min ignored")
            continue
        event_index += 1
        # Roles are assigned by position and drug status, not by a hard-coded
        # baseline medium name: any condition listed in condition_concentrations
        # is a drug phase; the first non-drug condition is the baseline; a return
        # to a non-drug condition after a drug is that drug's washout.
        if condition in concentrations:
            phase = f"drug_{condition}"
            previous_drug = last_drug
            last_drug = condition
        elif event_index == 1:
            phase = f"baseline_{condition}"
            previous_drug = None
        elif last_drug is not None:
            phase = f"washout_after_{last_drug}"
            previous_drug = last_drug
        else:
            phase = condition
            previous_drug = last_drug
        phase = _unique_phase(phase)
        rows.append(
            {
                "recording_id": h5_path.stem,
                "animal_id": animal_id,
                "slice_id": h5_path.stem,
                "experimental_unit": experimental_unit,
                "event_id": f"condition_{event_index:02d}",
                "event_class": "condition",
                "condition": condition,
                "phase": phase,
                "previous_drug": previous_drug,
                "concentration_nM": concentrations.get(condition),
                "source_label": source_label,
                "start_s": cursor_s,
                "stop_s": min(end_s, duration_s),
                "source": f"filename:{source.name}",
                "semantics": "initial_condition_at_zero; boundary_minute_starts_next_condition; final_minute_is_recording_end",
                "confirm_status": confirm_status,
                "uncertainty_s": None,
                "notes": (
                    "Transition semantics and slice unit confirmed; drug concentrations "
                    "follow configured condition_concentrations_nM"
                ),
            }
        )
        cursor_s = end_s
        if cursor_s >= duration_s:
            break

    tolerance = float(config.get("duration_tolerance_s", 90.0))
    if cursor_s < duration_s - tolerance:
        event_index += 1
        rows.append(
            {
                "recording_id": h5_path.stem,
                "animal_id": animal_id,
                "slice_id": h5_path.stem,
                "experimental_unit": experimental_unit,
                "event_id": f"condition_{event_index:02d}",
                "event_class": "condition",
                "condition": "UNLABELED",
                "phase": _unique_phase("UNLABELED"),
                "previous_drug": last_drug,
                "concentration_nM": None,
                "source_label": "MISSING_TERMINAL_INTERVAL",
                "start_s": cursor_s,
                "stop_s": duration_s,
                "source": f"filename:{source.name}",
                "semantics": "initial_condition_at_zero; boundary_minute_starts_next_condition; final_minute_is_recording_end",
                "confirm_status": confirm_status,
                "uncertainty_s": None,
                "notes": "Filename does not cover the complete recording",
            }
        )
        warnings.append("Filename endpoints do not cover the full H5 duration")
    elif abs(cursor_s - duration_s) > tolerance:
        warnings.append(
            f"Final filename endpoint ({cursor_s:.1f}s) differs from H5 duration ({duration_s:.1f}s)"
        )

    if renamed_phases:
        warnings.append(
            "Repeated applications produced duplicate phase labels; renamed by "
            f"occurrence to stay unique: {', '.join(renamed_phases)}"
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError(f"No event intervals parsed from {source.name}")
    return frame, warnings


def parse_inventory_events(inventory: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    events: list[pd.DataFrame] = []
    warning_rows: list[dict[str, str]] = []
    for row in inventory.itertuples(index=False):
        frame, warnings = parse_filename_events(row.file_path, row.duration_s, config)
        events.append(frame)
        warning_rows.extend({"recording_id": row.recording_id, "warning": item} for item in warnings)
    return pd.concat(events, ignore_index=True), pd.DataFrame(warning_rows, columns=["recording_id", "warning"])


def parse_inventory_timepoints(inventory: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Extract confirmed perfusion transitions plus the intended recording end."""
    aliases = {str(k).upper(): str(v).upper() for k, v in config["condition_aliases"].items()}
    concentrations = {
        str(k).upper(): float(v)
        for k, v in config.get("condition_concentrations_nM", {}).items()
    }
    confirm_status = str(config.get("confirm_status", "draft"))
    experimental_unit = str(config.get("experimental_unit", "recording"))
    rows: list[dict[str, Any]] = []
    for recording in inventory.itertuples(index=False):
        h5_path = Path(recording.file_path)
        source = _candidate_event_source(
            h5_path,
            aliases,
            bool(config.get("prefer_matching_png_name", True)),
            float(recording.duration_s),
        )
        tokens = TOKEN_RE.findall(source.stem.upper())
        try:
            start_index = next(index for index, token in enumerate(tokens) if token in aliases)
        except StopIteration:
            continue
        pairs: list[tuple[str, str, float]] = []
        index = start_index
        while index + 1 < len(tokens):
            label, time_token = tokens[index], tokens[index + 1]
            if label in aliases and _is_number(time_token):
                pairs.append((aliases[label], label, float(time_token) * 60.0))
                index += 2
            else:
                index += 1
        if not pairs:
            continue

        def add_point(
            point_index: int,
            event_class: str,
            label: str,
            source_label: str,
            time_s: float,
        ) -> None:
            rows.append(
                {
                    "recording_id": recording.recording_id,
                    "animal_id": (
                        recording.recording_id
                        if config.get("one_recording_per_animal", False)
                        else None
                    ),
                    "slice_id": recording.recording_id,
                    "experimental_unit": experimental_unit,
                    "timepoint_id": f"timepoint_{point_index:02d}",
                    "event_class": event_class,
                    "label": label,
                    "source_label": source_label,
                    "concentration_nM": concentrations.get(label),
                    "time_s": time_s,
                    "in_recording": 0.0 <= time_s <= float(recording.duration_s),
                    "source": f"filename:{source.name}",
                    "confirm_status": confirm_status,
                    "semantics": "condition_start_time; final point is intended recording_end",
                }
            )

        first_condition, first_source_label, _ = pairs[0]
        add_point(1, "initial_condition", first_condition, first_source_label, 0.0)
        for pair_index in range(1, len(pairs)):
            condition, source_label, _ = pairs[pair_index]
            transition_s = pairs[pair_index - 1][2]
            add_point(
                pair_index + 1,
                "perfusion_transition",
                condition,
                source_label,
                transition_s,
            )
        add_point(
            len(pairs) + 1,
            "recording_end",
            "RECORDING_END",
            "TERMINAL_MINUTE",
            pairs[-1][2],
        )
    return pd.DataFrame(rows)


def _is_number(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True
