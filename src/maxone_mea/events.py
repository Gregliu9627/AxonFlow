from __future__ import annotations

import glob as _glob
import re
from pathlib import Path
from typing import Any

import pandas as pd

from .io import split_recording_paths


TOKEN_RE = re.compile(r"[A-Za-z]+|\d+(?:\.\d+)?")


def _tokenize_with_aliases(stem: str, aliases: dict[str, str] | set[str]) -> list[str]:
    """Tokenize filename stem preserving configured alphanumeric drug names (e.g. MK801, 4AP, 5HT)."""
    text = stem.upper()
    known = sorted(
        {str(k).upper() for k in aliases if str(k).strip()},
        key=len,
        reverse=True,
    )
    special_known = [k for k in known if not k.isalpha()]
    if not special_known:
        return TOKEN_RE.findall(text)
    alias_pat = "|".join(re.escape(k) for k in special_known)
    combined = re.compile(rf"(?<![A-Z0-9])(?:{alias_pat})(?![A-Z0-9])|[A-Za-z]+|\d+(?:\.\d+)?")
    return combined.findall(text)


_DOSE_UNIT_TO_NM = {
    "PM": 1e-3,
    "NM": 1.0,
    "UM": 1e3,
    "MM": 1e6,
}
_DOSE_UNIT_DISPLAY = {
    "PM": "pM",
    "NM": "nM",
    "UM": "uM",
    "MM": "mM",
}
_GENERIC_DATA_STEMS = frozenset({"data", "raw", "recording", "experiment"})


def _source_text(path: Path) -> str:
    return path.name if path.is_dir() else path.stem


def _match_alias_token(
    token: str,
    aliases: dict[str, str],
) -> tuple[str | None, str | None]:
    """Return ``(canonical_condition, matched_alias_key)`` with prefix fallback for typos (len>=4)."""
    if token in aliases:
        return aliases[token], token
    if token.isalpha() and len(token) >= 5:
        for key in sorted(aliases, key=len, reverse=True):
            if len(key) >= 4 and key.isalpha() and (token.startswith(key) or (len(token) >= 6 and key.startswith(token))):
                return aliases[key], key
    return None, None


def _candidate_event_source(
    h5_path: Path,
    aliases: dict[str, str],
    prefer_png: bool,
    duration_s: float,
) -> Path:
    known = {key.upper() for key in aliases}

    def score(path: Path) -> tuple[int, float, int, int]:
        tokens = _tokenize_with_aliases(_source_text(path), known)
        try:
            start_index = next(index for index, token in enumerate(tokens) if token in known)
        except StopIteration:
            return (0, -float("inf"), 0, 0)
        tail = tokens[start_index:]
        numeric = [float(token) for token in tail if _is_number(token)]
        endpoint_s = numeric[-1] * 60.0 if numeric else float("inf")
        # Any source with recognized condition tokens outranks one with zero (e.g. data.raw.h5).
        # Among matching sources, endpoint agreement outranks token count.
        return (1, -abs(endpoint_s - duration_s), sum(token in known for token in tail), len(tail))

    candidates: list[Path] = [h5_path]
    h5_has_tokens = score(h5_path)[0] > 0
    clean_stem = h5_path.stem.replace(".raw", "").strip().lower()
    if prefer_png:
        if clean_stem in _GENERIC_DATA_STEMS or not h5_has_tokens:
            raw_pngs = list(h5_path.parent.glob("*.png"))
            candidates.extend(raw_pngs)
        else:
            prefix = h5_path.stem[:13]
            escaped = _glob.escape(prefix)
            raw_candidates = list(h5_path.parent.glob(f"{escaped}*.png"))
            candidates.extend(
                p
                for p in raw_candidates
                if len(prefix) >= 13
                or p.stem == prefix
                or (len(p.stem) > len(prefix) and not p.stem[len(prefix)].isalnum())
            )
    if not h5_has_tokens and h5_path.parent != h5_path and h5_path.parent.name:
        candidates.append(h5_path.parent)

    best = max(candidates, key=score)
    return best if score(best) > score(h5_path) else h5_path


def parse_filename_events(
    h5_path: str | Path,
    duration_s: float,
    config: dict[str, Any],
    *,
    recording_id: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Parse the confirmed initial-condition/transition-minute filename scheme.

    Supports both:
    - ``VEH_18_DRUG_37_VEH_60`` (condition followed by end minute; final minute
      is the intended recording endpoint).
    - ``0_ACSF_15_100um ket_30_acsf_45_300um ket_60_acsf`` (leading-zero start
      minutes with optional inline concentrations and terminal phase running to
      ``duration_s``, including MaxLab Live ``<protocol_folder>/data.raw.h5``).
    """
    h5_path = split_recording_paths(h5_path)[0]
    semantics = config.get("filename_semantics")
    if semantics not in {"initial_condition_transition_minutes", "start_minute_condition"}:
        raise ValueError("filename_semantics must be initial_condition_transition_minutes")
    aliases = {str(k).upper(): str(v).upper() for k, v in config["condition_aliases"].items()}
    concentrations = {
        str(k).upper(): float(v)
        for k, v in config.get("condition_concentrations_nM", {}).items()
    }
    confirm_status = str(config.get("confirm_status", "draft"))
    experimental_unit = str(config.get("experimental_unit", "recording"))
    rec_id = str(recording_id) if recording_id is not None else h5_path.stem
    animal_id = rec_id if config.get("one_recording_per_animal", False) else None
    source = _candidate_event_source(
        h5_path,
        aliases,
        bool(config.get("prefer_matching_png_name", True)),
        duration_s,
    )
    tokens = _tokenize_with_aliases(_source_text(source), aliases)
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

    # Auto-detect leading-zero start-minute schedules (`0_ACSF_15_100um ket_30_acsf...`)
    has_leading_zero = (
        start_index >= 1
        and _is_number(tokens[start_index - 1])
        and float(tokens[start_index - 1]) == 0.0
    )
    tail_last_cond, _ = _match_alias_token(tokens[-1], aliases)
    use_start_minute_mode = (
        semantics == "start_minute_condition"
        or (has_leading_zero and tail_last_cond is not None and not _is_number(tokens[-1]))
    )

    if use_start_minute_mode:
        seg_entries: list[tuple[float, str, str, float | None, str]] = []
        idx = start_index - 1 if has_leading_zero else start_index
        while idx < len(tokens):
            if not _is_number(tokens[idx]):
                idx += 1
                continue
            start_min = float(tokens[idx])
            idx += 1
            inline_conc_nm: float | None = None
            dose_tag = ""
            if (
                idx + 1 < len(tokens)
                and _is_number(tokens[idx])
                and tokens[idx + 1] in _DOSE_UNIT_TO_NM
            ):
                val_str = tokens[idx]
                unit_key = tokens[idx + 1]
                inline_conc_nm = float(val_str) * _DOSE_UNIT_TO_NM[unit_key]
                dose_tag = f"{val_str}{_DOSE_UNIT_DISPLAY[unit_key]}"
                idx += 2
            if idx < len(tokens):
                cond_canon, matched_key = _match_alias_token(tokens[idx], aliases)
                if cond_canon is not None:
                    raw_tok = tokens[idx]
                    if matched_key is not None and raw_tok != matched_key:
                        warnings.append(
                            f"Fuzzy prefix-matched token {raw_tok!r} to configured alias {matched_key!r}"
                        )
                    if not seg_entries or start_min > seg_entries[-1][0]:
                        seg_entries.append((start_min, cond_canon, raw_tok, inline_conc_nm, dose_tag))
                    else:
                        warnings.append(f"Non-increasing start minute {start_min:g} min ignored")
                    idx += 1
        for seg_i, (start_min, condition, source_label, inline_conc_nm, dose_tag) in enumerate(seg_entries):
            seg_start_s = start_min * 60.0
            if seg_start_s >= duration_s:
                break
            seg_stop_s = (
                min(seg_entries[seg_i + 1][0] * 60.0, duration_s)
                if seg_i + 1 < len(seg_entries)
                else float(duration_s)
            )
            if seg_stop_s <= seg_start_s:
                continue
            event_index += 1
            eff_conc_nm = inline_conc_nm if inline_conc_nm is not None else concentrations.get(condition)
            is_drug = (inline_conc_nm is not None) or (condition in concentrations)
            if is_drug:
                drug_tag = f"{condition}_{dose_tag}" if dose_tag else condition
                phase = f"drug_{drug_tag}"
                previous_drug = last_drug
                last_drug = drug_tag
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
                    "recording_id": rec_id,
                    "animal_id": animal_id,
                    "slice_id": rec_id,
                    "experimental_unit": experimental_unit,
                    "event_id": f"condition_{event_index:02d}",
                    "event_class": "condition",
                    "condition": condition,
                    "phase": phase,
                    "previous_drug": previous_drug,
                    "concentration_nM": eff_conc_nm,
                    "source_label": source_label,
                    "start_s": seg_start_s,
                    "stop_s": seg_stop_s,
                    "source": f"filename:{source.name}",
                    "semantics": "start_minute_condition; terminal_phase_to_recording_end",
                    "confirm_status": confirm_status,
                    "uncertainty_s": None,
                    "notes": (
                        "Parsed leading-zero start-minute schedule with inline concentrations"
                    ),
                }
            )
            cursor_s = seg_stop_s
        if renamed_phases:
            warnings.append(
                "Repeated applications produced duplicate phase labels; renamed by "
                f"occurrence to stay unique: {', '.join(renamed_phases)}"
            )
        frame = pd.DataFrame(rows)
        if frame.empty:
            raise ValueError(f"No event intervals parsed from {source.name}")
        return frame, warnings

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
                "recording_id": rec_id,
                "animal_id": animal_id,
                "slice_id": rec_id,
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
                "recording_id": rec_id,
                "animal_id": animal_id,
                "slice_id": rec_id,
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
        frame, warnings = parse_filename_events(
            row.file_path,
            row.duration_s,
            config,
            recording_id=str(row.recording_id),
        )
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
        h5_path = split_recording_paths(recording.file_path)[0]
        source = _candidate_event_source(
            h5_path,
            aliases,
            bool(config.get("prefer_matching_png_name", True)),
            float(recording.duration_s),
        )
        tokens = _tokenize_with_aliases(source.stem, aliases)
        try:
            start_index = next(index for index, token in enumerate(tokens) if token in aliases)
        except StopIteration:
            continue
        pairs: list[tuple[str, str, float]] = []
        cursor_tp_s = 0.0
        index = start_index
        while index + 1 < len(tokens):
            label, time_token = tokens[index], tokens[index + 1]
            if label in aliases and _is_number(time_token):
                end_tp_s = float(time_token) * 60.0
                if end_tp_s > cursor_tp_s:
                    pairs.append((aliases[label], label, end_tp_s))
                    cursor_tp_s = end_tp_s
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
