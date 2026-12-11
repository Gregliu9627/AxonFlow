#!/usr/bin/env python3
"""Events-driven phase-role and analysis-window resolution for workflow scripts.

Shared by analyze_sua_functional_coupling.py / plot_sua_functional_coupling.py so
no phase boundary, event id, or protocol time is ever hard-coded. The role
resolution uses the same ``baseline_`` / ``drug_`` / ``washout_after_`` phase
prefix rules as analyze_sua_detailed.resolve_phase_roles, and additionally
requires that the three roles resolve to three distinct events (clear error,
no silent fallback).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import pandas as pd

from maxone_mea.contracts import read_table


ROLES = ("baseline", "treatment", "recovery")
ROLE_PREFIXES = {
    "baseline": "baseline_",
    "treatment": "drug_",
    "recovery": "washout_after_",
}
REQUIRED_EVENT_COLUMNS = ("event_id", "phase", "start_s", "stop_s")


def load_events(deriv_dir: Path | str, recording_name: str) -> pd.DataFrame:
    """Load the reviewed events table and restrict it to one recording.

    Mirrors the loading convention of analyze_sua_detailed / plot_summary:
    the events table itself (or ``<derivatives>/metadata/events.csv`` when a
    derivatives root is passed) filtered on ``recording_id`` when
    that column is present.
    """
    path = Path(deriv_dir)
    if path.is_dir():
        path = path / "metadata" / "events.csv"
    if not path.exists():
        raise SystemExit(f"Reviewed events table not found: {path}")
    events = read_table(path)
    missing = [column for column in REQUIRED_EVENT_COLUMNS if column not in events.columns]
    if missing:
        raise SystemExit(f"{path} is missing required columns {missing}")
    if "recording_id" in events.columns:
        events = events.loc[
            events["recording_id"].astype(str) == str(recording_name)
        ].copy()
    if events.empty:
        raise SystemExit(f"{path} has no rows for recording_id={recording_name!r}")
    return events


def resolve_phase_roles(events: pd.DataFrame) -> dict[str, str]:
    """Map baseline/treatment/recovery roles to phase labels by prefix.

    Identical rules to analyze_sua_detailed.resolve_phase_roles: the first phase
    (by start time) whose name begins with the role prefix wins; baseline falls
    back to the earliest phase when no ``baseline_`` phase exists. All three
    roles must resolve or the caller gets a clear error.
    """
    phases = list(dict.fromkeys(events.sort_values("start_s")["phase"].astype(str)))

    def first_with_prefix(prefix: str) -> str | None:
        return next((phase for phase in phases if phase.startswith(prefix)), None)

    roles: dict[str, str | None] = {
        role: first_with_prefix(prefix) for role, prefix in ROLE_PREFIXES.items()
    }
    if roles["baseline"] is None and phases:
        roles["baseline"] = phases[0]
    missing = [role for role in ROLES if roles[role] is None]
    if missing:
        raise SystemExit(
            "Functional-coupling analysis expects a baseline_/drug_/washout_after_ "
            f"three-phase design; could not resolve roles {missing} from phases "
            f"{phases}."
        )
    resolved = {role: str(roles[role]) for role in ROLES}
    if len(set(resolved.values())) != len(ROLES):
        raise SystemExit(
            "Functional-coupling analysis requires baseline/treatment/recovery to map to "
            f"three distinct phases; resolved {resolved} from phases {phases}."
        )
    return resolved


@dataclass(frozen=True)
class RoleWindow:
    """One resolved analysis phase: role, source event, and absolute window."""

    role: str
    phase: str
    event_id: str
    start_s: float
    stop_s: float

    @property
    def duration_s(self) -> float:
        return self.stop_s - self.start_s


def resolve_role_windows(events: pd.DataFrame) -> dict[str, RoleWindow]:
    """Resolve one event/window per role and require three distinct events."""
    roles = resolve_phase_roles(events)
    windows: dict[str, RoleWindow] = {}
    for role in ROLES:
        phase = roles[role]
        rows = events.loc[events["phase"].astype(str) == phase].sort_values("start_s")
        if rows.empty:
            raise SystemExit(
                f"events table has no rows for the resolved {role} phase {phase!r}"
            )
        if len(rows) > 1:
            raise ValueError(
                f"events table has {len(rows)} rows for the resolved {role} phase "
                f"{phase!r} (event_ids {rows['event_id'].astype(str).tolist()}); "
                "phase labels must be unique per recording. Refusing to min/max-span "
                "interleaved epochs — disambiguate repeated applications "
                "(e.g. drug_DRUG_2) in the events table."
            )
        start = float(rows["start_s"].iloc[0])
        stop = float(rows["stop_s"].iloc[0])
        if not (math.isfinite(start) and math.isfinite(stop) and stop > start):
            raise SystemExit(
                f"Resolved {role} phase {phase!r} has an invalid or non-positive window "
                f"({start} .. {stop} s)"
            )
        windows[role] = RoleWindow(
            role=role,
            phase=phase,
            event_id=str(rows["event_id"].iloc[0]),
            start_s=start,
            stop_s=stop,
        )
    event_ids = [windows[role].event_id for role in ROLES]
    phase_names = [windows[role].phase for role in ROLES]
    if len(set(event_ids)) != len(ROLES) or len(set(phase_names)) != len(ROLES):
        raise SystemExit(
            "baseline/treatment/recovery must resolve to three distinct events; "
            f"got events {event_ids} for phases {phase_names}. Refusing to "
            "continue rather than silently mis-assigning spikes to phases."
        )
    return windows


def phase_windows(role_windows: dict[str, RoleWindow]) -> dict[str, tuple[float, float]]:
    """Full-phase analysis windows keyed by role name."""
    return {role: (window.start_s, window.stop_s) for role, window in role_windows.items()}


def split_half_windows(
    role_windows: dict[str, RoleWindow],
    roles: tuple[str, ...] = ("baseline", "treatment"),
) -> dict[str, tuple[float, float]]:
    """Split each requested phase into two equal halves (stability check)."""
    windows: dict[str, tuple[float, float]] = {}
    for role in roles:
        window = role_windows[role]
        midpoint = (window.start_s + window.stop_s) / 2
        windows[f"{role}_half1"] = (window.start_s, midpoint)
        windows[f"{role}_half2"] = (midpoint, window.stop_s)
    return windows


def matched_duration_windows(
    role_windows: dict[str, RoleWindow],
) -> dict[str, tuple[float, float]]:
    """Equal-duration windows per phase using the shortest phase's duration.

    Baseline and treatment windows are end-aligned (closest to the following
    transition); recovery gets a start-aligned early window and an end-aligned
    late window.
    """
    matched = min(window.duration_s for window in role_windows.values())
    baseline = role_windows["baseline"]
    treatment = role_windows["treatment"]
    recovery = role_windows["recovery"]
    return {
        "baseline_matched": (baseline.stop_s - matched, baseline.stop_s),
        "treatment_matched": (treatment.stop_s - matched, treatment.stop_s),
        "recovery_early_matched": (recovery.start_s, recovery.start_s + matched),
        "recovery_late_matched": (recovery.stop_s - matched, recovery.stop_s),
    }


def _role_of_window(name: str) -> str:
    for role in ROLES:
        if name.startswith(role):
            return role
    return name


def analysis_window_table(role_windows: dict[str, RoleWindow]) -> pd.DataFrame:
    """Tidy table of every derived window (the analysis/plot handoff artifact)."""
    rows: list[dict[str, object]] = []
    for kind, windows in (
        ("phase", phase_windows(role_windows)),
        ("split_half", split_half_windows(role_windows)),
        ("matched", matched_duration_windows(role_windows)),
    ):
        for name, (start, stop) in windows.items():
            role = _role_of_window(name)
            source = role_windows[role]
            rows.append(
                {
                    "window_name": name,
                    "window_kind": kind,
                    "role": role,
                    "phase": source.phase,
                    "event_id": source.event_id,
                    "start_s": float(start),
                    "stop_s": float(stop),
                    "duration_s": float(stop - start),
                }
            )
    return pd.DataFrame(rows)
