"""Events-driven phase-window resolution used by the functional-coupling workflow."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows"
if str(WORKFLOWS) not in sys.path:
    sys.path.insert(0, str(WORKFLOWS))

from events_windows import (  # noqa: E402
    analysis_window_table,
    load_events,
    matched_duration_windows,
    phase_windows,
    resolve_phase_roles,
    resolve_role_windows,
    split_half_windows,
)


def _events() -> pd.DataFrame:
    # Deliberately out of order and with an extra recording to exercise sorting
    # and filtering; times are synthetic, not from any real recording.
    return pd.DataFrame(
        {
            "recording_id": ["rec_a"] * 3,
            "event_id": ["ev_wash", "ev_base", "ev_drug"],
            "phase": ["washout_after_drugx", "baseline_pre", "drug_drugx"],
            "condition": ["washout", "acsf", "drugx"],
            "start_s": [1000.0, 0.0, 400.0],
            "stop_s": [2500.0, 300.0, 1000.0],
        }
    )


def test_roles_resolved_by_prefix() -> None:
    roles = resolve_phase_roles(_events())
    assert roles == {
        "baseline": "baseline_pre",
        "treatment": "drug_drugx",
        "recovery": "washout_after_drugx",
    }


def test_role_windows_and_event_ids() -> None:
    windows = resolve_role_windows(_events())
    assert windows["baseline"].event_id == "ev_base"
    assert windows["treatment"].event_id == "ev_drug"
    assert windows["recovery"].event_id == "ev_wash"
    assert phase_windows(windows) == {
        "baseline": (0.0, 300.0),
        "treatment": (400.0, 1000.0),
        "recovery": (1000.0, 2500.0),
    }


def test_split_halves_bisect_each_phase() -> None:
    windows = resolve_role_windows(_events())
    halves = split_half_windows(windows)
    assert halves == {
        "baseline_half1": (0.0, 150.0),
        "baseline_half2": (150.0, 300.0),
        "treatment_half1": (400.0, 700.0),
        "treatment_half2": (700.0, 1000.0),
    }


def test_matched_windows_use_shortest_phase_duration() -> None:
    windows = resolve_role_windows(_events())
    matched = matched_duration_windows(windows)
    # Shortest phase is baseline (300 s): all matched windows span 300 s.
    assert all(stop - start == 300.0 for start, stop in matched.values())
    assert matched["baseline_matched"] == (0.0, 300.0)
    assert matched["treatment_matched"] == (700.0, 1000.0)
    assert matched["recovery_early_matched"] == (1000.0, 1300.0)
    assert matched["recovery_late_matched"] == (2200.0, 2500.0)


def test_window_table_covers_all_windows_with_roles() -> None:
    windows = resolve_role_windows(_events())
    table = analysis_window_table(windows)
    assert set(table["window_kind"]) == {"phase", "split_half", "matched"}
    assert len(table) == 3 + 4 + 4
    phase_rows = table.loc[table["window_kind"] == "phase"].set_index("window_name")
    assert phase_rows.loc["baseline", "event_id"] == "ev_base"
    assert phase_rows.loc["recovery", "duration_s"] == 1500.0
    assert (table["duration_s"] > 0).all()
    assert set(table["role"]) == {"baseline", "treatment", "recovery"}


def test_missing_role_is_a_clear_error() -> None:
    events = _events()
    events = events.loc[events["phase"] != "drug_drugx"]
    with pytest.raises(SystemExit, match="could not resolve roles.*treatment"):
        resolve_role_windows(events)


def test_roles_must_map_to_distinct_events() -> None:
    # No baseline_ phase: baseline falls back to the earliest phase, which is
    # the drug phase itself -> must fail loudly rather than mis-assign spikes.
    events = pd.DataFrame(
        {
            "event_id": ["ev_drug", "ev_wash"],
            "phase": ["drug_drugx", "washout_after_drugx"],
            "start_s": [0.0, 600.0],
            "stop_s": [600.0, 1200.0],
        }
    )
    with pytest.raises(SystemExit, match="distinct"):
        resolve_role_windows(events)


def test_load_events_filters_by_recording(tmp_path: Path) -> None:
    events = _events()
    other = events.copy()
    other["recording_id"] = "rec_b"
    metadata_dir = tmp_path / "metadata"
    metadata_dir.mkdir()
    pd.concat([events, other]).to_csv(metadata_dir / "events.csv", index=False)
    loaded = load_events(tmp_path, "rec_a")
    assert set(loaded["recording_id"]) == {"rec_a"}
    assert len(loaded) == 3
    with pytest.raises(SystemExit, match="no rows"):
        load_events(tmp_path, "rec_missing")
