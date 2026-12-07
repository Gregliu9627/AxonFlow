"""Unique-phase-label guarantees for repeated drug applications.

A filename like ``VEH_18_DRUG_37_VEH_60_DRUG_80_VEH_100`` used to emit the
same phase label twice (``drug_DRUG``, ``washout_after_DRUG``), and every
consumer that computed phase bounds with min/max silently spanned the
interleaved epochs. These tests pin the three layers of the fix: the parser
disambiguates by occurrence index, contracts validation rejects duplicate
(recording_id, phase) rows, and the workflow window resolver refuses to
min/max-span a multi-row phase.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

from maxone_mea.contracts import validate_analysis_contracts
from maxone_mea.events import parse_filename_events

WORKFLOWS = Path(__file__).resolve().parents[1] / "workflows"
if str(WORKFLOWS) not in sys.path:
    sys.path.insert(0, str(WORKFLOWS))

from events_windows import resolve_role_windows  # noqa: E402


def _parser_config() -> dict:
    return {
        "filename_semantics": "initial_condition_transition_minutes",
        "condition_aliases": {"VEH": "VEH", "DRUG": "DRUG"},
        "condition_concentrations_nM": {"DRUG": 5.0},
        "confirm_status": "confirmed",
        "experimental_unit": "slice",
        "one_recording_per_animal": True,
        "prefer_matching_png_name": False,
        "duration_tolerance_s": 1.0,
    }


def test_repeated_application_yields_unique_phases_with_warning(tmp_path: Path) -> None:
    path = tmp_path / "260101_000000_VEH_18_DRUG_37_VEH_60_DRUG_80_VEH_100.h5"
    events, warnings = parse_filename_events(
        path, duration_s=100 * 60.0, config=_parser_config()
    )
    assert events["phase"].tolist() == [
        "baseline_VEH",
        "drug_DRUG",
        "washout_after_DRUG",
        "drug_DRUG_2",
        "washout_after_DRUG_2",
    ]
    assert not events["phase"].duplicated().any()
    # Interval boundaries themselves are untouched by the renaming.
    assert events["start_s"].tolist() == [0.0, 18 * 60.0, 37 * 60.0, 60 * 60.0, 80 * 60.0]
    rename_warnings = [w for w in warnings if "renamed" in w.lower()]
    assert len(rename_warnings) == 1
    assert "drug_DRUG_2" in rename_warnings[0]
    assert "washout_after_DRUG_2" in rename_warnings[0]


def test_single_application_phases_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "260101_000000_VEH_10_DRUG_20_VEH_30.h5"
    events, warnings = parse_filename_events(
        path, duration_s=1800.0, config=_parser_config()
    )
    assert warnings == []
    assert events["phase"].tolist() == ["baseline_VEH", "drug_DRUG", "washout_after_DRUG"]


def test_contracts_reject_duplicate_phase_per_recording() -> None:
    recordings = pd.DataFrame(
        {
            "recording_id": ["r1"],
            "recording_path": ["r1.json"],
            "experimental_unit_id": ["slice1"],
            "subject_id": ["animal1"],
            "group": ["treated"],
        }
    )
    events = pd.DataFrame(
        {
            "recording_id": ["r1"] * 4,
            "event_id": ["e1", "e2", "e3", "e4"],
            "start_s": [0.0, 10.0, 20.0, 30.0],
            "stop_s": [10.0, 20.0, 30.0, 40.0],
            "condition": ["vehicle", "compound", "vehicle", "compound"],
            "phase": ["baseline", "drug_X", "washout_after_X", "drug_X"],
        }
    )
    _, _, issues, report = validate_analysis_contracts(
        recordings, events, require_source_files=False
    )
    assert not report["valid"]
    duplicate_phase_errors = issues.loc[
        (issues["severity"] == "error")
        & issues["message"].str.contains("duplicate recording/phase")
    ]
    assert len(duplicate_phase_errors) == 1
    assert "drug_X" in duplicate_phase_errors.iloc[0]["message"]


def test_contracts_accept_disambiguated_phases() -> None:
    recordings = pd.DataFrame(
        {
            "recording_id": ["r1"],
            "recording_path": ["r1.json"],
            "experimental_unit_id": ["slice1"],
            "subject_id": ["animal1"],
            "group": ["treated"],
        }
    )
    events = pd.DataFrame(
        {
            "recording_id": ["r1"] * 4,
            "event_id": ["e1", "e2", "e3", "e4"],
            "start_s": [0.0, 10.0, 20.0, 30.0],
            "stop_s": [10.0, 20.0, 30.0, 40.0],
            "condition": ["vehicle", "compound", "vehicle", "compound"],
            "phase": ["baseline", "drug_X", "washout_after_X", "drug_X_2"],
        }
    )
    _, _, issues, report = validate_analysis_contracts(
        recordings, events, require_source_files=False
    )
    assert report["valid"], issues.to_dict(orient="records")


def test_role_windows_refuse_multi_row_phase() -> None:
    # Interleaved second application sharing the first application's labels:
    # the resolver must raise instead of min/max-spanning both epochs.
    events = pd.DataFrame(
        {
            "event_id": ["ev1", "ev2", "ev3", "ev4", "ev5"],
            "phase": [
                "baseline_VEH",
                "drug_DRUG",
                "washout_after_DRUG",
                "drug_DRUG",
                "washout_after_DRUG",
            ],
            "start_s": [0.0, 1080.0, 2220.0, 3600.0, 4800.0],
            "stop_s": [1080.0, 2220.0, 3600.0, 4800.0, 6000.0],
        }
    )
    with pytest.raises(ValueError, match=r"drug_DRUG.*ev2.*ev4"):
        resolve_role_windows(events)


def test_role_windows_record_correct_event_id_for_unique_phases() -> None:
    events = pd.DataFrame(
        {
            "event_id": ["ev1", "ev2", "ev3", "ev4", "ev5"],
            "phase": [
                "baseline_VEH",
                "drug_DRUG",
                "washout_after_DRUG",
                "drug_DRUG_2",
                "washout_after_DRUG_2",
            ],
            "start_s": [0.0, 1080.0, 2220.0, 3600.0, 4800.0],
            "stop_s": [1080.0, 2220.0, 3600.0, 4800.0, 6000.0],
        }
    )
    windows = resolve_role_windows(events)
    # Prefix matching picks the first application; each window carries its own
    # single source event and never spans into the second application.
    assert windows["treatment"].event_id == "ev2"
    assert (windows["treatment"].start_s, windows["treatment"].stop_s) == (1080.0, 2220.0)
    assert windows["recovery"].event_id == "ev3"
    assert (windows["recovery"].start_s, windows["recovery"].stop_s) == (2220.0, 3600.0)
