import sys
from pathlib import Path

import numpy as np
import pandas as pd

from maxone_mea.spatial_split import (
    ElectrodeBoundary,
    annotate_channel_sides,
    annotate_unit_sides,
)

_WORKFLOWS_DIR = str(Path(__file__).resolve().parents[1] / "workflows")
if _WORKFLOWS_DIR not in sys.path:
    sys.path.insert(0, _WORKFLOWS_DIR)

from split_maxone_slices import (  # noqa: E402
    _percent_change,
    _phase_contrast_pairs,
    _rate_contrasts,
)


def test_diagonal_boundary_from_first_to_last_array_row() -> None:
    boundary = ElectrodeBoundary(top_electrode=83, bottom_electrode=26290)

    assert boundary.top_column == 83
    assert boundary.bottom_column == 110
    assert boundary.column_at_row(0) == 83
    assert boundary.column_at_row(119) == 110


def test_channel_and_unit_side_assignment_agree() -> None:
    boundary = ElectrodeBoundary(top_electrode=83, bottom_electrode=26290)
    channels = pd.DataFrame(
        {
            "channel_id": [0, 1],
            "electrode_id": [20, 200],
            "x_um": [20 * 17.5, 200 * 17.5],
            "y_um": [0.0, 0.0],
        }
    )
    channel_sides = annotate_channel_sides(channels, boundary)
    units = pd.DataFrame(
        {
            "unit_id": ["a", "b"],
            "main_channel_id": ["0", "1"],
            "unit_x_um": [350.0, 3500.0],
            "unit_y_um": [0.0, 0.0],
        }
    )

    result = annotate_unit_sides(units, channel_sides, boundary)

    assert list(channel_sides["slice_side"]) == ["left", "right"]
    assert list(result["slice_side"]) == ["left", "right"]
    assert result["side_assignment_agrees"].all()


def test_phase_contrast_role_prefixes_take_precedence() -> None:
    events = pd.DataFrame(
        {
            "phase": ["baseline_VEH", "drug_KET", "washout_after_KET"],
            "start_s": [0.0, 100.0, 200.0],
        }
    )
    pairs = _phase_contrast_pairs(
        ["drug_KET", "baseline_VEH", "washout_after_KET"], events
    )
    assert pairs == [
        ("baseline_VEH", "drug_KET"),
        ("drug_KET", "washout_after_KET"),
        ("baseline_VEH", "washout_after_KET"),
    ]


def test_phase_contrast_fallback_orders_by_start_time_not_lexically() -> None:
    # Regression: the fallback followed the pandas pivot column order, which is
    # lexical, so "a_second" was treated as the reference of "z_first".
    events = pd.DataFrame(
        {
            "phase": ["z_first", "a_second", "m_third"],
            "start_s": [0.0, 100.0, 200.0],
        }
    )
    pairs = _phase_contrast_pairs(["a_second", "m_third", "z_first"], events)
    assert pairs == [("z_first", "a_second"), ("a_second", "m_third")]


def test_percent_change_guards_zero_reference() -> None:
    assert _percent_change(2.0, 1.0) == 100.0
    assert np.isnan(_percent_change(2.0, 0.0))
    assert np.isnan(_percent_change(2.0, 1e-15))
    assert np.isnan(_percent_change(2.0, float("nan")))


def test_rate_contrasts_report_undefined_percent_change_for_silent_reference() -> None:
    events = pd.DataFrame(
        {
            "recording_id": ["r1", "r1"],
            "event_id": ["e1", "e2"],
            "phase": ["z_first", "a_second"],
            "start_s": [0.0, 100.0],
            "stop_s": [100.0, 200.0],
        }
    )
    rates = pd.DataFrame(
        {
            "recording_id": ["r1"] * 4,
            "event_id": ["e1", "e1", "e2", "e2"],
            "unit_id": ["u1", "u2", "u1", "u2"],
            # Reference phase (chronologically first) is completely silent.
            "firing_rate_hz": [0.0, 0.0, 1.0, 2.0],
        }
    )

    rows = _rate_contrasts(rates, events, "unit_id", "SUA", "left")

    assert len(rows) == 1
    row = rows[0]
    # Chronological, not lexical: z_first (t=0) is the reference.
    assert row["reference"] == "z_first"
    assert row["comparison"] == "a_second"
    assert np.isnan(row["mean_rate_change_percent"])
    assert np.isnan(row["median_rate_change_percent"])
    assert row["mean_rate_change_percent_defined"] is False
    assert row["median_rate_change_percent_defined"] is False
    assert row["mean_comparison_rate_hz"] == 1.5
