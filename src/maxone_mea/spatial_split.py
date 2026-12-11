from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ElectrodeBoundary:
    """Straight boundary joining one electrode on the first and last array rows."""

    top_electrode: int
    bottom_electrode: int
    n_columns: int = 220
    n_rows: int = 120
    pitch_um: float = 17.5

    def __post_init__(self) -> None:
        if self.n_rows < 2:
            raise ValueError(f"n_rows must be >= 2 to define a top-to-bottom boundary; got {self.n_rows}")
        if self.n_columns < 1:
            raise ValueError(f"n_columns must be >= 1; got {self.n_columns}")
        if self.top_electrode // self.n_columns != 0:
            raise ValueError("top_electrode must lie on the first array row")
        if self.bottom_electrode // self.n_columns != self.n_rows - 1:
            raise ValueError("bottom_electrode must lie on the last array row")

    @property
    def top_column(self) -> int:
        return self.top_electrode % self.n_columns

    @property
    def bottom_column(self) -> int:
        return self.bottom_electrode % self.n_columns

    def column_at_row(self, row: np.ndarray | pd.Series | float) -> np.ndarray:
        row_values = np.asarray(row, dtype=float)
        return self.top_column + (self.bottom_column - self.top_column) * (
            row_values / (self.n_rows - 1)
        )

    def x_at_y_um(self, y_um: np.ndarray | pd.Series | float) -> np.ndarray:
        row = np.asarray(y_um, dtype=float) / self.pitch_um
        return self.column_at_row(row) * self.pitch_um

    def as_dict(self) -> dict[str, float | int | str]:
        result = asdict(self)
        result.update(
            {
                "top_column": self.top_column,
                "bottom_column": self.bottom_column,
                "top_x_um": self.top_column * self.pitch_um,
                "bottom_x_um": self.bottom_column * self.pitch_um,
                "assignment_rule": "left if x is less than boundary x at the same y; right otherwise",
            }
        )
        return result


def annotate_channel_sides(
    mapping: pd.DataFrame, boundary: ElectrodeBoundary
) -> pd.DataFrame:
    required = {"channel_id", "electrode_id", "x_um", "y_um"}
    missing = required - set(mapping.columns)
    if missing:
        raise ValueError(f"Channel mapping is missing columns: {sorted(missing)}")
    result = mapping.copy()
    result["channel_id"] = result["channel_id"].astype(str)
    result["electrode_id"] = pd.to_numeric(result["electrode_id"]).astype(int)
    result["array_row"] = result["electrode_id"] // boundary.n_columns
    result["array_column"] = result["electrode_id"] % boundary.n_columns
    result["boundary_column"] = boundary.column_at_row(result["array_row"])
    result["boundary_x_um"] = result["boundary_column"] * boundary.pitch_um
    result["signed_x_distance_um"] = result["x_um"] - result["boundary_x_um"]
    dist_ch = pd.to_numeric(result["signed_x_distance_um"], errors="coerce")
    result["slice_side"] = pd.Series(
        np.where(dist_ch.isna(), None, np.where(dist_ch < 0, "left", "right")),
        index=result.index,
        dtype="object",
    )
    return result


def annotate_unit_sides(
    waveform_table: pd.DataFrame,
    channel_sides: pd.DataFrame,
    boundary: ElectrodeBoundary,
) -> pd.DataFrame:
    required = {"unit_id", "main_channel_id", "unit_x_um", "unit_y_um"}
    missing = required - set(waveform_table.columns)
    if missing:
        raise ValueError(f"Waveform table is missing columns: {sorted(missing)}")
    side_by_channel = channel_sides.set_index("channel_id")["slice_side"]
    result = waveform_table.copy()
    result["unit_id"] = result["unit_id"].astype(str)
    result["main_channel_id"] = result["main_channel_id"].astype(str)
    result["main_channel_slice_side"] = result["main_channel_id"].map(side_by_channel)
    if result["main_channel_slice_side"].isna().any():
        raise ValueError("Some unit main channels are absent from the channel-side mapping")
    result["boundary_x_um"] = boundary.x_at_y_um(result["unit_y_um"])
    result["signed_x_distance_um"] = result["unit_x_um"] - result["boundary_x_um"]
    dist_u = pd.to_numeric(result["signed_x_distance_um"], errors="coerce")
    result["slice_side"] = pd.Series(
        np.where(dist_u.isna(), None, np.where(dist_u < 0, "left", "right")),
        index=result.index,
        dtype="object",
    )
    mismatch = result["slice_side"].isna() | (result["slice_side"] != result["main_channel_slice_side"])
    result["side_assignment_agrees"] = ~mismatch
    return result
