"""Network audit counts must describe the actual post-review spike population."""

import pandas as pd
import pytest

from maxone_mea.cli_stages.sorting_sua_commands import _filter_duplicate_candidate_spikes


@pytest.mark.parametrize("has_recording_id", [True, False])
def test_network_counts_only_flagged_units_with_input_spikes(tmp_path, has_recording_id):
    quality = pd.DataFrame({
        "recording_id": ["A", "A", "A", "B"],
        "unit_id": ["1", "2", "3", "1"],
        "duplicate_candidate_exclude": [True, False, True, False],
    })
    spikes = pd.DataFrame({"recording_id": ["A", "A", "A", "B"], "unit_id": [1, 1, 2, 1]})
    if not has_recording_id:
        quality = quality.iloc[:3].drop(columns="recording_id")
        spikes = spikes.iloc[:3]
    quality.to_parquet(tmp_path / "unit_quality_metrics.parquet", index=False)
    kept, count, _ = _filter_duplicate_candidate_spikes(
        spikes, tmp_path / "sorted_unit_spikes.parquet", "unit_id", False
    )
    assert count == 1
    pd.testing.assert_frame_equal(kept, spikes.iloc[2:])
