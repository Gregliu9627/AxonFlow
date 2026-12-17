"""Exercise the actual notebook config cell without a GPU, network or Colab runtime."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from maxone_mea import io


@pytest.mark.parametrize(
    "preset, reader, dtype, high",
    [
        ("dandi_hippocampus_slice", "nwb_recording", "uint16", 1023),
        ("gin_maxwell_smoke", "maxwell", "uint16", 1023),
        ("google_drive_custom", "nwb_recording", "uint16", None),
        ("dandi_hippocampus_slice", "nwb_recording", "float32", None),
    ],
)
def test_colab_adaptive_adc_settings(monkeypatch, tmp_path, preset, reader, dtype, high):
    path = Path(__file__).parents[1] / "notebooks" / "AxonFlow_Colab_Stress_Test.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = {c["id"]: "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"}
    rec = SimpleNamespace(
        sampling_frequency=20_000.0,
        dtype=dtype,
        get_num_channels=lambda: 942,
        get_total_duration=lambda: 50.07,
        get_num_frames=lambda: 1_001_400,
    )
    monkeypatch.setattr(io, "load_recording", lambda *args, **kwargs: rec)
    monkeypatch.setattr(io, "recording_channel_table", lambda rec: pd.DataFrame({"geometry_available": [True]}))
    env = dict(
        os=os,
        np=np,
        yaml=yaml,
        WORK_ROOT=tmp_path,
        SCORECARD={"environment": {}},
        DATASET_PRESET=preset,
        PRIMARY_SORTER="auto",
        preset_spec={"reader": reader},
        selected_files=[{"path": tmp_path / "recording.nwb"}],
    )
    exec(compile(cells["sec6_cfg_code"], str(path), "exec"), env)
    config = yaml.safe_load((tmp_path / "colab_config.yaml").read_text())
    for section in ("qc", "artifact_scan"):
        assert config[section]["adc_min_count"] == (0 if high else None)
        assert config[section]["adc_max_count"] == high
    reasons = config["artifact_scan"]["hard_mask_candidate_reasons"]
    assert ("saturation" in reasons) == (high is not None)
    assert "flat_top_clipping" in reasons
