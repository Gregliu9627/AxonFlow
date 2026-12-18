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


def _notebook_cell(cell_id):
    path = Path(__file__).parents[1] / "notebooks" / "AxonFlow_Colab_Stress_Test.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return "".join(next(c for c in notebook["cells"] if c["id"] == cell_id)["source"])


@pytest.mark.parametrize("mode", ["benchmark_ignore_manual", "interactive_human_review"])
def test_colab_curation_flag_and_mode_must_agree(tmp_path, mode, capsys):
    code = _notebook_cell("sec8_code").split("lock_path = ", 1)[1].split("# Core AxonFlow", 1)[0]
    code = "lock_path = " + code
    expected = mode == "benchmark_ignore_manual"
    lock = tmp_path / "bundle_lock.json"
    env = dict(json=json, DERIV_DIR=tmp_path, CURATION_MODE=mode, SCORECARD={})
    lock.write_text(json.dumps({"manual_curation_bypassed": expected}))
    exec(code, env)
    assert env["SCORECARD"]["manual_curation_bypassed"] is expected
    assert f"manual_curation_bypassed = {expected}" in capsys.readouterr().out
    lock.write_text(json.dumps({"manual_curation_bypassed": not expected}))
    with pytest.raises(RuntimeError, match="conflicts"):
        exec(code, env)


def _notebook_function(cell_id, name, env):
    import ast

    tree = ast.parse(_notebook_cell(cell_id))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), cell_id, "exec"), env)


@pytest.mark.parametrize("relocated", [False, True])
def test_colab_control_tampers_only_the_bound_lock(tmp_path, relocated):
    import hashlib
    import shutil

    from maxone_mea.downstream._validator_checks import _verify_manifest_and_bundle_binding

    lock = tmp_path / "bundle_lock.json"
    lock.write_text("{}")
    key = "old/bundle_lock.json" if relocated else str(lock.resolve())
    cmp_dir = tmp_path / "comparison"
    cmp_dir.mkdir()
    manifest = cmp_dir / "run_manifest.json"
    sha = hashlib.sha256(lock.read_bytes()).hexdigest()
    source = {"input_fingerprints": {key: {"sha256": sha}}, "extra": {"output_sha256": {}}}
    manifest.write_text(json.dumps(source))
    calls = []

    def validate(name, cmd, **kwargs):
        assert cmd[0:2] == ["axonflow-agent", "validate"] and "--json" in cmd
        copied = Path(cmd[2])
        modified = json.loads((copied / "run_manifest.json").read_text())
        assert modified["input_fingerprints"][key]["sha256"] != sha
        modified["input_fingerprints"][key]["sha256"] = sha
        assert modified == source
        issues = []
        _verify_manifest_and_bundle_binding(copied, lock, issues)
        assert kwargs["expected_validator_issue"] == "STALE_BUNDLE_LOCK_HASH"
        assert kwargs["expected_validator_issue"] in {issue["code"] for issue in issues}
        calls.append(name)

    env = dict(
        Path=Path, json=json, hashlib=hashlib, shutil=shutil, cmp_ok=True,
        cmp_dir=cmp_dir, AGENT_OUT_DIR=tmp_path, DERIV_DIR=tmp_path, run_stage=validate,
    )
    _notebook_function("sec2_code", "_sha256_file", env)
    exec(_notebook_cell("sec9_code").split("# 6. Negative-control", 1)[1].split("\n", 1)[1], env)
    assert calls == ["negative_control_validate_tampered"]
    assert json.loads(manifest.read_text()) == source and lock.read_text() == "{}"


@pytest.mark.parametrize(
    "rc, message, passed",
    [
        (1, '{"valid": false, "issues": [{"code": "STALE_BUNDLE_LOCK_HASH"}]}', True),
        (0, '{"valid": true, "issues": []}', False),
        (1, '{"valid": false, "issues": [{"code": "UNBOUND_BUNDLE_LOCK"}]}', False),
        (1, "Traceback: STALE_BUNDLE_LOCK_HASH", False),
    ],
)
def test_colab_control_requires_specific_validator_failure(tmp_path, rc, message, passed):
    import shutil
    import subprocess
    import sys
    import time

    env = dict(
        Path=Path, json=json, os=os, shutil=shutil, subprocess=subprocess, time=time,
        LOG_DIR=tmp_path, SCORECARD={"stages": []},
    )
    _notebook_function("sec1_code", "run_stage", env)
    result = env["run_stage"](
        "validator", [sys.executable, "-c", f"print({message!r}); raise SystemExit({rc})"],
        expect_nonzero=True, expected_validator_issue="STALE_BUNDLE_LOCK_HASH", soft_fail=True,
    )
    assert result["passed"] is passed
    assert env["SCORECARD"]["stages"] == [result]
