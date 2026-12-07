from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from maxone_mea.config import load_config
from maxone_mea.sorting import (
    check_native_sorter_input_compatibility,
    is_externally_filtered,
    load_prepared_binary,
    resolve_sorter_filter_overrides,
    run_sorting,
    run_sorting_from_prepared_binary,
    write_prepared_binary_metadata,
)


class _FakeRecording:
    dtype = np.dtype("float32")
    channel_ids = np.array(["a", "b"])
    sampling_frequency = 20_000.0

    def get_num_frames(self) -> int:
        return 3

    def get_num_channels(self) -> int:
        return 2

    def get_channel_locations(self) -> np.ndarray:
        return np.array([[0.0, 0.0], [17.5, 0.0]])


def test_prepared_metadata_uses_written_dtype_and_detects_content_change(tmp_path: Path) -> None:
    binary = tmp_path / "recording.dat"
    binary.write_bytes(np.arange(6, dtype=np.int16).tobytes())
    metadata_path = tmp_path / "recording_metadata.json"
    metadata = write_prepared_binary_metadata(
        binary,
        metadata_path,
        _FakeRecording(),
        source_h5=tmp_path / "source.json",
        preprocessing_config={},
        signal_preprocessing="external_ap_filtered_referenced_masked",
        binary_dtype="int16",
    )
    assert metadata["dtype"] == "int16"
    assert metadata["expected_bytes"] == 12

    changed = bytearray(binary.read_bytes())
    changed[0] ^= 1
    binary.write_bytes(changed)
    with pytest.raises(ValueError, match="fingerprint"):
        load_prepared_binary(binary, metadata_path)


def test_maxwell_profile_extends_generic_defaults() -> None:
    config = load_config("configs/maxwell_pharmacology.yaml")
    assert config["input"]["reader"] == "maxwell"
    assert config["qc"]["adc_max_count"] == 1023
    assert config["network"]["sttc_node_scope"] == "recording"


def test_is_externally_filtered_truth_table() -> None:
    assert is_externally_filtered("external_ap_filtered_referenced_masked")
    assert is_externally_filtered("external_spikeinterface")
    assert not is_externally_filtered("centered_masked_then_sorter_native")
    assert not is_externally_filtered("unspecified")
    assert not is_externally_filtered(None)


def test_filter_overrides_disable_wrapper_filtering_on_prefiltered_input() -> None:
    params, applied, conflicts = resolve_sorter_filter_overrides(
        "mountainsort5", {"whiten": True}, input_is_filtered=True
    )
    assert params == {"whiten": True, "filter": False}
    assert applied == {"filter": False}
    assert conflicts == []

    params, applied, conflicts = resolve_sorter_filter_overrides(
        "spykingcircus2", {}, input_is_filtered=True
    )
    assert params == {"apply_preprocessing": False}
    assert applied == {"apply_preprocessing": False}
    assert conflicts == []

    # Kilosort keeps its native preprocessing chain untouched.
    params, applied, conflicts = resolve_sorter_filter_overrides(
        "kilosort4", {"do_CAR": True}, input_is_filtered=True
    )
    assert params == {"do_CAR": True}
    assert applied == {}
    assert conflicts == []

    # Unfiltered input must never be silently stripped of wrapper filtering.
    params, applied, conflicts = resolve_sorter_filter_overrides(
        "mountainsort5", {}, input_is_filtered=False
    )
    assert params == {}
    assert applied == {}
    assert conflicts == []


def test_filter_overrides_keep_explicit_user_values_but_warn() -> None:
    params, applied, conflicts = resolve_sorter_filter_overrides(
        "mountainsort5", {"filter": True}, input_is_filtered=True
    )
    assert params == {"filter": True}
    assert applied == {}
    assert len(conflicts) == 1
    assert "DOUBLE FILTERING" in conflicts[0]

    # An explicit value matching the override is kept quietly.
    params, applied, conflicts = resolve_sorter_filter_overrides(
        "spykingcircus2", {"apply_preprocessing": False}, input_is_filtered=True
    )
    assert params == {"apply_preprocessing": False}
    assert applied == {}
    assert conflicts == []


def test_native_sorter_guard_rejects_externally_filtered_input() -> None:
    with pytest.raises(ValueError, match="native preprocessing"):
        check_native_sorter_input_compatibility(
            "kilosort4", "external_ap_filtered_referenced_masked"
        )
    # Escape hatch for deliberate overrides.
    check_native_sorter_input_compatibility(
        "kilosort4",
        "external_ap_filtered_referenced_masked",
        allow_filtered_input_for_native_sorter=True,
    )
    # The intended kilosort input passes.
    check_native_sorter_input_compatibility(
        "kilosort4", "centered_masked_then_sorter_native"
    )
    # Comparison sorters accept externally filtered input.
    check_native_sorter_input_compatibility(
        "mountainsort5", "external_ap_filtered_referenced_masked"
    )


def test_prepared_binary_round_trip_sets_is_filtered(tmp_path: Path) -> None:
    binary = tmp_path / "recording.dat"
    binary.write_bytes(np.arange(6, dtype=np.int16).tobytes())

    filtered_metadata_path = tmp_path / "filtered_metadata.json"
    write_prepared_binary_metadata(
        binary,
        filtered_metadata_path,
        _FakeRecording(),
        source_h5=tmp_path / "source.json",
        preprocessing_config={},
        signal_preprocessing="external_ap_filtered_referenced_masked",
        binary_dtype="int16",
    )
    recording, metadata = load_prepared_binary(binary, filtered_metadata_path)
    assert metadata["signal_preprocessing"] == "external_ap_filtered_referenced_masked"
    assert recording.is_filtered() is True

    native_metadata_path = tmp_path / "native_metadata.json"
    write_prepared_binary_metadata(
        binary,
        native_metadata_path,
        _FakeRecording(),
        source_h5=tmp_path / "source.json",
        preprocessing_config={},
        signal_preprocessing="centered_masked_then_sorter_native",
        binary_dtype="int16",
    )
    recording, metadata = load_prepared_binary(binary, native_metadata_path)
    assert recording.is_filtered() is False


def test_run_sorting_guards_external_filtering_under_native_sorter(
    tmp_path: Path,
) -> None:
    # With kilosort_native_preprocessing false, run_sorting would apply the
    # external 300-6000 Hz bandpass + CAR chain and Kilosort4 would stack its
    # native high-pass/CAR/whitening on top. The guard must fire before the
    # recording (or even the output directory) is touched.
    output_dir = tmp_path / "sorting"
    with pytest.raises(ValueError, match="native preprocessing"):
        run_sorting(
            h5_path=tmp_path / "missing.h5",
            output_dir=output_dir,
            preprocessing_config={"kilosort_native_preprocessing": False},
            sorting_config={"primary_sorter": "kilosort4", "sorter_params": {}},
        )
    assert not output_dir.exists()
    # The escape hatch defers the failure past the guard (here: to the missing
    # recording file), mirroring the prepared-binary path.
    with pytest.raises(Exception) as excinfo:
        run_sorting(
            h5_path=tmp_path / "missing.h5",
            output_dir=output_dir,
            preprocessing_config={"kilosort_native_preprocessing": False},
            sorting_config={"primary_sorter": "kilosort4", "sorter_params": {}},
            allow_filtered_input_for_native_sorter=True,
        )
    assert "native preprocessing" not in str(excinfo.value)


def test_run_from_prepared_guards_filtered_input_before_reading_binary(
    tmp_path: Path,
) -> None:
    import json

    metadata_path = tmp_path / "recording_metadata.json"
    metadata_path.write_text(
        json.dumps({"signal_preprocessing": "external_ap_filtered_referenced_masked"}),
        encoding="utf-8",
    )
    missing_binary = tmp_path / "missing.dat"
    with pytest.raises(ValueError, match="native preprocessing"):
        run_sorting_from_prepared_binary(
            binary_path=missing_binary,
            metadata_path=metadata_path,
            output_dir=tmp_path / "out",
            sorting_config={"primary_sorter": "kilosort4", "sorter_params": {}},
        )
    # The guard fired from metadata alone; the binary was never opened.
    assert not missing_binary.exists()


def test_sorter_job_settings_match_installed_wrappers():
    from maxone_mea.sorting import _apply_job_settings
    from spikeinterface.sorters import get_default_sorter_params

    job = dict(n_jobs=2, chunk_duration="1s", progress_bar=False)
    for sorter in ("kilosort4", "mountainsort5", "spykingcircus2"):
        params = {"job_kwargs": {"n_jobs": 3}} if sorter == "spykingcircus2" else {}
        _apply_job_settings(sorter, params, job)
        assert set(params) <= set(get_default_sorter_params(sorter))
        assert params.get("job_kwargs", params)["n_jobs"] == (3 if sorter == "spykingcircus2" else 2)


def test_short_ks4_preflight_preserves_requested_sorter(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import spikeinterface.sorters as ss
    from maxone_mea.sorting import _run_configured_sorter

    monkeypatch.setattr(ss, "run_sorter", lambda **kwargs: kwargs)
    recording = SimpleNamespace(get_num_frames=lambda: 1_200_000)
    with pytest.warns(UserWarning, match="one batch.*6 spike clips"):
        called = _run_configured_sorter("kilosort4", recording, tmp_path, {})
    assert called["sorter_name"] == "kilosort4" and called["recording"] is recording
