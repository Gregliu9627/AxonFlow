from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from maxone_mea.events import parse_filename_events, parse_inventory_timepoints
from maxone_mea.io import inspect_maxwell_h5
from maxone_mea.vendor_spikes import check_frame_drop_alignment, export_vendor_spikes


def _minimal_h5(
    path: Path,
    *,
    spikes: list[tuple[int, int, float]] | None = None,
    include_spikes: bool = True,
    include_gain_lsb: bool = True,
    frame_nos: np.ndarray | None = None,
) -> None:
    mapping_dtype = np.dtype([("channel", "<i4"), ("electrode", "<i4"), ("x", "<f8"), ("y", "<f8")])
    mapping = np.array([(0, 100, 0.0, 0.0), (1, 101, 17.5, 0.0)], dtype=mapping_dtype)
    spike_dtype = np.dtype([("frameno", "<i8"), ("channel", "<i4"), ("amplitude", "<f4")])
    event_dtype = np.dtype(
        [("frameno", "<i8"), ("eventtype", "<u4"), ("eventid", "<u4"), ("message", h5py.string_dtype())]
    )
    with h5py.File(path, "w") as handle:
        handle.create_dataset("version", data=np.array([b"20190530"]))
        handle.create_dataset("mxw_version", data=np.array([b"25.1.4.2"]))
        assay = handle.create_group("assay/inputs")
        assay.create_dataset("spike_only", data=np.array([b"false"]))
        base = handle.create_group("data_store/data0000")
        base.create_dataset("recording_id", data=np.array([b"rec0000"]))
        base.create_dataset("well_id", data=np.array([b"well000"]))
        settings = base.create_group("settings")
        settings.create_dataset("sampling", data=[20_000.0])
        settings.create_dataset("hpf", data=[300.0])
        if include_gain_lsb:
            settings.create_dataset("gain", data=[512.0])
            settings.create_dataset("lsb", data=[6.29425e-6])
        settings.create_dataset("mapping", data=mapping)
        routed = base.create_group("groups/routed")
        routed.create_dataset("raw", data=np.zeros((2, 100), dtype=np.uint16))
        routed.create_dataset(
            "frame_nos",
            data=np.arange(500, 600, dtype=np.int64) if frame_nos is None else frame_nos,
        )
        routed.create_dataset("channels", data=np.array([0, 1], dtype=np.uint16))
        if include_spikes:
            base.create_dataset(
                "spikes",
                data=np.array(
                    [(510, 0, -12.0)] if spikes is None else spikes, dtype=spike_dtype
                ),
            )
            base.create_dataset("events", shape=(0,), dtype=event_dtype)


def test_inspect_minimal_maxone(tmp_path: Path) -> None:
    path = tmp_path / "260101_000000_ACSF_1.h5"
    _minimal_h5(path)
    info = inspect_maxwell_h5(path)
    assert info.n_channels == 2
    assert info.n_frames == 100
    assert info.raw_frame_start == 500
    assert info.raw_frame_stop_exclusive == 600
    assert info.hardware_hpf_hz == 300
    assert not info.spike_only
    assert info.frame_numbers_monotonic is True
    assert info.has_vendor_spikes is True
    assert info.vendor_spike_count == 1


def test_inspect_without_vendor_spikes_is_supported(tmp_path: Path) -> None:
    # A file recorded without vendor online detection legitimately lacks the
    # spikes/events datasets: it inspects fine with explicit zero counts.
    path = tmp_path / "no_spikes.h5"
    _minimal_h5(path, include_spikes=False)

    info = inspect_maxwell_h5(path)

    assert info.has_vendor_spikes is False
    assert info.vendor_spike_count == 0
    assert info.events_in_h5 == 0


def test_inspect_missing_gain_raises_contract_error(tmp_path: Path) -> None:
    # gain/lsb are dereferenced unconditionally, so a file missing them must
    # fail with the diagnostic contract error, not a bare KeyError.
    path = tmp_path / "no_gain.h5"
    _minimal_h5(path, include_gain_lsb=False)

    with pytest.raises(ValueError, match="Not a supported routed MaxOne recording.*gain"):
        inspect_maxwell_h5(path)


def test_inspect_nonmonotonic_frame_nos_raises(tmp_path: Path) -> None:
    # Endpoints agree with the raw frame count, but frame numbers go backwards
    # inside the file: vendor-spike alignment guarantees are void, so this must
    # fail as loudly as the span-tolerance check.
    frame_nos = np.arange(500, 600, dtype=np.int64)
    frame_nos[40], frame_nos[60] = frame_nos[60], frame_nos[40]
    path = tmp_path / "nonmonotonic.h5"
    _minimal_h5(path, frame_nos=frame_nos)

    with pytest.raises(ValueError, match="monotonic"):
        inspect_maxwell_h5(path)


def test_parse_initial_condition_and_transition_minutes(tmp_path: Path) -> None:
    path = tmp_path / "260101_000000_VEH_10_DRUG_20_VEH_30.h5"
    config = {
        "filename_semantics": "initial_condition_transition_minutes",
        "condition_aliases": {"VEH": "VEH", "VEHICLE": "VEH", "DRUG": "DRUG"},
        "condition_concentrations_nM": {"DRUG": 5.0},
        "confirm_status": "confirmed",
        "experimental_unit": "slice",
        "one_recording_per_animal": True,
        "prefer_matching_png_name": False,
        "duration_tolerance_s": 1.0,
    }
    events, warnings = parse_filename_events(path, duration_s=1800.0, config=config)
    assert warnings == []
    assert events["condition"].tolist() == ["VEH", "DRUG", "VEH"]
    assert events["start_s"].tolist() == [0.0, 600.0, 1200.0]
    assert events["stop_s"].tolist() == [600.0, 1200.0, 1800.0]
    assert events["phase"].tolist() == ["baseline_VEH", "drug_DRUG", "washout_after_DRUG"]
    assert events["concentration_nM"].tolist()[1] == 5.0
    assert set(events["slice_id"]) == {path.stem}
    assert set(events["animal_id"]) == {path.stem}
    assert set(events["experimental_unit"]) == {"slice"}
    assert set(events["confirm_status"]) == {"confirmed"}


def test_transition_timepoints_shift_to_next_label(tmp_path: Path) -> None:
    path = tmp_path / "260101_000000_VEH_10_DRUG_20_VEH_30.h5"
    table = pd.DataFrame(
        {"recording_id": [path.stem], "file_path": [str(path)], "duration_s": [1800.0]}
    )
    config = {
        "filename_semantics": "initial_condition_transition_minutes",
        "condition_aliases": {"VEH": "VEH", "DRUG": "DRUG"},
        "condition_concentrations_nM": {"DRUG": 5.0},
        "confirm_status": "confirmed",
        "experimental_unit": "slice",
        "one_recording_per_animal": True,
        "prefer_matching_png_name": False,
    }

    points = parse_inventory_timepoints(table, config)

    assert points["event_class"].tolist() == [
        "initial_condition",
        "perfusion_transition",
        "perfusion_transition",
        "recording_end",
    ]
    assert points["label"].tolist() == ["VEH", "DRUG", "VEH", "RECORDING_END"]
    assert points["time_s"].tolist() == [0.0, 600.0, 1200.0, 1800.0]
    assert set(points["animal_id"]) == {path.stem}


def test_png_can_repair_incomplete_h5_name(tmp_path: Path) -> None:
    h5_path = tmp_path / "260101_000000_VEH_10_DRUG_20_30.h5"
    (tmp_path / "260101_000000_VEH_10_DRUG_20_VEH_30.png").touch()
    config = {
        "filename_semantics": "initial_condition_transition_minutes",
        "condition_aliases": {"VEH": "VEH", "DRUG": "DRUG"},
        "prefer_matching_png_name": True,
        "duration_tolerance_s": 1.0,
    }
    events, warnings = parse_filename_events(h5_path, duration_s=1800.0, config=config)
    assert warnings == []
    assert events["condition"].tolist() == ["VEH", "DRUG", "VEH"]
    assert events.iloc[-1]["source"].endswith(".png")


def test_vendor_mua_retains_zero_channels_and_uses_valid_duration(tmp_path: Path) -> None:
    path = tmp_path / "recording.h5"
    _minimal_h5(path)
    events = pd.DataFrame(
        {
            "recording_id": [path.stem],
            "event_id": ["e1"],
            "condition": ["baseline"],
            "start_s": [0.0],
            "stop_s": [0.005],
        }
    )
    bad = pd.DataFrame(
        {"recording_id": [path.stem], "start_s": [0.002], "stop_s": [0.003]}
    )

    _, rates, population, summary = export_vendor_spikes(path, events, bad_intervals=bad)

    assert rates.set_index("channel_id")["n_spikes"].to_dict() == {"0": 1, "1": 0}
    assert np.isclose(rates.set_index("channel_id").loc["0", "firing_rate_hz"], 250.0)
    assert np.isclose(population.loc[0, "valid_duration_s"], 0.004)
    assert summary["zero_count_channel_events_retained"]


def test_vendor_event_windows_are_clipped_to_recording_duration(tmp_path: Path) -> None:
    # Recording lasts 0.005 s (100 frames at 20 kHz); one spike at 0.0005 s on
    # channel 0. e2 is declared past the end, e3 lies entirely beyond it.
    path = tmp_path / "recording.h5"
    _minimal_h5(path)
    events = pd.DataFrame(
        {
            "recording_id": [path.stem] * 3,
            "event_id": ["e1", "e2", "e3"],
            "condition": ["baseline", "drug", "washout"],
            "start_s": [0.0, 0.003, 0.010],
            "stop_s": [0.002, 0.008, 0.020],
        }
    )

    _, rates, _, summary = export_vendor_spikes(path, events)

    by_event = rates.set_index(["event_id", "channel_id"]).sort_index()

    # Partially truncated event: the denominator is the in-recording time only.
    assert by_event.loc[("e2", "0"), "valid_duration_s"] == pytest.approx(0.002)
    assert by_event.loc[("e2", "0"), "in_recording_duration_s"] == pytest.approx(0.002)
    assert by_event.loc[("e2", "0"), "declared_duration_s"] == pytest.approx(0.005)
    assert by_event.loc[("e2", "0"), "firing_rate_hz"] == pytest.approx(0.0)
    assert not bool(by_event.loc[("e2", "0"), "event_outside_recording"])

    # Event entirely beyond the recording end: NaN, never a fake 0.0 Hz.
    assert np.isnan(by_event.loc[("e3", "0"), "firing_rate_hz"])
    assert bool(by_event.loc[("e3", "0"), "event_outside_recording"])
    assert by_event.loc[("e3", "0"), "in_recording_duration_s"] == 0.0

    # A fully in-recording event still reports its real rate.
    assert by_event.loc[("e1", "0"), "firing_rate_hz"] == pytest.approx(500.0)

    assert summary["event_windows_clipped_to_recording"] is True
    assert summary["n_events_outside_recording"] == 1
    assert summary["event_truncated_total_s"] == pytest.approx(0.013)


def test_vendor_channel_qc_namespace_mismatch_raises(tmp_path: Path) -> None:
    path = tmp_path / "recording.h5"
    _minimal_h5(path)
    events = pd.DataFrame(
        {
            "recording_id": [path.stem],
            "event_id": ["e1"],
            "condition": ["baseline"],
            "start_s": [0.0],
            "stop_s": [0.005],
        }
    )
    # QC keyed by electrode numbers: disjoint from the H5 spike channel ids.
    electrode_keyed_qc = pd.DataFrame({"channel_id": ["100", "101"], "is_good": [True, True]})

    with pytest.raises(ValueError, match="namespace"):
        export_vendor_spikes(path, events, electrode_keyed_qc)

    matched_qc = pd.DataFrame({"channel_id": ["0", "1"], "is_good": [True, True]})
    _, _, _, summary = export_vendor_spikes(path, events, matched_qc)
    assert summary["qc_channel_match_fraction"] == pytest.approx(1.0)


def _one_event(recording_id: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "recording_id": [recording_id],
            "event_id": ["e1"],
            "condition": ["baseline"],
            "start_s": [0.0],
            "stop_s": [0.005],
        }
    )


def test_vendor_duplicate_rows_are_dropped_and_audited(tmp_path: Path) -> None:
    path = tmp_path / "recording.h5"
    # (510, ch0) is stored twice; left in, it would double-count every rate.
    _minimal_h5(path, spikes=[(510, 0, -12.0), (510, 0, -12.0), (520, 1, -8.0)])

    spikes, rates, _, summary = export_vendor_spikes(path, _one_event(path.stem))

    assert summary["n_duplicate_vendor_rows_dropped"] == 1
    assert len(spikes) == 2
    assert rates.set_index("channel_id")["n_spikes"].to_dict() == {"0": 1, "1": 1}


def test_vendor_export_without_spike_dataset_raises_clearly(tmp_path: Path) -> None:
    path = tmp_path / "recording.h5"
    _minimal_h5(path, include_spikes=False)

    with pytest.raises(ValueError, match="no vendor spike dataset"):
        export_vendor_spikes(path, _one_event(path.stem))


def test_unmasked_export_with_frame_drops_beyond_tolerance_raises(tmp_path: Path) -> None:
    # One dropped frame (span 101 vs 100 stored samples) offsets the vendor
    # timeline by 0.05 ms. With a tighter-than-default alignment tolerance the
    # gate must fire even when no bad_intervals are supplied: the drift is in
    # the exported timestamps themselves, not only in mask application.
    frame_nos = np.append(np.arange(500, 599, dtype=np.int64), np.int64(600))
    path = tmp_path / "recording.h5"
    _minimal_h5(path, frame_nos=frame_nos)
    events = _one_event(path.stem)

    with pytest.raises(ValueError, match="allow_unmasked_frame_drops"):
        export_vendor_spikes(path, events, max_frame_drop_offset_s=1e-6)

    # The explicit override exports anyway and audits the misalignment.
    _, _, _, summary = export_vendor_spikes(
        path, events, max_frame_drop_offset_s=1e-6, allow_unmasked_frame_drops=True
    )
    assert summary["masks_alignable"] is False
    assert summary["frame_drop_extra_frames"] == 1
    assert summary["allow_unmasked_frame_drops"] is True


def test_frame_drop_alignment_flags_masks_that_cannot_be_applied() -> None:
    # A 0.3 s drop offsets every later vendor spike from the stored-sample
    # timeline the artifact masks are defined on.
    misaligned = check_frame_drop_alignment(6_000, 20_000.0)
    assert misaligned["frame_drop_offset_s"] == pytest.approx(0.3)
    assert misaligned["masks_alignable"] is False

    # A single frame is far below the 10 ms artifact bin and stays usable.
    aligned = check_frame_drop_alignment(1, 20_000.0)
    assert aligned["masks_alignable"] is True

    assert check_frame_drop_alignment(0, 20_000.0)["frame_drop_offset_s"] == 0.0


def test_missing_frame_numbers_with_matching_endpoints(tmp_path):
    path = tmp_path / "bad.h5"
    _minimal_h5(path, frame_nos=np.r_[np.arange(500, 590), 599])
    with pytest.raises(ValueError, match="frame_nos length"):
        inspect_maxwell_h5(path)


@pytest.mark.parametrize("field", ["settings/hpf", "groups/routed/raw", "groups/routed/frame_nos", "settings/mapping"])
def test_independent_well_branch_must_agree(tmp_path, field):
    path = tmp_path / "duplicate.h5"
    _minimal_h5(path)
    with h5py.File(path, "r+") as handle:
        well = handle.require_group("wells/well000")
        handle.copy("data_store/data0000", well, name="rec0000")
    inspect_maxwell_h5(path)
    with h5py.File(path, "r+") as handle:
        data = handle[f"wells/well000/rec0000/{field}"]
        if field.endswith("mapping"):
            row = data[0]
            row["electrode"] += 1
            data[0] = row
        else:
            data[0] = data[0] + 1
    with pytest.raises(ValueError, match="branches disagree"):
        inspect_maxwell_h5(path)


def test_partial_vendor_namespace_and_local_time(tmp_path):
    path = tmp_path / "001.h5"
    _minimal_h5(path, spikes=[(510, 0, -8.), (510, 1, -8.), (550, 1, -8.), (551, 9, -8.)])
    qc = pd.DataFrame({"channel_id": ["0", "1"], "is_good": [True, True]})
    masks = pd.DataFrame({"recording_id": ["001"], "start_s": [0.], "stop_s": [.001], "channel_id": ["0"]})
    spikes, rates, population, summary = export_vendor_spikes(path, _one_event("001"), qc, masks)
    rates = rates.set_index("channel_id")
    assert rates.valid_duration_s.to_dict() == pytest.approx({"0": .004, "1": .005})
    assert rates.n_spikes.to_dict() == {"0": 0, "1": 2}
    assert spikes.included_in_condition_rates.sum() == summary["n_spikes_in_condition_rates"] == 2
    assert summary["n_spikes_exported"] == 4
    assert summary["qc_channel_match_fraction"] == pytest.approx(2/3)
    assert summary["qc_spike_match_fraction"] == .75
    assert summary["partial_qc_match"]
    assert population.iloc[0].n_spikes == 1
    assert population.iloc[0].valid_duration_s == pytest.approx(.004)


def test_protocol_batch_preserves_ids_resolves_paths_and_protects_tables(tmp_path):
    import subprocess
    import sys

    protocols = tmp_path / "protocols"
    protocols.mkdir()
    _minimal_h5(protocols / "raw.h5")
    files = []
    for identifier in ("001", "002"):
        path = protocols / f"{identifier}.yaml"
        path.write_text(
            f"recording:\n  recording_id: {identifier}\n  recording_path: raw.h5\n"
            f"  experimental_unit_id: slice{identifier}\nphases:\n"
            "  - {event_id: 01, condition: rest, start_s: 0, stop_s: 0.005}\n"
        )
        files.append(path)
    script = Path(__file__).resolve().parents[1] / "scripts" / "make_protocol_tables.py"
    out = tmp_path / "metadata"
    cmd = [sys.executable, str(script), *map(str, files), "--output-dir", str(out)]
    subprocess.run(cmd, check=True, cwd=tmp_path, capture_output=True)
    recordings = pd.read_csv(out / "recordings.csv", dtype=str)
    assert recordings.recording_id.tolist() == ["001", "002"]
    assert set(recordings.recording_path) == {str(protocols / "raw.h5")}
    events = pd.read_csv(out / "events.csv", dtype=str)
    assert events.event_id.tolist() == ["01", "01"]
    before = (out / "recordings.csv").read_bytes()
    assert subprocess.run(cmd, cwd=tmp_path, capture_output=True).returncode != 0
    assert (out / "recordings.csv").read_bytes() == before
