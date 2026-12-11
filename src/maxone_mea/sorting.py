from __future__ import annotations

import json
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .preprocessing import apply_ap_signal_processing, build_ap_recording
from .provenance import fast_file_hash

# signal_preprocessing values that mean the traces handed to the sorter were
# already band-pass filtered (300-6000 Hz) and common-referenced externally.
EXTERNALLY_FILTERED_SIGNAL_PREPROCESSING = frozenset(
    {
        "external_ap_filtered_referenced_masked",
        "external_spikeinterface",
    }
)

# Per-sorter parameter overrides that disable the wrapper's own filtering when
# the input recording has already been filtered/referenced externally.  In
# SpikeInterface 0.103, MountainSort5 defaults to
# {'filter': True, 'freq_min': 300, 'freq_max': 6000, ...} and its wrapper
# applies bandpass_filter when filter is true; SpykingCircus2 defaults to
# apply_preprocessing=True.  Whitening is intentionally left at each sorter's
# default: it is part of the sorter's detection model, not a repeat of the
# external AP chain.
SORTER_INTERNAL_FILTER_OVERRIDES: dict[str, dict[str, Any]] = {
    "mountainsort5": {"filter": False},
    "spykingcircus2": {"apply_preprocessing": False},
}


def _apply_job_settings(sorter_name: str, params: dict, sorting_config: dict) -> None:
    from spikeinterface.sorters import get_default_sorter_params

    supported = get_default_sorter_params(sorter_name)
    nested = "job_kwargs" in supported
    job = dict(params.get("job_kwargs", {})) if nested else params
    for key in ("n_jobs", "chunk_duration", "progress_bar"):
        if nested and key in params:
            job.setdefault(key, params.pop(key))
        if key in sorting_config and (nested or key in supported):
            job.setdefault(key, sorting_config[key])
    if nested:
        params["job_kwargs"] = job


def _run_configured_sorter(sorter_name: str, recording, output_dir: Path, params: dict):
    import spikeinterface.sorters as ss

    if sorter_name == "kilosort4":
        effective = {**ss.get_default_sorter_params(sorter_name), **params}
        # KS4 4.1.1 learns universal waveforms from every 25th data batch.
        templates_from_data = bool(effective.get("templates_from_data", True))
        batch_size = int(effective.get("batch_size", 60000))
        n_templates = int(effective.get("n_templates", 6))
        if templates_from_data and recording.get_num_frames() <= 25 * batch_size:
            warnings.warn(
                f"Short KS4 input: template learning samples one batch here and needs "
                f"{n_templates} spike clips. A sparse excerpt can fail even "
                "with valid input. Use a longer recording for SUA, or select the MUA stages.",
                UserWarning, stacklevel=2,
            )
    return ss.run_sorter(sorter_name=sorter_name, recording=recording, folder=output_dir / "sorter_work",
                         remove_existing_folder=False, verbose=True, **params)


def is_externally_filtered(signal_preprocessing: str | None) -> bool:
    """Whether metadata marks traces as already AP-filtered and referenced."""
    return signal_preprocessing in EXTERNALLY_FILTERED_SIGNAL_PREPROCESSING


def resolve_sorter_filter_overrides(
    sorter_name: str,
    sorter_params: dict[str, Any],
    *,
    input_is_filtered: bool,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    """Disable a wrapper's internal filtering when the input is pre-filtered.

    Returns ``(effective_params, applied_overrides, conflict_warnings)``.
    Keys the user set explicitly in ``sorter_params`` always win, but a value
    that re-enables the wrapper's filter on already-filtered input produces a
    warning message describing the resulting double filtering.
    """
    params = dict(sorter_params)
    applied: dict[str, Any] = {}
    conflicts: list[str] = []
    if not input_is_filtered:
        return params, applied, conflicts
    for key, value in SORTER_INTERNAL_FILTER_OVERRIDES.get(sorter_name, {}).items():
        if key in params:
            if params[key] != value:
                conflicts.append(
                    f"DOUBLE FILTERING: sorter_params[{sorter_name!r}][{key!r}]="
                    f"{params[key]!r} was set explicitly and is kept, but the "
                    "input recording is already band-pass filtered and "
                    f"common-referenced externally, so {sorter_name} will "
                    "filter the data a second time. Remove the key or set it "
                    f"to {value!r} unless this is intentional."
                )
        else:
            params[key] = value
            applied[key] = value
    return params, applied, conflicts


def check_native_sorter_input_compatibility(
    sorter_name: str,
    signal_preprocessing: str | None,
    *,
    allow_filtered_input_for_native_sorter: bool = False,
) -> None:
    """Refuse to feed externally filtered traces to a native-preprocessing sorter.

    The Kilosort4 profile in this pipeline assumes the sorter's own high-pass/
    CAR/whitening chain runs on centered, unfiltered data.  Sorting an
    externally band-passed and referenced binary with Kilosort4 stacks two
    filtering chains and invalidates the calibrated parameters.
    """
    if allow_filtered_input_for_native_sorter:
        return
    if sorter_name.startswith("kilosort") and is_externally_filtered(signal_preprocessing):
        raise ValueError(
            f"Sorter input traces carry signal_preprocessing="
            f"{signal_preprocessing!r} (externally band-passed and "
            f"common-referenced), but sorter {sorter_name!r} expects to run its "
            "native preprocessing on centered, unfiltered data; sorting them "
            "would stack two filtering chains. Keep "
            "preprocessing.kilosort_native_preprocessing true for a kilosort "
            "primary sorter (a prepared binary is then written as "
            "'centered_masked_then_sorter_native'), or pass "
            "allow_filtered_input_for_native_sorter=True to override "
            "deliberately."
        )


def run_sorting(
    h5_path: str | Path,
    output_dir: str | Path,
    preprocessing_config: dict[str, Any],
    sorting_config: dict[str, Any],
    channel_qc: pd.DataFrame | None = None,
    bad_intervals: pd.DataFrame | None = None,
    sorter_name: str | None = None,
    duration_s: float | None = None,
    max_channels: int | None = None,
    recording_id: str | None = None,
    pulses: pd.DataFrame | None = None,
    *,
    allow_filtered_input_for_native_sorter: bool = False,
):
    """Run a SpikeInterface sorter and persist a portable sorting object."""
    import spikeinterface.sorters as ss

    output_dir = Path(output_dir)
    sorter_name = sorter_name or str(sorting_config["primary_sorter"])
    native_kilosort = sorter_name.startswith("kilosort") and bool(
        preprocessing_config.get("kilosort_native_preprocessing", True)
    )
    # Same double-filtering guard as run_sorting_from_prepared_binary: with
    # kilosort_native_preprocessing false the external 300-6000 Hz bandpass +
    # CAR chain runs here first, and Kilosort4 would stack its own high-pass/
    # CAR/whitening on top with no warning.  Fail before touching the data.
    check_native_sorter_input_compatibility(
        sorter_name,
        "sorter_native" if native_kilosort else "external_spikeinterface",
        allow_filtered_input_for_native_sorter=allow_filtered_input_for_native_sorter,
    )
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty sorting directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    recording = build_ap_recording(
        h5_path=h5_path,
        config=preprocessing_config,
        channel_qc=channel_qc,
        bad_intervals=bad_intervals,
        duration_s=duration_s,
        max_channels=max_channels,
        apply_signal_processing=not native_kilosort,
        recording_id=recording_id,
        pulses=pulses,
    )
    installed = ss.installed_sorters()
    if sorter_name not in installed:
        raise RuntimeError(f"Sorter {sorter_name!r} is not installed; installed sorters: {installed}")

    params_by_sorter = sorting_config.get("sorter_params", {})
    params = dict(params_by_sorter.get(sorter_name, {}))
    # The external AP chain (bandpass + common reference) already ran when
    # apply_signal_processing was true; stop the wrapper filtering again.
    params, filter_overrides, override_conflicts = resolve_sorter_filter_overrides(
        sorter_name, params, input_is_filtered=not native_kilosort
    )
    for message in override_conflicts:
        warnings.warn(message, UserWarning, stacklevel=2)
    # SpikeInterface consumes these as generic job kwargs when it has to
    # materialize a lazy recording as a binary file.  Propagating them avoids
    # falling back to one worker with one-second chunks for multi-hour MEA data.
    _apply_job_settings(sorter_name, params, sorting_config)
    sorting = _run_configured_sorter(sorter_name, recording, output_dir, params)
    saved = sorting.save(folder=output_dir / "sorting")
    from .io import split_recording_paths

    resolved_duration_s = float(recording.get_num_frames() / float(recording.sampling_frequency))
    metadata = {
        "sorter_name": sorter_name,
        "sorter_params": params,
        "sorter_param_filter_overrides": filter_overrides,
        "source_h5": ";".join(str(p.resolve()) for p in split_recording_paths(h5_path)),
        "duration_s": resolved_duration_s,
        "requested_duration_s": duration_s,
        "max_channels": max_channels,
        "n_units": int(saved.get_num_units()),
        "n_channels": int(recording.get_num_channels()),
        "sampling_rate_hz": float(recording.sampling_frequency),
        "signal_preprocessing": "sorter_native" if native_kilosort else "external_spikeinterface",
        "smoke_test": duration_s is not None or max_channels is not None,
    }
    (output_dir / "sorting_summary.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return saved, metadata


def load_saved_sorting(path: str | Path):
    import spikeinterface as si

    loader = getattr(si, "load", None) or si.load_extractor
    return loader(Path(path))


def extract_spike_frames_by_unit(
    sorting,
    wanted_unit_ids: Iterable[str] | None = None,
) -> dict[str, np.ndarray]:
    """Extract sorted segment-0 spike frame arrays for requested units in one vector pass.

    SpikeInterface's ``get_unit_spike_train`` scans the full spike vector linearly per
    unit (``O(N_units * N_spikes)``), which costs tens of seconds on 1,000-unit Kilosort4
    recordings. Reading ``to_spike_vector(concatenated=False)[0]`` once and grouping by
    ``unit_index`` avoids repeated scans while falling back cleanly for mock sortings.
    """
    all_uids = list(sorting.unit_ids)
    wanted = {str(u) for u in wanted_unit_ids} if wanted_unit_ids is not None else None
    out: dict[str, np.ndarray] = {
        str(u): np.empty(0, dtype=np.int64)
        for u in all_uids
        if wanted is None or str(u) in wanted
    }
    if not out:
        return out

    to_sv = getattr(sorting, "to_spike_vector", None)
    if callable(to_sv):
        try:
            sv_raw = to_sv(concatenated=False)
            sv = sv_raw[0] if isinstance(sv_raw, (list, tuple)) else sv_raw
            names = set(getattr(getattr(sv, "dtype", None), "names", None) or ())
            if {"sample_index", "unit_index"} <= names:
                if len(sv) > 0:
                    u_idx = np.asarray(sv["unit_index"], dtype=np.int64)
                    s_idx = np.asarray(sv["sample_index"], dtype=np.int64)
                    order = np.argsort(u_idx, kind="stable")
                    u_sorted = u_idx[order]
                    s_sorted = s_idx[order]
                    uniq_u, split_starts = np.unique(u_sorted, return_index=True)
                    chunks = np.split(s_sorted, split_starts[1:])
                    n_all = len(all_uids)
                    for ui, chunk in zip(uniq_u, chunks, strict=True):
                        ui_int = int(ui)
                        if 0 <= ui_int < n_all:
                            uid_str = str(all_uids[ui_int])
                            if uid_str in out:
                                out[uid_str] = np.sort(chunk)
                return out
        except (AttributeError, NotImplementedError, TypeError, ValueError, IndexError):
            pass

    for u in all_uids:
        uid_str = str(u)
        if uid_str in out:
            frames = np.asarray(sorting.get_unit_spike_train(unit_id=u, segment_index=0), dtype=np.int64)
            out[uid_str] = np.sort(frames)
    return out


def prepare_sorting_binary(
    h5_path: str | Path,
    output_dir: str | Path,
    preprocessing_config: dict[str, Any],
    sorting_config: dict[str, Any],
    channel_qc: pd.DataFrame | None = None,
    bad_intervals: pd.DataFrame | None = None,
    recording_id: str | None = None,
    pulses: pd.DataFrame | None = None,
    sorter_name: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Materialize the centered, masked AP input for a fresh sorter process."""
    import spikeinterface as si

    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty prepared directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    sorter_name = str(sorter_name or sorting_config["primary_sorter"])
    native_kilosort = sorter_name.startswith("kilosort") and bool(
        preprocessing_config.get("kilosort_native_preprocessing", True)
    )
    recording = build_ap_recording(
        h5_path=h5_path,
        config=preprocessing_config,
        channel_qc=channel_qc,
        bad_intervals=bad_intervals,
        apply_signal_processing=not native_kilosort,
        recording_id=recording_id,
        pulses=pulses,
    )
    binary_dtype = (
        str(preprocessing_config.get("native_sorter_dtype", "int16"))
        if native_kilosort
        else str(preprocessing_config.get("filtered_sorter_dtype", "float32"))
    )
    binary_path = output_dir / "recording.dat"
    si.write_binary_recording(
        recording,
        file_paths=[binary_path],
        dtype=binary_dtype,
        n_jobs=int(sorting_config.get("n_jobs", 8)),
        chunk_duration=str(sorting_config.get("chunk_duration", "5s")),
        progress_bar=bool(sorting_config.get("progress_bar", True)),
    )
    blanking_shared_periods: list[list[int]] = []
    blanking_local_periods_by_col: dict[str, list[list[int]]] = {}
    if (
        bool(preprocessing_config.get("silence_artifacts", True))
        and bad_intervals is not None
        and not bad_intervals.empty
    ):
        from .io import split_recording_paths as _split_rec_paths
        from .preprocessing import resolve_channel_blanking_periods

        rec_key = recording_id or _split_rec_paths(h5_path)[0].stem
        sh_p, loc_p = resolve_channel_blanking_periods(
            bad_intervals,
            str(rec_key),
            [str(ch) for ch in recording.channel_ids],
            float(recording.sampling_frequency),
            int(recording.get_num_frames()),
            local_mask_scope=str(preprocessing_config.get("local_mask_scope", "per_channel")),
        )
        blanking_shared_periods = sh_p.astype(int).tolist() if len(sh_p) else []
        blanking_local_periods_by_col = {
            str(col): arr.astype(int).tolist() for col, arr in loc_p.items() if len(arr)
        }
    metadata = write_prepared_binary_metadata(
        binary_path=binary_path,
        metadata_path=output_dir / "recording_metadata.json",
        recording=recording,
        source_h5=h5_path,
        preprocessing_config=preprocessing_config,
        signal_preprocessing=(
            "centered_masked_then_sorter_native"
            if native_kilosort
            else "external_ap_filtered_referenced_masked"
        ),
        binary_dtype=binary_dtype,
        blanking_shared_periods=blanking_shared_periods,
        blanking_local_periods_by_col=blanking_local_periods_by_col,
    )
    return binary_path, metadata


def write_prepared_binary_metadata(
    binary_path: str | Path,
    metadata_path: str | Path,
    recording,
    source_h5: str | Path,
    preprocessing_config: dict[str, Any],
    signal_preprocessing: str = "unspecified",
    binary_dtype: str | None = None,
    blanking_shared_periods: list[list[int]] | None = None,
    blanking_local_periods_by_col: dict[str, list[list[int]]] | None = None,
) -> dict[str, Any]:
    """Describe and validate a materialized AP binary for a fresh sorter process."""
    binary_path = Path(binary_path).resolve()
    dtype = np.dtype(binary_dtype or recording.dtype)
    expected_bytes = int(recording.get_num_frames() * recording.get_num_channels() * dtype.itemsize)
    actual_bytes = binary_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"Prepared binary size mismatch: expected {expected_bytes}, found {actual_bytes} bytes"
        )
    from .io import split_recording_paths

    channel_ids = [item.item() if isinstance(item, np.generic) else item for item in recording.channel_ids]
    has_scale = bool(getattr(recording, "has_scaleable_traces", lambda: False)())
    gain_to_uV = (
        np.asarray(recording.get_channel_gains(), dtype=float).tolist()
        if has_scale
        else None
    )
    offset_to_uV = (
        np.asarray(recording.get_channel_offsets(), dtype=float).tolist()
        if has_scale
        else None
    )
    source_parts = split_recording_paths(source_h5)
    metadata = {
        "binary_path": str(binary_path),
        "source_h5": ";".join(str(p) for p in source_parts),
        "sampling_frequency_hz": float(recording.sampling_frequency),
        "dtype": dtype.name,
        "n_channels": int(recording.get_num_channels()),
        "n_frames": int(recording.get_num_frames()),
        "channel_ids": channel_ids,
        "channel_locations_um": recording.get_channel_locations().tolist(),
        "gain_to_uV": gain_to_uV,
        "offset_to_uV": offset_to_uV,
        "preprocessing_config": preprocessing_config,
        "signal_preprocessing": signal_preprocessing,
        "blanking_shared_periods": list(blanking_shared_periods or []),
        "blanking_local_periods_by_col": dict(blanking_local_periods_by_col or {}),
        "expected_bytes": expected_bytes,
        "fast_hash_blake2b": fast_file_hash(binary_path),
    }
    metadata_path = Path(metadata_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


def load_prepared_binary(binary_path: str | Path, metadata_path: str | Path):
    """Load a binary created by AP preprocessing without copying its samples."""
    import spikeinterface as si

    binary_path = Path(binary_path).resolve()
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    if binary_path.stat().st_size != int(metadata["expected_bytes"]):
        raise ValueError("Prepared binary is incomplete or no longer matches its metadata")
    expected_hash = metadata.get("fast_hash_blake2b")
    if expected_hash and fast_file_hash(binary_path) != expected_hash:
        raise ValueError("Prepared binary content fingerprint does not match its metadata")
    recording = si.BinaryRecordingExtractor(
        file_paths=binary_path,
        sampling_frequency=float(metadata["sampling_frequency_hz"]),
        dtype=str(metadata["dtype"]),
        num_channels=int(metadata["n_channels"]),
        channel_ids=metadata["channel_ids"],
        # Prepared binaries written after the external AP chain are already
        # band-passed and referenced; advertise that so downstream consumers
        # (sorter wrappers, analyzers) do not treat them as raw wideband data.
        is_filtered=is_externally_filtered(metadata.get("signal_preprocessing")),
    )
    gains = metadata.get("gain_to_uV")
    offsets = metadata.get("offset_to_uV")
    if gains is not None:
        recording.set_channel_gains(np.asarray(gains, dtype=float))
        recording.set_channel_offsets(
            np.asarray(offsets, dtype=float)
            if offsets is not None
            else np.zeros(recording.get_num_channels(), dtype=float)
        )
    recording.set_channel_locations(np.asarray(metadata["channel_locations_um"], dtype=float))
    recording.set_property("group", np.zeros(recording.get_num_channels(), dtype=np.int64))
    return recording, metadata


def run_sorting_from_prepared_binary(
    binary_path: str | Path,
    metadata_path: str | Path,
    output_dir: str | Path,
    sorting_config: dict[str, Any],
    sorter_name: str | None = None,
    *,
    allow_filtered_input_for_native_sorter: bool = False,
):
    """Sort a prepared binary in a clean process, avoiding fork/CUDA deadlocks."""
    import spikeinterface.sorters as ss

    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty sorting directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    sorter_name = sorter_name or str(sorting_config["primary_sorter"])
    # Fail before touching (or hashing) a multi-hour binary when the prepared
    # data cannot legitimately feed the requested sorter.
    declared = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    check_native_sorter_input_compatibility(
        sorter_name,
        declared.get("signal_preprocessing"),
        allow_filtered_input_for_native_sorter=allow_filtered_input_for_native_sorter,
    )
    recording, prepared = load_prepared_binary(binary_path, metadata_path)
    native_kilosort_input = prepared.get("signal_preprocessing") == (
        "centered_masked_then_sorter_native"
    )
    comparison_external_applied = (
        not sorter_name.startswith("kilosort") and native_kilosort_input
    )
    if comparison_external_applied:
        recording = apply_ap_signal_processing(
            recording, prepared["preprocessing_config"]
        )
        sh_raw = prepared.get("blanking_shared_periods") or []
        loc_raw = prepared.get("blanking_local_periods_by_col") or {}
        if sh_raw or loc_raw:
            from .preprocessing import wrap_tapered_blanking_recording

            sh_arr = (
                np.asarray(sh_raw, dtype=np.int64).reshape(-1, 2)
                if sh_raw
                else np.empty((0, 2), dtype=np.int64)
            )
            loc_map = {
                int(col): np.asarray(periods, dtype=np.int64).reshape(-1, 2)
                for col, periods in loc_raw.items()
                if periods
            }
            recording = wrap_tapered_blanking_recording(
                recording,
                shared_periods=sh_arr,
                local_periods_by_col=loc_map,
                taper_ms=0.0,
                bridge_mode="zero",
            )
    if sorter_name not in ss.installed_sorters():
        raise RuntimeError(f"Sorter {sorter_name!r} is not installed")
    params = dict(sorting_config.get("sorter_params", {}).get(sorter_name, {}))
    # Whether the traces reaching the sorter are already band-passed and
    # referenced: either the binary was written that way, or the external AP
    # chain was just applied in-process for a comparison sorter.  Either way the
    # wrapper must not filter again.
    params, filter_overrides, override_conflicts = resolve_sorter_filter_overrides(
        sorter_name,
        params,
        input_is_filtered=(
            is_externally_filtered(prepared.get("signal_preprocessing"))
            or comparison_external_applied
        ),
    )
    for message in override_conflicts:
        warnings.warn(message, UserWarning, stacklevel=2)
    # The source binary lives outside the sorter work directory and is retained
    # until postprocessing has completed successfully.
    if sorter_name.startswith("kilosort"):
        params["use_binary_file"] = True
        params["delete_recording_dat"] = False
    _apply_job_settings(sorter_name, params, sorting_config)
    sorting = _run_configured_sorter(sorter_name, recording, output_dir, params)
    saved = sorting.save(folder=output_dir / "sorting")
    summary = {
        "sorter_name": sorter_name,
        "sorter_params": params,
        "sorter_param_filter_overrides": filter_overrides,
        "source_h5": prepared["source_h5"],
        "prepared_binary": str(Path(binary_path).resolve()),
        "duration_s": float(prepared["n_frames"] / prepared["sampling_frequency_hz"]),
        "max_channels": None,
        "n_units": int(saved.get_num_units()),
        "n_channels": int(recording.get_num_channels()),
        "sampling_rate_hz": float(recording.sampling_frequency),
        "signal_preprocessing": prepared.get("signal_preprocessing", "unspecified"),
        "comparison_external_ap_preprocessing_applied": bool(comparison_external_applied),
        "smoke_test": False,
    }
    (output_dir / "sorting_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return saved, summary
