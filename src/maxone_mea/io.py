from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np
import pandas as pd

from .provenance import fast_file_hash, full_sha256


DATASTORE = "/data_store/data0000"


def _scalar(dataset: h5py.Dataset):
    value = dataset[0]
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _as_bool(value) -> bool:
    """Interpret an H5 flag stored as text, number, or numpy bool.

    Firmware versions differ on how they store ``spike_only``. Matching only the
    string ``"true"`` would read a numeric ``1`` as False — and False is the
    "there is a continuous stream" side of the branch, so the mistake would send
    a spike-only file on to the LFP eligibility check instead of stopping it.
    """
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes", "y", "t"}


@dataclass(frozen=True)
class RecordingInfo:
    recording_id: str
    file_path: str
    file_size_bytes: int
    fast_hash_blake2b: str | None
    sha256: str | None
    format_version: str
    mxw_version: str
    recording_name: str
    well_id: str
    sampling_rate_hz: float
    hardware_hpf_hz: float
    gain: float
    lsb_volts: float
    spike_only: bool
    n_channels: int
    n_frames: int
    duration_s: float
    raw_frame_start: int
    raw_frame_stop_exclusive: int
    frame_numbers_monotonic: bool
    has_vendor_spikes: bool
    vendor_spike_count: int
    events_in_h5: int
    x_min_um: float
    x_max_um: float
    y_min_um: float
    y_max_um: float


def _validate_routed_branches(handle: h5py.File, well: str = "well000", rec: str = "rec0000") -> None:
    base = handle[DATASTORE]
    raw = base["groups/routed/raw"]
    frames = base["groups/routed/frame_nos"]
    if raw.ndim != 2 or not raw.shape[1] or frames.shape != (raw.shape[1],):
        raise ValueError(f"frame_nos length must match raw frames: {frames.shape} vs {raw.shape}")
    if "wells" not in handle:
        return
    name = f"wells/{well}/{rec}"
    if name not in handle:
        raise ValueError(f"Missing Maxwell reader branch {name}")
    other = handle[name]
    if base.id == other.id:
        return
    for key in ("groups/routed/raw", "groups/routed/frame_nos", "groups/routed/channels",
                "settings/mapping", "settings/sampling", "settings/hpf", "settings/gain", "settings/lsb"):
        left = base[key]
        right = other.get(key)
        if right is None or right.shape != left.shape or left.dtype != right.dtype:
            raise ValueError(f"Maxwell branches disagree on {key} shape or dtype")
        if left.id == right.id:
            continue
        # Usually hard links. For independent datasets compare bounded blocks,
        # including traces: equal dimensions do not guarantee equal signals.
        block = max(1, (8 << 20) // (left.dtype.itemsize * max(1, int(np.prod(left.shape[:-1])))))
        for start in range(0, left.shape[-1], block):
            selection = (..., slice(start, start + block))
            if not np.array_equal(left[selection], right[selection]):
                raise ValueError(f"Maxwell branches disagree on {key}")


def inspect_maxwell_h5(path: str | Path, hash_mode: str = "none") -> RecordingInfo:
    path = Path(path).resolve()
    if hash_mode not in {"none", "fast", "full"}:
        raise ValueError("hash_mode must be one of: none, fast, full")

    fast_hash = fast_file_hash(path) if hash_mode == "fast" else None
    sha256 = full_sha256(path) if hash_mode == "full" else None
    with h5py.File(path, "r") as handle:
        # Everything this function dereferences unconditionally belongs here;
        # a path left off the list surfaces as a bare KeyError instead of the
        # contract error that tells the caller what kind of file they handed in.
        # {DATASTORE}/spikes and {DATASTORE}/events are deliberately NOT
        # required: a file recorded without vendor online detection legitimately
        # lacks them, so they are optional and reported as counts of 0 with
        # has_vendor_spikes=False.
        required = [
            f"{DATASTORE}/groups/routed/raw",
            f"{DATASTORE}/groups/routed/frame_nos",
            f"{DATASTORE}/groups/routed/channels",
            f"{DATASTORE}/settings/mapping",
            f"{DATASTORE}/settings/sampling",
            f"{DATASTORE}/settings/hpf",
            f"{DATASTORE}/settings/gain",
            f"{DATASTORE}/settings/lsb",
            "/assay/inputs/spike_only",
            "/version",
            "/mxw_version",
        ]
        missing = [item for item in required if item not in handle]
        if missing:
            raise ValueError(f"Not a supported routed MaxOne recording; missing: {missing}")

        _validate_routed_branches(handle)
        base = handle[DATASTORE]
        settings = base["settings"]
        routed = base["groups/routed"]
        raw = routed["raw"]
        mapping = settings["mapping"][:]
        frame_nos = routed["frame_nos"]
        n_channels, n_frames = map(int, raw.shape)
        if len(mapping) != n_channels or len(routed["channels"]) != n_channels:
            raise ValueError(
                f"Channel contract failed: raw={n_channels}, mapping={len(mapping)}, "
                f"routed/channels={len(routed['channels'])}"
            )
        sampling = float(_scalar(settings["sampling"]))
        frame_start = int(frame_nos[0])
        frame_stop = int(frame_nos[-1]) + 1
        # MaxOne files can encode rare acquisition drops as a repeated frame
        # number followed by a small forward jump.  The raw matrix still has
        # exactly one column per stored sample, so reject material endpoint
        # mismatches but do not make small, explicitly numbered drops fatal for
        # otherwise usable recordings.  The tolerance is proportional (0.01% of
        # the frame count), so on a two-hour 20 kHz file it admits roughly
        # 14 000 frames ≈ 0.7 s of drift, not a sub-millisecond gap.  Vendor
        # spike alignment is checked separately and much more tightly
        # (``vendor_spikes.check_frame_drop_alignment``, 5 ms by default), so a
        # file accepted here can still be refused a mask alignment there.
        frame_span_extra = frame_stop - frame_start - n_frames
        allowed_span_extra = max(1, int(np.ceil(n_frames * 1e-4)))
        if frame_span_extra < 0 or frame_span_extra > allowed_span_extra:
            raise ValueError(
                "frame_nos span does not match raw frame count within the allowed "
                f"0.01% drop tolerance: extra={frame_span_extra}, "
                f"allowed={allowed_span_extra}"
            )
        # Endpoint agreement alone cannot see an internal reordering: a
        # non-monotonic frame_nos sequence with matching endpoints would still
        # void every vendor-spike alignment guarantee (frame numbers are the
        # only bridge between the vendor and stored-sample timelines).  The
        # dataset is read lazily, so scan it in chunks and compare across chunk
        # boundaries; fail as loudly as the span-tolerance check does.
        frame_numbers_monotonic = True
        check_block = 4_000_000
        previous_last: int | None = None
        for block_start in range(0, len(frame_nos), check_block):
            block = np.asarray(
                frame_nos[block_start : block_start + check_block], dtype=np.int64
            )
            if previous_last is not None and len(block) and block[0] < previous_last:
                frame_numbers_monotonic = False
                break
            if len(block) > 1 and not bool(np.all(np.diff(block) >= 0)):
                frame_numbers_monotonic = False
                break
            if len(block):
                previous_last = int(block[-1])
        if not frame_numbers_monotonic:
            raise ValueError(
                "frame_nos is not monotonically non-decreasing: frame numbers go "
                "backwards inside the recording, so vendor-spike alignment "
                "guarantees are void and the file cannot be used."
            )

        spike_only_raw = _scalar(handle["/assay/inputs/spike_only"])
        spike_only = _as_bool(spike_only_raw)
        recording_name = str(_scalar(base["recording_id"])) if "recording_id" in base else "rec0000"
        well_id = str(_scalar(base["well_id"])) if "well_id" in base else "well000"
        # Vendor online detection is optional: a file recorded without it has no
        # spikes/events datasets. Report counts of 0 with an explicit flag
        # instead of failing, and let vendor-spike consumers refuse loudly.
        has_vendor_spikes = "spikes" in base
        vendor_spike_count = int(base["spikes"].shape[0]) if has_vendor_spikes else 0
        events_in_h5 = int(base["events"].shape[0]) if "events" in base else 0

        return RecordingInfo(
            recording_id=path.stem,
            file_path=str(path),
            file_size_bytes=path.stat().st_size,
            fast_hash_blake2b=fast_hash,
            sha256=sha256,
            format_version=str(_scalar(handle["/version"])),
            mxw_version=str(_scalar(handle["/mxw_version"])),
            recording_name=recording_name,
            well_id=well_id,
            sampling_rate_hz=sampling,
            hardware_hpf_hz=float(_scalar(settings["hpf"])),
            gain=float(_scalar(settings["gain"])),
            lsb_volts=float(_scalar(settings["lsb"])),
            spike_only=spike_only,
            n_channels=n_channels,
            n_frames=n_frames,
            duration_s=n_frames / sampling,
            raw_frame_start=frame_start,
            raw_frame_stop_exclusive=frame_stop,
            frame_numbers_monotonic=frame_numbers_monotonic,
            has_vendor_spikes=has_vendor_spikes,
            vendor_spike_count=vendor_spike_count,
            events_in_h5=events_in_h5,
            x_min_um=float(np.min(mapping["x"])),
            x_max_um=float(np.max(mapping["x"])),
            y_min_um=float(np.min(mapping["y"])),
            y_max_um=float(np.max(mapping["y"])),
        )


def build_inventory(paths: Iterable[str | Path], hash_mode: str = "none") -> pd.DataFrame:
    rows = [asdict(inspect_maxwell_h5(path, hash_mode=hash_mode)) for path in paths]
    if not rows:
        raise ValueError("No H5 recordings were supplied")
    return pd.DataFrame(rows).sort_values("recording_id").reset_index(drop=True)


def read_mapping(path: str | Path) -> pd.DataFrame:
    with h5py.File(path, "r") as handle:
        mapping = handle[f"{DATASTORE}/settings/mapping"][:]
    return pd.DataFrame(
        {
            "channel_id": mapping["channel"].astype(int),
            "electrode_id": mapping["electrode"].astype(int),
            "x_um": mapping["x"].astype(float),
            "y_um": mapping["y"].astype(float),
        }
    )


def load_recording(
    path: str | Path,
    reader: str = "auto",
    reader_kwargs: dict[str, Any] | None = None,
):
    """Load a recording lazily through a supported SpikeInterface adapter.

    ``auto`` reads MaxWell H5 files by extension and also accepts
    serialized SpikeInterface extractors (JSON or extractor folders).  Other
    acquisition formats must name their SpikeInterface reader explicitly, for
    example ``mcsraw``, ``biocam``, ``nwb_recording`` or ``openephys``.  This
    explicitness prevents an HDF5 file from being silently interpreted as the
    wrong vendor format.
    """
    import spikeinterface as si
    import spikeinterface.extractors as se

    source = Path(path).resolve()
    kwargs = dict(reader_kwargs or {})
    normalized_reader = str(reader).strip().lower().replace("-", "_")
    if normalized_reader in {"spikeinterface", "serialized", "extractor"}:
        return si.load_extractor(source)
    if normalized_reader == "auto":
        if source.suffix.lower() == ".json" or source.is_dir():
            return si.load_extractor(source)
        if source.suffix.lower() in {".h5", ".hdf5"}:
            normalized_reader = "maxwell"
        elif source.suffix.lower() == ".nwb":
            normalized_reader = "nwb_recording"
        else:
            raise ValueError(
                f"Cannot infer the recording reader for {source}. Supply a SpikeInterface "
                "reader name or serialize the extractor to JSON."
            )
    reader_function = getattr(se, f"read_{normalized_reader}", None)
    if reader_function is None:
        available = sorted(name[5:] for name in dir(se) if name.startswith("read_"))
        raise ValueError(
            f"Unknown SpikeInterface reader {reader!r}. Available readers include: "
            f"{', '.join(available)}"
        )
    if normalized_reader == "maxwell":
        with h5py.File(source, "r") as handle:
            if DATASTORE in handle:
                _validate_routed_branches(handle, kwargs.get("stream_id") or "well000",
                                          kwargs.get("rec_name") or "rec0000")
    return reader_function(source, **kwargs)


def recording_channel_table(recording) -> pd.DataFrame:
    """Return a platform-neutral channel/geometry table from an extractor."""
    channel_ids = [str(item) for item in recording.channel_ids]
    table = pd.DataFrame({"channel_id": channel_ids})
    try:
        locations = np.asarray(recording.get_channel_locations(), dtype=float)
    except Exception:  # SpikeInterface extractors may legitimately omit geometry.
        locations = np.empty((0, 0), dtype=float)
    if locations.ndim == 2 and len(locations) == len(table):
        table["x_um"] = locations[:, 0]
        table["y_um"] = locations[:, 1] if locations.shape[1] > 1 else 0.0
        table["geometry_available"] = True
    else:
        # Do not invent physical coordinates. Channel order remains available
        # for deterministic subsampling, while spatial analyses must stop or
        # explicitly attach a probe geometry.
        table["x_um"] = np.nan
        table["y_um"] = np.nan
        table["geometry_available"] = False
    prop_keys_fn = getattr(recording, "get_property_keys", None)
    keys = prop_keys_fn() if callable(prop_keys_fn) else ()
    electrode = next((recording.get_property(key) for key in ("electrode", "electrode_id") if key in keys), None)
    table["electrode_id"] = electrode if electrode is not None else pd.NA
    return table
