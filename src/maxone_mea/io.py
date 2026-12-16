from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import sys
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterable
import urllib.error

import h5py
import numpy as np
import pandas as pd

from .provenance import fast_file_hash, full_sha256


DATASTORE = "/data_store/data0000"


def _open_h5_read(path: str | Path) -> h5py.File:
    """Open an HDF5 file read-only with an enlarged chunk cache for MaxWell 200-sample gzip chunks."""
    return h5py.File(path, "r", rdcc_nbytes=64 << 20, rdcc_nslots=100_003, rdcc_w0=0.75)


def _scalar(dataset: h5py.Dataset):
    value = dataset[()] if getattr(dataset, "ndim", 1) == 0 else dataset[0]
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    return value


def split_recording_paths(
    path_spec: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> list[Path]:
    """Parse a single recording path or a `;`-separated ordered list of H5 segments."""
    raw_text = str(path_spec).strip()
    if not raw_text:
        raise ValueError("recording_path is empty")
    tokens = [tok.strip() for tok in raw_text.split(";") if tok.strip()]
    if not tokens:
        raise ValueError(f"recording_path contains no valid paths: {path_spec!r}")
    root = Path(base_dir).resolve() if base_dir is not None else None
    resolved: list[Path] = []
    for tok in tokens:
        p = Path(tok).expanduser()
        if not p.is_absolute() and root is not None:
            p = root / p
        resolved.append(p.resolve())
    return resolved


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


def _normalize_well_name(value: str) -> str:
    text = str(value).strip()
    return f"well{int(text):03d}" if text.isdigit() else text


def _normalize_rec_name(value: str) -> str:
    text = str(value).strip()
    return f"rec{int(text):04d}" if text.isdigit() else text


def extract_well_rec(reader_kwargs: dict[str, Any] | None) -> tuple[str | None, str | None]:
    """Extract MaxWell well/recording identifiers from SpikeInterface reader_kwargs."""
    if not reader_kwargs:
        return None, None

    def _first_present(keys: tuple[str, ...]) -> object | None:
        for k in keys:
            val = reader_kwargs.get(k)
            if val is not None and str(val).strip() != "":
                return val
        return None

    well = _first_present(("stream_id", "well", "well_id"))
    rec = _first_present(("rec_name", "rec", "recording_name"))
    return (
        _normalize_well_name(str(well)) if well is not None else None,
        _normalize_rec_name(str(rec)) if rec is not None else None,
    )



# Fixed sampling frequency of the MaxOne 20160704 format (Neo MaxwellRawIO).
LEGACY_FS = 20_000.0


def _legacy_maxone(handle: h5py.File) -> bool:
    return ("data_store" not in handle and "version" in handle and
            str(_scalar(handle["version"])) == "20160704" and "sig" in handle)


def _legacy_mapping(handle: h5py.File, well=None, rec=None) -> np.ndarray:
    if not _legacy_maxone(handle):
        raise ValueError("Expected a MaxOne 20160704 recording")
    if ((well is not None and _normalize_well_name(str(well)) != "well000") or
            (rec is not None and _normalize_rec_name(str(rec)) != "rec0000")):
        raise ValueError("MaxOne 20160704 supports only well000 / rec0000")
    for key in ("mapping", "settings/lsb", "settings/hpf", "settings/gain"):
        if key not in handle:
            raise ValueError(f"Missing MaxOne 20160704 dataset: {key}")
    sig = handle["sig"]
    if sig.ndim != 2 or sig.shape[0] != 1028 or not sig.shape[1] or sig.dtype.kind != "u" or sig.dtype.itemsize != 2:
        raise ValueError("Expected 1028 rows of uint16 MaxOne 20160704 /sig including two clock words")
    if "settings/sampling" in handle and float(_scalar(handle["settings/sampling"])) != LEGACY_FS:
        raise ValueError("Unexpected sampling rate for MaxOne 20160704")
    lsb = float(_scalar(handle["settings/lsb"]))
    if not np.isfinite(lsb) or lsb <= 0:
        raise ValueError("Invalid MaxOne 20160704 ADC scale")
    mapping = handle["mapping"][:]
    if mapping.ndim != 1 or not {"channel", "electrode", "x", "y"}.issubset(mapping.dtype.names or ()):
        raise ValueError("Invalid MaxOne 20160704 mapping fields")
    mapping = mapping[mapping["channel"] >= 0]
    ch = mapping["channel"]
    if (not len(ch) or ch.dtype.kind not in "iu" or np.any(ch >= 1024) or len(np.unique(ch)) != len(ch)
            or np.any(mapping["electrode"] < 0) or not np.isfinite(mapping["x"]).all()
            or not np.isfinite(mapping["y"]).all()):
        raise ValueError("Invalid or duplicate MaxOne 20160704 channel mapping")
    return mapping


class _LegacyFrameClock:
    """Read the last two /sig words as low / high uint16 halves of the frame counter."""

    def __init__(self, signal: h5py.Dataset):
        self._signal = signal
        self.file = signal.file
        self.name = signal.name + "#maxone-u32-clock"
        self.shape = (signal.shape[1],)
        self.dtype = np.dtype("<i8")
        self.is_virtual = signal.is_virtual
        self.external = signal.external

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        lo, hi = self._signal[-2:, key].astype(np.int64)
        return lo | (hi << 16)


def _legacy_info(handle, path, well, rec, fast_hash, sha256):
    mapping = _legacy_mapping(handle, well, rec)
    clock = _LegacyFrameClock(handle["sig"])
    n = len(clock)
    start, stop = int(clock[0]), int(clock[-1]) + 1
    if not 0 <= stop - start - n <= max(1, int(np.ceil(n * 1e-4))):
        raise ValueError("MaxOne 20160704 clock span disagrees with /sig length (drop or counter wrap)")
    _validated_frame_runs(clock)
    spikes = handle.get("proc0/spikeTimes")
    settings = handle["settings"]
    return RecordingInfo(
        recording_id=path.stem, file_path=str(path), file_size_bytes=path.stat().st_size,
        fast_hash_blake2b=fast_hash, sha256=sha256, format_version="20160704",
        mxw_version="unknown", recording_name="rec0000", well_id="well000",
        sampling_rate_hz=LEGACY_FS, hardware_hpf_hz=float(_scalar(settings["hpf"])),
        gain=float(_scalar(settings["gain"])), lsb_volts=float(_scalar(settings["lsb"])),
        spike_only=False, n_channels=len(mapping), n_frames=n, duration_s=n / LEGACY_FS,
        raw_frame_start=start, raw_frame_stop_exclusive=stop, frame_numbers_monotonic=True,
        has_vendor_spikes=spikes is not None, vendor_spike_count=0 if spikes is None else len(spikes),
        events_in_h5=len(handle["bits"]) if "bits" in handle else 0,
        x_min_um=float(mapping["x"].min()), x_max_um=float(mapping["x"].max()),
        y_min_um=float(mapping["y"].min()), y_max_um=float(mapping["y"].max()),
    )


class AmbiguousMaxwellSelection(ValueError):
    """More than one well or recording matches the requested stream."""


def _discover_maxwell_datastore(
    handle: h5py.File,
    *,
    well: str | None = None,
    rec: str | None = None,
) -> str:
    """Locate the matching `/data_store/data*` group (supporting MaxOne and MaxTwo wells)."""
    if "data_store" not in handle:
        return DATASTORE
    ds_group = handle["data_store"]
    candidates = sorted(
        key for key in ds_group.keys() if str(key).startswith("data")
    )
    if not candidates:
        return DATASTORE
    if well is not None or rec is not None or len(candidates) > 1:
        well_str = _normalize_well_name(str(well)) if well is not None else None
        rec_str = _normalize_rec_name(str(rec)) if rec is not None else None
        available_pairs: list[tuple[str, str]] = []
        matches: list[str] = []
        for key in candidates:
            grp = ds_group[key]
            raw_well = str(_scalar(grp["well_id"])) if "well_id" in grp else "well000"
            raw_rec = str(_scalar(grp["recording_id"])) if "recording_id" in grp else "rec0000"
            g_well = _normalize_well_name(raw_well)
            g_rec = _normalize_rec_name(raw_rec)
            available_pairs.append((g_well, g_rec))
            well_match = well_str is None or g_well == well_str
            rec_match = rec_str is None or g_rec == rec_str
            if well_match and rec_match:
                matches.append(key)
        if len(matches) == 1:
            return f"/data_store/{matches[0]}"
        if matches:
            raise AmbiguousMaxwellSelection(
                f"Multiple MaxWell streams match in {handle.filename}. Select one via "
                f"input.reader_kwargs.stream_id and, if needed, input.reader_kwargs.rec_name "
                f"in the pipeline YAML (--config). Available (well, recording) pairs: {available_pairs}"
            )
        raise ValueError(
            f"Requested MaxWell datastore (well={well_str!r}, rec={rec_str!r}) was not found "
            f"in {getattr(handle, 'filename', '<h5py.File>')}; available (well_id, recording_id) "
            f"pairs: {available_pairs}"
        )
    if "data0000" in ds_group:
        return DATASTORE
    return f"/data_store/{candidates[0]}"


def _validate_routed_branches(
    handle: h5py.File,
    well: str = "well000",
    rec: str = "rec0000",
    datastore: str = DATASTORE,
) -> None:
    base = handle[datastore]
    raw = base["groups/routed/raw"]
    frames = base["groups/routed/frame_nos"]
    if raw.ndim != 2 or not raw.shape[1] or frames.shape != (raw.shape[1],):
        raise ValueError(f"frame_nos length must match raw frames: {frames.shape} vs {raw.shape}")
    if "wells" not in handle:
        return
    norm_well = _normalize_well_name(well)
    norm_rec = _normalize_rec_name(rec)
    name = f"wells/{norm_well}/{norm_rec}"
    if name not in handle:
        fallback = f"wells/{well}/{rec}"
        if fallback in handle:
            name = fallback
        else:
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
        if left.ndim == 0:
            if not np.array_equal(left[()], right[()]):
                raise ValueError(f"Maxwell branches disagree on {key}")
            continue
        # Usually hard links. For independent datasets compare bounded blocks,
        # including traces: equal dimensions do not guarantee equal signals.
        block = max(1, (8 << 20) // (left.dtype.itemsize * max(1, int(np.prod(left.shape[:-1])))))
        for start in range(0, left.shape[-1], block):
            selection = (..., slice(start, start + block))
            if not np.array_equal(left[selection], right[selection]):
                raise ValueError(f"Maxwell branches disagree on {key}")


def _frame_identity(dataset: h5py.Dataset) -> str:
    path = Path(dataset.file.filename).resolve()
    stat = path.stat()
    identity = (str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns,
                stat.st_ctime_ns, dataset.name, dataset.shape, dataset.dtype.str,
                int(dataset[0]), int(dataset[-1]))
    return hashlib.sha256(repr(identity).encode()).hexdigest()


def _validated_frame_runs(dataset: h5py.Dataset) -> np.ndarray:
    """Validate every clock sample and index breaks as (stored sample, raw frame).

    Each subsequent unit-slope run ends immediately before the next one starts.
    Cache only validated, self-checksummed sparse indices for unchanged, local
    datasets. Virtual/external data may change independently of the container.
    """
    n = len(dataset)
    key = _frame_identity(dataset)
    cache = None
    if (n >= 500_000 and not dataset.is_virtual and not dataset.external
            and os.environ.get("AXONFLOW_FRAME_CACHE", "1") != "0"):
        try:
            folder = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "axonflow" / "clock-v1"
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            cache = folder / (key + ".json")
            if cache.is_file() and cache.stat().st_size < 8 << 20:
                payload = json.loads(cache.read_text(encoding="utf-8"))
                rows = np.asarray(payload["runs"], dtype="<i8")
                if (rows.ndim == 2 and rows.shape[1] == 2 and len(rows)
                        and payload["sha256"] == hashlib.sha256(key.encode() + rows.tobytes()).hexdigest()):
                    return rows
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            pass  # An unavailable or damaged cache never excuses a clock check.
    pieces = [np.array([[0, int(dataset[0])]], dtype="<i8")]
    step = 4_000_000
    for start in range(0, n, step):
        # Overlap by one sample to catch out-of-order frames across blocks.
        offset = max(0, start - 1)
        block = np.asarray(dataset[offset:start + step], dtype=np.int64)
        delta = np.diff(block)
        if np.any(delta < 0):
            raise ValueError("frame_nos is not monotonically non-decreasing: frame numbers go "
                             "backwards inside the recording, so vendor-spike alignment guarantees are void.")
        jumps = np.flatnonzero(delta != 1) + 1
        if len(jumps):
            pieces.append(np.column_stack((jumps + offset, block[jumps])))
        if n > step:
            print(f"Validating frame_nos: {min(start + step, n):,}/{n:,} frames", file=sys.stderr, flush=True)
    rows = np.concatenate(pieces).astype("<i8", copy=False)
    if _frame_identity(dataset) != key:
        raise ValueError("Recording changed during frame_nos validation; retry with an immutable file.")
    if cache is not None and len(rows) < 200_000:
        tmp = None
        try:
            payload = {"runs": rows.tolist(), "sha256": hashlib.sha256(key.encode() + rows.tobytes()).hexdigest()}
            with tempfile.NamedTemporaryFile(mode="w", dir=cache.parent, delete=False) as fh:
                tmp = Path(fh.name)
                json.dump(payload, fh)
            os.replace(tmp, cache)
        except OSError:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
    return rows


def _stored_sample_indices(runs: np.ndarray, n: int, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equivalent to searchsorted(full_clock, frames, side='left') for in-range frames."""
    ends = runs[:, 1] + np.diff(np.r_[runs[:, 0], n]) - 1
    which = np.searchsorted(ends, frames, side="left")
    delta = frames - runs[which, 1]
    return runs[which, 0] + np.maximum(0, delta), delta < 0


def inspect_maxwell_h5(
    path: str | Path,
    hash_mode: str = "none",
    *,
    well: str | None = None,
    rec: str | None = None,
) -> RecordingInfo:
    if hash_mode not in {"none", "fast", "full"}:
        raise ValueError("hash_mode must be one of: none, fast, full")
    parts = split_recording_paths(path)
    if len(parts) > 1:
        infos = [inspect_maxwell_h5(part, hash_mode=hash_mode, well=well, rec=rec) for part in parts]
        ref = infos[0]
        ref_map = read_mapping(parts[0], well=well, rec=rec)
        for seg_path, seg_info in zip(parts[1:], infos[1:]):
            if not np.isclose(seg_info.sampling_rate_hz, ref.sampling_rate_hz, rtol=0.0, atol=1e-6):
                raise ValueError(
                    f"Multi-H5 sampling rate mismatch between {parts[0].name} ({ref.sampling_rate_hz} Hz) "
                    f"and {seg_path.name} ({seg_info.sampling_rate_hz} Hz)"
                )
            if not np.isclose(seg_info.hardware_hpf_hz, ref.hardware_hpf_hz, rtol=0.0, atol=1e-6):
                raise ValueError(
                    f"Multi-H5 hardware HPF mismatch between {parts[0].name} ({ref.hardware_hpf_hz} Hz) "
                    f"and {seg_path.name} ({seg_info.hardware_hpf_hz} Hz)"
                )
            if seg_info.spike_only != ref.spike_only:
                raise ValueError(
                    f"Multi-H5 spike_only mismatch between {parts[0].name} and {seg_path.name}"
                )
            if seg_info.n_channels != ref.n_channels:
                raise ValueError(
                    f"Multi-H5 channel count mismatch between {parts[0].name} ({ref.n_channels}) "
                    f"and {seg_path.name} ({seg_info.n_channels})"
                )
            if (
                np.isfinite(ref.gain)
                and np.isfinite(seg_info.gain)
                and not np.isclose(seg_info.gain, ref.gain, rtol=1e-4, atol=1e-9)
            ):
                raise ValueError(
                    f"Multi-H5 amplifier gain mismatch between {parts[0].name} ({ref.gain}) "
                    f"and {seg_path.name} ({seg_info.gain})"
                )
            if (
                np.isfinite(ref.lsb_volts)
                and np.isfinite(seg_info.lsb_volts)
                and not np.isclose(seg_info.lsb_volts, ref.lsb_volts, rtol=1e-4, atol=1e-12)
            ):
                raise ValueError(
                    f"Multi-H5 LSB voltage mismatch between {parts[0].name} ({ref.lsb_volts}) "
                    f"and {seg_path.name} ({seg_info.lsb_volts})"
                )
            seg_map = read_mapping(seg_path, well=well, rec=rec)
            if (
                not np.array_equal(seg_map["channel_id"].to_numpy(), ref_map["channel_id"].to_numpy())
                or not np.array_equal(seg_map["electrode_id"].to_numpy(), ref_map["electrode_id"].to_numpy())
                or not np.allclose(seg_map["x_um"].to_numpy(float), ref_map["x_um"].to_numpy(float), equal_nan=True)
                or not np.allclose(seg_map["y_um"].to_numpy(float), ref_map["y_um"].to_numpy(float), equal_nan=True)
            ):
                raise ValueError(
                    f"Multi-H5 channel mapping mismatch between {parts[0].name} and {seg_path.name}"
                )
        total_frames = sum(i.n_frames for i in infos)
        return RecordingInfo(
            recording_id=ref.recording_id,
            file_path=";".join(str(p) for p in parts),
            file_size_bytes=sum(i.file_size_bytes for i in infos),
            fast_hash_blake2b=";".join(i.fast_hash_blake2b or "" for i in infos) if hash_mode == "fast" else None,
            sha256=";".join(i.sha256 or "" for i in infos) if hash_mode == "full" else None,
            format_version=ref.format_version,
            mxw_version=ref.mxw_version,
            recording_name=ref.recording_name,
            well_id=ref.well_id,
            sampling_rate_hz=ref.sampling_rate_hz,
            hardware_hpf_hz=ref.hardware_hpf_hz,
            gain=ref.gain,
            lsb_volts=ref.lsb_volts,
            spike_only=ref.spike_only,
            n_channels=ref.n_channels,
            n_frames=total_frames,
            duration_s=sum(i.duration_s for i in infos),
            raw_frame_start=ref.raw_frame_start,
            raw_frame_stop_exclusive=ref.raw_frame_start
            + sum(int(i.raw_frame_stop_exclusive - i.raw_frame_start) for i in infos),
            frame_numbers_monotonic=all(i.frame_numbers_monotonic for i in infos),
            has_vendor_spikes=any(i.has_vendor_spikes for i in infos),
            vendor_spike_count=sum(i.vendor_spike_count for i in infos),
            events_in_h5=sum(i.events_in_h5 for i in infos),
            x_min_um=ref.x_min_um,
            x_max_um=ref.x_max_um,
            y_min_um=ref.y_min_um,
            y_max_um=ref.y_max_um,
        )

    path = parts[0]
    fast_hash = fast_file_hash(path) if hash_mode == "fast" else None
    sha256 = full_sha256(path) if hash_mode == "full" else None
    with _open_h5_read(path) as handle:
        if _legacy_maxone(handle):
            return _legacy_info(handle, path, well, rec, fast_hash, sha256)
        datastore = _discover_maxwell_datastore(handle, well=well, rec=rec)
        # Everything this function dereferences unconditionally belongs here;
        # a path left off the list surfaces as a bare KeyError instead of the
        # contract error that tells the caller what kind of file they handed in.
        # {datastore}/spikes and {datastore}/events are deliberately NOT
        # required: a file recorded without vendor online detection legitimately
        # lacks them, so they are optional and reported as counts of 0 with
        # has_vendor_spikes=False.
        required = [
            f"{datastore}/groups/routed/raw",
            f"{datastore}/groups/routed/frame_nos",
            f"{datastore}/groups/routed/channels",
            f"{datastore}/settings/mapping",
            f"{datastore}/settings/sampling",
            f"{datastore}/settings/hpf",
            f"{datastore}/settings/gain",
            f"{datastore}/settings/lsb",
            "/assay/inputs/spike_only",
            "/version",
            "/mxw_version",
        ]
        missing = [item for item in required if item not in handle]
        if missing:
            raise ValueError(f"Not a supported routed MaxOne recording; missing: {missing}")

        base = handle[datastore]
        recording_name = str(_scalar(base["recording_id"])) if "recording_id" in base else "rec0000"
        well_id = str(_scalar(base["well_id"])) if "well_id" in base else "well000"
        _validate_routed_branches(handle, well=well_id, rec=recording_name, datastore=datastore)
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
        _validated_frame_runs(frame_nos)
        frame_numbers_monotonic = True

        spike_only_raw = _scalar(handle["/assay/inputs/spike_only"])
        spike_only = _as_bool(spike_only_raw)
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


def build_inventory(
    paths: Iterable[str | Path],
    hash_mode: str = "none",
    *,
    well: str | None = None,
    rec: str | None = None,
) -> pd.DataFrame:
    rows = [
        asdict(inspect_maxwell_h5(path, hash_mode=hash_mode, well=well, rec=rec))
        for path in paths
    ]
    if not rows:
        raise ValueError("No H5 recordings were supplied")
    return pd.DataFrame(rows).sort_values("recording_id").reset_index(drop=True)


def read_mapping(
    path: str | Path,
    *,
    well: str | None = None,
    rec: str | None = None,
) -> pd.DataFrame:
    parts = split_recording_paths(path)
    with _open_h5_read(parts[0]) as handle:
        if _legacy_maxone(handle):
            mapping = _legacy_mapping(handle, well, rec)
        else:
            datastore = _discover_maxwell_datastore(handle, well=well, rec=rec)
            mapping = handle[f"{datastore}/settings/mapping"][:]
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

    Supports single recording paths as well as `;`-separated ordered lists of
    continuous segments (for example, split MaxOne `.raw.h5` files concatenated
    in time after verifying matching sampling rate, channel IDs, and geometry).

    ``auto`` reads MaxWell H5 files by extension and also accepts
    serialized SpikeInterface extractors (JSON or extractor folders).  Other
    acquisition formats must name their SpikeInterface reader explicitly, for
    example ``mcsraw``, ``biocam``, ``nwb_recording`` or ``openephys``.  This
    explicitness prevents an HDF5 file from being silently interpreted as the
    wrong vendor format.
    """
    import spikeinterface as si
    import spikeinterface.extractors as se

    parts = split_recording_paths(path)
    if len(parts) > 1:
        segments = [
            load_recording(part, reader=reader, reader_kwargs=reader_kwargs)
            for part in parts
        ]
        first = segments[0]
        first_fs = float(first.sampling_frequency)
        first_ids = [str(ch) for ch in first.channel_ids]
        try:
            first_locs = np.asarray(first.get_channel_locations(), dtype=float)
        except Exception:
            first_locs = None
        first_has_scale = bool(first.has_scaleable_traces())
        first_gains = (
            np.asarray(first.get_channel_gains(), dtype=float)
            if first_has_scale
            else None
        )
        first_offsets = (
            np.asarray(first.get_channel_offsets(), dtype=float)
            if first_has_scale
            else None
        )
        for idx, seg in enumerate(segments[1:], start=1):
            if not np.isclose(float(seg.sampling_frequency), first_fs, rtol=0.0, atol=1e-6):
                raise ValueError(
                    f"Cannot concatenate segment {parts[idx].name}: sampling_frequency "
                    f"{seg.sampling_frequency} != {first_fs}"
                )
            if [str(ch) for ch in seg.channel_ids] != first_ids:
                raise ValueError(
                    f"Cannot concatenate segment {parts[idx].name}: channel_ids do not match {parts[0].name}"
                )
            seg_has_scale = bool(seg.has_scaleable_traces())
            if seg_has_scale != first_has_scale:
                raise ValueError(
                    f"Cannot concatenate segment {parts[idx].name}: has_scaleable_traces "
                    f"({seg_has_scale}) does not match {parts[0].name} ({first_has_scale})"
                )
            if first_gains is not None and seg_has_scale:
                seg_gains = np.asarray(seg.get_channel_gains(), dtype=float)
                if seg_gains.shape != first_gains.shape or not np.allclose(
                    seg_gains, first_gains, rtol=1e-4, atol=1e-9, equal_nan=True
                ):
                    raise ValueError(
                        f"Cannot concatenate segment {parts[idx].name}: channel gains/LSB do not match {parts[0].name}"
                    )
                seg_offsets = np.asarray(seg.get_channel_offsets(), dtype=float)
                if (
                    first_offsets is not None
                    and (
                        seg_offsets.shape != first_offsets.shape
                        or not np.allclose(seg_offsets, first_offsets, rtol=1e-4, atol=1e-6, equal_nan=True)
                    )
                ):
                    raise ValueError(
                        f"Cannot concatenate segment {parts[idx].name}: channel offsets do not match {parts[0].name}"
                    )
            if first_locs is not None:
                try:
                    seg_locs = np.asarray(seg.get_channel_locations(), dtype=float)
                except Exception:
                    seg_locs = None
                if seg_locs is None or seg_locs.shape != first_locs.shape or not np.allclose(
                    seg_locs, first_locs, equal_nan=True
                ):
                    raise ValueError(
                        f"Cannot concatenate segment {parts[idx].name}: channel geometry does not match {parts[0].name}"
                    )
        return si.concatenate_recordings(segments)

    source = parts[0]
    kwargs = dict(reader_kwargs or {})
    normalized_reader = str(reader).strip().lower().replace("-", "_")
    if normalized_reader in {"spikeinterface", "serialized", "extractor"}:
        return si.load_extractor(source)
    if normalized_reader == "auto":
        if source.suffix.lower() == ".json" or source.is_dir():
            return si.load_extractor(source)
        if source.suffix.lower() in {".h5", ".hdf5"}:
            with h5py.File(source, "r") as handle:
                is_maxwell = any(
                    marker in handle
                    for marker in ("data_store", "wells", "mxw_version", "sig", "mapping")
                )
            if not is_maxwell:
                raise ValueError(
                    f"{source} is an HDF5 file without MaxWell structure "
                    "('data_store', 'wells', 'mxw_version', 'sig', or 'mapping'). "
                    "Specify input.reader explicitly (for example 'mcsraw', 'biocam', or 'nwb_recording')."
                )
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
        env_plugin = os.environ.get("HDF5_PLUGIN_PATH")
        has_valid_plugin_dir = bool(
            env_plugin
            and any(
                Path(entry).expanduser().is_dir()
                for entry in env_plugin.split(os.pathsep)
                if entry.strip()
            )
        )
        plugin_target = (
            Path(env_plugin.split(os.pathsep)[0]).expanduser()
            if env_plugin and env_plugin.split(os.pathsep)[0].strip()
            else (Path.home() / "hdf5_plugin_path_maxwell")
        )
        if not has_valid_plugin_dir and not plugin_target.is_dir():
            check_parent = plugin_target.parent
            while not check_parent.exists() and check_parent != check_parent.parent:
                check_parent = check_parent.parent
            if not os.access(check_parent, os.W_OK):
                uid_tag = getattr(os, "getuid", lambda: 0)()
                fallback_plugin = Path(tempfile.gettempdir()) / f"hdf5_plugin_path_maxwell_{uid_tag}"
                fallback_plugin.mkdir(parents=True, exist_ok=True)
                for cand_dir in (
                    Path.home() / "hdf5_plugin_path_maxwell",
                    Path.home() / ".hdf5_plugins",
                ):
                    if cand_dir.is_dir():
                        for lib in cand_dir.iterdir():
                            if lib.is_file() and lib.suffix.lower() in {".so", ".dylib", ".dll"}:
                                dst = fallback_plugin / lib.name
                                if not dst.exists():
                                    try:
                                        shutil.copy2(lib, dst)
                                    except OSError:
                                        pass
                os.environ["HDF5_PLUGIN_PATH"] = str(fallback_plugin)
        needs_custom_filter = False
        req_well, req_rec = extract_well_rec(kwargs)
        with h5py.File(source, "r") as handle:
            if _legacy_maxone(handle):
                from .legacy_maxwell import LegacyMaxOneRecording

                _legacy_mapping(handle, req_well, req_rec)
                allowed = {"stream_id", "well", "well_id", "rec_name", "rec", "recording_name", "install_maxwell_plugin"}
                if unknown := set(kwargs) - allowed:
                    raise ValueError(f"Unsupported MaxOne 20160704 reader options: {sorted(unknown)}")
                return LegacyMaxOneRecording(source)
            datastore = _discover_maxwell_datastore(
                handle,
                well=req_well,
                rec=req_rec,
            )
            if datastore in handle:
                base = handle[datastore]
                well_val = req_well or (
                    str(_scalar(base["well_id"])) if "well_id" in base else "well000"
                )
                rec_val = req_rec or (
                    str(_scalar(base["recording_id"])) if "recording_id" in base else "rec0000"
                )
                _validate_routed_branches(handle, well=well_val, rec=rec_val, datastore=datastore)
                raw_ds = base.get("groups/routed/raw")
            else:
                raw_ds = handle.get("sig")
            if raw_ds is not None and hasattr(raw_ds, "id"):
                try:
                    dcpl = raw_ds.id.get_create_plist()
                    needs_custom_filter = any(
                        dcpl.get_filter(i)[0] >= 256 for i in range(dcpl.get_nfilters())
                    )
                except Exception:
                    needs_custom_filter = True
        if "install_maxwell_plugin" not in kwargs and not needs_custom_filter:
            return reader_function(source, **{**kwargs, "install_maxwell_plugin": False})
        try:
            return reader_function(source, **kwargs)
        except (urllib.error.URLError, OSError):
            if "install_maxwell_plugin" not in kwargs:
                return reader_function(source, **{**kwargs, "install_maxwell_plugin": False})
            raise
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
        x_vals = locations[:, 0]
        y_vals = locations[:, 1] if locations.shape[1] > 1 else np.zeros(len(table), dtype=float)
        table["x_um"] = x_vals
        table["y_um"] = y_vals
        table["geometry_available"] = bool(np.isfinite(x_vals).all() and np.isfinite(y_vals).all())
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
