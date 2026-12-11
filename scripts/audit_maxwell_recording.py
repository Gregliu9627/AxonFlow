#!/usr/bin/env python3
"""Audit MaxOne H5 structure, acquisition settings, and LFP eligibility."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.signal import welch

_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if (_REPO_SRC / "maxone_mea" / "__init__.py").is_file() and str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from maxone_mea.io import _discover_maxwell_datastore  # noqa: E402

SPIKE_ONLY = "/assay/inputs/spike_only"
# np.trapz was renamed to np.trapezoid in numpy 2.0; the project allows
# numpy >= 1.26, so resolve whichever name this numpy provides.
_trapezoid = getattr(np, "trapezoid", getattr(np, "trapz", None))
BANDS_HZ = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 80), (80, 200), (200, 300),
            (300, 600), (600, 1000), (1000, 3000))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("recording", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--times-s",
        default="",
        help="Comma-separated segment starts for optional spectrum audit.",
    )
    parser.add_argument("--segment-seconds", type=float, default=4.0)
    parser.add_argument("--channels", type=int, default=32)
    return parser.parse_args()


def scalar(handle: h5py.File, path: str):
    value = handle[path][0]
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    return value


def list_datasets(handle: h5py.File) -> list[dict]:
    rows: list[dict] = []

    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            rows.append(
                {
                    "path": f"/{name}",
                    "shape": [int(item) for item in obj.shape],
                    "dtype": str(obj.dtype),
                }
            )

    handle.visititems(visitor)
    return rows


def as_bool(value) -> bool:
    """Interpret an H5 flag stored as text, number, or numpy bool.

    Local copy of maxone_mea.io._as_bool (this script is standalone). Firmware
    versions differ on how they store ``spike_only``; matching only the string
    ``"true"`` would read a numeric ``1`` as False and send a spike-only file
    on to the LFP eligibility check instead of stopping it.
    """
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes", "y", "t"}


def lfp_decision(hpf_hz: float, spike_only: bool | None, has_continuous: bool) -> tuple[str, str]:
    if spike_only is None:
        return (
            "not_assessable",
            f"{SPIKE_ONLY} is missing, so a continuous voltage stream cannot be "
            "confirmed; refusing LFP eligibility.",
        )
    if not has_continuous or spike_only:
        return "not_available", "No usable continuous voltage stream is stored."
    if hpf_hz <= 5:
        return (
            "candidate_wideband_for_lfp",
            "Hardware HPF is low enough for an LFP branch; verify transfer function and artifacts.",
        )
    return (
        "not_valid_for_standard_lfp",
        f"Hardware HPF is {hpf_hz:g} Hz. Sub-cutoff amplitude and phase are distorted at acquisition.",
    )


def spectrum_rows(
    raw: h5py.Dataset,
    fs: float,
    times_s: list[float],
    duration_s: float,
    segment_seconds: float,
    n_channels: int,
) -> list[dict]:
    rows: list[dict] = []
    n_total_channels, n_frames = map(int, raw.shape)
    selected = np.linspace(
        0, n_total_channels - 1, min(n_channels, n_total_channels)
    ).round().astype(int)
    n_segment = int(round(segment_seconds * fs))
    if n_segment < 2048:
        raise ValueError("segment-seconds is too short for a useful spectral audit")
    for start_s in times_s:
        start = int(round(start_s * fs))
        stop = start + n_segment
        if start < 0 or stop > n_frames:
            raise ValueError(
                f"spectrum segment {start_s:g}-{start_s + segment_seconds:g}s "
                f"is outside recording duration {duration_s:g}s"
            )
        # MaxOne H5 chunks span all routed channels. Reading all channels once
        # allows a defensible common-median reference without a giant cache.
        block = raw[:, start:stop]
        common = np.median(block, axis=0).astype(np.float32)
        traces = block[selected].astype(np.float32)
        del block
        traces -= np.median(traces, axis=1, keepdims=True)
        traces -= common[None, :] - np.median(common)
        nperseg = min(65536, traces.shape[1])
        freq, psd = welch(
            traces,
            fs=fs,
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
            detrend="constant",
            scaling="density",
            axis=1,
        )
        median_psd = np.median(psd, axis=0)
        for low, high in BANDS_HZ:
            mask = (freq >= low) & (freq < high)
            power = float(_trapezoid(median_psd[mask], freq[mask])) if mask.sum() > 1 else None
            rows.append(
                {
                    "segment_start_s": start_s,
                    "segment_stop_s": start_s + segment_seconds,
                    "reference": "common_median",
                    "low_hz": low,
                    "high_hz": high,
                    "median_band_power_adc2": power,
                }
            )
    return rows


def main() -> int:
    args = parse_args()
    source = args.recording.expanduser().resolve()
    if not source.is_file():
        raise SystemExit(f"recording not found: {source}")
    times_s = [float(item) for item in args.times_s.split(",") if item.strip()]

    with h5py.File(source, "r") as handle:
        base = _discover_maxwell_datastore(handle)
        raw_path = f"{base}/groups/routed/raw"
        settings_path = f"{base}/settings"
        required = [raw_path, f"{settings_path}/sampling", f"{settings_path}/hpf"]
        missing = [path for path in required if path not in handle]
        if missing:
            raise SystemExit(f"unsupported MaxOne/MaxTwo H5; missing: {missing}")
        raw = handle[raw_path]
        fs = float(scalar(handle, f"{settings_path}/sampling"))
        hpf_hz = float(scalar(handle, f"{settings_path}/hpf"))
        # Missing spike_only is treated as unknown (None), never as False:
        # unknown refuses LFP eligibility instead of crashing with a KeyError.
        spike_only = as_bool(scalar(handle, SPIKE_ONLY)) if SPIKE_ONLY in handle else None
        n_channels, n_frames = map(int, raw.shape)
        duration_s = n_frames / fs
        datasets = list_datasets(handle)
        continuous_candidates = [
            item["path"]
            for item in datasets
            if item["path"].lower().endswith(("/raw", "/sig", "/lfp"))
        ]
        decision, reason = lfp_decision(hpf_hz, spike_only, raw_path in handle)
        spectral = spectrum_rows(
            raw,
            fs,
            times_s,
            duration_s,
            args.segment_seconds,
            args.channels,
        ) if times_s else []
        report = {
            "recording": str(source),
            "file_size_bytes": source.stat().st_size,
            "sampling_rate_hz": fs,
            "hardware_hpf_hz": hpf_hz,
            "spike_only": spike_only,
            "n_channels": n_channels,
            "n_frames": n_frames,
            "duration_s": duration_s,
            "continuous_stream_candidates": continuous_candidates,
            "lfp_status": decision,
            "lfp_reason": reason,
            "interpretation_guardrail": (
                "Low-frequency residual power after a high hardware HPF does not restore "
                "the attenuated or phase-distorted LFP and must not be relabeled as LFP."
            ),
            "datasets": datasets,
            "spectrum_segments": len(times_s),
        }

    if args.output_dir:
        output = args.output_dir.expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        (output / "maxwell_recording_audit.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        if spectral:
            with (output / "spectral_band_power.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(spectral[0]))
                writer.writeheader()
                writer.writerows(spectral)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
