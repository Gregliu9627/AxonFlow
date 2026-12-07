"""Build the real-background digital replay used in the 1.1 audit, in a fresh directory."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from maxone_mea.io import DATASTORE, _as_bool, inspect_maxwell_h5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Low-HPF MaxOne H5 with routed traces and vendor detections")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with h5py.File(args.source) as source:
        base = source[DATASTORE]
        routed = base["groups/routed"]
        fs = float(base["settings/sampling"][0])
        start = round(65 * fs)
        stop = start + round(48 * fs)
        n_channels, n_frames = routed["raw"].shape
        if (_as_bool(source["assay/inputs/spike_only"][0]) or base["settings/hpf"][0] > 5
                or n_frames < stop or n_channels < 48 or "spikes" not in base):
            parser.error("Replay needs continuous low-HPF data, 48 routed channels, vendor spikes and 113 s")
        mapping = base["settings/mapping"][:]
        distance = (mapping["x"] - 1000.)**2 + (mapping["y"] - 1200.)**2
        chosen = mapping["channel"][np.argsort(distance)[:48]]
        routing = routed["channels"][:]
        indices = np.flatnonzero(np.isin(routing, chosen))
        if len(indices) != 48:
            raise ValueError("Mapping channel IDs disagree with routed channel IDs")
        channels = routing[indices]
        # Mapping and raw rows may be stored in different orders.
        by_channel = {row["channel"]: row for row in mapping}
        selected_mapping = np.asarray([by_channel[ch] for ch in channels], dtype=mapping.dtype)
        raw = routed["raw"][indices, start:stop]
        frames = routed["frame_nos"][start:stop]
        dataset = base["spikes"]
        spike_blocks = []
        for left in range(0, len(dataset), 1_000_000):
            block = dataset[left:left + 1_000_000]
            keep = ((block["frameno"] >= frames[0]) & (block["frameno"] <= frames[-1])
                    & np.isin(block["channel"], channels))
            if keep.any():
                spike_blocks.append(block[keep])
        spikes = np.concatenate(spike_blocks) if spike_blocks else np.empty(0, dtype=dataset.dtype)
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=False)
        for name in ("real", "injected"):
            target = output / (name + ".h5")
            traces = raw
            if name == "injected":
                phase = np.arange(raw.shape[1]) * 2 * np.pi * 12 / fs
                polarity = np.where(np.arange(len(channels)) % 2, 1, -1)
                signal = 6 * polarity[:, None] * np.cos(phase)
                traces = np.clip(np.rint(raw + signal), 0, 1023).astype(raw.dtype)
                traces[0, round(4.98 * fs):round(5.08 * fs)] = 1023
            with h5py.File(target, "w") as dest:
                for key in ("version", "mxw_version", "assay"):
                    source.copy(key, dest, name=key)
                group = dest.create_group(DATASTORE)
                for key in ("recording_id", "well_id"):
                    base.copy(key, group, name=key)
                settings = group.create_group("settings")
                for key in ("sampling", "hpf", "lsb", "gain"):
                    base["settings"].copy(key, settings, name=key)
                settings["mapping"] = selected_mapping
                stream = group.create_group("groups/routed")
                stream["raw"], stream["frame_nos"], stream["channels"] = traces, frames, channels
                group["spikes"] = spikes
                dest.require_group("wells/well000")["rec0000"] = group
            inspect_maxwell_h5(target)
            pd.DataFrame([dict(recording_id=name, recording_path=str(target),
                               experimental_unit_id="replay")]).to_csv(output / f"{name}-rec.csv", index=False)
            pd.DataFrame([dict(recording_id=name, event_id="e01", condition="baseline", phase="baseline",
                               start_s=0., stop_s=48.)]).to_csv(output / f"{name}-events.csv", index=False)


if __name__ == "__main__":
    main()
