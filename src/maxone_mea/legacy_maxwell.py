"""SpikeInterface adapter for MaxOne 20160704. Keep raw ADC samples and physical channel IDs."""

from pathlib import Path

import h5py
import numpy as np
from spikeinterface.core import BaseRecording, BaseRecordingSegment

from .io import _legacy_mapping, _scalar, LEGACY_FS


class _LegacySegment(BaseRecordingSegment):
    def __init__(self, path, n_frames, rows):
        super().__init__(sampling_frequency=LEGACY_FS)
        self.path = path
        self.n_frames = n_frames
        self.rows = rows

    def get_num_samples(self):
        return self.n_frames

    def get_traces(self, start_frame, end_frame, channel_indices):
        # /sig is chunked across all channels. Map once *after* reading each
        # slab so a non-contiguous mapping or reordered request stays exact.
        indices = self.rows if channel_indices is None else self.rows[channel_indices]
        with h5py.File(self.path, "r") as h:
            return h["sig"][:, start_frame:end_frame][indices].T


class LegacyMaxOneRecording(BaseRecording):
    """Read the mapped electrodes without auxiliary and clock words from /sig."""

    def __init__(self, file_path):
        path = str(Path(file_path).resolve())
        with h5py.File(path, "r") as h:
            mapping = _legacy_mapping(h)
            rows = mapping["channel"].astype(int)
            raw = h["sig"]
            super().__init__(LEGACY_FS, rows.astype(str), raw.dtype)
            self.add_recording_segment(_LegacySegment(path, raw.shape[1], rows))
            self.set_channel_gains(float(_scalar(h["settings/lsb"])) * 1e6)
            self.set_channel_offsets(0.0)
            self.set_channel_locations(np.column_stack([mapping["x"], mapping["y"]]))
            self.set_property("electrode", mapping["electrode"].astype(int))
        self._kwargs = {"file_path": path}
