"""Spatial waveform maps: MUA and SUA waveforms drawn at their electrode sites.

The figure answers "what did each electrode actually record, and where?" by
drawing one representative waveform glyph at every contributing electrode
position on the array, with amplitude encoded as colour.

Two independent views, kept separate the same way the phenotype views are:

- **MUA view** — a spike-triggered average per electrode, built from vendor
  threshold crossings on the declared analysis window. It describes electrode
  activity, not neurons, and never claims single-unit identity.
- **SUA view** — each sorted unit's real main-channel template placed at that
  channel's position. Nothing is refitted; templates come from postprocessing.

Contract points enforced here:

- Only mask-passing time and QC-passing channels contribute (``time_is_good``
  and ``channel_is_good`` when present, plus the reviewed event window).
- Glyphs are **shape-normalized**: every waveform is drawn at the same glyph
  height so weak electrodes stay visible, and amplitude is carried by colour
  alone. The source-data table keeps the real amplitude of every glyph.
- Amplitudes stay in native ADC counts unless a verified LSB is supplied. A
  figure built without a gain says ``counts`` on its colourbar rather than
  quietly implying µV.
- The source-data tables are written before the figure, so the figure can be
  regenerated or redrawn elsewhere without re-reading raw data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .intervals import bad_for_recording, subtract_bad_intervals


@dataclass
class ArrayWaveformMapResult:
    """Source data for one spatial waveform map."""

    summary: pd.DataFrame
    waveforms: np.ndarray
    time_ms: np.ndarray
    amplitude_unit: str
    view: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def waveform_table(self) -> pd.DataFrame:
        """Long-form table of every drawn glyph, one row per sample."""
        if not len(self.summary) or not self.waveforms.size:
            return pd.DataFrame(
                columns=[
                    "view",
                    "site_key",
                    "channel_id",
                    "x_um",
                    "y_um",
                    "time_ms",
                    "amplitude",
                    "amplitude_unit",
                ]
            )
        rows = []
        for position, row in enumerate(self.summary.itertuples(index=False)):
            waveform = self.waveforms[position]
            rows.append(
                pd.DataFrame(
                    {
                        "view": self.view,
                        "site_key": str(row.site_key),
                        "channel_id": str(row.channel_id),
                        "x_um": float(row.x_um),
                        "y_um": float(row.y_um),
                        "time_ms": self.time_ms,
                        "amplitude": waveform,
                        "amplitude_unit": self.amplitude_unit,
                    }
                )
            )
        return pd.concat(rows, ignore_index=True)


def _event_windows(
    events: pd.DataFrame | None,
    *,
    recording_id: str,
    window_label: str | None,
    label_column: str,
    duration_s: float,
) -> list[tuple[float, float]]:
    """Half-open analysis windows, clipped to the recording extent."""
    if events is None or not len(events):
        return [(0.0, float(duration_s))]
    table = events.copy()
    if "recording_id" in table:
        table = table.loc[table["recording_id"].astype(str).eq(str(recording_id))]
    if window_label is not None:
        if label_column not in table:
            raise ValueError(f"events table lacks the label column {label_column!r}")
        table = table.loc[table[label_column].astype(str).eq(str(window_label))]
        if table.empty:
            raise ValueError(
                f"no event labelled {window_label!r} in {label_column!r} for "
                f"recording {recording_id!r}"
            )
    windows: list[tuple[float, float]] = []
    for event in table.sort_values("start_s").itertuples(index=False):
        start = max(0.0, float(event.start_s))
        stop = min(float(duration_s), float(event.stop_s))
        if stop > start:
            windows.append((start, stop))
    if not windows:
        raise ValueError("the declared analysis window lies outside the recording")
    return windows


def _clean_windows(
    windows: list[tuple[float, float]],
    bad_intervals: pd.DataFrame | None,
    recording_id: str,
) -> list[tuple[float, float]]:
    recording_bad = bad_for_recording(bad_intervals, recording_id)
    clean: list[tuple[float, float]] = []
    for start, stop in windows:
        clean.extend(subtract_bad_intervals(start, stop, recording_bad))
    return clean


def _in_windows(times: np.ndarray, windows: list[tuple[float, float]]) -> np.ndarray:
    keep = np.zeros(len(times), dtype=bool)
    for start, stop in windows:
        keep |= (times >= start) & (times < stop)
    return keep


def extract_mua_channel_waveforms(
    recording,
    spikes: pd.DataFrame,
    channel_qc: pd.DataFrame,
    *,
    recording_id: str,
    preprocessing_config: dict[str, Any],
    events: pd.DataFrame | None = None,
    bad_intervals: pd.DataFrame | None = None,
    pulses: pd.DataFrame | None = None,
    window_label: str | None = None,
    label_column: str = "phase",
    min_spikes_per_channel: int = 100,
    max_spikes_per_channel: int = 24,
    ms_before: float = 1.0,
    ms_after: float = 2.0,
    align_search_ms: float = 0.5,
    filter_margin_ms: float = 10.0,
    lsb_uv: float | None = None,
) -> ArrayWaveformMapResult:
    """Spike-triggered average AP waveform per electrode, at its array position.

    Snippets are read with a margin, run through the declared AP chain, then
    trimmed, so filter edge transients never reach the displayed window. Each
    snippet is re-aligned on its own trough before averaging: vendor threshold
    crossings are not sample-accurate, and averaging unaligned snippets
    flattens the very shape the map is meant to show. The per-channel
    representative is the median across snippets.

    Snippet selection is deterministic by design: when a channel has more
    detections than ``max_spikes_per_channel`` the sample is taken at even
    intervals across the window rather than drawn at random, so the average
    covers the whole phase and repeats exactly. There is no random seed here.
    """
    from .preprocessing import apply_ap_signal_processing

    sampling_rate = float(recording.sampling_frequency)
    duration_s = float(recording.get_num_frames()) / sampling_rate

    windows = _event_windows(
        events,
        recording_id=recording_id,
        window_label=window_label,
        label_column=label_column,
        duration_s=duration_s,
    )
    clean_windows = _clean_windows(windows, bad_intervals, recording_id)
    if not clean_windows:
        raise ValueError("the analysis window is entirely masked; nothing to average")

    selected = spikes.copy()
    if "recording_id" in selected:
        selected = selected.loc[selected["recording_id"].astype(str).eq(str(recording_id))]
    for flag in ("time_is_good", "channel_is_good"):
        if flag in selected:
            selected = selected.loc[selected[flag].fillna(False)]
    selected = selected.loc[
        _in_windows(selected["time_s"].to_numpy(float), clean_windows)
    ]

    geometry = channel_qc.copy()
    geometry["channel_id"] = geometry["channel_id"].astype(str)
    if "is_good" in geometry:
        geometry = geometry.loc[geometry["is_good"].fillna(False)]
    if not {"x_um", "y_um"}.issubset(geometry.columns):
        raise ValueError("channel QC table lacks x_um/y_um geometry")
    geometry = geometry.dropna(subset=["x_um", "y_um"]).set_index("channel_id")

    # The extractor's own channel order is the only safe way to index traces.
    raw_channel_ids = list(recording.channel_ids)
    channel_ids = [str(item) for item in raw_channel_ids]
    raw_id_by_str = {str(item): item for item in raw_channel_ids}
    channel_position = {channel: index for index, channel in enumerate(channel_ids)}

    counts = selected["channel_id"].astype(str).value_counts()
    active = [
        channel
        for channel in counts.index
        if counts[channel] >= int(min_spikes_per_channel)
        and channel in geometry.index
        and channel in channel_position
    ]
    active.sort(key=lambda channel: channel_position[channel])

    # Restrict CMR/bandpass to QC-passing channels when supported so noisy/dead/rail channels
    # cannot contaminate the common median reference.
    rec_for_ap = recording
    if hasattr(recording, "select_channels"):
        good_raw_ids = [raw_id_by_str[ch] for ch in geometry.index if ch in raw_id_by_str]
        if good_raw_ids and set(active).issubset({str(c) for c in good_raw_ids}):
            rec_for_ap = recording.select_channels(good_raw_ids)

    if pulses is not None and not pulses.empty:
        from .stim_blanking import wrap_stimulus_blanking_recording

        rec_for_ap = wrap_stimulus_blanking_recording(
            rec_for_ap, pulses=pulses, recording_id=str(recording_id), config=preprocessing_config
        )
    rec_dtype = (
        rec_for_ap.get_dtype()
        if hasattr(rec_for_ap, "get_dtype")
        else getattr(rec_for_ap, "dtype", None)
    )
    if rec_dtype is not None and np.issubdtype(np.dtype(rec_dtype), np.unsignedinteger):
        import spikeinterface.preprocessing as spre

        rec_for_ap = spre.unsigned_to_signed(rec_for_ap)
        rec_for_ap = spre.center(
            rec_for_ap,
            mode="median",
            dtype="float32",
            seed=int(preprocessing_config.get("centering_seed", 20260715)),
        )
    mua_shared_periods = np.empty((0, 2), dtype=np.int64)
    mua_local_periods: dict[int, np.ndarray] = {}
    if (
        bad_intervals is not None
        and not bad_intervals.empty
        and bool(preprocessing_config.get("silence_artifacts", True))
    ):
        from .preprocessing import (
            resolve_channel_blanking_periods,
            wrap_tapered_blanking_recording,
        )

        mua_shared_periods, mua_local_periods = resolve_channel_blanking_periods(
            bad_intervals,
            str(recording_id),
            [str(ch) for ch in rec_for_ap.channel_ids],
            sampling_rate,
            int(rec_for_ap.get_num_frames()),
            local_mask_scope=str(preprocessing_config.get("local_mask_scope", "per_channel")),
        )
        if (len(mua_shared_periods) or mua_local_periods) and hasattr(rec_for_ap, "_recording_segments"):
            rec_for_ap = wrap_tapered_blanking_recording(
                rec_for_ap,
                shared_periods=mua_shared_periods,
                local_periods_by_col=mua_local_periods,
                taper_ms=float(preprocessing_config.get("silence_taper_ms", 3.0)),
                bridge_mode="zero",
            )

    processed = apply_ap_signal_processing(rec_for_ap, preprocessing_config)
    if (len(mua_shared_periods) or mua_local_periods) and hasattr(processed, "_recording_segments"):
        from .preprocessing import wrap_tapered_blanking_recording

        processed = wrap_tapered_blanking_recording(
            processed,
            shared_periods=mua_shared_periods,
            local_periods_by_col=mua_local_periods,
            taper_ms=0.0,
            bridge_mode="zero",
        )
    pre = int(round(ms_before * sampling_rate / 1e3))
    post = int(round(ms_after * sampling_rate / 1e3))
    margin = int(round(filter_margin_ms * sampling_rate / 1e3))
    search = int(round(align_search_ms * sampling_rate / 1e3))
    n_frames = int(recording.get_num_frames())

    # Batch snippet requests chronologically into bounded chunks instead of triggering one
    # full-array HDF5 decode + bandpass filter per individual spike snippet.
    snippet_requests: list[tuple[int, int, str]] = []
    for channel in active:
        times = np.sort(
            selected.loc[selected["channel_id"].astype(str).eq(channel), "time_s"].to_numpy(float)
        )
        if len(times) > int(max_spikes_per_channel):
            # Spread the sample over the whole window rather than taking the
            # first N: activity is not stationary across a pharmacology phase.
            picks = np.linspace(0, len(times) - 1, int(max_spikes_per_channel))
            times = times[np.unique(picks.astype(int))]
        for spike_time in times:
            centre = int(round(spike_time * sampling_rate))
            start = centre - pre - search - margin
            stop = centre + post + search + margin
            if start < 0 or stop > n_frames:
                continue
            snippet_requests.append((start, stop, channel))

    snippets_by_channel: dict[str, list[np.ndarray]] = {ch: [] for ch in active}
    if snippet_requests:
        snippet_requests.sort(key=lambda item: (item[0], item[1]))
        max_merge_gap = max(20_000, int(round(1.0 * sampling_rate)))
        max_chunk_frames = max(200_000, int(round(10.0 * sampling_rate)))
        chunks: list[tuple[int, int, list[tuple[int, int, str]]]] = []
        cur_start, cur_stop, cur_items = (
            snippet_requests[0][0],
            snippet_requests[0][1],
            [snippet_requests[0]],
        )
        for req in snippet_requests[1:]:
            r_start, r_stop, _ = req
            proposed_stop = max(cur_stop, r_stop)
            if r_start <= cur_stop + max_merge_gap and (proposed_stop - cur_start) <= max_chunk_frames:
                cur_stop = proposed_stop
                cur_items.append(req)
            else:
                chunks.append((cur_start, cur_stop, cur_items))
                cur_start, cur_stop, cur_items = r_start, r_stop, [req]
        chunks.append((cur_start, cur_stop, cur_items))

        proc_id_by_str = {str(item): item for item in processed.channel_ids}
        nominal = pre + search
        for c_start, c_stop, items in chunks:
            chunk_ch_strs = sorted({ch for _, _, ch in items}, key=lambda ch: channel_position[ch])
            chunk_raw_ids = [proc_id_by_str[ch] for ch in chunk_ch_strs]
            col_idx = {ch: idx for idx, ch in enumerate(chunk_ch_strs)}
            traces = np.asarray(
                processed.get_traces(start_frame=c_start, end_frame=c_stop, channel_ids=chunk_raw_ids),
                dtype=float,
            )
            if traces.ndim == 1:
                traces = traces[:, None]
            for r_start, r_stop, ch in items:
                seg = traces[r_start - c_start : r_stop - c_start, col_idx[ch]]
                trimmed = seg[margin:-margin] if margin > 0 else seg
                lo_search = max(0, nominal - search)
                hi_search = min(len(trimmed), nominal + search + 1)
                if hi_search <= lo_search:
                    continue
                trough = lo_search + int(np.argmin(trimmed[lo_search:hi_search]))
                lo, hi = trough - pre, trough + post
                if lo >= 0 and hi <= len(trimmed):
                    snippets_by_channel[ch].append(trimmed[lo:hi])

    waveforms: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    dropped_degenerate: list[str] = []
    n_dropped_no_snippet = 0
    for channel in active:
        snippets = snippets_by_channel[channel]
        if not snippets:
            n_dropped_no_snippet += 1
            continue
        stack = np.asarray(snippets, dtype=float)
        representative = np.median(stack, axis=0)
        scale = float(lsb_uv) if lsb_uv else 1.0
        representative = representative * scale
        # A channel with detections but a flat or non-finite average carries no
        # shape. Keeping it would put a row in the source data that the figure
        # cannot draw, so drop it here and report the count instead.
        amplitude = float(np.ptp(representative))
        if not np.isfinite(amplitude) or amplitude <= 0:
            dropped_degenerate.append(channel)
            continue
        rows.append(
            {
                "view": "mua",
                "site_key": channel,
                "channel_id": channel,
                "unit_id": pd.NA,
                "x_um": float(geometry.loc[channel, "x_um"]),
                "y_um": float(geometry.loc[channel, "y_um"]),
                "n_spikes_in_window": int(counts[channel]),
                "n_waveforms_averaged": int(len(snippets)),
                "peak_to_peak": float(np.ptp(representative)),
                "trough_depth": float(-np.min(representative - np.median(representative[:pre]))),
            }
        )
        waveforms.append(representative)

    mua_summary_cols = [
        "view",
        "site_key",
        "channel_id",
        "unit_id",
        "x_um",
        "y_um",
        "n_spikes_in_window",
        "n_waveforms_averaged",
        "peak_to_peak",
        "trough_depth",
    ]
    summary = pd.DataFrame(rows, columns=mua_summary_cols)
    waveform_array = (
        np.asarray(waveforms, dtype=float)
        if waveforms
        else np.empty((0, pre + post), dtype=float)
    )
    time_ms = (np.arange(waveform_array.shape[1]) - pre) / sampling_rate * 1e3
    return ArrayWaveformMapResult(
        summary=summary,
        waveforms=waveform_array,
        time_ms=time_ms,
        amplitude_unit="uV" if lsb_uv else "adc_counts",
        view="mua",
        metadata={
            "recording_id": str(recording_id),
            "window_label": window_label,
            "analysis_windows_s": [list(window) for window in windows],
            "clean_windows_s": [list(window) for window in clean_windows],
            "clean_duration_s": float(sum(stop - start for start, stop in clean_windows)),
            "min_spikes_per_channel": int(min_spikes_per_channel),
            "max_spikes_per_channel": int(max_spikes_per_channel),
            "n_electrodes_above_spike_threshold": int(len(active)),
            "n_active_electrodes": int(len(summary)),
            "n_electrodes_dropped_flat_average": int(len(dropped_degenerate)),
            "electrodes_dropped_flat_average": dropped_degenerate,
            "n_electrodes_dropped_no_usable_snippet": int(n_dropped_no_snippet),
            "alignment": "per_snippet_trough_realigned_then_median",
            "signal_chain": (
                f"{preprocessing_config.get('freq_min_hz')}-"
                f"{preprocessing_config.get('freq_max_hz')} Hz, "
                f"{preprocessing_config.get('common_reference')} reference"
            ),
            "amplitude_unit": "uV" if lsb_uv else "adc_counts",
            "lsb_uv": float(lsb_uv) if lsb_uv else None,
            "interpretation": (
                "electrode-level multi-unit activity; vendor threshold crossings "
                "are not single units"
            ),
            "snippet_selection": "deterministic_even_spacing_across_window",
        },
    )


def extract_sua_template_waveforms(
    waveform_features: pd.DataFrame,
    templates: pd.DataFrame | None = None,
    *,
    quality_metrics: pd.DataFrame | None = None,
    quality_tiers: list[str] | None = None,
    analyzer_dir: str | Path | None = None,
    lsb_uv: float | None = None,
) -> ArrayWaveformMapResult:
    """Real main-channel templates placed at their main-channel positions.

    Templates are read from the postprocessing outputs; nothing is refitted.
    ``unit_template_waveforms.parquet`` holds peak-to-peak-normalized shapes,
    so the real amplitude from the waveform-feature table is multiplied back in
    to restore the measured template. When that table is absent the sorting
    analyzer is read instead.
    """
    features = waveform_features.copy()
    features["unit_id"] = features["unit_id"].astype(str)
    required = {"main_channel_x_um", "main_channel_y_um", "peak_to_peak_amplitude"}
    missing = sorted(required - set(features.columns))
    if missing:
        raise ValueError(f"waveform feature table lacks {missing}")

    if quality_metrics is not None and quality_tiers:
        tiers = quality_metrics.copy()
        tiers["unit_id"] = tiers["unit_id"].astype(str)
        keep = tiers["quality_tier"].isin(quality_tiers)
        if "quality_tier_enhanced" in tiers:
            keep |= tiers["quality_tier_enhanced"].isin(quality_tiers)
        features = features.loc[features["unit_id"].isin(set(tiers.loc[keep, "unit_id"]))]

    features = features.dropna(subset=["main_channel_x_um", "main_channel_y_um"])
    if "waveform_metric_valid" in features:
        features = features.loc[features["waveform_metric_valid"].fillna(False)]

    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    template_source = "unavailable"
    if templates is not None and len(templates):
        table = templates.copy()
        table["unit_id"] = table["unit_id"].astype(str)
        for unit_id, part in table.groupby("unit_id", observed=True):
            part = part.sort_values("time_ms")
            curves[str(unit_id)] = (
                part["time_ms"].to_numpy(float),
                part["normalized_value"].to_numpy(float),
            )
        template_source = "unit_template_waveforms_normalized"
    elif analyzer_dir is not None:
        from spikeinterface import load_sorting_analyzer

        analyzer = load_sorting_analyzer(str(analyzer_dir))
        template_data = analyzer.get_extension("templates").get_data()
        sampling_rate = float(analyzer.sampling_frequency)
        for index, unit_id in enumerate(analyzer.unit_ids):
            template = np.asarray(template_data[index], dtype=float)
            main = int(np.argmax(np.ptp(template, axis=0)))
            trace = template[:, main]
            centred = trace - np.median(trace[: max(1, len(trace) // 5)])
            amplitude = float(np.ptp(centred))
            if not np.isfinite(amplitude) or amplitude <= 0:
                continue
            time_ms = np.arange(len(trace)) / sampling_rate * 1e3
            curves[str(unit_id)] = (time_ms, centred / amplitude)
        template_source = "sorting_analyzer_templates"
    if not curves:
        raise ValueError(
            "no SUA templates available: supply unit_template_waveforms.parquet "
            "or a sorting analyzer directory"
        )

    features = features.loc[features["unit_id"].isin(curves)]
    if features.empty:
        raise ValueError("no curated unit has both a template and a main-channel position")

    # One shared time grid across retained curated units so every glyph spans the same window.
    retained_curves = [curves[str(u)] for u in features["unit_id"]]
    grid_start = max(float(times[0]) for times, _ in retained_curves)
    grid_stop = min(float(times[-1]) for times, _ in retained_curves)
    step = min(float(np.median(np.diff(times))) for times, _ in retained_curves)
    if not np.isfinite(step) or step <= 0 or grid_stop <= grid_start:
        raise ValueError("SUA templates do not share a usable time grid")
    grid = np.arange(grid_start, grid_stop + 0.5 * step, step)

    features_in_uv = (
        "amplitude_unit" in features.columns
        and not features["amplitude_unit"].dropna().empty
        and set(features["amplitude_unit"].dropna().astype(str).str.strip().str.lower()) == {"uv"}
    )
    already_in_uv = features_in_uv
    scale = 1.0 if already_in_uv else (float(lsb_uv) if lsb_uv else 1.0)
    resolved_unit = "uV" if (already_in_uv or lsb_uv) else "adc_counts"
    waveforms: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    dropped_degenerate: list[str] = []
    for feature in features.itertuples(index=False):
        unit_id = str(feature.unit_id)
        times, normalized = curves[unit_id]
        amplitude = float(getattr(feature, "peak_to_peak_amplitude", np.nan))
        if not np.isfinite(amplitude) or amplitude <= 0:
            dropped_degenerate.append(unit_id)
            continue
        # Restore the measured amplitude and native polarity the PCA normalization transformed.
        unit_norm = normalized
        if template_source == "unit_template_waveforms_normalized":
            trough_idx = int(np.argmin(unit_norm))
            post_span = float(np.max(unit_norm[trough_idx:]) - unit_norm[trough_idx]) if trough_idx < len(unit_norm) else 0.0
            scale_ptp = amplitude / post_span if (np.isfinite(post_span) and post_span > 1e-6) else amplitude
            was_inv = bool(getattr(feature, "waveform_was_inverted", False))
            if not was_inv and str(getattr(feature, "waveform_polarity", "")) == "positive_first_inverted":
                was_inv = True
            unit_restored = (-unit_norm if was_inv else unit_norm) * scale_ptp
        else:
            unit_restored = unit_norm * amplitude
        waveform = np.interp(grid, times, unit_restored) * scale
        if not np.isfinite(waveform).all() or np.ptp(waveform) <= 0:
            dropped_degenerate.append(unit_id)
            continue
        waveforms.append(waveform)
        rows.append(
            {
                "view": "sua",
                "site_key": unit_id,
                "channel_id": str(getattr(feature, "main_channel_id", "")),
                "unit_id": unit_id,
                "x_um": float(feature.main_channel_x_um),
                "y_um": float(feature.main_channel_y_um),
                "unit_x_um": float(getattr(feature, "unit_x_um", np.nan)),
                "unit_y_um": float(getattr(feature, "unit_y_um", np.nan)),
                "n_spikes_in_window": pd.NA,
                "n_waveforms_averaged": pd.NA,
                "peak_to_peak": float(np.ptp(waveform)),
                "spatial_spread_um": float(getattr(feature, "spatial_spread_um", np.nan)),
            }
        )

    sua_summary_cols = [
        "view",
        "site_key",
        "channel_id",
        "unit_id",
        "x_um",
        "y_um",
        "unit_x_um",
        "unit_y_um",
        "n_spikes_in_window",
        "n_waveforms_averaged",
        "peak_to_peak",
        "spatial_spread_um",
    ]
    summary = pd.DataFrame(rows, columns=sua_summary_cols)
    waveform_array = (
        np.asarray(waveforms, dtype=float) if waveforms else np.empty((0, len(grid)), dtype=float)
    )
    return ArrayWaveformMapResult(
        summary=summary,
        waveforms=waveform_array,
        time_ms=grid,
        amplitude_unit=resolved_unit,
        view="sua",
        metadata={
            "template_source": template_source,
            "n_units": int(len(summary)),
            "n_units_dropped_flat_template": int(len(dropped_degenerate)),
            "units_dropped_flat_template": dropped_degenerate,
            "quality_tiers": list(quality_tiers) if quality_tiers else None,
            "amplitude_unit": resolved_unit,
            "lsb_uv": None if already_in_uv else (float(lsb_uv) if lsb_uv else None),
            "already_scaled_in_uV": bool(already_in_uv),
            "position": "sorted-unit main channel",
            "interpretation": (
                "curated single-unit templates from postprocessing; labels are not "
                "refitted by this figure"
            ),
        },
    )


def draw_waveform_glyph(
    ax,
    x_um: float,
    y_um: float,
    waveform: np.ndarray,
    *,
    width_um: float,
    height_um: float,
    color,
    linewidth: float = 0.75,
    alpha: float = 0.9,
    zorder: int = 3,
    y_axis_inverted: bool = True,
) -> bool:
    """Draw one shape-normalized waveform centred on an electrode position.

    Every glyph is drawn at the same height so a weak electrode stays visible;
    amplitude belongs to the colour scale, never to glyph size.
    """
    waveform = np.asarray(waveform, dtype=float)
    amplitude = float(np.ptp(waveform))
    if not np.isfinite(amplitude) or amplitude <= 0:
        return False
    centred = waveform - 0.5 * (np.nanmax(waveform) + np.nanmin(waveform))
    x = x_um + np.linspace(-width_um / 2.0, width_um / 2.0, len(waveform))
    offset = centred / amplitude * height_um
    # With an inverted spatial y-axis a negative trough must be drawn downward.
    y = y_um - offset if y_axis_inverted else y_um + offset
    ax.plot(
        x,
        y,
        color=color,
        lw=linewidth,
        alpha=alpha,
        zorder=zorder,
        solid_capstyle="round",
        solid_joinstyle="round",
    )
    return True


def glyph_crowding(summary: pd.DataFrame, width_um: float) -> dict[str, Any]:
    """Report how much neighbouring glyphs overlap at the requested width."""
    if len(summary) < 2:
        return {"n_sites": int(len(summary)), "median_nearest_um": None, "overlap_fraction": 0.0}
    points = summary[["x_um", "y_um"]].to_numpy(float)
    deltas = points[:, None, :] - points[None, :, :]
    distances = np.sqrt((deltas**2).sum(axis=-1))
    np.fill_diagonal(distances, np.inf)
    nearest = distances.min(axis=1)
    return {
        "n_sites": int(len(summary)),
        "median_nearest_um": float(np.median(nearest)),
        "min_nearest_um": float(np.min(nearest)),
        "overlap_fraction": float(np.mean(nearest < width_um)),
        "glyph_width_um": float(width_um),
    }


def plot_array_waveform_map(
    results: list[ArrayWaveformMapResult],
    channel_qc: pd.DataFrame,
    *,
    glyph_width_um: float = 125.0,
    glyph_height_um: float = 86.0,
    colormap: str = "viridis",
    figure_width_in: float = 7.2,
    titles: dict[str, str] | None = None,
):
    """Render one spatial waveform map panel per supplied view."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    if not results:
        raise ValueError("at least one view is required")

    geometry = channel_qc.copy()
    geometry["channel_id"] = geometry["channel_id"].astype(str)
    geometry = geometry.dropna(subset=["x_um", "y_um"])
    good = (
        geometry.loc[geometry["is_good"].fillna(False)]
        if "is_good" in geometry
        else geometry
    )
    excluded = (
        geometry.loc[~geometry["is_good"].fillna(False)]
        if "is_good" in geometry
        else geometry.iloc[0:0]
    )

    n_panels = len(results)
    figure, axes = plt.subplots(
        1,
        n_panels,
        figsize=(figure_width_in * n_panels, figure_width_in * 0.72),
        squeeze=False,
    )
    default_titles = {
        "mua": "MUA waveform map",
        "sua": "SUA template map",
    }
    titles = {**default_titles, **(titles or {})}

    for axis, result in zip(axes[0], results, strict=True):
        axis.scatter(
            good["x_um"],
            good["y_um"],
            s=2.0,
            c="#C9D2D8",
            marker="s",
            linewidths=0,
            zorder=0,
            label=f"QC-passing sites (n={len(good)})",
        )
        if len(excluded):
            axis.scatter(
                excluded["x_um"],
                excluded["y_um"],
                s=9,
                c="#D2762B",
                marker="x",
                linewidths=0.7,
                alpha=0.65,
                zorder=1,
                label=f"excluded (n={len(excluded)})",
            )
        summary = result.summary
        if len(summary):
            amplitudes = summary["peak_to_peak"].to_numpy(float)
            finite = amplitudes[np.isfinite(amplitudes)]
            normalizer = mpl.colors.Normalize(
                vmin=float(np.percentile(finite, 5)) if finite.size else 0.0,
                vmax=float(np.percentile(finite, 95)) if finite.size else 1.0,
                clip=True,
            )
            cmap = mpl.colormaps[colormap]
            for position, row in enumerate(summary.itertuples(index=False)):
                draw_waveform_glyph(
                    axis,
                    float(row.x_um),
                    float(row.y_um),
                    result.waveforms[position],
                    width_um=glyph_width_um,
                    height_um=glyph_height_um,
                    color=cmap(normalizer(float(row.peak_to_peak))),
                    zorder=3,
                )
            unit_label = "µV" if result.amplitude_unit == "uV" else "ADC counts"
            colorbar = figure.colorbar(
                mpl.cm.ScalarMappable(norm=normalizer, cmap=cmap),
                ax=axis,
                fraction=0.033,
                pad=0.025,
            )
            colorbar.set_label(f"waveform peak-to-peak ({unit_label})", fontsize=9)
            colorbar.ax.tick_params(labelsize=8.5)
        axis.set_xlabel("x (µm)")
        axis.set_ylabel("y (µm)")
        count_label = (
            f"{len(summary)} electrodes"
            if result.view == "mua"
            else f"{len(summary)} units"
        )
        window = result.metadata.get("window_label")
        subtitle = f"{count_label}" + (f" · {window}" if window else "")
        axis.set_title(f"{titles.get(result.view, result.view)}\n{subtitle}", pad=8)
        axis.set_aspect("equal")
        axis.invert_yaxis()
        # Below the axes: an in-axes legend sits on top of the glyphs on a wide
        # array, which is exactly the data the panel exists to show.
        axis.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            ncol=2,
            fontsize=8,
            frameon=False,
            handletextpad=0.4,
        )
    figure.tight_layout()
    return figure
