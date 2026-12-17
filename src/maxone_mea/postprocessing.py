from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .features import assign_quality_tiers
from .intervals import (
    bad_for_recording,
    mask_times_to_intervals,
    pulse_blank_intervals,
    subtract_bad_intervals,
    total_interval_duration,
)
from .preprocessing import (
    apply_ap_signal_processing,
    build_ap_recording,
    resolve_channel_blanking_periods,
    wrap_tapered_blanking_recording,
)
from .sorting import load_prepared_binary, load_saved_sorting


class _EmptyExtensionStub:
    def __init__(self, data: np.ndarray) -> None:
        self._data = data

    def get_data(self, *args: Any, **kwargs: Any) -> np.ndarray:
        return self._data


class _EmptySortingAnalyzer:
    """Minimal SpikeInterface SortingAnalyzer stand-in for 0-unit sortings."""

    def __init__(self, recording: Any, sorting: Any, duplicate_pairs: pd.DataFrame) -> None:
        self.recording = recording
        self.sorting = sorting
        self.unit_ids = np.asarray([], dtype=object)
        self.channel_ids = np.asarray(recording.channel_ids)
        self.sampling_frequency = float(recording.sampling_frequency)
        self.return_in_uV = False
        self._maxone_duplicate_candidate_pairs = duplicate_pairs

    def get_channel_locations(self) -> np.ndarray:
        return np.asarray(self.recording.get_channel_locations(), dtype=float)

    def get_extension(self, name: str) -> Any:
        if name == "templates":
            return _EmptyExtensionStub(np.empty((0, 0, len(self.channel_ids)), dtype=float))
        if name == "unit_locations":
            return _EmptyExtensionStub(np.empty((0, 2), dtype=float))
        return None


def analyze_sorting(
    h5_path: str | Path,
    sorting_path: str | Path,
    analyzer_dir: str | Path,
    preprocessing_config: dict[str, Any],
    curation_config: dict[str, Any],
    postprocessing_config: dict[str, Any] | None = None,
    channel_qc: pd.DataFrame | None = None,
    prepared_binary_path: str | Path | None = None,
    prepared_metadata_path: str | Path | None = None,
    bad_intervals: pd.DataFrame | None = None,
    recording_id: str | None = None,
    events: pd.DataFrame | None = None,
    pulses: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, Any]:
    """Compute SpikeInterface analyzer extensions and quality metrics.

    Imports are intentionally local because qualitymetrics requires a Numba-
    compatible NumPy version. The project environment pins NumPy accordingly.
    """
    import spikeinterface as si
    try:
        from spikeinterface.metrics import quality as sqm
    except ModuleNotFoundError as exc:
        if exc.name != "spikeinterface.metrics":
            raise
        import spikeinterface.qualitymetrics as sqm

    postprocessing_config = postprocessing_config or {}
    n_jobs = int(postprocessing_config.get("n_jobs", 8))
    chunk_duration = str(postprocessing_config.get("chunk_duration", "5s"))
    si.set_global_job_kwargs(
        n_jobs=n_jobs,
        chunk_duration=chunk_duration,
        progress_bar=True,
    )

    # Waveform metrics must use the same signal-processing domain as the sorter.
    # Kilosort templates are evaluated on a controlled AP-band/CAR recording,
    # while the sorter itself uses its native high-pass/CAR/whitening path.
    sorting_path = Path(sorting_path)
    from .io import split_recording_paths

    resolved_rec_id = str(recording_id or split_recording_paths(h5_path)[0].stem)
    summary_path = sorting_path.parent / "sorting_summary.json"
    sorting_context = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    if prepared_binary_path is not None:
        if prepared_metadata_path is None:
            raise ValueError("prepared_metadata_path is required with a prepared binary")
        recording, prepared = load_prepared_binary(prepared_binary_path, prepared_metadata_path)
        if prepared.get("signal_preprocessing") in {
            None,
            "unspecified",
            "centered_masked_then_sorter_native",
        }:
            recording = apply_ap_signal_processing(recording, preprocessing_config)
            if (
                bool(preprocessing_config.get("silence_artifacts", True))
                and bad_intervals is not None
                and not bad_intervals.empty
            ):
                shared_p, local_p = resolve_channel_blanking_periods(
                    bad_intervals,
                    resolved_rec_id,
                    [str(ch) for ch in recording.channel_ids],
                    float(recording.sampling_frequency),
                    int(recording.get_num_frames()),
                    local_mask_scope=str(
                        preprocessing_config.get("local_mask_scope", "per_channel")
                    ),
                )
                if len(shared_p) or local_p:
                    recording = wrap_tapered_blanking_recording(
                        recording,
                        shared_periods=shared_p,
                        local_periods_by_col=local_p,
                        taper_ms=0.0,
                        bridge_mode="zero",
                    )
    else:
        # The prepared-binary path already carries the artifact mask (silenced
        # at prepare time).  The H5 fallback must apply the same bad-interval
        # silencing, or every noise/SNR estimate here would be computed on
        # unmasked traces the sorter never saw.
        recording = build_ap_recording(
            h5_path,
            preprocessing_config,
            channel_qc=channel_qc,
            bad_intervals=bad_intervals,
            duration_s=sorting_context.get("duration_s"),
            max_channels=sorting_context.get("max_channels"),
            apply_signal_processing=True,
            recording_id=resolved_rec_id,
            pulses=pulses,
        )
    sorting = load_saved_sorting(sorting_path)
    analyzer_dir = Path(analyzer_dir)
    if int(sorting.get_num_units()) == 0:
        empty_metrics = pd.DataFrame(
            columns=[
                "unit_id",
                "num_spikes",
                "firing_rate",
                "presence_ratio",
                "snr",
                "isi_violations_ratio",
                "isi_violations_count",
                "amplitude_cutoff",
                "total_duration_s",
                "valid_duration_s",
                "masked_fraction",
                "n_spikes_in_bad_intervals",
                "snr_valid_noise",
                "isi_violations_ratio_valid_time",
                "presence_ratio_valid_time",
                "quality_tier",
                "quality_tier_reason",
                "passes_sua_strict",
                "passes_sua_lenient",
                "quality_tier_enhanced",
                "quality_tier_enhanced_reason",
                "tier_metric_basis",
                "duplicate_candidate_exclude",
                "duplicate_candidate_partner_count",
                "duplicate_unevaluated_partner_count",
                "split_drift_partner_count",
                "duplicate_resolution_order",
            ]
        )
        empty_dups = pd.DataFrame(
            columns=[
                "unit_id_a",
                "unit_id_b",
                "template_similarity",
                "pair_distance_um",
                "pair_geometry_source",
                "pair_evaluation_reason",
                "pair_status",
                "shared_exposure_s",
                "shared_exposure_definition",
                "n_spikes_in_overlap_a",
                "n_spikes_in_overlap_b",
                "coincidence_fraction_a",
                "coincidence_fraction_b",
                "coincidence_fraction_smaller_train",
                "coincidence_fraction_in_overlap",
                "n_coincident_spikes",
                "n_coincident_spikes_in_overlap",
                "duplicate_candidate",
                "split_drift_candidate",
                "recommended_keep_unit_id",
                "recommended_exclude_unit_id",
                "final_excluded_unit_id",
            ]
        )
        return empty_metrics, _EmptySortingAnalyzer(recording, sorting, empty_dups)

    import hashlib
    import json as _json
    import shutil as _shutil

    from .provenance import input_fingerprint

    bad_sig = ""
    if bad_intervals is not None and not bad_intervals.empty:
        bad_sig = hashlib.sha256(
            pd.util.hash_pandas_object(bad_intervals.reset_index(drop=True), index=False).to_numpy().tobytes()
        ).hexdigest()
    pulses_sig = ""
    if pulses is not None and not pulses.empty:
        pulses_sig = hashlib.sha256(
            pd.util.hash_pandas_object(pulses.reset_index(drop=True), index=False).to_numpy().tobytes()
        ).hexdigest()
    prep_sig = hashlib.sha256(
        _json.dumps(preprocessing_config or {}, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    post_fp_keys = (
        "sparsity_radius_um",
        "sparsity_spikes_per_unit",
        "random_spikes_per_unit",
        "quality_metric_seed",
        "waveform_ms_before",
        "waveform_ms_after",
        "compute_spike_locations",
        "spike_location_method",
        "compute_principal_components",
        "principal_components_n_components",
        "principal_components_mode",
        "principal_components_whiten",
        "duplicate_template_max_lag_ms",
    )
    post_sig = hashlib.sha256(
        _json.dumps(
            {k: postprocessing_config.get(k) for k in post_fp_keys},
            sort_keys=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()
    expected_fp = {
        "sorting": input_fingerprint(sorting_path),
        "n_frames": int(recording.get_num_frames()),
        "channel_ids": [str(c) for c in recording.channel_ids],
        "bad_intervals_sha256": bad_sig,
        "pulses_sha256": pulses_sig,
        "preprocessing_config_sha256": prep_sig,
        "postprocessing_config_sha256": post_sig,
        "sparsity_radius_um": float(postprocessing_config.get("sparsity_radius_um", 70.0)),
    }
    fp_path = analyzer_dir / "analyzer_fingerprint.json"
    cache_valid = False
    if analyzer_dir.is_dir() and fp_path.is_file():
        try:
            saved_fp = _json.loads(fp_path.read_text(encoding="utf-8"))
            cache_valid = saved_fp == expected_fp
        except (OSError, ValueError):
            cache_valid = False
    if analyzer_dir.is_dir() and not cache_valid:
        _shutil.rmtree(analyzer_dir)
    if analyzer_dir.is_dir():
        # A failed downstream export must not force several hours of waveform
        # extraction to be repeated.  Load a fingerprint-verified on-disk analyzer
        # and compute only extensions that are still missing.
        analyzer = si.load_sorting_analyzer(analyzer_dir, load_extensions=True)
    else:
        analyzer = si.create_sorting_analyzer(
            sorting=sorting,
            recording=recording,
            format="binary_folder",
            folder=analyzer_dir,
            sparse=True,
            method="radius",
            radius_um=float(postprocessing_config.get("sparsity_radius_um", 70.0)),
            num_spikes_for_sparsity=int(postprocessing_config.get("sparsity_spikes_per_unit", 100)),
            n_jobs=n_jobs,
            chunk_duration=chunk_duration,
            progress_bar=True,
            overwrite=False,
        )
        fp_path.write_text(_json.dumps(expected_fp, indent=2, sort_keys=True), encoding="utf-8")

    def compute_if_missing(extension_name: str, **kwargs: Any) -> None:
        if analyzer.get_extension(extension_name) is None:
            analyzer.compute(extension_name, **kwargs)

    qm_seed = int(postprocessing_config.get("quality_metric_seed", 0))
    compute_if_missing(
        "random_spikes",
        max_spikes_per_unit=int(
            postprocessing_config.get("random_spikes_per_unit", 500)
        ),
        seed=qm_seed,
    )
    compute_if_missing(
        "waveforms",
        ms_before=float(postprocessing_config.get("waveform_ms_before", 1.0)),
        ms_after=float(postprocessing_config.get("waveform_ms_after", 2.0)),
    )
    compute_if_missing("templates")
    compute_if_missing("noise_levels", seed=qm_seed)
    compute_if_missing("spike_amplitudes")
    compute_if_missing("unit_locations")
    if (
        bool(postprocessing_config.get("compute_spike_locations", True))
        and analyzer.get_extension("spike_locations") is None
    ):
        analyzer.compute(
            "spike_locations",
            method=str(
                postprocessing_config.get("spike_location_method", "center_of_mass")
            ),
        )
    if (
        bool(postprocessing_config.get("compute_principal_components", True))
        and analyzer.get_extension("principal_components") is None
    ):
        analyzer.compute(
            "principal_components",
            n_components=int(
                postprocessing_config.get("principal_components_n_components", 3)
            ),
            mode=str(
                postprocessing_config.get(
                    "principal_components_mode", "by_channel_local"
                )
            ),
            whiten=bool(
                postprocessing_config.get("principal_components_whiten", True)
            ),
        )
    if (
        bool(postprocessing_config.get("compute_template_similarity", True))
        and analyzer.get_extension("template_similarity") is None
    ):
        analyzer.compute(
            "template_similarity",
            method="cosine",
            max_lag_ms=float(
                postprocessing_config.get("duplicate_template_max_lag_ms", 0.2)
            ),
            support="union",
        )
    # Do not materialize the full N x N correlogram tensor before curation.
    # With ~2,000 candidates it is multi-GB and mostly consists of rejected
    # pairs; curated pairwise structure is handled by the network stage.
    # Both supported SI series accept metric_params. The qm_params alias
    # was removed in 0.104. Keep the configured thresholds in the analyzer.
    metrics = sqm.compute_quality_metrics(
        analyzer,
        metric_params={
            "isi_violation": {
                "isi_threshold_ms": float(postprocessing_config.get("isi_violations_threshold_ms", 1.5)),
                "min_isi_ms": float(postprocessing_config.get("isi_violations_min_ms", 0.0)),
            }
        },
        skip_pc_metrics=not bool(
            postprocessing_config.get("compute_principal_components", True)
        ),
        seed=qm_seed,
    )
    metrics = metrics.reset_index().rename(columns={metrics.index.name or "index": "unit_id"})
    metrics["unit_id"] = metrics["unit_id"].astype(str)
    metrics["spikeinterface_version"] = str(si.__version__)
    metrics["snr_threshold_policy"] = (
        "version_bound; recalibrate curation thresholds when SpikeInterface changes "
        "the SNR implementation"
    )
    # Preserve sorter-native labels as orthogonal evidence. They are reported
    # alongside, but do not replace, the reproducible SpikeInterface rules.
    unit_positions = {str(unit_id): index for index, unit_id in enumerate(sorting.unit_ids)}
    for source_name, output_name in (
        ("KSLabel", "sorter_label"),
        ("ContamPct", "sorter_contamination_pct"),
        ("Amplitude", "sorter_amplitude"),
    ):
        if source_name in sorting.get_property_keys():
            values = sorting.get_property(source_name)
            metrics[output_name] = metrics["unit_id"].map(
                lambda unit_id: values[unit_positions[unit_id]]
            )
    # Valid-time companions: SpikeInterface's duration-based metrics span the
    # full recording, artifact-masked (zeroed) time included.  Recompute the
    # duration-sensitive ones on unmasked time only, as NEW columns; the
    # SpikeInterface originals stay untouched for auditability.
    if not np.array_equal(
        np.asarray(recording.channel_ids).astype(str), np.asarray(analyzer.channel_ids).astype(str)
    ):
        raise ValueError(
            "recording/analyzer channel mismatch: valid-time noise levels "
            f"cannot be aligned ({recording.get_num_channels()} recording "
            f"channels vs {len(analyzer.channel_ids)} analyzer channels)"
        )
    fs = float(recording.sampling_frequency)
    peak_sign = str(postprocessing_config.get("snr_peak_sign", "neg"))
    peak_mode = str(postprocessing_config.get("snr_peak_mode", "extremum"))
    extremum_channel_index_by_unit = {
        str(unit_id): int(index)
        for unit_id, index in si.get_template_extremum_channel(
            analyzer, peak_sign=peak_sign, mode=peak_mode, outputs="index"
        ).items()
    }
    extremum_amplitude_by_unit = {
        str(unit_id): float(value)
        for unit_id, value in si.get_template_extremum_amplitude(
            analyzer, peak_sign=peak_sign, mode=peak_mode
        ).items()
    }
    spike_times_s_by_unit = {
        str(unit_id): np.asarray(
            sorting.get_unit_spike_train(unit_id=unit_id, segment_index=0),
            dtype=np.int64,
        )
        / fs
        for unit_id in sorting.unit_ids
    }
    spike_amplitudes_by_unit: dict[str, np.ndarray] = {}
    amp_ext = analyzer.get_extension("spike_amplitudes")
    if amp_ext is not None:
        try:
            amps_by_unit = amp_ext.get_data(outputs="by_unit")
            if isinstance(amps_by_unit, list):
                amps_by_unit = amps_by_unit[0]
            if isinstance(amps_by_unit, dict):
                spike_amplitudes_by_unit = {
                    str(uid): np.asarray(vals, dtype=float) for uid, vals in amps_by_unit.items()
                }
        except Exception:
            spike_amplitudes_by_unit = {}
    rec_channel_ids = [str(ch) for ch in recording.channel_ids]
    unit_channels_map = {
        str(uid): rec_channel_ids[int(ch_idx)]
        for uid, ch_idx in extremum_channel_index_by_unit.items()
        if 0 <= int(ch_idx) < len(rec_channel_ids)
    }
    # Persist the estimator channel separately from the peak-to-peak display
    # channel. Preserve the original SI and valid-time SNRs and tier rules.
    metrics["snr_channel_id"] = metrics["unit_id"].astype(str).map(unit_channels_map)
    metrics["snr_peak_sign"] = peak_sign
    metrics["snr_peak_mode"] = peak_mode
    templates = analyzer.get_extension("templates").get_data()
    display_channels = {
        str(uid): int(np.argmax(np.ptp(templates[i], axis=0)))
        for i, uid in enumerate(analyzer.unit_ids)
    }
    metrics = append_valid_time_quality_metrics(
        metrics,
        recording=recording,
        spike_times_s_by_unit=spike_times_s_by_unit,
        extremum_amplitude_by_unit=extremum_amplitude_by_unit,
        extremum_channel_index_by_unit=extremum_channel_index_by_unit,
        bad_intervals=bad_intervals,
        recording_id=resolved_rec_id,
        postprocessing_config=postprocessing_config,
        return_in_uV=bool(
            getattr(analyzer, "return_in_uV", getattr(analyzer, "return_scaled", False))
        ),
        events=events,
        spike_amplitudes_by_unit=spike_amplitudes_by_unit or None,
        pulses=pulses,
        unit_channels=unit_channels_map or None,
        display_channels=display_channels,
    )
    metrics = assign_quality_tiers(metrics, curation_config)
    # Duplicate knobs are named ``duplicate_*`` in BOTH config blocks
    # (``duplicate_template_max_lag_ms`` already lives at the postprocessing
    # level).  Accept either placement so a knob written in the wrong block is
    # honoured instead of silently falling back to its default; the nested
    # ``duplicate_detection`` block wins on conflict.
    duplicate_config = {
        **{
            key: value
            for key, value in postprocessing_config.items()
            if key.startswith("duplicate_") and key != "duplicate_detection"
        },
        **dict(postprocessing_config.get("duplicate_detection", {})),
    }
    # Spatial adjacency of the two main channels is a second reason to EVALUATE
    # a pair (see identify_duplicate_unit_candidates).  The extremum channel
    # per unit is already resolved above; pair it with the probe geometry here
    # so the duplicate screen never has to re-derive templates.
    main_channel_positions_um = _main_channel_positions_um(
        analyzer, extremum_channel_index_by_unit
    )
    duplicate_pairs, duplicate_unit_flags = identify_duplicate_unit_candidates(
        analyzer,
        metrics,
        duplicate_config,
        unit_positions_um=main_channel_positions_um,
        bad_intervals=bad_intervals,
        recording_id=resolved_rec_id,
    )
    metrics = metrics.merge(
        duplicate_unit_flags, on="unit_id", how="left", validate="one_to_one"
    )
    metrics["duplicate_candidate_exclude"] = metrics[
        "duplicate_candidate_exclude"
    ].fillna(False)
    metrics["duplicate_candidate_partner_count"] = metrics[
        "duplicate_candidate_partner_count"
    ].fillna(0).astype(int)
    # A unit whose duplicate status could not be decided is not "clean": the
    # count is carried onto the unit table so an unknown pair stays visible
    # after the pair table is left behind.
    metrics["duplicate_unevaluated_partner_count"] = metrics[
        "duplicate_unevaluated_partner_count"
    ].fillna(0).astype(int)
    analyzer._maxone_duplicate_candidate_pairs = duplicate_pairs
    return metrics, analyzer


def merged_valid_intervals(
    total_duration_s: float,
    bad_intervals: pd.DataFrame | None,
    recording_id: str,
    *,
    channel_ids: tuple[str, ...] | None = None,
    pulses: pd.DataFrame | None = None,
) -> list[tuple[float, float]]:
    """Half-open artifact-free intervals covering [0, total_duration_s)."""
    recording_bad = bad_for_recording(bad_intervals, recording_id, channel_ids=channel_ids)
    pulse_bad = pulse_blank_intervals(pulses, recording_id)
    if not pulse_bad.empty:
        parts = [pulse_bad]
        if not recording_bad.empty:
            parts.append(recording_bad.assign(recording_id=str(recording_id)))
        recording_bad = bad_for_recording(pd.concat(parts, ignore_index=True), recording_id)
    return subtract_bad_intervals(0.0, float(total_duration_s), recording_bad)


def compute_valid_noise_levels(
    recording,
    valid_intervals_s: list[tuple[float, float]],
    *,
    num_chunks: int = 20,
    chunk_duration_s: float = 1.0,
    seed: int = 0,
    return_in_uV: bool = False,
) -> np.ndarray:
    """Per-channel noise as scaled MAD over chunks drawn only from valid time.

    SpikeInterface's ``noise_levels`` samples random chunks across the whole
    recording, so artifact-masked (zeroed) spans deflate the estimate and
    inflate SNR.  This mirrors the same 1.4826 * MAD estimator but constrains
    every chunk to lie entirely inside an artifact-free interval.  Sampling is
    seeded and interval-length weighted.  When no valid span is long enough for
    ``chunk_duration_s`` the chunk length shrinks to the longest valid span; a
    fully masked recording raises loudly.
    """
    fs = float(recording.sampling_frequency)
    n_frames = int(recording.get_num_frames())
    chunk_frames = max(1, int(round(float(chunk_duration_s) * fs)))
    frame_ranges: list[tuple[int, int]] = []
    for start_s, stop_s in valid_intervals_s:
        start = max(0, int(np.ceil(float(start_s) * fs)))
        stop = min(n_frames, int(np.floor(float(stop_s) * fs)))
        if stop > start:
            frame_ranges.append((start, stop))
    if not frame_ranges:
        raise ValueError(
            "no artifact-free time remains: valid-time noise levels cannot be "
            "estimated on a fully masked recording"
        )
    longest = max(stop - start for start, stop in frame_ranges)
    chunk_frames = min(chunk_frames, longest)
    frame_ranges = [
        (start, stop) for start, stop in frame_ranges if stop - start >= chunk_frames
    ]
    lengths = np.asarray(
        [stop - start - chunk_frames + 1 for start, stop in frame_ranges], dtype=float
    )
    rng = np.random.default_rng(int(seed))
    picked_ranges = rng.choice(
        len(frame_ranges), size=max(1, int(num_chunks)), p=lengths / lengths.sum()
    )
    # A 20 x 1 s sample at 20 kHz on 905 channels already occupies 2.7 GiB.
    # Keep one private, channel-major buffer so both median partitions can
    # run in place. Never mutate views into the input recording.
    for i, index in enumerate(picked_ranges):
        start, stop = frame_ranges[int(index)]
        offset = int(rng.integers(0, stop - start - chunk_frames + 1))
        traces = recording.get_traces(
            start_frame=start + offset,
            end_frame=start + offset + chunk_frames,
            return_in_uV=return_in_uV,
        )
        if i == 0:
            data = np.empty((traces.shape[1], len(picked_ranges) * chunk_frames), dtype=float)
        data[:, i * chunk_frames : (i + 1) * chunk_frames] = traces.T
        del traces
    # Partitioning changes sample order within each channel, which leaves
    # its median absolute deviation invariant.
    medians = np.median(data, axis=1, overwrite_input=True)
    data -= medians[:, None]
    np.abs(data, out=data)
    return 1.4826 * np.median(data, axis=1, overwrite_input=True)


def presence_ratio_valid_time(
    spike_times_s: np.ndarray,
    total_duration_s: float,
    valid_intervals_s: list[tuple[float, float]],
    *,
    bin_duration_s: float = 60.0,
    min_valid_bin_fraction: float = 0.5,
) -> float:
    """Presence ratio whose denominator only counts mostly-valid bins.

    Bins with less than ``min_valid_bin_fraction`` of their span inside valid
    (unmasked) time are excluded from the denominator: a unit cannot be present
    in time that was zeroed out.  With no mask this reduces to the plain
    fraction of occupied ``bin_duration_s`` bins.
    """
    total_duration_s = float(total_duration_s)
    if total_duration_s <= 0:
        return float("nan")
    spike_times_s = np.asarray(spike_times_s, dtype=float)
    if bin_duration_s <= 0 or not 0 < min_valid_bin_fraction <= 1:
        raise ValueError("presence needs positive bins and a valid fraction in (0, 1]")
    edges = np.arange(int(np.floor(total_duration_s / bin_duration_s)) + 1) * bin_duration_s
    if len(edges) < 2:
        return float("nan")
    trailing_span = total_duration_s - float(edges[-1])
    if trailing_span >= float(min_valid_bin_fraction) * float(bin_duration_s) - 1e-9:
        edges = np.append(edges, total_duration_s)
    clean_times = spike_times_s[mask_times_to_intervals(spike_times_s, valid_intervals_s)]
    counts, _ = np.histogram(clean_times[clean_times < edges[-1]], bins=edges)
    included = occupied = 0
    for left, right, count in zip(edges[:-1], edges[1:], counts):
        span = right - left
        if span <= 0:
            continue
        valid_overlap = sum(
            max(0.0, min(right, stop) - max(left, start))
            for start, stop in valid_intervals_s
        )
        if valid_overlap < float(min_valid_bin_fraction) * float(bin_duration_s) - 1e-12:
            continue
        included += 1
        if count:
            occupied += 1
    return occupied / included if included else float("nan")


def resolve_curation_reference_intervals(
    events: pd.DataFrame | None,
    total_duration_s: float,
    bad_intervals: pd.DataFrame | None,
    recording_id: str,
    postprocessing_config: dict[str, Any] | None = None,
) -> list[tuple[float, float]] | None:
    """Resolve non-challenge valid intervals when a depolarizing challenge phase exists.

    During depolarizing challenges (e.g. high K+, 4-AP), healthy neurons rapidly
    fire and then enter physiological depolarization block (spike amplitudes
    shrink and firing pauses). Evaluating ``presence_ratio`` and
    ``amplitude_cv_range`` over the challenge phase would falsely reject real
    neurons. Returns ``None`` when no challenge phase or explicit reference
    phase list is active.
    """
    cfg = dict(postprocessing_config or {})
    explicit_ref = [str(p) for p in (cfg.get("curation_reference_phases") or [])]
    explicit_chal = {str(p).lower() for p in (cfg.get("challenge_phases") or [])}
    if events is None or events.empty:
        return None
    ev = events.copy()
    if "recording_id" in ev.columns:
        ev = ev.loc[ev["recording_id"].astype(str) == str(recording_id)].copy()
    if ev.empty:
        return None

    role_col = ev["role"].astype(str).str.lower() if "role" in ev.columns else pd.Series("", index=ev.index)
    phase_col = ev["phase"].astype(str) if "phase" in ev.columns else ev["condition"].astype(str)
    cond_col = ev["condition"].astype(str) if "condition" in ev.columns else phase_col

    if explicit_ref:
        ref_mask = phase_col.isin(explicit_ref) | cond_col.isin(explicit_ref)
        if not ref_mask.any():
            return None
        selected_rows = ev.loc[ref_mask]
    else:
        default_keywords = (
            "challenge_depolarizing",
            "viability_positive_control",
            "high_k",
            "highk",
            "kcl",
            "4-ap",
            "4ap",
        )
        is_challenge = (
            role_col.isin({"challenge_depolarizing", "viability_positive_control"})
            | phase_col.str.lower().isin(explicit_chal)
            | cond_col.str.lower().isin(explicit_chal)
            | phase_col.str.lower().map(lambda s: any(tok in s for tok in default_keywords))
            | cond_col.str.lower().map(lambda s: any(tok in s for tok in default_keywords))
        ) & ~role_col.eq("baseline")
        if not is_challenge.any():
            return None
        selected_rows = ev.loc[~is_challenge]
        if selected_rows.empty:
            return None

    rec_bad = bad_for_recording(bad_intervals, recording_id)
    spans: list[tuple[float, float]] = []
    for row in selected_rows.sort_values("start_s").itertuples(index=False):
        s = float(np.clip(float(row.start_s), 0.0, total_duration_s))
        e = float(np.clip(float(row.stop_s), 0.0, total_duration_s))
        if e > s:
            spans.extend(subtract_bad_intervals(s, e, rec_bad))
    return spans if spans else None


def amplitude_cv_range_in_intervals(
    spike_times_s: np.ndarray,
    spike_amplitudes: np.ndarray,
    intervals_s: list[tuple[float, float]],
    *,
    percentile_low: float = 5.0,
    percentile_high: float = 95.0,
    min_spikes: int = 20,
) -> float:
    """Compute robust amplitude CV range `(p95 - p05) / |median|` inside clean reference spans."""
    times = np.asarray(spike_times_s, dtype=float)
    amps = np.asarray(spike_amplitudes, dtype=float)
    if len(times) != len(amps) or len(times) == 0 or not intervals_s:
        return float("nan")
    keep = mask_times_to_intervals(times, intervals_s) & np.isfinite(amps)
    kept_amps = np.abs(amps[keep])
    if len(kept_amps) < int(min_spikes):
        return float("nan")
    med = float(np.median(kept_amps))
    if med <= 0:
        return float("nan")
    lo, hi = np.percentile(kept_amps, [float(percentile_low), float(percentile_high)])
    # Normalize by 2 * 1.64485 * med to match SpikeInterface's normal-calibrated range CV scale
    return float((hi - lo) / (2.0 * 1.6448536269514722 * med))


def amplitude_cutoff_in_intervals(
    spike_times_s: np.ndarray,
    spike_amplitudes: np.ndarray,
    intervals_s: list[tuple[float, float]],
    *,
    num_histogram_bins: int = 500,
    histogram_smoothing_value: int = 3,
    min_spikes: int = 50,
) -> float:
    """Estimate fraction of missing spikes below detection threshold inside reference spans."""
    from scipy.ndimage import gaussian_filter1d

    times = np.asarray(spike_times_s, dtype=float)
    amps = np.asarray(spike_amplitudes, dtype=float)
    if len(times) != len(amps) or len(times) == 0 or not intervals_s:
        return float("nan")
    keep = mask_times_to_intervals(times, intervals_s) & np.isfinite(amps)
    kept_amps = np.abs(amps[keep])
    if len(kept_amps) < int(min_spikes):
        return float("nan")
    if float(np.ptp(kept_amps)) <= 0.0:
        return 0.0
    n_bins = max(10, min(int(num_histogram_bins), len(kept_amps) // 2))
    h, b = np.histogram(kept_amps, bins=n_bins, density=True)
    pdf = gaussian_filter1d(h.astype(float), float(histogram_smoothing_value))
    support = b[:-1]
    peak_index = int(np.argmax(pdf))
    # Mirror lower edge density against upper tail beyond the distribution mode
    tail = pdf[peak_index:]
    if len(tail) == 0:
        return float("nan")
    G = int(np.argmin(np.abs(tail - pdf[0]))) + peak_index
    bin_size = float(np.mean(np.diff(support))) if len(support) > 1 else 1.0
    fraction_missing = float(np.sum(pdf[G:]) * bin_size)
    return float(min(max(fraction_missing, 0.0), 0.5))


def append_valid_time_quality_metrics(
    metrics: pd.DataFrame,
    *,
    recording,
    spike_times_s_by_unit: dict[str, np.ndarray],
    extremum_amplitude_by_unit: dict[str, float],
    extremum_channel_index_by_unit: dict[str, int],
    bad_intervals: pd.DataFrame | None,
    recording_id: str,
    postprocessing_config: dict[str, Any] | None = None,
    return_in_uV: bool = False,
    events: pd.DataFrame | None = None,
    spike_amplitudes_by_unit: dict[str, np.ndarray] | None = None,
    pulses: pd.DataFrame | None = None,
    unit_channels: Mapping[str, str] | None = None,
    display_channels: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Append valid-time (mask-aware) companion columns to a metrics table.

    New columns (SpikeInterface originals are left untouched):

    - ``total_duration_s`` / ``valid_duration_s`` / ``masked_fraction``:
      per-unit (when channel-scoped masks apply) or per-recording time
      bookkeeping after merging bad-interval and pulse-blank masks.
    - ``isi_violations_ratio_valid_time``: Hill's contamination ratio is
      violations * T / (2 * N**2 * (t_ref - t_min)), linear in the observation
      duration T.  Spikes only occur in valid time (masked spans are zeroed
      before sorting), so replacing T = total_duration_s with valid_duration_s
      rescales the SpikeInterface value by exactly valid/total.
    - ``snr_valid_noise``: the template extremum amplitude on the unit's main
      channel (matching SpikeInterface's ``snr`` numerator) divided by a noise
      MAD estimated only from artifact-free chunks.
    - ``presence_ratio_valid_time``: presence over bins where bins with less
      than half their span valid are excluded from the denominator.

    With ``masked_fraction == 0`` the corrected values equal the originals
    (within sampling tolerance for the noise estimate).
    """
    config = dict(postprocessing_config or {})
    result = metrics.copy()
    fs = float(recording.sampling_frequency)
    total_duration_s = int(recording.get_num_frames()) / fs
    valid_intervals = merged_valid_intervals(
        total_duration_s, bad_intervals, recording_id, pulses=pulses
    )
    valid_duration_s = total_interval_duration(valid_intervals)
    rec_ch_ids = [str(ch) for ch in getattr(recording, "channel_ids", ())]
    resolved_unit_ch: dict[str, str] = {}
    if unit_channels is not None:
        resolved_unit_ch = {str(k): str(v) for k, v in unit_channels.items()}
    elif rec_ch_ids:
        for uid, ch_idx in extremum_channel_index_by_unit.items():
            if ch_idx is not None and 0 <= int(ch_idx) < len(rec_ch_ids):
                resolved_unit_ch[str(uid)] = rec_ch_ids[int(ch_idx)]
    has_local_channel_masks = bool(
        bad_intervals is not None
        and not bad_intervals.empty
        and "channel_id" in bad_intervals.columns
        and bad_intervals["channel_id"].notna().any()
    )
    _unit_iv_cache: dict[str | None, tuple[list[tuple[float, float]], float]] = {}

    def _intervals_for_unit(unit_key: str) -> tuple[list[tuple[float, float]], float]:
        ch_id = resolved_unit_ch.get(unit_key) if has_local_channel_masks else None
        if ch_id not in _unit_iv_cache:
            if ch_id is not None:
                ivs = merged_valid_intervals(
                    total_duration_s,
                    bad_intervals,
                    recording_id,
                    channel_ids=(ch_id,),
                    pulses=pulses,
                )
            else:
                ivs = valid_intervals
            _unit_iv_cache[ch_id] = (ivs, total_interval_duration(ivs))
        return _unit_iv_cache[ch_id]

    result["total_duration_s"] = total_duration_s
    unit_valid_durs: list[float] = []
    unit_valid_ivs_list: list[list[tuple[float, float]]] = []
    for unit in result["unit_id"].astype(str):
        u_ivs, u_dur = _intervals_for_unit(unit)
        unit_valid_ivs_list.append(u_ivs)
        unit_valid_durs.append(u_dur)
    result["valid_duration_s"] = unit_valid_durs
    result["masked_fraction"] = [
        (1.0 - d / total_duration_s if total_duration_s > 0 else np.nan) for d in unit_valid_durs
    ]
    if "isi_violations_ratio" in result:
        raw_isi = pd.to_numeric(result["isi_violations_ratio"], errors="coerce").to_numpy(float)
        scales = np.asarray(
            [(d / total_duration_s if total_duration_s > 0 else np.nan) for d in unit_valid_durs],
            dtype=float,
        )
        result["isi_violations_ratio_valid_time"] = raw_isi * scales
    isi_threshold_s = float(config.get("isi_violations_threshold_ms", 1.5)) / 1000.0
    isi_min_s = max(0.0, float(config.get("isi_violations_min_ms", 0.0)) / 1000.0)
    eff_isi_window_s = max(1e-6, isi_threshold_s - isi_min_s)
    masked_counts = []
    for pos, (index, unit) in enumerate(result["unit_id"].items()):
        u_ivs = unit_valid_ivs_list[pos]
        u_dur = unit_valid_durs[pos]
        times = np.asarray(spike_times_s_by_unit.get(str(unit), []), dtype=float)
        clean = mask_times_to_intervals(times, u_ivs)
        n_masked = int((~clean).sum())
        masked_counts.append(n_masked)
        if n_masked and "isi_violations_ratio" in result:
            # A sorter can emit spikes inside a blanked interval near its edge.
            # Recount ALL spike pairs (i < j) within isi_threshold_s independently
            # in each observable interval, matching Hill et al. (2011) fpRate with
            # censored dead-time subtraction (t_ref - t_min).
            segments = [np.sort(times[(times >= left) & (times < right)]) for left, right in u_ivs]
            count = int(clean.sum())
            violations = 0
            for segment in segments:
                if segment.size >= 2:
                    right_idx = np.searchsorted(segment, segment + isi_threshold_s, side="left")
                    left_idx = (
                        np.searchsorted(segment, segment + isi_min_s, side="right")
                        if isi_min_s > 0.0
                        else np.arange(segment.size) + 1
                    )
                    violations += int(np.sum(np.maximum(0, right_idx - np.maximum(left_idx, np.arange(segment.size) + 1))))
            ratio = (
                violations * u_dur / (2.0 * count**2 * eff_isi_window_s)
                if count and eff_isi_window_s > 0
                else np.nan
            )
            result.at[index, "isi_violations_ratio_valid_time"] = ratio
    result["n_spikes_in_bad_intervals"] = masked_counts
    valid_noise: np.ndarray | None = None
    if valid_duration_s > 0:
        try:
            valid_noise = compute_valid_noise_levels(
                recording,
                valid_intervals,
                num_chunks=int(config.get("valid_noise_num_chunks", 20)),
                chunk_duration_s=float(config.get("valid_noise_chunk_duration_s", 1.0)),
                seed=int(config.get("quality_metric_seed", 0)),
                return_in_uV=return_in_uV,
            )
        except ValueError:
            valid_noise = None
    if valid_noise is not None:

        def unit_snr(unit_id: str) -> float:
            amplitude = extremum_amplitude_by_unit.get(unit_id)
            channel = extremum_channel_index_by_unit.get(unit_id)
            if amplitude is None or channel is None:
                return float("nan")
            noise = float(valid_noise[int(channel)])
            return abs(float(amplitude)) / noise if noise > 0 else float("nan")

        result["snr_valid_noise"] = [
            unit_snr(unit_id) for unit_id in result["unit_id"].astype(str)
        ]
    elif has_local_channel_masks:
        noise_cache: dict[tuple[tuple[float, float], ...], np.ndarray | None] = {}
        snr_vals: list[float] = []
        for pos, unit_id in enumerate(result["unit_id"].astype(str)):
            amplitude = extremum_amplitude_by_unit.get(unit_id)
            channel = extremum_channel_index_by_unit.get(unit_id)
            u_ivs = unit_valid_ivs_list[pos]
            u_dur = unit_valid_durs[pos]
            if amplitude is None or channel is None or u_dur <= 0:
                snr_vals.append(float("nan"))
                continue
            key = tuple(u_ivs)
            if key not in noise_cache:
                try:
                    noise_cache[key] = compute_valid_noise_levels(
                        recording,
                        u_ivs,
                        num_chunks=int(config.get("valid_noise_num_chunks", 20)),
                        chunk_duration_s=float(config.get("valid_noise_chunk_duration_s", 1.0)),
                        seed=int(config.get("quality_metric_seed", 0)),
                        return_in_uV=return_in_uV,
                    )
                except ValueError:
                    noise_cache[key] = None
            cached = noise_cache[key]
            if cached is None:
                snr_vals.append(float("nan"))
                continue
            noise = float(cached[int(channel)])
            snr_vals.append(abs(float(amplitude)) / noise if noise > 0 else float("nan"))
        result["snr_valid_noise"] = snr_vals
    else:
        result["snr_valid_noise"] = np.nan
    if display_channels is not None:
        # Only reuse a denominator when it was sampled on common valid
        # intervals. Never substitute another channel's local noise.
        cols = [display_channels[uid] for uid in result["unit_id"].astype(str)]
        result["ptp_channel_id"] = [rec_ch_ids[col] for col in cols]
        result["ptp_channel_valid_noise"] = [
            float(valid_noise[col]) if valid_noise is not None else np.nan for col in cols
        ]
    bin_duration_s = float(config.get("presence_ratio_bin_duration_s", 60.0))
    result["presence_ratio_valid_time"] = [
        presence_ratio_valid_time(
            spike_times_s_by_unit.get(unit_id, np.empty(0)),
            total_duration_s,
            unit_valid_ivs_list[pos],
            bin_duration_s=bin_duration_s,
        )
        for pos, unit_id in enumerate(result["unit_id"].astype(str))
    ]
    ref_intervals = resolve_curation_reference_intervals(
        events,
        total_duration_s=total_duration_s,
        bad_intervals=bad_intervals,
        recording_id=recording_id,
        postprocessing_config=config,
    )
    if ref_intervals is not None and len(ref_intervals) > 0:
        ref_start = min(start for start, _ in ref_intervals)
        ref_stop = max(stop for _, stop in ref_intervals)
        shifted_ref_intervals = [(start - ref_start, stop - ref_start) for start, stop in ref_intervals]
        ref_span_s = max(0.0, ref_stop - ref_start)
        ref_valid_dur = total_interval_duration(ref_intervals)
        result["curation_reference_duration_s"] = ref_valid_dur
        result["presence_ratio_reference_span"] = [
            presence_ratio_valid_time(
                spike_times_s_by_unit.get(unit_id, np.empty(0)) - ref_start,
                ref_span_s,
                shifted_ref_intervals,
                bin_duration_s=min(bin_duration_s, max(5.0, ref_valid_dur)),
            )
            for unit_id in result["unit_id"].astype(str)
        ]
        if spike_amplitudes_by_unit:
            result["amplitude_cv_range_reference_span"] = [
                amplitude_cv_range_in_intervals(
                    spike_times_s_by_unit.get(unit_id, np.empty(0)),
                    spike_amplitudes_by_unit.get(unit_id, np.empty(0)),
                    ref_intervals,
                    min_spikes=int(config.get("reference_amplitude_cv_min_spikes", 20)),
                )
                for unit_id in result["unit_id"].astype(str)
            ]
            result["amplitude_cutoff_reference_span"] = [
                amplitude_cutoff_in_intervals(
                    spike_times_s_by_unit.get(unit_id, np.empty(0)),
                    spike_amplitudes_by_unit.get(unit_id, np.empty(0)),
                    ref_intervals,
                    min_spikes=int(config.get("reference_amplitude_cutoff_min_spikes", 50)),
                )
                for unit_id in result["unit_id"].astype(str)
            ]
    return result


def _coincidence_fractions(
    first: np.ndarray, second: np.ndarray, tolerance_frames: int
) -> tuple[float, float, int]:
    """Count one-to-one near-coincident spikes without a dense time matrix.

    The two-pointer merge is exact but runs in Python, and the evaluation
    universe now also contains spatially adjacent pairs (many more pairs than
    the old similarity-only prefilter).  Materializing the frames as Python
    ints first avoids a NumPy scalar box on every step, which is the whole
    per-iteration cost here.
    """
    first_list = np.asarray(first, dtype=np.int64).tolist()
    second_list = np.asarray(second, dtype=np.int64).tolist()
    tolerance = int(tolerance_frames)
    i = j = matches = 0
    n_first = len(first_list)
    n_second = len(second_list)
    while i < n_first and j < n_second:
        delta = first_list[i] - second_list[j]
        if -tolerance <= delta <= tolerance:
            matches += 1
            i += 1
            j += 1
        elif delta < 0:
            i += 1
        else:
            j += 1
    return (
        matches / n_first if n_first else 0.0,
        matches / n_second if n_second else 0.0,
        matches,
    )


# Explicit pair-status vocabulary.  A pair that could not be evaluated is
# UNKNOWN, not "not a duplicate": absence of evidence is not evidence of
# absence.  Such rows stay in the audit table carrying the reason they could
# not be decided, and can never hold ``duplicate_candidate == True``.
PAIR_STATUS_EVALUATED = "evaluated"
PAIR_STATUS_INSUFFICIENT_OVERLAP = "insufficient_overlap_exposure"
PAIR_STATUS_INSUFFICIENT_SPIKES = "insufficient_spikes_in_overlap"

# Why a pair entered the evaluation universe at all (template similarity is
# still REQUIRED for the final duplicate call; adjacency only buys evaluation).
PAIR_REASON_TEMPLATE = "template_similarity"
PAIR_REASON_SPATIAL = "spatial_adjacency"
PAIR_REASON_BOTH = "both"

# What the shared-exposure denominator actually measured, recorded per row so a
# reader never has to guess whether the artifact mask was available.
SHARED_EXPOSURE_MASKED = "spike_span_intersection_minus_bad_intervals"
SHARED_EXPOSURE_UNMASKED = "spike_span_intersection_no_mask_available"


def _main_channel_positions_um(
    analyzer, extremum_channel_index_by_unit: dict[str, int]
) -> dict[str, tuple[float, float]]:
    """Map each unit onto the (x, y) position of its extremum channel.

    Returns an empty mapping when the recording carries no probe geometry: the
    neighbour criterion is an optional WIDENING of the evaluation universe, so
    a missing probe must degrade the duplicate screen to similarity-only (and
    say so in ``pair_geometry_source``) rather than abort a postprocessing run
    that already cost hours of waveform extraction.
    """
    try:
        channel_locations = np.asarray(analyzer.get_channel_locations(), dtype=float)
    except (AttributeError, ValueError, TypeError):
        return {}
    if channel_locations.ndim != 2 or channel_locations.shape[1] < 2:
        return {}
    positions: dict[str, tuple[float, float]] = {}
    for unit_id, channel_index in extremum_channel_index_by_unit.items():
        index = int(channel_index)
        if 0 <= index < len(channel_locations):
            positions[str(unit_id)] = (
                float(channel_locations[index, 0]),
                float(channel_locations[index, 1]),
            )
    return positions


def _resolve_unit_positions_um(
    analyzer, unit_positions_um: dict[str, tuple[float, float]] | None
) -> tuple[dict[str, tuple[float, float]], str]:
    """Best available per-unit position, plus the audit label for its source."""
    if unit_positions_um:
        positions = {
            str(unit_id): (float(position[0]), float(position[1]))
            for unit_id, position in unit_positions_um.items()
            if position is not None and len(position) >= 2
        }
        if positions:
            return positions, "main_channel_locations"
    # Fallback: the analyzer's own unit_locations (center of mass) is a
    # coarser but still physical position, and analyze_sorting always computes
    # it.  It is labelled distinctly because it is NOT the main-channel site.
    try:
        extension = analyzer.get_extension("unit_locations")
        data = None if extension is None else np.asarray(extension.get_data(), dtype=float)
    except (AttributeError, ValueError, TypeError):
        data = None
    unit_ids = [str(unit_id) for unit_id in analyzer.unit_ids]
    if (
        data is not None
        and data.ndim == 2
        and data.shape[0] == len(unit_ids)
        and data.shape[1] >= 2
    ):
        return (
            {
                unit_id: (float(row[0]), float(row[1]))
                for unit_id, row in zip(unit_ids, data)
            },
            "unit_locations_extension",
        )
    return {}, "unavailable"


def _pairwise_distances_um(
    unit_ids: list[str], positions: dict[str, tuple[float, float]]
) -> np.ndarray:
    """Symmetric distance matrix; NaN wherever a position is unknown."""
    coordinates = np.full((len(unit_ids), 2), np.nan, dtype=float)
    for index, unit_id in enumerate(unit_ids):
        position = positions.get(unit_id)
        if position is not None:
            coordinates[index] = (float(position[0]), float(position[1]))
    delta_x = coordinates[:, 0][:, None] - coordinates[:, 0][None, :]
    delta_y = coordinates[:, 1][:, None] - coordinates[:, 1][None, :]
    return np.sqrt(delta_x**2 + delta_y**2)


def _observation_window_s(spike_frames: np.ndarray, fs: float) -> tuple[float, float] | None:
    """The span a unit was actually observed over: first spike to last spike.

    A sorted unit carries no explicit "on" interval, so its own spike train is
    the only per-unit evidence of when it was being observed.  A unit with no
    spikes has no observation window at all.
    """
    if len(spike_frames) == 0:
        return None
    return (float(spike_frames[0]) / fs, float(spike_frames[-1]) / fs)


def _intersect_windows(
    window_a: tuple[float, float] | None, window_b: tuple[float, float] | None
) -> tuple[float, float] | None:
    if window_a is None or window_b is None:
        return None
    start = max(window_a[0], window_b[0])
    stop = min(window_a[1], window_b[1])
    return (start, stop) if stop > start else None


def _count_spikes_in_intervals(
    spike_frames: np.ndarray, intervals_s: list[tuple[float, float]], fs: float
) -> int:
    total = 0
    for start_s, stop_s in intervals_s:
        left = int(np.searchsorted(spike_frames, start_s * fs, side="left"))
        right = int(np.searchsorted(spike_frames, stop_s * fs, side="right"))
        total += max(0, right - left)
    return total


def _filter_spikes_in_intervals(
    spike_frames: np.ndarray, intervals_s: list[tuple[float, float]], fs: float
) -> np.ndarray:
    """Select spikes within `intervals_s` using endpoint-inclusive bounds matching `_count_spikes_in_intervals`."""
    if len(spike_frames) == 0 or not intervals_s:
        return np.empty(0, dtype=np.int64)
    chunks: list[np.ndarray] = []
    for start_s, stop_s in intervals_s:
        left = int(np.searchsorted(spike_frames, start_s * fs, side="left"))
        right = int(np.searchsorted(spike_frames, stop_s * fs, side="right"))
        if right > left:
            chunks.append(spike_frames[left:right])
    if not chunks:
        return np.empty(0, dtype=np.int64)
    if len(chunks) == 1:
        return chunks[0]
    return np.unique(np.concatenate(chunks))


def identify_duplicate_unit_candidates(
    analyzer,
    quality_metrics: pd.DataFrame,
    config: dict[str, Any],
    *,
    unit_positions_um: dict[str, tuple[float, float]] | None = None,
    bad_intervals: pd.DataFrame | None = None,
    recording_id: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flag likely duplicate sorter units using template and spike-time overlap.

    This is an auditable sensitivity flag, not an irreversible automatic merge.
    The lower-quality member is recommended for exclusion only when both the
    template and coincidence thresholds are met.

    WHICH PAIRS ARE EVALUATED.  Template similarity used to be a hard
    prefilter: coincidence was never even computed below
    ``template_similarity_min``.  On a 17.5 um-pitch HD-MEA a drifting or
    over-split unit routinely falls below a 0.95 cosine while still being the
    same neuron, so the evaluation universe is now "template-similar OR main
    channels within ``duplicate_neighbor_radius_um``".  ``pair_evaluation_reason``
    records which criterion pulled the pair in (``template_similarity``,
    ``spatial_adjacency``, ``both``).  Template similarity remains a REQUIRED
    condition for the final duplicate CALL, so the criterion itself is
    unchanged — adjacency only buys a pair a row in the audit table, which is
    the point: the table should show what was considered, not only what was
    already similar.  With no probe geometry reachable the universe degrades to
    similarity-only and every row says ``pair_geometry_source == "unavailable"``.

    EXPOSURE AND SPIKE-COUNT GATES.  A handful of coincidences between two
    units that were barely observed together is not evidence of duplication.
    Both gates are computed on the INTERSECTION of the two units' observation
    time — each unit's first-to-last spike span, intersected pairwise, minus
    the bad-interval mask when the caller supplies one (``shared_exposure_s``,
    with ``shared_exposure_definition`` naming exactly what was measured).  A
    pair below ``duplicate_min_overlap_s`` or whose smaller in-overlap spike
    count is below ``duplicate_min_pair_spikes`` is UNKNOWN, not clean: it is
    reported with ``pair_status`` of ``insufficient_overlap_exposure`` /
    ``insufficient_spikes_in_overlap``, its coincidence columns stay NaN rather
    than a misleading zero, and it can never be marked
    ``duplicate_candidate``.  Only ``evaluated`` pairs can drive an exclusion.

    The coincidence decision compares ``coincidence_fraction_min`` against the
    coincidence fraction of the SMALLER spike train (the larger of the two
    directional fractions, reported as ``coincidence_fraction_smaller_train``).
    A contained duplicate — e.g. a 350-spike unit whose spikes all coincide
    with events of a 1000-spike unit — is thereby flagged even though the
    larger train's fraction stays low.  Both directional fractions remain in
    the pair table for auditability.  The fractions are deliberately still computed over the FULL
    spike trains: the gates decide whether a pair may be judged at all, they do
    not redefine the coincidence statistic.

    The per-pair ``recommended_keep/exclude`` columns are pairwise statements
    only.  The FINAL exclusion set is resolved greedily over the whole
    duplicate-pair graph: the best-scored unit still involved in an unresolved
    pair is kept and its partners are excluded; excluding a unit resolves every
    pair it participates in.  A transitive chain A~B~C (with A best) therefore
    excludes only B instead of the pairwise union {B, C}.  The resolved set is
    reported as ``duplicate_candidate_exclude`` (with the greedy step recorded
    in ``duplicate_resolution_order``), and each duplicate pair carries the
    resolving member(s) in ``final_excluded_unit_id``.
    """
    columns = [
        "unit_id_a",
        "unit_id_b",
        "template_similarity",
        "pair_distance_um",
        "pair_geometry_source",
        "pair_evaluation_reason",
        "pair_status",
        "shared_exposure_s",
        "shared_exposure_definition",
        "n_spikes_in_overlap_a",
        "n_spikes_in_overlap_b",
        "coincidence_fraction_a",
        "coincidence_fraction_b",
        "coincidence_fraction_smaller_train",
        "coincidence_fraction_in_overlap",
        "n_coincident_spikes",
        "n_coincident_spikes_in_overlap",
        "duplicate_candidate",
        "split_drift_candidate",
        "recommended_keep_unit_id",
        "recommended_exclude_unit_id",
        "final_excluded_unit_id",
    ]
    unit_ids = [str(unit_id) for unit_id in analyzer.unit_ids]
    empty_flags = pd.DataFrame(
        {
            "unit_id": pd.Series(unit_ids, dtype="object"),
            "duplicate_candidate_exclude": pd.Series([False] * len(unit_ids), dtype=bool),
            "duplicate_candidate_partner_count": pd.Series([0] * len(unit_ids), dtype="int64"),
            "duplicate_unevaluated_partner_count": pd.Series([0] * len(unit_ids), dtype="int64"),
            "split_drift_partner_count": pd.Series([0] * len(unit_ids), dtype="int64"),
            "duplicate_resolution_order": pd.Series(
                [pd.NA] * len(unit_ids), dtype="Int64"
            ),
        }
    )
    if not bool(config.get("enabled", True)):
        return pd.DataFrame(columns=columns), empty_flags
    extension = analyzer.get_extension("template_similarity")
    if extension is None:
        return pd.DataFrame(columns=columns), empty_flags

    similarity = np.asarray(extension.get_data(), dtype=float)
    if similarity.shape != (len(unit_ids), len(unit_ids)):
        raise ValueError(
            "template_similarity/unit mismatch: duplicate screening cannot be "
            f"aligned ({similarity.shape} similarity matrix vs "
            f"{len(unit_ids)} units)"
        )
    similarity_threshold = float(config.get("template_similarity_min", 0.95))
    coincidence_threshold = float(config.get("coincidence_fraction_min", 0.50))
    high_coinc_sim_min = float(config.get("high_coincidence_similarity_min", 0.80))
    high_coinc_frac_min = float(config.get("high_coincidence_fraction_min", 0.80))
    split_drift_distance_um = float(config.get("split_drift_distance_um", 35.0))
    split_drift_sim_min = float(config.get("split_drift_similarity_min", 0.90))
    # Reference-pipeline-style exposure gates.  Defaults are deliberately
    # conservative: one minute of shared observation and 50 spikes each is the
    # least on which a coincidence fraction means anything.
    min_overlap_s = float(config.get("duplicate_min_overlap_s", 60.0))
    min_pair_spikes = int(config.get("duplicate_min_pair_spikes", 50))
    # 50 um on a 17.5 um pitch reaches the immediate electrode neighbourhood,
    # which is where one neuron's footprint gets split across sites.  Setting
    # this to 0 restores the old similarity-only evaluation universe.
    neighbor_radius_um = float(config.get("duplicate_neighbor_radius_um", 50.0))
    fs = float(analyzer.sampling_frequency)
    tolerance_frames = max(
        1,
        int(round(float(config.get("coincidence_tolerance_ms", 0.2)) * fs / 1000.0)),
    )
    if bad_intervals is not None and recording_id is None:
        raise ValueError(
            "recording_id is required when bad_intervals are supplied: the "
            "shared-exposure gate would otherwise silently score a masked "
            "recording as fully observed"
        )
    recording_bad = (
        bad_for_recording(bad_intervals, str(recording_id))
        if bad_intervals is not None
        else None
    )
    shared_exposure_definition = (
        SHARED_EXPOSURE_MASKED if bad_intervals is not None else SHARED_EXPOSURE_UNMASKED
    )
    metrics = quality_metrics.set_index("unit_id")

    def _finite(value: object, default: float) -> float:
        """NaN-safe scalar: a NaN SNR must sort as worst, not poison the tuple.

        Tuple comparison through NaN is order dependent (every NaN comparison
        is False), which silently made keep/exclude depend on unit order
        instead of quality.
        """
        try:
            number = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return default
        return number if not np.isnan(number) else default

    def unit_score(unit_id: str) -> tuple[float, float, float]:
        row = metrics.loc[unit_id]
        tier_score = {
            "SUA_strict": 2.0,
            "SUA_lenient": 1.0,
            "multi_unit_or_noise": 0.0,
        }.get(str(row.get("quality_tier", "")), 0.0)
        snr_valid = _finite(row.get("snr_valid_noise", np.nan), np.nan)
        snr_score = snr_valid if np.isfinite(snr_valid) else _finite(row.get("snr", -np.inf), -np.inf)
        return (
            tier_score,
            snr_score,
            _finite(row.get("num_spikes", 0.0), 0.0),
        )

    rows: list[dict[str, Any]] = []
    partner_counts = {unit_id: 0 for unit_id in unit_ids}
    unevaluated_counts = {unit_id: 0 for unit_id in unit_ids}
    split_drift_counts = {unit_id: 0 for unit_id in unit_ids}
    duplicate_pairs_set: list[tuple[str, str]] = []

    # The evaluation universe: template-similar (or moderate-similarity candidate
    # for high-coincidence axonal splits) OR spatially adjacent.
    similar_mask = np.triu(similarity >= similarity_threshold, k=1)
    high_coinc_sim_mask = np.triu(similarity >= high_coinc_sim_min, k=1)
    positions, geometry_source = _resolve_unit_positions_um(analyzer, unit_positions_um)
    adjacent_mask = np.zeros_like(similar_mask, dtype=bool)
    distances_um: np.ndarray | None = None
    if positions and neighbor_radius_um > 0:
        distances_um = _pairwise_distances_um(unit_ids, positions)
        # NaN distances (unknown position) compare False, i.e. "not adjacent".
        with np.errstate(invalid="ignore"):
            adjacent_mask = np.triu(distances_um <= neighbor_radius_um, k=1)
    candidate_indices = np.argwhere(similar_mask | high_coinc_sim_mask | adjacent_mask)

    # Spike trains are now fetched for many more pairs than under the old
    # similarity-only prefilter, and a unit shows up in every one of its
    # neighbour pairs; fetch each train from the sorting at most once.
    train_cache: dict[int, np.ndarray] = {}

    def spike_frames(index: int) -> np.ndarray:
        if index not in train_cache:
            train_cache[index] = np.asarray(
                analyzer.sorting.get_unit_spike_train(analyzer.unit_ids[index]),
                dtype=np.int64,
            )
        return train_cache[index]

    window_cache: dict[int, tuple[float, float] | None] = {}

    def observation_window(index: int) -> tuple[float, float] | None:
        if index not in window_cache:
            window_cache[index] = _observation_window_s(spike_frames(index), fs)
        return window_cache[index]

    for index_a, index_b in candidate_indices:
        index_a = int(index_a)
        index_b = int(index_b)
        unit_a = unit_ids[index_a]
        unit_b = unit_ids[index_b]
        is_similar = bool(similar_mask[index_a, index_b])
        is_adjacent = bool(adjacent_mask[index_a, index_b])
        evaluation_reason = (
            PAIR_REASON_BOTH
            if is_similar and is_adjacent
            else (
                PAIR_REASON_TEMPLATE
                if is_similar
                else (PAIR_REASON_SPATIAL if is_adjacent else PAIR_REASON_TEMPLATE)
            )
        )
        spikes_a = spike_frames(index_a)
        spikes_b = spike_frames(index_b)
        shared_window = _intersect_windows(
            observation_window(index_a), observation_window(index_b)
        )
        shared_intervals = (
            subtract_bad_intervals(shared_window[0], shared_window[1], recording_bad)
            if shared_window is not None
            else []
        )
        shared_exposure_s = total_interval_duration(shared_intervals)
        n_overlap_a = _count_spikes_in_intervals(spikes_a, shared_intervals, fs)
        n_overlap_b = _count_spikes_in_intervals(spikes_b, shared_intervals, fs)
        if shared_exposure_s < min_overlap_s:
            pair_status = PAIR_STATUS_INSUFFICIENT_OVERLAP
        elif min(n_overlap_a, n_overlap_b) < min_pair_spikes:
            pair_status = PAIR_STATUS_INSUFFICIENT_SPIKES
        else:
            pair_status = PAIR_STATUS_EVALUATED

        # Un-evaluated pairs keep NaN coincidence columns on purpose: a zero
        # would read as "measured, and they never fire together".
        fraction_a = fraction_b = np.nan
        smaller_train_fraction = np.nan
        overlap_smaller_fraction = np.nan
        n_matches: Any = pd.NA
        overlap_matches: Any = pd.NA
        duplicate = False
        if pair_status == PAIR_STATUS_EVALUATED:
            # Full-train directional coincidence statistics remain intact for auditability
            # (e.g. contained duplicates), while overlap-restricted coincidence catches
            # drifting / partial-overlap split units whose spikes coincide inside shared time.
            fraction_a, fraction_b, n_matches = _coincidence_fractions(
                spikes_a, spikes_b, tolerance_frames
            )
            smaller_train_fraction = max(fraction_a, fraction_b)
            overlap_a = _filter_spikes_in_intervals(spikes_a, shared_intervals, fs)
            overlap_b = _filter_spikes_in_intervals(spikes_b, shared_intervals, fs)
            ov_frac_a, ov_frac_b, overlap_matches = _coincidence_fractions(
                overlap_a, overlap_b, tolerance_frames
            )
            overlap_smaller_fraction = max(ov_frac_a, ov_frac_b)
            # Primary duplicate gate: high template similarity (>=0.95) with >=50%
            # spike coincidence. Secondary axonal/drifted split gate: strong spike
            # coincidence (>=80%) paired with solid waveform similarity (>=0.80),
            # even when soma/axon footprint distance exceeds neighbor_radius_um.
            max_coinc = max(smaller_train_fraction, overlap_smaller_fraction)
            sim_val = float(similarity[index_a, index_b])
            duplicate = bool(
                (is_similar and max_coinc >= coincidence_threshold)
                or (sim_val >= high_coinc_sim_min and max_coinc >= high_coinc_frac_min)
            )
        else:
            unevaluated_counts[unit_a] += 1
            unevaluated_counts[unit_b] += 1
        dist_val = float(distances_um[index_a, index_b]) if distances_um is not None else np.nan
        split_drift_cand = bool(
            shared_exposure_s < min_overlap_s
            and float(similarity[index_a, index_b]) >= split_drift_sim_min
            and np.isfinite(dist_val)
            and dist_val <= split_drift_distance_um
        )
        if split_drift_cand:
            split_drift_counts[unit_a] += 1
            split_drift_counts[unit_b] += 1
        keep = exclude = pd.NA
        if duplicate:
            partner_counts[unit_a] += 1
            partner_counts[unit_b] += 1
            duplicate_pairs_set.append((unit_a, unit_b))
            keep, exclude = (
                (unit_a, unit_b)
                if unit_score(unit_a) >= unit_score(unit_b)
                else (unit_b, unit_a)
            )
        rows.append(
            {
                "unit_id_a": unit_a,
                "unit_id_b": unit_b,
                "template_similarity": float(similarity[index_a, index_b]),
                "pair_distance_um": (
                    float(distances_um[index_a, index_b])
                    if distances_um is not None
                    else np.nan
                ),
                "pair_geometry_source": geometry_source,
                "pair_evaluation_reason": evaluation_reason,
                "pair_status": pair_status,
                "shared_exposure_s": shared_exposure_s,
                "shared_exposure_definition": shared_exposure_definition,
                "n_spikes_in_overlap_a": n_overlap_a,
                "n_spikes_in_overlap_b": n_overlap_b,
                "coincidence_fraction_a": fraction_a,
                "coincidence_fraction_b": fraction_b,
                "coincidence_fraction_smaller_train": smaller_train_fraction,
                "coincidence_fraction_in_overlap": overlap_smaller_fraction,
                "n_coincident_spikes": n_matches,
                "n_coincident_spikes_in_overlap": overlap_matches,
                "duplicate_candidate": duplicate,
                "split_drift_candidate": split_drift_cand,
                "recommended_keep_unit_id": keep,
                "recommended_exclude_unit_id": exclude,
                "final_excluded_unit_id": pd.NA,
            }
        )
    # Greedy resolution over the duplicate-pair graph.  Per-pair
    # recommendations over-exclude transitive chains (A~B, B~C would drop both
    # B and C although removing B alone resolves every pair) and can flag a
    # unit as keep in one row and exclude in another.  Repeatedly keep the
    # best-scored unit still involved in an unresolved pair and exclude its
    # partners; a pair is resolved as soon as one member is excluded.
    # ``duplicate_pairs_set`` only ever receives evaluated pairs (``duplicate``
    # is forced False for every other status), so an unknown pair can never
    # exclude a unit.
    exclusion_order: dict[str, int] = {}
    unresolved = list(duplicate_pairs_set)
    while unresolved:
        involved = {unit for pair in unresolved for unit in pair}
        best = max(involved, key=lambda unit: (unit_score(unit), str(unit)))
        partners = sorted(
            {
                (b if a == best else a)
                for a, b in unresolved
                if best in (a, b)
            },
            key=lambda unit: (unit_score(unit), str(unit)),
        )
        for unit in partners:
            exclusion_order[unit] = len(exclusion_order) + 1
        removed = set(partners)
        unresolved = [
            pair for pair in unresolved if not (set(pair) & removed)
        ]
    pairs = pd.DataFrame(rows, columns=columns)
    if len(pairs):
        # Nullable integer: an un-evaluated pair has NO coincidence count, and
        # a float NaN column would quietly turn counts into floats downstream.
        pairs["n_coincident_spikes"] = pd.array(
            pairs["n_coincident_spikes"], dtype="Int64"
        )
        pairs["n_coincident_spikes_in_overlap"] = pd.array(
            pairs["n_coincident_spikes_in_overlap"], dtype="Int64"
        )
        pairs["final_excluded_unit_id"] = [
            (
                ";".join(
                    unit
                    for unit in (row.unit_id_a, row.unit_id_b)
                    if unit in exclusion_order
                )
                or pd.NA
            )
            if bool(row.duplicate_candidate)
            else pd.NA
            for row in pairs.itertuples(index=False)
        ]
    flags = pd.DataFrame(
        {
            "unit_id": pd.Series(unit_ids, dtype="object"),
            "duplicate_candidate_exclude": [
                unit_id in exclusion_order for unit_id in unit_ids
            ],
            "duplicate_candidate_partner_count": [
                partner_counts[unit_id] for unit_id in unit_ids
            ],
            # Pairs this unit took part in that could NOT be decided.  A high
            # count means "duplicate status unknown", which is a different
            # statement from the zero-partner "screened and clean".
            "duplicate_unevaluated_partner_count": [
                unevaluated_counts[unit_id] for unit_id in unit_ids
            ],
            "split_drift_partner_count": [
                split_drift_counts[unit_id] for unit_id in unit_ids
            ],
            "duplicate_resolution_order": pd.array(
                [exclusion_order.get(unit_id) for unit_id in unit_ids],
                dtype="Int64",
            ),
        }
    )
    return pairs, flags
