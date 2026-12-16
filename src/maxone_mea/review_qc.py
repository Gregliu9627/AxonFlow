"""Diagnostic evidence only. Nothing here assigns a tier or a manual decision."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from .postprocessing import compute_valid_noise_levels, merged_valid_intervals


def intersect(a, b):
    """Intersection of sorted, disjoint half-open valid windows."""
    i = j = 0
    result = []
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo < hi:
            result.append((lo, hi))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return result


def inside(frames, intervals, fs, before=0, after=1):
    """Only keep complete [sample-before, sample+after) windows in one valid span."""
    if not intervals:
        return np.zeros(len(frames), dtype=bool)
    lo, hi = np.ceil(np.asarray(intervals).T * fs - 1e-7).astype(np.int64)
    i = np.searchsorted(lo, frames - before, side="right") - 1
    return (i >= 0) & (frames + after <= hi[i])


def nearest_delta(frames, peer, radius):
    """Signed nearest lag, truncated to a window already checked for gaps."""
    out = np.full(len(frames), radius + 1, dtype=np.int64)
    if len(peer):
        j = np.searchsorted(peer, frames)
        left = peer[np.maximum(0, j - 1)] - frames
        right = peer[np.minimum(j, len(peer) - 1)] - frames
        diff = np.where(abs(left) < abs(right), left, right)
        ok = abs(diff) <= radius
        out[ok] = diff[ok]
    return out


def thin(n, limit):
    return np.linspace(0, n - 1, min(n, limit), dtype=int)


def vector(x):
    return np.round(np.asarray(x, dtype=float), 3).tolist()


def timing_peak(frames, peer, fs, iv, radius, half):
    """Screen with at most 4096 events. Pick the central lag on a tied plateau."""
    centers = frames[thin(len(frames), 4096)]
    centers = centers[inside(centers, iv, fs, radius, radius + 1)]
    if not len(centers) or not len(peer):
        return None
    lag = nearest_delta(centers, peer, radius)
    hist = np.bincount(lag + radius, minlength=2 * radius + 2)[: 2 * radius + 1]
    counts = np.convolve(hist, np.ones(2 * half + 1, dtype=int), mode="valid")
    if not counts.max():
        return None
    possible = np.flatnonzero(counts == counts.max()) + half
    # Among windows with the same count, prefer a center with more events.
    pos = min(possible, key=lambda k: (-int(hist[k]), abs(k - radius)))
    return float(counts.max() / len(centers)), int(counts.max()), int(pos - radius)


def timing_detail(target, peer, fs, iv, radius, half, lag, samples, waves):
    """Directional hits, local time-shift controls and a matched waveform contrast."""
    usable = target[inside(target, iv, fs, radius, radius + 1)]
    hits = int(np.count_nonzero(abs(nearest_delta(usable, peer, radius) - lag) <= half))
    inverse = peer[inside(peer, iv, fs, radius, radius + 1)]
    back = int(np.count_nonzero(abs(nearest_delta(inverse, target, radius) + lag) <= half))
    # Compare proportions, since the number of eligible centers can differ
    # between shifted samples at boundaries. Never shift across a mask.
    refs = usable[thin(len(usable), 4096)]
    controls = []
    for ms in (-50, -40, -30, -20, -10, -5, 5, 10, 20, 30, 40, 50):
        shift = round(ms * fs / 1000)
        keep = inside(refs, iv, fs, radius + max(0, -shift), radius + 1 + max(0, shift))
        if keep.any():
            diff = nearest_delta(refs[keep] + shift, peer, radius)
            controls.append(float(np.mean(abs(diff - lag) <= half)))
    result = dict(
        lag_ms=round(lag * 1000 / fs, 4),
        tolerance_ms=round(half * 1000 / fs, 4),
        hits=hits,
        n=len(usable),
        reverse_hits=back,
        reverse_n=len(inverse),
        control=round(float(np.median(controls)), 5) if controls else None,
    )
    if samples is not None:
        ok = inside(samples, iv, fs, radius, radius + 1)
        match = abs(nearest_delta(samples, peer, radius) - lag) <= half
        for tag, group in (("hit", ok & match), ("rest", ok & ~match)):
            result[tag + "_n"] = int(group.sum())
            if group.any():
                result[tag] = vector(waves[group].mean(axis=0, dtype=float))
    return result


def shape_evidence(y, before, fs, config):
    """No polarity flips. Amplitude ratios describe the visible signed waveform."""
    idx = int(np.argmin(y))
    depth = -float(y[idx])
    offset = (idx - before) * 1000 / fs
    post = float(np.max(y[idx:])) / depth if depth > 0 else None
    return dict(
        trough_ms=round(offset, 4),
        trough_offset=abs(offset) > float(config.get("offset_warn_ms", 0.25)),
        edge=idx in (0, len(y) - 1),
        post_ratio=round(post, 4) if post is not None else None,
        positive_dominant=float(y.max()) > depth,
    )


def snippet_evidence(w, limit):
    if not len(w):
        return {}
    avg = w.mean(axis=0, dtype=float)
    valley = int(np.argmin(avg))
    return dict(
        examples=vector(w[thin(len(w), limit)]),
        median=vector(np.median(w, axis=0)),
        sample_mean=vector(avg),
        sampled_n=len(w),
        negative_fraction=round(float(np.mean(w[:, valley] < 0)), 4),
        ptp_quantiles=vector(np.percentile(np.ptp(w, axis=1), [10, 50, 90])),
    )


def native_recording(folder, analyzer):
    """Only show verified, centered pre-AP samples from this recording's native input."""
    if folder is None or analyzer is None:
        return None
    path, metadata = folder / "recording.dat", folder / "recording_metadata.json"
    if not (path.is_file() and metadata.is_file()):
        return None
    from .sorting import load_prepared_binary

    raw, meta = load_prepared_binary(path, metadata)
    if meta.get("signal_preprocessing") != "centered_masked_then_sorter_native":
        return None
    if (
        raw.get_num_frames() != analyzer.get_num_samples()
        or float(raw.sampling_frequency) != float(analyzer.sampling_frequency)
        or not np.array_equal(raw.channel_ids.astype(str), analyzer.channel_ids.astype(str))
        or not np.allclose(raw.get_channel_locations(), analyzer.get_channel_locations())
    ):
        raise ValueError(f"{folder}: pre-AP channel geometry or timebase differs from analyzer")
    if analyzer.return_in_uV and not raw.has_scaleable_traces():
        return None
    return raw


def native_evidence(raw, col, samples, waves, before, scaled, limit):
    if raw is None or samples is None or not len(samples) or limit == 0:
        return {}
    # A common subset and the same time axis for the two means. No alignment,
    # rescaling or filtering of the original signal. Remove only a constant.
    take = thin(len(samples), limit)
    x = np.stack(
        [
            raw.get_traces(
                start_frame=int(t) - before,
                end_frame=int(t) - before + waves.shape[1],
                channel_ids=[raw.channel_ids[col]],
                return_in_uV=scaled,
            )[:, 0]
            for t in samples[take]
        ]
    ).astype(float)
    if not np.isfinite(x).all():
        return {}
    m = x.mean(axis=0)
    m -= np.mean(m[: max(1, before // 2)])
    return dict(native=vector(m), processed=vector(waves[take].mean(axis=0, dtype=float)), native_n=len(take))


def display_noise(analyzer, units, extrema, duration, bad, rec, pulses, config):
    """Recover the original common valid-noise estimator for legacy exports."""
    needed = set()
    for row in units.itertuples():
        if str(row.main_channel_id) == extrema[str(row.unit_id)]:
            continue
        if pd.notna(getattr(row, "snr_valid_noise", None)) and not hasattr(row, "ptp_channel_valid_noise"):
            needed.add(str(row.main_channel_id))
    if not needed or not analyzer.has_recording():
        return {}
    iv = merged_valid_intervals(duration, bad, rec, pulses=pulses)
    if not iv:
        return {}
    recording = analyzer.recording
    ids = [c for c in recording.channel_ids if str(c) in needed]
    levels = compute_valid_noise_levels(
        recording.select_channels(ids),
        iv,
        num_chunks=int(config.get("valid_noise_num_chunks", 20)),
        chunk_duration_s=float(config.get("valid_noise_chunk_duration_s", 1.0)),
        seed=int(config.get("quality_metric_seed", 0)),
        return_in_uV=analyzer.return_in_uV,
    )
    return dict(zip(map(str, ids), levels))


def channel_evidence(row, ch, peak, main, template, noise, full_noise, config, before):
    valid = pd.notna(getattr(row, "snr_valid_noise", None)) and np.isfinite(row.snr_valid_noise)
    mode = config.get("snr_peak_mode", "extremum") if valid else "extremum"
    sign = config.get("snr_peak_sign", "neg") if valid else "neg"
    if valid:
        for name, expected in (
            ("snr_channel_id", ch[peak]),
            ("ptp_channel_id", ch[main]),
            ("snr_peak_mode", mode),
            ("snr_peak_sign", sign),
        ):
            if str(getattr(row, name, expected)) != str(expected):
                raise ValueError(f"unit {row.unit_id}: inconsistent {name} in saved quality metrics")
    else:
        # SI's original, whole-recording SNR uses the default negative extremum.
        peak = int(np.argmax(np.abs(template.min(axis=0))))
    y = template[:, main]
    num = {
        "at_index": abs(y[before]),
        "peak_to_peak": np.ptp(y),
        "extremum": {"neg": abs(y.min()), "pos": abs(y.max()), "both": abs(y).max()}[sign],
    }[mode]
    den = (
        getattr(row, "ptp_channel_valid_noise", noise.get(str(ch[main])))
        if valid
        else (full_noise[main] if full_noise is not None else None)
    )
    snr = getattr(row, "snr_valid_noise" if valid else "snr", None)
    if peak != main:
        snr = float(num) / float(den) if pd.notna(den) and np.isfinite(den) and den > 0 else None
    return dict(
        snr_channel=str(ch[peak]),
        channel_diff=bool(peak != main),
        main_wave=vector(y) if peak != main else None,
        display_snr=round(float(snr), 3) if pd.notna(snr) and np.isfinite(snr) else None,
        snr_wave=vector(template[:, peak]) if peak != main else None,
    )


def timing_scan(main_windows, locations, all_main, cfg, fs, frames, windows):
    """Build a bounded, geometry-based peer screen, including non-candidates."""
    radius = round(float(cfg.get("lag_search_ms", 2.5)) * fs / 1000)
    half = round(float(cfg.get("lag_tolerance_ms", 0.2)) * fs / 1000)
    distance = float(cfg.get("neighbor_radius_um", 50))
    if not 0 <= half < radius or distance < 0 or radius > fs / 20:
        raise ValueError("Invalid waveform review lag range, tolerance or neighbor radius")
    xy = locations[all_main, :2]

    @lru_cache(maxsize=128)
    def window(i):
        return intersect(windows(i), main_windows(i))

    def scan(i, sampled, w):
        dist = np.linalg.norm(xy - xy[i], axis=1)
        nearby = np.flatnonzero((dist <= distance) | (all_main == all_main[i]))
        peers = sorted((int(j) for j in nearby if j != i), key=lambda j: (dist[j], j))
        top = None
        target = frames(i)
        tested = 0
        for j in peers[:32]:
            iv = intersect(window(i), window(j))
            if not iv:
                continue
            other = frames(j)
            if not len(other):
                continue
            tested += 1
            score = timing_peak(target, other, fs, iv, radius, half)
            if score is None:
                continue
            fraction, n, lag = score
            rank = (min(1, n / 10) * fraction, n, -dist[j], -j)
            if top is None or rank > top[0]:
                top = rank, j, lag, iv
        result = dict(neighbors=len(peers), screened=tested, truncated=len(peers) > 32)
        if top is None:
            return result
        _, j, lag, iv = top
        detail = timing_detail(target, frames(j), fs, iv, radius, half, lag, sampled, w)
        control = detail["control"]
        proportion = detail["hits"] / max(1, detail["n"])
        detail["alert"] = bool(
            detail["hits"] >= 10
            and proportion >= float(cfg.get("lag_warn_fraction", 0.20))
            and (control is None or proportion >= 2 * control)
        )
        result.update(timing=detail, peer_index=j)
        return result

    return scan
