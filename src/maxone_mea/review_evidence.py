"""Descriptive evidence for manual review, computed from saved sorter outputs only."""

from __future__ import annotations

from typing import Any
from functools import lru_cache

import numpy as np
import pandas as pd

from .intervals import mask_times_to_intervals, total_interval_duration
from .postprocessing import merged_valid_intervals
from . import review_diagnostics as diagnostics
from . import review_qc as qc


def lag_counts(a: np.ndarray, b: np.ndarray, fs: float, *, autocorrelation: bool = False) -> list[int]:
    """Count b minus a at 0.5 ms spacing. Exclude only self-pairs from an ACG."""
    # Integer frame edges avoid floating point cancellation late in a recording.
    edges = np.ceil((np.arange(-50, 52) - 0.5) * fs / 2000).astype(np.int64)
    counts = np.zeros(101, dtype=np.int64)
    for start in range(0, len(a), 4096):
        cut = a[start : start + 4096, None] + edges
        counts += np.diff(np.searchsorted(b, cut).sum(axis=0))
    if autocorrelation:
        counts[50] -= len(a)
    return counts.tolist()


def time_evidence(frames, fs, duration, intervals, sampled_frames, ptp):
    """Respect acquisition time. Neither intervals nor pairs cross a masked span."""
    isi = np.zeros(50, dtype=np.int64)
    acg = np.zeros(101, dtype=np.int64)
    short = count = 0
    edges = np.linspace(0, duration, 11)
    exposure = np.zeros(10)
    counts = np.zeros(10)
    bounds = np.searchsorted(frames / fs, intervals) if intervals else []
    for (lo, hi), (i, j) in zip(intervals, bounds):
        spikes = frames[i:j]
        gaps = np.diff(spikes) * (1000.0 / fs)
        count += len(gaps)
        short += int(np.count_nonzero(gaps < 2))
        isi += np.histogram(gaps[gaps < 25], bins=50, range=(0, 25))[0]
        if len(spikes) > 1:
            acg += lag_counts(spikes, spikes, fs, autocorrelation=True)
        exposure += np.maximum(0, np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo))
        counts += np.histogram(spikes / fs, bins=edges)[0]
    out = {
        "isi": isi.tolist(),
        "short": short,
        "intervals": count,
        "acg": acg.tolist(),
        "duration": round(duration, 5),
        "hz": [round(float(n / dt), 3) if dt > 0 else None for n, dt in zip(counts, exposure)],
    }
    if sampled_frames is not None and len(sampled_frames) == len(ptp):
        t = sampled_frames / fs
        valid = mask_times_to_intervals(t, intervals) & np.isfinite(ptp)
        medians = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            values = ptp[valid & (t >= lo) & (t < hi)]
            medians.append(round(float(np.median(values)), 3) if len(values) else None)
        out["ptp"] = medians
    return out


def joint_pca(a: np.ndarray, b: np.ndarray, *, evidence: dict | None = None) -> list | None:
    """Fit both groups on identical contacts and samples. Keep a bounded, balanced display."""
    a = a[np.isfinite(a).all(axis=1)]
    b = b[np.isfinite(b).all(axis=1)]
    n = min(80, len(a), len(b))
    if n < 5:
        return None
    x = np.concatenate([v[np.linspace(0, len(v) - 1, n, dtype=int)] for v in (a, b)])
    x = x.astype(float) - x.mean(axis=0, dtype=float)
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    if len(s) < 2 or s[1] < 1e-9:
        return None
    if evidence is not None:
        evidence["agreement"] = diagnostics.neighbor_agreement(u[:, :6] * s[:6])
    signs = np.sign(vt[np.arange(2), np.abs(vt[:2]).argmax(axis=1)])
    return np.round((u[:, :2] * s[:2] * signs).reshape(2, n, 2), 4).tolist()


def build_evidence(
    analyzer: Any,
    units: pd.DataFrame,
    pairs: pd.DataFrame | None,
    bad_intervals: pd.DataFrame | None,
    pulses: pd.DataFrame | None,
    post_config: dict | None = None,
    *,
    review_config: dict | None = None,
    curation: dict | None = None,
    native=None,
    dead_ms: float | None = None,
) -> dict[str, dict]:
    """One record at a time. Use the same analyzer as the displayed waveform."""
    if analyzer is None or analyzer.sorting.get_num_segments() != 1:
        return {}
    sorting = analyzer.sorting
    fs = float(analyzer.sampling_frequency)
    duration = analyzer.get_num_samples() / fs
    rec = str(units.iloc[0]["recording_id"])
    labels = sorting.get_property("KSLabel") if "KSLabel" in sorting.get_property_keys() else None
    indices = {str(uid): i for i, uid in enumerate(analyzer.unit_ids)}
    ch = np.asarray(analyzer.channel_ids).astype(str)
    locations = analyzer.get_channel_locations()
    waveforms = analyzer.get_extension("waveforms")
    templates = analyzer.get_extension("templates").get_data()
    random_spikes = analyzer.get_extension("random_spikes")
    selected = None
    if random_spikes is not None:
        selected = sorting.to_spike_vector()[random_spikes.get_data()]
    peers: dict[str, list[tuple[float, str]]] = {}
    if pairs is not None and {"unit_id_a", "unit_id_b", "template_similarity"} <= set(pairs):
        for pair in pairs.itertuples(index=False):
            score = float(pair.template_similarity)
            a, b = str(pair.unit_id_a), str(pair.unit_id_b)
            if a != b and np.isfinite(score) and a in indices and b in indices:
                peers.setdefault(a, []).append((score, b))
                peers.setdefault(b, []).append((score, a))

    def channels(i):
        if analyzer.sparsity is None:
            return np.arange(len(ch))
        return np.asarray(analyzer.sparsity.unit_id_to_channel_indices[analyzer.unit_ids[i]])

    def snippets(i):
        return waveforms.get_waveforms_one_unit(analyzer.unit_ids[i])

    @lru_cache(maxsize=64)
    def frames(i):
        return sorting.get_unit_spike_train(unit_id=analyzer.unit_ids[i]).astype(np.int64)

    # Reuse the quality estimator's channel, which can differ from the PTP peak.
    import spikeinterface.full as si

    config = post_config or {}
    extrema = si.get_template_extremum_channel(
        analyzer,
        peak_sign=config.get("snr_peak_sign", "neg"),
        mode=config.get("snr_peak_mode", "extremum"),
        outputs="index",
    )

    @lru_cache(maxsize=128)
    def windows(i):
        peak = extrema[analyzer.unit_ids[i]]
        return merged_valid_intervals(duration, bad_intervals, rec, channel_ids=(ch[peak],), pulses=pulses)

    cfg = review_config or {}
    strict_min = int((curation or {}).get("strict", {}).get("num_spikes_min", 500))
    example_count = int(cfg.get("example_count", 12))
    native_count = int(cfg.get("native_compare_count", 64))
    if not 1 <= example_count <= 64 or not 0 <= native_count <= 500:
        raise ValueError("Review example_count must be 1–64 and native_compare_count 0–500")
    if not 0 <= float(cfg.get("lag_warn_fraction", 0.2)) <= 1:
        raise ValueError("Invalid lag_warn_fraction")
    before = int(waveforms.nbefore)
    all_main = np.empty(len(indices), dtype=int)
    for i in range(len(indices)):
        local = channels(i)
        if not len(local):
            raise ValueError("Cannot compare a unit with an empty spatial channel set")
        all_main[i] = local[np.argmax(np.ptp(templates[i][:, local], axis=0))]
    peak_ids = {str(uid): str(ch[index]) for uid, index in extrema.items()}
    noise = qc.display_noise(analyzer, units, peak_ids, duration, bad_intervals, rec, pulses, config)
    noise_ext = analyzer.get_extension("noise_levels")
    full_noise = noise_ext.get_data() if noise_ext is not None else None

    def main_windows(i):
        return merged_valid_intervals(
            duration, bad_intervals, rec, channel_ids=(ch[all_main[i]],), pulses=pulses
        )

    scan = qc.timing_scan(main_windows, locations, all_main, cfg, fs, frames, windows)
    out = {}
    for row in units.itertuples(index=False):
        uid = str(row.unit_id)
        i = indices[uid]
        target = frames(i)
        if len(target) != int(row.num_spikes):
            raise ValueError(f"{rec} unit {uid}: analyzer spike count differs from the quality table")
        local = channels(i)
        tpl = templates[i][:, local]
        order = np.argsort(-np.ptp(tpl, axis=0), kind="stable")
        if not len(order) or ch[local[order[0]]] != str(row.main_channel_id):
            raise ValueError(f"{rec} unit {uid}: waveform and quality table have different main channels")
        spatial = []
        for k in order[:6]:
            j = local[k]
            if np.isfinite(locations[j, :2]).all() and np.isfinite(tpl[:, k]).all():
                spatial.append(
                    [
                        ch[j],
                        *np.round(locations[j, :2], 2).tolist(),
                        np.round(tpl[:, k].astype(float), 2).tolist(),
                    ]
                )
        data = {"ks": str(labels[i]) if labels is not None else None, "spatial": spatial}
        main = int(all_main[i])
        data.update(
            qc.channel_evidence(
                row, ch, extrema[analyzer.unit_ids[i]], main, templates[i], noise, full_noise, config, before
            )
        )
        data.update(qc.shape_evidence(templates[i, :, main], before, fs, cfg))
        data["signed"] = diagnostics.signed_shape(templates[i, :, main], before, fs)
        data["neighbors70"] = (
            int(np.count_nonzero(np.linalg.norm(locations[:, :2] - locations[main, :2], axis=1) <= 70)) - 1
        )
        out[uid] = data
        iv = windows(i)
        expected = getattr(row, "valid_duration_s", duration)
        valid = mask_times_to_intervals(target / fs, iv)
        if not np.isclose(total_interval_duration(iv), expected, rtol=0, atol=1e-7) or int(
            (~valid).sum()
        ) != int(getattr(row, "n_spikes_in_bad_intervals", 0)):
            # An external mask may no longer be available in a relocated project.
            data["mask_unavailable"] = True
            continue
        wf = snippets(i)
        data["rp"] = diagnostics.refractory(target, fs, iv, dead_ms)
        sampled = selected["sample_index"][selected["unit_index"] == i] if selected is not None else None
        elapsed = total_interval_duration(iv)
        data.update(
            valid_s=round(elapsed, 5),
            strict_min=strict_min,
            floor_hz=round(strict_min / elapsed, 4) if elapsed > 0 else None,
            short_recording=elapsed < float(cfg.get("duration_warn_s", 300)),
            count_limited=len(target) < strict_min,
        )
        waves = wf[:, :, order[0]]
        wave_frames, good_waves = None, waves[:0]
        if sampled is not None and len(sampled) == len(waves):
            display_iv = qc.intersect(iv, main_windows(i))
            keep = qc.inside(sampled, display_iv, fs, before, waves.shape[1] - before)
            keep &= np.isfinite(waves).all(axis=1)
            wave_frames, good_waves = sampled[keep], waves[keep]
            data.update(qc.snippet_evidence(good_waves, example_count))
            data["halves"] = diagnostics.time_halves(good_waves, wave_frames, analyzer.get_num_samples() / 2)
            data.update(
                qc.native_evidence(
                    native, main, wave_frames, good_waves, before, analyzer.return_in_uV, native_count
                )
            )
        timing = scan(i, wave_frames, good_waves)
        if "peer_index" in timing:
            j = timing.pop("peer_index")
            timing["timing"].update(peer=str(analyzer.unit_ids[j]), channel=str(ch[all_main[j]]))
        data.update(timing)
        data.update(time_evidence(target, fs, duration, iv, sampled, np.ptp(wf[:, :, order[0]], axis=1)))
        for score, other in sorted(peers.get(uid, []), reverse=True):
            j = indices[other]
            peer_ch = channels(j)
            common = [k for k in order if local[k] in peer_ch][:3]
            if not common:
                continue
            peer = frames(j)
            peer_iv = windows(j)
            ccg = np.zeros(101, dtype=np.int64)
            overlap = 0.0
            t1, t2 = target / fs, peer / fs
            left = right = 0
            while left < len(iv) and right < len(peer_iv):
                lo = max(iv[left][0], peer_iv[right][0])
                hi = min(iv[left][1], peer_iv[right][1])
                if lo < hi:
                    overlap += hi - lo
                    first, last = np.searchsorted(t1, [lo, hi])
                    start, end = np.searchsorted(t2, [lo, hi])
                    ccg += lag_counts(target[first:last], peer[start:end], fs)
                if iv[left][1] < peer_iv[right][1]:
                    left += 1
                else:
                    right += 1
            data.update(peer=other, sim=round(score, 4), overlap=round(overlap, 4))
            if overlap > 0:
                data["ccg"] = ccg.tolist()
            # A shared sparse contact can be masked even if both SNR contacts are clean.
            shared_iv = merged_valid_intervals(
                duration, bad_intervals, rec, channel_ids=tuple(ch[local[common]]), pulses=pulses
            )
            if np.isclose(overlap, duration, rtol=0, atol=1e-7) and np.isclose(
                total_interval_duration(shared_iv), duration, rtol=0, atol=1e-7
            ):
                other_cols = [np.flatnonzero(peer_ch == local[k])[0] for k in common]
                peer_wf = snippets(j)
                if len(wf) and len(peer_wf):
                    data["pc"] = joint_pca(
                        wf[:, :, common].reshape(len(wf), -1),
                        peer_wf[:, :, other_cols].reshape(len(peer_wf), -1),
                        evidence=data,
                    )
                    data["shared"] = ch[local[common]].tolist()
            break
    return out
