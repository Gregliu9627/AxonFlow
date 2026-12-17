"""Additional review evidence on the recorded clock. No selection or label changes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.distance import cdist
from scipy.special import gammaincinv

from .review_qc import vector


def signed_shape(wave, before, fs):
    """Use the displayed polarity, including when clustering flips the template."""
    y = np.asarray(wave, dtype=float)
    base_n = max(2, int(round(0.0003 * fs)))
    if not np.isfinite(y).all() or not base_n <= before < len(y) - 1 or len(y) < 5:
        return {"reason": "insufficient_baseline"}
    baseline = float(y[:base_n].mean())
    out = {"base_n": base_n, "baseline": round(baseline, 5)}
    # Preserve the native grid, with ten subdivisions per sample as in celltypes.
    grid = np.arange((len(y) - 1) * 10 + 1) / 10
    z = CubicSpline(np.arange(len(y)), y - baseline)(grid)
    k = int(z.argmin())
    if k < base_n * 10 or k >= len(z) - 10 or z[k] >= 0:
        return dict(out, reason="unresolved_trough")
    left = int(z[:k].argmax())
    right = k + int(z[k:].argmax())
    depth = -z[k]
    if left == 0 or right == len(z) - 1:
        return dict(out, reason="edge_peak")
    # Cubic interpolation alone can add two apparent peaks to a negative impulse.
    # Demand a positive native sample bracketing each maximum. A fluctuation in
    # the baseline used for centering cannot establish a distinct leading peak.
    native = y - baseline
    eps = 1e-12 * depth
    if native[k // 10 : (k + 9) // 10 + 1].min() >= -eps:
        return dict(out, reason="unresolved_trough")
    if any(native[j // 10 : (j + 9) // 10 + 1].max() <= eps for j in (left, right)):
        return dict(out, reason="missing_positive_peak")
    if left < base_n * 10:
        return dict(out, reason="peak_in_baseline")
    lower = np.flatnonzero(z[:k] >= -depth / 2)
    upper = np.flatnonzero(z[k:] >= -depth / 2)
    if not lower.size or not upper.size:
        return dict(out, reason="missing_crossing")
    return dict(
        out,
        depth=round(float(depth), 5),
        pre=round(float(z[left]), 5),
        post=round(float(z[right]), 5),
        landmarks=[round(float(grid[j]), 2) for j in (left, k, right)],
        trace=vector(y - baseline),
        asymmetry=round(float((z[right] - z[left]) / (z[right] + z[left])), 5),
        half_width_ms=round(float((k + upper[0] - lower[-1]) * 100 / fs), 5),
        recovery_ms=round(float((right - k) * 100 / fs), 5),
    )


def time_halves(waves, frames, midpoint):
    """Split valid sampled snippets by elapsed time on the display contact."""
    early = frames < midpoint
    out = {"counts": [int(early.sum()), int((~early).sum())]}
    if min(out["counts"]) < 20:
        return out
    a, b = (waves[mask].mean(axis=0, dtype=float) for mask in (early, ~early))
    out.update(first=vector(a), last=vector(b))
    if min(np.ptp(a), np.ptp(b)) <= 0:
        return out
    out["ptp_ratio"] = round(float(np.ptp(b) / np.ptp(a)), 4)
    a -= a.mean()
    b -= b.mean()
    out["correlation"] = round(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))), 5)
    return out


def neighbor_agreement(scores):
    """Balanced 5-nearest-neighbor label agreement in up to 6 shared PCs."""
    n = len(scores) // 2
    if n < 20:
        return None
    d = cdist(scores[:, :6], scores[:, :6])
    np.fill_diagonal(d, np.inf)
    # Fractional votes among tied neighbors avoid bias toward the first label.
    cutoff = np.partition(d, 4, axis=1)[:, 4:5]
    closer, tied = d < cutoff, d == cutoff
    weight = closer + tied * ((5 - closer.sum(axis=1)) / tied.sum(axis=1))[:, None]
    group = np.arange(2 * n) < n
    agreement = weight[group[:, None] == group[None, :]].sum() / (10 * n)
    return round(float(agreement), 5)


def saved_dead_ms(path: Path, fs: float) -> float | None:
    """Require recorded Kilosort4 parameters. SI reloads may lose annotations."""
    if not path.is_file():
        return None
    try:
        info = json.loads(path.read_text(encoding="utf-8"))["annotations"]["__sorting_info__"]
        params = info["params"]
        if params["sorter_name"] != "kilosort4" or info["recording"]["kwargs"]["sampling_frequency"] != fs:
            return None
        ms = float(params["sorter_params"]["duplicate_spike_ms"])
    except (KeyError, TypeError, ValueError):
        return None
    if not np.isfinite(ms) or ms < 0:
        return None
    return int(ms * (fs / 1000)) * 1000 / fs


def refractory(frames, fs, spans, dead_ms):
    """EphysFlow's four-window Poisson screen on disjoint clean spans, in integer frames."""
    if dead_ms is None:
        return {"status": "unavailable"}
    dead = dead_ms / 1000
    periods = np.array([0.001, 0.0015, 0.002, 0.0025])
    periods = periods[periods > dead]
    out = {"status": "insufficient", "dead_ms": dead_ms}
    if not len(periods) or not spans:
        return out
    # The sorter removes short duplicates. Reduce opportunity, never discard actual pairs.
    bounds = np.searchsorted(frames / fs, spans)
    widths = np.ceil(periods * fs - 1e-9).astype(np.int64)
    counts = np.zeros(len(periods), dtype=np.int64)
    opportunity = np.zeros(len(periods))
    n = 0
    duration = 0.0
    for (lo, hi), (i, j) in zip(spans, bounds):
        seg = frames[i:j]
        n += len(seg)
        length = hi - lo
        duration += length
        # Integrated positive/negative lag opportunity, including short segments.
        stop = np.minimum(length, periods)
        opportunity += np.maximum(0, stop - dead) * (2 * length - dead - stop)
        for k, width in enumerate(widths):
            # Count all forward pairs, including simultaneous events, excluding self.
            counts[k] += np.searchsorted(seg, seg + width).sum() - len(seg) * (len(seg) + 1) // 2
    out.update(n=n, windows_ms=(periods * 1000).tolist(), pairs=counts.tolist())
    if opportunity.max() <= 0:
        return out
    alpha = 0.10 / len(periods)
    limit = 0.10
    needed = -np.log(alpha) * duration**2 / (opportunity.max() * limit)
    minimum = int(np.ceil((1 + np.sqrt(1 + 4 * needed)) / 2))
    out["minimum"] = minimum
    if n < 2:
        return out
    exposure = opportunity * n * (n - 1) / duration**2
    upper = gammaincinv(counts + 1, 1 - alpha) / exposure
    best = int(upper.argmin())
    if upper[best] <= limit:
        out["status"] = "supported"
    elif n >= minimum:
        out["status"] = "not_supported"
    out.update(upper=float(upper[best]), best=best)
    return out
