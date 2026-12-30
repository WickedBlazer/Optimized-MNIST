"""Exact open decision intervals and fixed scalar encoders for one channel."""

import numpy as np

from model import BETA


def intervals(s, t):
    p = s.argmin(1)
    margin = s - s[np.arange(len(p)), p, None]
    slope = BETA - BETA[p, None]
    root = np.divide(-margin, slope, out=np.zeros_like(margin), where=slope != 0)
    lo = t + np.where(slope > 0, root, -np.inf).max(1)
    hi = t + np.where(slope < 0, root, np.inf).min(1)
    assert np.all((lo < t) & (t < hi))
    return lo, hi


def partition(t, lo, hi):
    """Fewest contiguous nonempty cells of T that preserve all strict winners.

    A cell is feasible iff the open intervals have a common value. Extend it
    until the intersection empties. Any feasible first cell ends no later.
    Cutting that prefix from a competing partition never increases the
    remaining cell count. Apply inductively. Each new cell starts beyond the
    preceding intersection because hi[i] > t[i] >= all preceding t's.
    """
    order = np.argsort(t)
    assert np.all(np.diff(t[order]) > 0)  # true of the samples studied
    cells = []
    start = 0
    left, right = -np.inf, np.inf
    for k, i in enumerate(order):
        if lo[i] >= right:
            cells.append((start, k, left, right))
            start = k
            left, right = -np.inf, np.inf
        left, right = max(left, lo[i]), min(right, hi[i])
        assert left < right
    cells.append((start, len(t), left, right))
    q = np.empty_like(t)
    for start, end, left, right in cells:
        group = order[start:end]
        # Pick an interior representative, using sample values for infinite ends.
        q[group] = (max(left, t[group[0]]) + min(right, t[group[-1]])) / 2
    assert np.all((lo < q) & (q < hi)) and np.all(np.diff(q[order]) >= 0)
    return cells, q


def inversion(g, lo, hi):
    """Exhibit two images ruling out any monotone nondecreasing repair of G."""
    order = np.argsort(g)
    bad = np.where(np.maximum.accumulate(lo[order]) >= hi[order])[0]
    if not len(bad):
        return None
    k = bad[0]
    return [int(order[np.argmax(lo[order[:k]])]), int(order[k])]


def fit(values, bits):
    cuts = (
        np.array([0.0])
        if bits == 1
        else np.quantile(values, np.arange(1, 2**bits) / 2**bits)
    )
    group = np.searchsorted(cuts, values)
    levels = np.bincount(group, weights=values) / np.bincount(group)
    return {"cuts": cuts.tolist(), "levels": levels.tolist()}


def encode(values, book):
    return np.array(book["levels"])[np.searchsorted(book["cuts"], values)]
