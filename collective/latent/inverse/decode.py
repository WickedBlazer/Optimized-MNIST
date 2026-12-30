"""Recover letters from a finite table of observed margins, without the key."""

from functools import cache

import numpy as np
from scipy.spatial import cKDTree

from .bar import (
    CENTERS,
    PAIRS,
    WEIGHTS,
    coefficients,
    expand,
    scaled_bar,
    spectrum,
    triple_vectors,
)


class Unresolved(ValueError):
    """The numerical decoder's assumptions or tolerances failed."""


def estimate_levels(y):
    """Closest pair of projected unoriented lines in the k=2 response."""
    u, v = PAIRS.T
    diff = WEIGHTS[v] - WEIGHTS[u]
    if not y.any():
        raise Unresolved("No vertical signal")
    rem = diff - np.outer(diff @ y, y) / (y @ y)
    norms = np.linalg.norm(rem, axis=1)
    if np.min(norms) < 1e-12:
        raise Unresolved("One difference is already collinear")
    unit = rem / norms[:, None]
    # A match may have either sign. Exclude the point itself in the first query.
    tree = cKDTree(unit)
    dist, near = tree.query(unit, k=2)
    neg, opposite = tree.query(-unit)
    dist[near == np.arange(len(unit))[:, None]] = np.inf
    i, col = np.unravel_index(np.argmin(dist), dist.shape)
    j = near[i, col]
    if neg.min() < dist[i, col]:
        i = neg.argmin()
        j = opposite[i]
    scales = np.linalg.lstsq(diff[[i, j]].T, y, rcond=None)[0]
    s, r = sorted(abs(scales))
    if not r > 3 * s > 0:
        raise Unresolved("No positive brightness pair")
    return np.sqrt(s), np.sqrt((r - 3 * s) / 2)


@cache
def index():
    vectors = triple_vectors(WEIGHTS)
    return cKDTree(vectors), np.max(np.linalg.norm(vectors, axis=1))


def matching_real_pairs(x, r, s, partial, radius):
    """All real-part candidates within radius, up to numerical precision."""
    tree, max_norm = index()
    if partial:
        for i in tree.query_ball_point(x / r, radius / r):
            yield i, None
        return
    # If ||x-rX-sY|| <= radius, then ||X-x/r|| <= (s max||Y||+radius)/r.
    ids = np.array(tree.query_ball_point(x / r, (s * max_norm + radius) / r), dtype=int)
    target = (x - r * tree.data[ids]) / s
    dist, _ = tree.query(target, distance_upper_bound=radius / s)
    for n in np.flatnonzero(np.isfinite(dist)):
        for j in tree.query_ball_point(target[n], radius / s):
            yield int(ids[n]), j


def decode_block(k, x, y, a, b, eps=1e-7):
    """Minimize joint spectral error up to a fixed stopping threshold."""
    r, s, t = coefficients(k, a, b)
    errors = {}
    for radius in (1e-5, 0.003, 0.03, 0.2):
        for ij in matching_real_pairs(x, r, s, k == 9, radius):
            for block in expand(*ij):
                X, Y = scaled_bar(block, k, r, s, t, WEIGHTS)
                errors[block] = np.linalg.norm([X - x, Y - y])
        best = min(errors.values(), default=np.inf)
        if best + eps < radius:
            choices = sorted(w for w, e in errors.items() if e <= best + eps)
            return choices, float(best)
    raise Unresolved("No sufficiently close block")


def decode(length, responses, centers=CENTERS):
    """No labels, images, training traces, brightnesses or model key enter."""
    x, y = spectrum(length, responses, centers)
    a, b = estimate_levels(y[2])
    blocks = []
    residual = []
    for k, (real, imag) in enumerate(zip(x, y)):
        choices, error = decode_block(k, real, imag, a, b)
        blocks.append(choices)
        residual.append(error)
    return blocks, np.array([a, b]) * 255, np.array(residual)
