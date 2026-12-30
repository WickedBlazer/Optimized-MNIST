"""Exact two-donor rank means, with no random permutations or Gaussian assumptions."""

import numpy as np

from collective.cuts import blocks, cuts


def exact_ranks(x, y, w):
    """Balanced mean number of rivals strictly ahead for every two-donor cut.

    x is N by D, already scaled as intended before connecting blocks. y is
    the length-N digit vector and w the D-by-10 readout, smaller scores win.
    Return one value per partition in the order of collective.cuts.cuts.

    Each donor comes independently and uniformly from all rows with a given
    true label. Include self-pairs and both ordered directions. All ten class
    means are combined with equal weights. This is also the expectation of
    measure_cuts(..., same_digit(y, rng))[:,0] over random permutations.
    """
    if x.ndim != 2 or y.shape != (len(x),) or w.shape != (x.shape[1], 10):
        raise ValueError("Expected x (N,D), y (N,), w (D,10)")
    parts = blocks(x, w)
    masks = cuts(len(parts))
    left = masks.astype(float)
    right = left - 1.0
    out = np.zeros(len(masks))
    for digit in range(10):
        a = parts[:, y == digit, :]
        n = a.shape[1]
        if not n:
            raise ValueError("Every digit must be represented")
        count = np.zeros(len(masks), dtype=np.int64)
        for rival in range(10):
            if digit == rival:
                continue
            delta = a[:, :, rival] - a[:, :, digit]
            # Count u_i < -v_j over every pair i,j without a quadratic array.
            u = left @ delta
            minus_v = right @ delta
            u.sort(axis=1)
            minus_v.sort(axis=1)
            for row, (p, q) in enumerate(zip(u, minus_v)):
                count[row] += np.searchsorted(p, q, side="left").sum()
        out += count / (10.0 * n * n)
    return out
