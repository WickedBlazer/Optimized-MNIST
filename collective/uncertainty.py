"""Paired inference for a mean effect, allowing within-writer correlation."""

import numpy as np
from scipy.stats import t


def interval(delta, groups=None):
    delta = np.asarray(delta)
    m = delta.mean()
    if groups is None:
        n = len(delta)
        se = delta.std(ddof=1) / np.sqrt(n)
    else:
        _, ids = np.unique(groups, return_inverse=True)
        total = np.bincount(ids, delta - m)
        n = len(total)
        se = np.linalg.norm(total) / len(delta) * np.sqrt(n / (n - 1))
    d = se * t.ppf(0.975, n - 1)
    return {"clusters": n, "mean": float(m), "ci": [float(m - d), float(m + d)]}
