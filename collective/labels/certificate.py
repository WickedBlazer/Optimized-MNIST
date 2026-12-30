"""Exact integer bounds for selected labels-only witnesses."""

import numpy as np

from collective.layout_fit.alphabet import feature_rows, power
from pairs.exact import cosine
from seed import PRINTABLE

# Subtracting columns can exceed int64. Use arbitrary precision throughout.
WEIGHTS = np.array([[power(a, k) for k in range(10)] for a in PRINTABLE], dtype=object)


def certify(images, rows, labels, key, j, alternative):
    """Prove unique survivors, then exhibit an ambiguity with one more slot free."""
    f = feature_rows(images[rows], cosine())[:, : len(key)]
    code = np.array(list(key)) - 32
    target = 95 * code[j] + code[j + 1]
    truth = WEIGHTS[code].copy()
    truth[j : j + 2] = 0
    if alternative is not None:
        alt = np.array(list(alternative.encode("ascii"))) - 32
        assert len(alt) == 3 and alt[1] != alt[2]
    # Times 4*9072*10^30 with the score denominator 2^63 also cleared.
    error = 2 * len(key) * 2**63 * 192 * 784 * 255**2
    remain = np.ones(95**2, dtype=bool)
    sizes = []
    for i, y in enumerate(labels):
        base = f[i] @ truth
        estimates = (
            base + f[i, j] * WEIGHTS[:, None, :] + f[i, j + 1] * WEIGHTS[None, :, :]
        )
        delta = estimates.reshape(-1, 10) - estimates[:, :, y].reshape(-1, 1)
        margin = np.delete(delta, y, axis=1).min(1)
        assert min(abs(margin)) > error and margin[target] > error
        remain &= margin > error
        sizes.append(int(remain.sum()))
        if alternative is not None:
            alt_base = base + f[i, j - 1] * (WEIGHTS[alt[0]] - WEIGHTS[code[j - 1]])
            scores = alt_base + f[i, j : j + 2] @ WEIGHTS[alt[1:]]
            assert min(np.delete(scores, y)) - scores[y] > error
    assert remain.sum() == 1 and remain[target]
    return sizes
