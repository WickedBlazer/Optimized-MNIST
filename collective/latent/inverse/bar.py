"""Geometry, literal observations and a finite weight dictionary."""

from functools import cache
from itertools import product

import numpy as np

from seed import PRINTABLE, features, weights

# Absolute (row, column) of the middle pixel. Fixed from the 57-slot
# trigonometric design alone via pivoted QR and volume-improving exchanges.
CENTERS = np.array(
    [
        [2, 3],
        [16, 12],
        [19, 16],
        [6, 9],
        [10, 23],
        [2, 22],
        [24, 4],
        [6, 4],
        [15, 24],
        [11, 18],
        [19, 3],
        [20, 23],
        [11, 3],
        [25, 24],
        [8, 14],
        [2, 15],
        [5, 24],
        [25, 12],
        [14, 5],
    ]
)
PAIRS = np.column_stack(np.triu_indices(95, 1))
# Wrap signed powers first. Contrast subtraction may exceed int64.
_RAW = weights(PRINTABLE).T.astype(object)
INTEGER = _RAW[:, :9] - _RAW[:, 9, None]
WEIGHTS = INTEGER.astype(float) / float(2**63)


def observe(key, a=117, b=213, centers=CENTERS, asymmetry=0):
    """Use the original FFT, with raw intensities [a-d,b,a+d] at each position."""
    rows = []
    for y, x in centers:
        image = np.zeros((28, 28))
        image[y, x - 1 : x + 2] = [a - asymmetry, b, a + asymmetry]
        rows.append(features(image)[: len(key)])
    scores = np.array(rows) @ (weights(key).T / float(2**63))
    return (scores[:, :9] - scores[:, 9, None]) * (9072 / (255**2 * np.sqrt(3)))


def design(length, centers=CENTERS, tables=None):
    """Column order 1, cos_1 ... cos_n, -sin_1 ... -sin_n."""
    assert length in (54, 57)
    y, x = np.asarray(centers).T
    u, v = np.divmod(np.arange((length + 5) // 6), 3)
    idx = (14 * x[:, None] * u + 27 * y[:, None] * v) % 756
    if tables is None:
        phi = 2 * np.pi * idx / 756
        return np.column_stack([np.cos(phi), -np.sin(phi[:, 1:])])
    c, s = tables
    return np.column_stack([c[idx], -s[idx[:, 1:]]])


def spectrum(length, responses, centers=CENTERS):
    coeff = np.linalg.lstsq(design(length, centers), responses, rcond=None)[0]
    n = (length + 5) // 6
    x = -2 * np.sqrt(3) * coeff[:n]
    y = 2 * np.vstack([np.zeros((1, 9)), coeff[n:]])
    return x, y


def columns(block, table):
    if len(block) == 3:
        block += b"@@@"
    a, b, c, d, e, f = table[np.frombuffer(block, np.uint8) - 32]
    return 2 * a - b - c, 2 * d - e - f, f - e, c - b, a + b + c


def scaled_bar(block, k, r, s, t, table):
    """The two components measured by spectrum(), up to common units."""
    X, Y, D, H, J = columns(block, table)
    return r * X + s * Y, r * D + s * H - t * J if k else np.zeros_like(X)


def coefficients(k, a, b):
    """For floating-point work use intensities a,b scaled to [0,1]."""
    psi = 2 * np.pi * (k // 3) / 54
    s = a * a * np.cos(psi)
    return 2 * b * b + 3 * s, s, 8 * a * b * np.sin(psi) / np.sqrt(3)


@cache
def triples():
    """Canonical ordered head and unordered tail. Restore both orders later."""
    b, c = np.triu_indices(95)
    return np.column_stack(
        [np.repeat(np.arange(95), len(b)), np.tile(b, 95), np.tile(c, 95)]
    ).astype(np.int16)


def triple_vectors(table):
    a, b, c = triples().T
    return 2 * table[a] - table[b] - table[c]


def expand(i, j):
    """Convert canonical triple indices back to printable ASCII."""

    def orders(t):
        a, b, c = map(int, triples()[t] + 32)
        if b == c:
            return [bytes([a, b, c])]
        return [bytes([a, b, c]), bytes([a, c, b])]

    if j is None:
        yield from orders(i)
    else:
        for even, odd in product(orders(i), orders(j)):
            yield even + odd
