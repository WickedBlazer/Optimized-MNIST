"""Finite alphabet counts and an exact rank test on selected training images."""

from itertools import combinations_with_replacement
from math import log2

import numpy as np

from collective.latent.ranks import PRIME, rank, tables

ALL = tuple(range(32, 127))
PLAIN = tuple(a for a in ALL if a not in (34, 92))


def power(code, digit):
    unsigned = pow(int(code), 11 + digit, 2**64)
    return unsigned if unsigned < 2**63 else unsigned - 2**64


def coefficient(code, j=1):
    # Python integers. Subtraction happens *after* both signed decodes.
    if j == 0:
        return power(code, 0)
    return power(code, j) - power(code, 0)


def certify(codes):
    """Enumerate each decisive class pair. Zero DC contrast merges n constants."""
    n = len(codes)
    for j in range(10):
        g = [coefficient(a, j) for a in codes]
        assert len(set(g)) == n
        assert len({x - y for x in g for y in g}) == n * (n - 1) + 1
        sums = {x + y for x, y in combinations_with_replacement(g, 2)}
        assert len(sums) == n * (n + 1) // 2
        assert len({2 * x - s for x in g for s in sums}) == n * len(sums) - n + 1
        if j:
            assert power(32, j) == power(96, j)
    assert power(32, 0) != power(96, 0) and 32 in codes and 96 in codes
    # Exact count of distinct gap functions, independent of key or loss.
    pair = n * (n + 1) // 2
    aligned = n * pair
    dc = aligned - n + 1
    equilateral = n**3 - n + 1
    return {
        "alphabet": n,
        "ordered_nonzero_differences": n * (n - 1),
        "unordered_sums": pair,
        "dc_even": aligned,
        "dc_odd": dc,
        "equilateral": equilateral,
        "repeated": aligned,
        "bits_lost_repeating_eight": 8 * log2(equilateral / aligned),
        "totals": {
            str(d): {
                "nominal_log2": d * log2(n),
                **{
                    name: {
                        "maps": n ** (d - 30) * aligned * dc * block**8,
                        "log2": log2(n ** (d - 30) * aligned * dc * block**8),
                    }
                    for name, block in [
                        ("equilateral", equilateral),
                        ("repeated", aligned),
                    ]
                },
            }
            for d in (54, 57)
        },
    }


def twice_derivative(x, axis):
    """Two times the default np.gradient stencil on integer inputs."""
    y = np.moveaxis(x, axis, 0)
    out = np.empty_like(y)
    out[1:-1] = y[2:] - y[:-2]
    out[0] = 2 * (y[1] - y[0])
    out[-1] = 2 * (y[-1] - y[-2])
    return np.moveaxis(out, 0, axis)


def feature_rows(images, cosine):
    """4*9072*features(X) using integer stencils and a cosine table of period 756.

    With the modular cosine table the unreduced dot products fit int64.
    The high-precision enclosure uses an object array of Python integers.
    """
    x = np.asarray(images, dtype=np.int64)
    assert 0 <= x.min() and x.max() <= 255 and x.shape[1:] == (28, 28)
    dy = twice_derivative(x, 1)
    dx = twice_derivative(x, 2)
    operators = (
        2 * (dx - dy),
        twice_derivative(dy, 1),
        twice_derivative(dy, 2),
        twice_derivative(dx, 2),
    )
    y, col = np.indices((28, 28))
    k, odd, r = np.unravel_index(np.arange(57), (10, 2, 3))
    phase = 14 * (k // 3)[:, None, None] * col + 27 * (k % 3)[:, None, None] * y
    alpha = 252 * r[:, None, None]
    c0, c1, c2 = [cosine[(phase + j * alpha) % 756] for j in range(3)]
    s = (-1) ** odd[:, None, None]
    kernels = ((1 + s) * c0, c1, s * c1 + c2, s * c2)
    mult = np.where((col == 0) | (col == 27), 1, 2)
    return sum(
        (x * op * mult).reshape(len(x), -1) @ ker.reshape(57, -1).T
        for op, ker in zip(operators, kernels, strict=True)
    )


def certify_rank(images, d):
    """The span has dimension d-11 over the reals by a nonzero modular minor."""
    rows = feature_rows(images, tables()[0])[:, :d] % PRIME
    r = rank(rows)
    assert r == d - 11
    return r
