"""Fixed-point enclosure of the ideal real cosine decoder for interior images.

All inequalities used for the enclosures use Python integers or fractions.
Input intensities are in raw 0..255 units. The ideal feature scale here is
4 * 9072 times the raw unnormalized FFT output, hence 4*sqrt(3) times the
feature scale from the note on the same inputs. No floating-point sine or
FFT enters a proof. Independent literal FFT comparisons are separate.
"""

from fractions import Fraction as F
from functools import lru_cache
from math import factorial

import numpy as np

from model import CODE

SCALE = 10**30
N = 2**63
WEIGHTS = np.array(
    [[(pow(b, k, 2 * N) + N) % (2 * N) - N for b in CODE] for k in range(11, 21)],
    dtype=object,
)
# Coefficient error numerators (4,2,4,2) times stencil row and column
# l1 bounds (8,4,4,4) sum to 64. Both one-sided boundary rows are inactive.
# Thus |feature| error <= 64 * 784 * max_pixel^2 / SCALE.
F_ERR = 64 * 784 * 255**2
J_ERR = 2 * 64 * 255
Q_ERR = 64


def atan_reciprocal(n):
    # Alternating series, absolute remainder <= first omitted term.
    return sum(F((-1) ** j, (2 * j + 1) * n ** (2 * j + 1)) for j in range(40))


@lru_cache(maxsize=1)
def cosine():
    """Round SCALE*cos(2*pi*j/756) to within 1 using Machin and Taylor."""
    pi = 16 * atan_reciprocal(5) - 4 * atan_reciprocal(239)
    assert 16 * F(1, 81 * 5**81) + 4 * F(1, 81 * 239**81) < F(1, 10**55)
    # Round pi to 44 decimal places. The arguments below are <= pi/2.
    pi = F(round(pi * 10**44), 10**44)
    assert F(2**62, factorial(62)) < F(1, 10**40)
    lut = []
    for k in range(190):
        z = 2 * pi * k / 756
        # Taylor through degree 61. Rounding plus both errors < 1 / SCALE.
        term = F(1)
        total = term
        for j in range(1, 31):
            term *= -z * z / ((2 * j - 1) * (2 * j))
            total += term
        lut.append(round(total * SCALE))

    def entry(k):
        k = min(k, 756 - k)
        return lut[k] if k <= 189 else -lut[378 - k]

    return np.array([entry(k) for k in range(756)], dtype=object)


@lru_cache(maxsize=1)
def kernel():
    y, x = np.indices((28, 28))
    u, v, b, r = np.indices((3, 3, 2, 3)).reshape(4, -1, 1, 1)
    p = 14 * u * x + 27 * v * y
    factor = np.where((x == 0) | (x == 27), 1, 2)
    c0, c1, c2 = [factor * cosine()[(p + 252 * j * r) % 756] for j in range(3)]
    s = (-1) ** b
    return ((1 + s) * c0, c1, s * c1 + c2, c2 * s)


def stencil(x, k):
    # All certificates require border width 2 identically zero. Periodic
    # stencils then agree on the active interior with NumPy's differences.
    def d(a, axis):
        return np.roll(a, -1, axis=axis) - np.roll(a, 1, axis=axis)

    if k == 0:
        return 2 * (d(x, -1) - d(x, -2))
    if k == 1:
        return d(d(x, -2), -2)
    if k == 2:
        return d(d(x, -1), -2)
    return d(d(x, -1), -1)


def interior(x):
    assert x.shape == (28, 28)
    assert not (x[:2].any() or x[-2:].any() or x[:, :2].any() or x[:, -2:].any())


def features_int(x):
    """Integer numerator. If x represents intensities times L, divide by SCALE*L²."""
    interior(x)
    q = np.asarray(x, dtype=object)
    assert all(type(a) is int for a in q.flat)
    mask = q != 0
    return sum(c[:, mask] @ (q * stencil(q, k))[mask] for k, c in enumerate(kernel()))


def jac_int(m, mask):
    """Jacobian times SCALE. Entry error at most J_ERR in numerator."""
    interior(m)
    interior(mask)
    m = m.astype(object)
    return sum(
        (c * stencil(m, k) + (-1 if k == 0 else 1) * stencil(c * m, k))[:, mask]
        for k, c in enumerate(kernel())
    )


def quadratic_int(weights, mask):
    """Symmetric part of weighted quadratic form times 2*N*SCALE."""
    interior(mask)
    eye = np.zeros((mask.sum(), 28, 28), dtype=np.int64)
    eye[:, mask] = np.eye(mask.sum(), dtype=np.int64)
    A = sum(
        (weights @ c[:, mask])[:, None] * stencil(eye, k)[:, mask].T
        for k, c in enumerate(kernel())
    )
    return A + A.T


def strict_margin(x, target, denominator=1):
    """Certified lower bound in the same units as 4 * 9072 times FFT."""
    assert min(x.flat) >= 0 and max(x.flat) <= 255 * denominator
    s = WEIGHTS @ features_int(x)
    gap = min(s[i] - s[target] for i in range(10) if i != target)
    lower = F(gap, N * SCALE * denominator**2) - F(108 * F_ERR, SCALE)
    assert lower > 0
    return lower
