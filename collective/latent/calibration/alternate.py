"""Can another pair of intensities mimic the response at two decimal places?

Exclude the known-brightness case here. That is checked by precision.certify.
"""

import json
from collections import Counter
from fractions import Fraction
from functools import cache
from pathlib import Path

import numpy as np

from collective.latent.inverse.bar import design, expand, scaled_bar
from collective.latent.precision.certify import Q, W, enumerate_real
from pairs.exact import SCALE, cosine
from seed import CRANMER, SHORT

from .levels import possible

HERE = Path(__file__).parent
L = 10**12
RADIUS = Fraction(1, 200)
TOL = 2 * RADIUS + Fraction(2, 100000)
ORDER = (7, 1, 4, 2, 5, 8, 9, 3, 6, 0)


@cache
def matrix(n):
    lut = cosine()
    c = lut[(189 - np.arange(756)) % 756]
    d = design(n, tables=(lut, c))
    v = (n + 5) // 6
    d[:, :v] *= -2 * int(lut[63])
    d[:, v:] *= 3 * SCALE
    # Each column is -cos/(2sqrt(3)) or -sin/2.
    return (d * L + 3 * SCALE**2) // (6 * SCALE**2)


@cache
def eliminator(n, prior, tolerance):
    """Integer rows for solving the next pair and for rejecting prior blocks."""
    d = matrix(n)
    size = (n + 5) // 6
    labels = [(k, False) for k in range(size)] + [(k, True) for k in range(1, size)]
    k = next(i for i in ORDER if i < size and i not in prior)
    want = [i for i, pair in enumerate(labels) if pair[0] == k]
    known = [i for i, pair in enumerate(labels) if pair[0] in prior]
    free = [i for i in range(len(labels)) if i not in known]
    sub = d[:, free].astype(float) / L
    inv = np.linalg.pinv(sub)
    # Float only proposes multiplier rows. They do not have to be correct.
    p = np.vstack((inv[[free.index(i) for i in want]], np.eye(len(d)) - sub @ inv))
    p = np.rint(p * L).astype(np.int64).astype(object)
    m = p @ d
    for i, j in enumerate(want):
        m[i, j] -= L**2
    radius = (
        abs(p).sum(1) * L * tolerance.numerator * Q**2 // tolerance.denominator
        + abs(m[:, free]).sum(1) * 54 * Q**2
    )
    return k, len(want), [labels[i] for i in known], m[:, known], radius, p


@cache
def params(k, a, b):
    p = 14 * (k // 3)
    lut = cosine()
    s = Fraction(a * a * int(lut[p]), 255**2 * SCALE)
    r = Fraction(2 * b * b, 255**2) + 3 * s
    t = Fraction(16 * a * b * int(lut[189 - p]) * int(lut[63]), 3 * 255**2 * SCALE**2)
    return tuple(round(z * Q) for z in (r, s, t))


@cache
def base(key, k):
    return scaled_bar(key[k * 6 : k * 6 + 6], k, *params(k, 117, 213), W)


def visit(n, a, b, done, counts, center_table, tolerance):
    """Outer approximation. Emit every full string passing the integer test."""
    prior = tuple(sorted(done))
    if len(prior) == (n + 5) // 6:
        coeff = np.vstack(
            [done[i][0] for i in prior] + [done[i][1] for i in prior if i]
        )
        peak = abs(matrix(n) @ coeff.astype(object) - center_table).max()
        if peak * tolerance.denominator <= L * Q**2 * tolerance.numerator:
            yield b"".join(done[i][2] for i in prior)
        else:
            counts["direct"] += 1
        return
    k, wanted, known, m, radius, p = eliminator(n, prior, tolerance)
    vals = np.array([done[j][int(im)] for j, im in known], dtype=object).reshape(-1, 9)
    adjust = p @ center_table - m @ vals
    # Combinations orthogonal to all remaining blocks (up to the residual).
    if (abs(adjust[wanted:]).max(1) > radius[wanted:]).any():
        counts["projection"] += 1
        return
    vectors = []
    errors = []
    for i in range(wanted):
        center = adjust[i] // L**2
        tol = int(radius[i] // L**2) + 1
        if (abs(center) > 54 * Q**2 + tol).any():
            counts["outside"] += 1
            return
        assert tol < 8 * Q**2 and (abs(center) < 64 * Q**2).all()
        vectors.append(center.astype(np.int64))
        errors.append(tol)
    r, s, t = params(k, a, b)
    assert 0 < r <= 5 * Q and 0 < s <= Q and abs(t) <= 5 * Q
    counts[f"tested_{k}"] += 1
    for ij in enumerate_real(k, vectors[0], r, s, errors[0]):
        for block in expand(*ij):
            x, y = scaled_bar(block, k, r, s, t, W)
            assert abs(x - vectors[0]).max() <= errors[0]
            if k and abs(y - vectors[1]).max() > errors[1]:
                continue
            counts[f"passed_{k}"] += 1
            yield from visit(
                n, a, b, {**done, k: (x, y, block)}, counts, center_table, tolerance
            )


def audit(key):

    from collective.latent.precision.certify import amplification

    assert amplification(len(key), 2, True) < Fraction(11, 2) and Q == 10**8
    options = possible(key, Fraction(55, 1000))
    assert [117, 213] in options
    counts = Counter()
    blocks = [base(key, k) for k in range((len(key) + 5) // 6)]
    coeff = np.vstack([row[0] for row in blocks] + [row[1] for row in blocks[1:]])
    center = matrix(len(key)) @ coeff.astype(object)
    for a, b in options:
        if (a, b) != (117, 213):
            for candidate in visit(len(key), a, b, {}, counts, center, TOL):
                raise AssertionError(f"Unresolved alternative at {a},{b}: {candidate}")
    return {"possible_after_y2": options, "branches": dict(counts)}


if __name__ == "__main__":
    out = {}
    for name, key in [("Solstice", SHORT), ("Cranmer", CRANMER)]:
        r = audit(key)
        print(name, len(r["possible_after_y2"]), r["branches"], flush=True)
        out[name] = r
    (HERE / "alternate.json").write_text(json.dumps(out, indent=2) + "\n")
