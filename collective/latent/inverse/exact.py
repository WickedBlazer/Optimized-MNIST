"""Finite certificates for the one-stroke inverse problem.

Reduction is a rejection test only. The verification asserts that the entire
survivor set is exactly the set of known identical representations.
"""

import json
from fractions import Fraction
from functools import cache
from math import isqrt
from pathlib import Path

import numpy as np

from seed import CRANMER, SHORT

from ..ranks import PRIME, fitted_keys, rank, tables
from .bar import INTEGER, PAIRS, design, expand, scaled_bar, triple_vectors

HERE = Path(__file__).parent
REDUCED = np.asarray(INTEGER % PRIME, dtype=np.int64)


def calibrate(y):
    """Recover A,B from k=2, or fail if the one-collision proof won't apply.

    Input is y in raw units, multiplied by 255^2 * 2^63. The observed example
    has integer scaling. A competing bar may have any positive real levels.
    """
    p = PRIME
    target = np.asarray(y % p, dtype=np.int64)
    i = int(np.flatnonzero(target)[0])
    u, v = PAIRS.T
    diff = (REDUCED[v] - REDUCED[u]) % p
    rem = (diff * target[i] - diff[:, i, None] * target) % p
    # Every letter difference is independent of y, so a one-term
    # explanation (including a repeated letter) is impossible.
    assert rem.any(axis=1).all()
    pivot = rem[np.arange(len(rem)), (rem != 0).argmax(axis=1)]
    inv = np.array([pow(int(x), -1, p) for x in pivot])
    lines = rem * inv[:, None] % p
    _, idx, count = np.unique(lines, axis=0, return_inverse=True, return_counts=True)
    assert np.array_equal(count[count > 1], [2])
    pairs = PAIRS[np.flatnonzero(idx.ravel() == count.argmax())]
    # A unique possible unordered pair remains. Check independence and
    # determine both oriented coefficients in exact characteristic zero.
    u, v = pairs.T
    first, second = INTEGER[v] - INTEGER[u]
    j = next(j for j in range(9) if first[j])
    det = first[j] * second - second[j] * first
    l = next(l for l in range(9) if det[l])
    r = Fraction(y[j] * second[l] - y[l] * second[j], det[l])
    s = Fraction(first[j] * y[l] - first[l] * y[j], det[l])
    assert np.array_equal(y, first * r + second * s)
    r, s = sorted([abs(r), abs(s)], reverse=True)
    assert r > 3 * s > 0
    a, b = isqrt(int(s)), isqrt(int((r - 3 * s) / 2))
    assert a * a == s and 2 * b * b + 3 * a * a == r
    return a, b


def residue_coefficients(k, a, b):
    c, s = tables()
    phase = 14 * (k // 3)
    S = int(c[phase]) * a * a % PRIME
    T = 8 * a * b * int(s[phase]) * pow(int(2 * s[252]), -1, PRIME) % PRIME
    return (2 * b * b + 3 * S) % PRIME, S, T


def packed(vals):
    assert PRIME**3 < 2**63
    return (vals[:, 0] * PRIME + vals[:, 1]) * PRIME + vals[:, 2]


@cache
def index():
    # Three coordinates are an efficient filter. Test all nine later.
    v = triple_vectors(REDUCED[:, :3]) % PRIME
    h = packed(v)
    order = np.argsort(h)
    return v, h[order], order


def matching_triples(x, r, s, partial):
    v, h, order = index()
    if partial:
        want = x[:3] * pow(r, -1, PRIME) % PRIME
        for i in np.flatnonzero((v == want).all(axis=1)):
            yield int(i), None
        return
    wants = (x[:3] - v * r) % PRIME * pow(s, -1, PRIME) % PRIME
    code = packed(wants)
    pos = h.searchsorted(code)
    active = np.flatnonzero(h[pos.clip(max=len(h) - 1)] == code)
    for i in active:
        for j in order[pos[i] : h.searchsorted(code[i], side="right")]:
            yield int(i), int(j)


def certify_block(block, k, a, b):
    r, s, t = residue_coefficients(k, a, b)
    x, y = (v % PRIME for v in scaled_bar(block, k, r, s, t, REDUCED))
    survivors = set()
    for ij in matching_triples(x, r, s, k == 9):
        for other in expand(*ij):
            X, Y = scaled_bar(other, k, r, s, t, REDUCED)
            if np.array_equal(X % PRIME, x) and np.array_equal(Y % PRIME, y):
                survivors.add(other)
    # At DC reversing either pair of tail letters is an exact symmetry.
    # At all other frequencies the tested keys have a unique survivor.
    expected = {block}
    if not k:
        expected = {
            block[0:1] + p + block[3:4] + q
            for p in [block[1:3], block[1:3][::-1]]
            for q in [block[4:6], block[4:6][::-1]]
        }
    assert survivors == expected, (block, k, survivors)
    return sorted(b.decode("ascii") for b in survivors)


def certify(key):
    # The observation generator supplies just the k=2 sine vector here.
    a, b = 117, 213
    y = scaled_bar(key[12:18], 2, 2 * b * b + 3 * a * a, a * a, 0, INTEGER)[1]
    levels = calibrate(y)
    assert levels == (a, b)
    blocks = [
        certify_block(key[i : i + 6], i // 6, *levels) for i in range(0, len(key), 6)
    ]
    return {"bar": levels, "blocks": blocks}


def run():
    keys = {"Cranmer": CRANMER, "Solstice": SHORT, **fitted_keys()}
    assert len(keys) == 12
    out = {"prime": PRIME, "position_ranks": {}, "keys": {}}
    for length in (54, 57):
        matrix = design(length, tables=tables())
        n = rank(matrix)
        assert n == matrix.shape[1]
        out["position_ranks"][str(length)] = n
    for name, key in keys.items():
        row = certify(key)
        print(name, row, flush=True)
        out["keys"][name] = row
    return out


if __name__ == "__main__":
    (HERE / "certificate.json").write_text(json.dumps(run(), indent=2) + "\n")
