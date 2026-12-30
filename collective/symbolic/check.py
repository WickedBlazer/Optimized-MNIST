"""Why exact symbolic scores and ordinary floating-point scores are different experiments."""

import json
from fractions import Fraction
from functools import cache
from itertools import permutations
from math import gcd
from pathlib import Path

import numpy as np

from collective.data import mnist
from collective.latent.ranks import PERIOD, PRIME, rank
from collective.layout_fit.alphabet import ALL, coefficient, twice_derivative
from collective.layout_fit.probe import pack
from seed import CRANMER, SHORT, features, weights

HERE = Path(__file__).parent
ROWS = (0, 1, 71)
N = PERIOD


@cache
def cyclotomic(n):
    """Exact monic polynomial for primitive nth roots. Lowest power first."""
    f = np.zeros(n + 1, dtype=object)
    f[-1] = 1
    f[0] = -1
    for d in range(1, n):
        if n % d:
            continue
        g = cyclotomic(d)
        q = np.zeros(len(f) - len(g) + 1, dtype=object)
        for i in reversed(range(len(q))):
            q[i] = f[i + len(g) - 1]
            f[i : i + len(g)] -= q[i] * g
        assert not any(f)
        f = q
    return f


@cache
def twice_cosines():
    """2 cos(2π r/756) = z^r + z^(-r) in the power basis of a primitive root z."""
    p = cyclotomic(N)
    d = len(p) - 1
    x = np.zeros((N + 1, d), dtype=object)
    x[0, 0] = 1
    for r in range(N):
        x[r + 1, 1:] = x[r, :-1]
        x[r + 1] -= x[r, -1] * p[:-1]
    assert d == 216 and np.array_equal(x[0], x[-1])
    rows = x[:-1] + x[:0:-1]
    assert np.abs(rows).max() <= 10
    return rows.astype(np.int64)


def integers(images):
    """Coefficient tables for 8·9072 times each raw FFT feature, all inputs integral."""
    assert images.dtype == np.uint8
    x = images.astype(np.int64)
    y, col = np.indices((28, 28))
    mult = np.where((col == 0) | (col == 27), 1, 2)
    dy, dx = twice_derivative(x, 1), twice_derivative(x, 2)
    L = 2 * (dx - dy)
    yy = twice_derivative(dy, 1)
    yx = twice_derivative(dy, 2)
    xx = twice_derivative(dx, 2)
    cos = twice_cosines()
    block = []
    for j in range(57):
        k, h = divmod(j, 6)
        u, v = divmod(k, 3)
        phi = 14 * col * u + 27 * y * v
        theta = 252 * (h % 3)
        s = 1 if h < 3 else -1
        total = np.zeros((len(x), cos.shape[1]), np.int64)
        for index, z in enumerate(((1 + s) * L, yy + s * yx, yx + s * xx)):
            b = (x * z * mult).reshape(len(x), -1)
            C = cos[((phi + index * theta) % N).ravel()]
            total += b @ C
        block.append(total)
    return np.stack(block, axis=-1)


def basis(A):
    """Use half of feature 4 so the reduced weight is an integer."""
    n = A.shape[-1]
    keep = [0, 1, 3] + [j for j in range(6, n) if j % 6 != 5]
    b = A[..., keep].copy()
    assert not np.any(b[..., 2] % 2)
    b[..., 2] //= 2
    return b


def independent(A):
    """Row indices in a nonsingular minor, selected by finite reduction."""
    a = (A.T % PRIME).copy()
    pivots = []
    for j in range(a.shape[1]):
        i = len(pivots)
        rows = np.flatnonzero(a[i:, j])
        if not len(rows):
            continue
        k = i + rows[0]
        a[[i, k]] = a[[k, i]]
        a[i, j:] = a[i, j:] * pow(int(a[i, j]), -1, PRIME) % PRIME
        a[i + 1 :, j:] = (a[i + 1 :, j:] - a[i + 1 :, j, None] * a[i, j:]) % PRIME
        pivots.append(j)
        if len(pivots) == len(a):
            return pivots
    raise ValueError("Did not certify full column rank.")


def solve(A, Y):
    """Fraction-free integer elimination followed by rational back substitution."""
    rows = independent(A)
    b = np.column_stack([A[rows], Y[rows]]).astype(object)
    n = len(rows)
    old = 1
    for k in range(n - 1):
        nz = k + np.flatnonzero(b[k:, k])[0]
        b[[k, nz]] = b[[nz, k]]
        a = b[k, k]
        v = b[k + 1 :, k + 1 :] * a - b[k + 1 :, k, None] * b[k, k + 1 :]
        assert not np.any(v % old)
        b[k + 1 :, k + 1 :] = v // old
        old = a
    out = np.zeros((n, b.shape[1] - n), dtype=object)
    for k in reversed(range(n)):
        r = b[k, n:] - b[k, k + 1 : n] @ out[k + 1 :]
        out[k] = [Fraction(q, b[k, k]) for q in r]
    assert np.array_equal(A.astype(object) @ out, Y)
    return out


def two_images(A, key):
    """Can the one-dimensional ambiguity hit a second valid digit-0 coefficient?"""
    d = len(key)
    a = A[[0, 2], :, :d]
    b = basis(a)
    assert not np.any(b[:, 1:, :3])
    dc = b[:, 0, :3].astype(object)
    cross = [
        dc[0, j] * dc[1, k] - dc[0, k] * dc[1, j] for j, k in ((1, 2), (2, 0), (0, 1))
    ]
    vector = np.array([t // gcd(*cross) for t in cross], dtype=object)
    assert vector[0] != 0 and not np.any(dc @ vector)
    design = b.reshape(-1, b.shape[-1])
    assert rank(design) == d - 12 and rank(design[:, 1:]) == d - 12
    collisions = []
    for j in range(10):
        vals = [coefficient(c, j) for c in ALL]
        diffs = [x - y for x, y in permutations(vals, 2)]
        assert len(diffs) == 95 * 94
        collisions.append(sum(int(delta % vector[0] == 0) for delta in diffs))
    assert not any(collisions)
    # Decode by trying each possible first coefficient. Use a particular
    # rational solution with first coefficient fixed at zero, plus the null line.
    score = a.reshape(-1, d).astype(object) @ weights(key)[0].astype(object)
    part = solve(design[:, 1:], score[:, None])[:, 0]
    recovered = []
    for v in ALL:
        g = coefficient(v, 0)
        step = Fraction(g, vector[0])
        last = part[:2] + step * vector[1:]
        if all(item.denominator == 1 for item in last):
            recovered.append([g, *last, *part[2:]])
    assert len(recovered) == 1
    np.testing.assert_array_equal(recovered[0], pack(weights(key).astype(object))[0])
    return {
        "dc_rows": dc.tolist(),
        "primitive_null": vector.tolist(),
        "rank": rank(design),
        "multiples_in_ordered_differences": collisions,
        "admissible_first_letters": len(recovered),
    }


def precision(A, d, n=93):
    """Bound the precision cost of digit-0 score identification for a finite book."""
    # A is the integer table of 8*9072*f. Bound differences in every conjugate.
    D = 8 * 9072 * 2**63
    m = int(np.abs(A[[0, 2], :, :d]).sum((1, 2)).max())
    B = (2**64 - 1) * m
    # Degree 108 in the maximal real field. For fixed-point rounding, a cell
    # of width smaller than 1 / (D B^107) cannot contain both observations.
    fraction_bits = (D * B**107).bit_length()
    aligned = n * n * (n + 1) // 2
    maps = n ** (d - 30) * aligned * (aligned - n + 1) * (n**3 - n + 1) ** 8
    return {
        "symbols": n,
        "maximum_row_l1": m,
        "B": B,
        "D": D,
        "sufficient_fraction_bits": fraction_bits,
        "necessary_bits_per_score": ((maps - 1).bit_length() + 1) // 2,
    }


def verify(images):
    C = integers(images)
    root = np.exp(2j * np.pi / N)
    real = np.real(root ** np.arange(C.shape[1]))
    observed = np.einsum("ijk,j->ik", C, real) / (8 * 9072)
    direct = np.stack([features(x) for x in images])
    np.testing.assert_allclose(observed, direct, atol=1e-8, rtol=1e-11)
    result = {
        "max_score_feature_discrepancy": float(np.max(abs(observed - direct))),
        "arbitrary": {},
        "dc_intercept_zero": {},
        "two_images": {},
        "precision": {},
    }
    for key in (SHORT, CRANMER):
        d = len(key)
        result["two_images"][str(d)] = two_images(C, key)
        result["precision"][str(d)] = [precision(C, d, n) for n in (93, 95)]
        a = C[:, :, :d].reshape(-1, d)
        b = basis(a)
        np.testing.assert_array_equal(a[:432, 0] + 2 * a[:432, 1], 0)
        assert np.any(a[432:, 0] + 2 * a[432:, 1])
        scores = a.astype(object) @ weights(key).T.astype(object)
        # Each column of Y is one scalar score, with 216 integer entries per image.
        U = solve(b, scores)
        original = pack(weights(key).astype(object)).T
        np.testing.assert_array_equal(U, original)
        assert rank(b) == d - 11
        small = b[:432, 1:]
        reduced = solve(small, scores[:432])
        original[1] -= 2 * original[0]
        np.testing.assert_array_equal(reduced, original[1:])
        result["arbitrary"][str(d)] = {
            "rank": rank(b),
            "terms": len(b),
            "independent_DC": rank(b[:, :3]),
            "score_table_abs_bits": max(abs(v).bit_length() for v in scores.ravel()),
            "recovered": len(U.T),
        }
        result["dc_intercept_zero"][str(d)] = {
            "rank": rank(small),
            "terms": len(small),
            "independent_DC": rank(small[:, :2]),
            "recovered": len(reduced.T),
        }
    return result


def run():
    images, labels = mnist(0, max(ROWS) + 1)
    return {
        "mnist_rows": list(ROWS),
        "labels": labels[list(ROWS)].tolist(),
        "ordinary_images": verify(images[list(ROWS)]),
    }


if __name__ == "__main__":
    result = run()
    print(result)
    (HERE / "check.json").write_text(json.dumps(result, indent=2) + "\n")
