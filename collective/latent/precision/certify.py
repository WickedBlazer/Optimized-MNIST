"""Target-specific stability certificates for the known-brightness bar.

Only the proposed left inverses use floating point. Integer checks enclose
their errors and every pruning decision, including observation rounding.
"""

import json
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from pathlib import Path

import numpy as np

from pairs.exact import SCALE, cosine
from seed import CRANMER, SHORT

from ..inverse.bar import INTEGER, design, expand, scaled_bar, triple_vectors

# Spectral table scale, high-precision observation scale and proposed inverse scale.
Q = 10**8
HIGH = 10**20
DUAL = 10**12
DENOM = 6 * SCALE**2
OBS = DENOM * HIGH**2
RADIUS = Fraction(1, 200)


@cache
def columns(length):
    """Map spectral rows x_k, y_k to bar gaps. Error <=1/SCALE per entry."""
    if length not in (54, 57):
        raise ValueError("Expected length 54 or 57")
    n = (length + 5) // 6
    c = cosine()
    s = c[(189 - np.arange(756)) % 756]
    v = design(length, tables=(c, s))
    # Real columns are -cos(phi)/(2sqrt(3)) and imaginary columns
    # -sin(phi)/2. Use cos(pi/6)=sqrt(3)/2 to avoid any irrational division.
    v[:, :n] *= -2 * int(c[63])
    v[:, n:] *= 3 * SCALE
    labels = [(k, False) for k in range(n)] + [(k, True) for k in range(1, n)]
    assert all(type(z) is int for z in v.flat)
    return dict(zip(labels, v.T, strict=True))


@dataclass
class Row:
    weights: np.ndarray
    norm: Fraction
    error: Fraction


@cache
def dual(length, known=()):
    """An approximate inverse on the remaining columns with proven row errors."""
    active = {label: v for label, v in columns(length).items() if label[0] not in known}
    v = np.column_stack(list(active.values()))
    proposal = np.linalg.pinv(v.astype(float) / DENOM)
    w = np.rint(proposal * DUAL).astype(np.int64).astype(object)
    size = np.sum(abs(w), axis=1)
    residual = w @ v - np.eye(len(active), dtype=object) * (DUAL * DENOM)
    error = np.sum(abs(residual), axis=1) + len(active) * 6 * SCALE * size
    assert all(type(z) is int for z in residual.flat)
    if max(error) >= DUAL * DENOM:
        raise ValueError("Proposal does not certify a left inverse")
    return {
        label: Row(w[i], Fraction(size[i], DUAL), Fraction(error[i], DUAL * DENOM))
        for i, label in enumerate(active)
    }


def amplification(length, k, imag=False, known=()):
    """Infinity gain for x_k or y_k, conditional on already resolved blocks."""
    rows = dual(length, tuple(sorted(known)))
    largest = max(r.norm for r in rows.values()) / (
        1 - max(r.error for r in rows.values())
    )
    row = rows[k, imag]
    return row.norm + row.error * largest


def table(q):
    return np.array(
        [[round(Fraction(int(z) * q, 2**63)) for z in row] for row in INTEGER],
        dtype=object if q == HIGH else np.int64,
    )


W = table(Q)
PRECISE = table(HIGH)


@cache
def multipliers(k, q=Q):
    """Approximate R, S, T at scale q with absolute errors below 1/q."""
    a, b = 117, 213
    psi = 14 * (k // 3)
    c = cosine()
    s = Fraction(a * a * int(c[psi]), 255**2 * SCALE)
    r = Fraction(2 * b * b, 255**2) + 3 * s
    t = Fraction(16 * a * b * int(c[189 - psi]) * int(c[63]), 3 * 255**2 * SCALE**2)
    result = tuple(round(z * q) for z in (r, s, t))
    assert 0 < result[0] < 3 * q and 0 < result[1] < q and 0 <= result[2] < 2 * q
    return result


def contribution(length, k, block):
    """One block's 19 x 9 gap table, in units of 1/OBS."""
    x, y = scaled_bar(block, k, *multipliers(k, HIGH), PRECISE)
    d = columns(length)
    out = np.outer(d[k, False], x)
    if k:
        out += np.outer(d[k, True], y)
    return out


def observations(key):
    """All spectral contributions. Error <=41/HIGH per design column."""
    return sum(
        contribution(len(key), i // 6, key[i : i + 6]) for i in range(0, len(key), 6)
    )


def rounded(gaps, length):
    """Integer hundredths, with a strict check against every rounding boundary."""
    center = (100 * gaps + OBS // 2) // OBS
    distance = abs(100 * gaps - center * OBS).max()
    error = 100 * len(columns(length)) * 41 * OBS // HIGH
    if 2 * (distance + error) >= OBS:
        raise ValueError("Ambiguous rounding")
    return center


@cache
def vectors():
    return triple_vectors(W)


def enumerate_real(k, target, r, s, tol):
    """All triple pairs inside the fixed-point real box. No float pruning."""
    v = vectors()
    if k == 9:
        ids = np.flatnonzero((abs(target - r * v) <= tol).all(axis=1))
        for i in ids:
            yield int(i), None
        return

    # Each row of V lies in [-8Q,8Q]^9. Eliminate impossible choices
    # for the first triple before forming any pairs.
    keep = np.flatnonzero((abs(target - r * v) <= tol + 8 * Q * s).all(axis=1))
    other = (s * v).T.copy()
    order = other[0].argsort()
    axis = other[0, order]
    for i in keep:
        need = target - r * v[i]
        lo = axis.searchsorted(need[0] - tol)
        hi = axis.searchsorted(need[0] + tol, side="right")
        rows = order[lo:hi]
        for j in range(1, 9):
            if not len(rows):
                break
            rows = rows[abs(other[j, rows] - need[j]) <= tol]
        for m in rows:
            yield int(i), int(m)


def box(row, residual, radius):
    """Enclose the estimated spectral row on the integer scale Q²."""
    center = ((row.weights @ residual) * Q**2) // (DUAL * OBS)
    uncertainty = row.norm * radius + 32 * row.error
    tol = int(uncertainty * Q**2) + 40 * Q + 1
    # All subsequent array arithmetic is signed int64. Even pessimistic
    # intermediate bounds are below 128 Q². Refuse larger search windows.
    if tol > Q**2 or abs(center).max() > 64 * Q**2:
        raise ValueError("Observation outside the certified arithmetic range")
    return center.astype(np.int64), tol


def compatible(length, known, k, residual, radius):
    """Necessary conditions for one new block after earlier choices."""
    rows = dual(length, known)
    real, tx = box(rows[k, False], residual, radius)
    if k:
        imag, ty = box(rows[k, True], residual, radius)
    r, s, t = multipliers(k)
    pairs = 0
    matches = []
    for pair in enumerate_real(k, real, r, s, tx):
        pairs += 1
        for other in expand(*pair):
            x, y = scaled_bar(other, k, r, s, t, W)
            assert abs(x - real).max() <= tx
            if k == 0 or abs(y - imag).max() <= ty:
                matches.append(other)
    return pairs, sorted(matches)


def search(length, center, radius):
    """Keep every key within radius of the supplied gap table in OBS units.

    The center may itself approximate an ideal response, so reserve an
    extra rounding allowance for it as well as all subtracted contributions.
    """
    order = [7, 1, 4, 2, 5, 8] + ([9] if length == 57 else []) + [3, 6, 0]
    trace = []
    fuzz = Fraction(2 * len(columns(length)) * 41, HIGH)

    def visit(chosen, residual):
        if len(chosen) == len(order):
            yield b"".join(chosen[j] for j in range(len(order)))
            return
        k = order[len(chosen)]
        known = tuple(sorted(chosen))
        pairs, matches = compatible(length, known, k, residual, radius + fuzz)
        trace.append(
            {
                "frequency": k,
                "parent": chosen[order[len(chosen) - 1]].decode("ascii")
                if chosen
                else None,
                "real_pairs": pairs,
                "matches": [z.decode("ascii") for z in matches],
            }
        )
        for block in matches:
            left = residual - contribution(length, k, block)
            yield from visit({**chosen, k: block}, left)

    return sorted(visit({}, center)), trace


def decode(length, hundredths):
    """Two-decimal recovery from a table of 19 x 9 signed integers."""
    if hundredths.shape != (19, 9) or not all(
        isinstance(x, (int, np.integer)) for x in hundredths.flat
    ):
        raise ValueError("Expected 19 by 9 integer hundredths")
    return search(length, hundredths.astype(object) * (OBS // 100), RADIUS)


def verify(key, result):
    """The four DC spellings are analytically equivalent on every image."""
    expected = {
        key[:1] + left + key[3:4] + right + key[6:]
        for left in (key[1:3], key[2:0:-1])
        for right in (key[4:6], key[5:3:-1])
    }
    if set(result) != expected or len(result) != len(expected):
        raise ValueError("Search failed to isolate the exact DC class")


def certify(key, radius=RADIUS):
    """Show that two error boxes around inequivalent spellings cannot overlap."""
    if not isinstance(radius, Fraction) or not 0 < radius <= RADIUS:
        raise ValueError("Use an exact positive fraction no larger than 1/200")
    gaps = observations(key)
    result, trace = search(len(key), gaps, 2 * radius)
    verify(key, result)
    return trace


def study(key):
    trace = certify(key)
    z = rounded(observations(key), len(key))
    result, applied = decode(len(key), z)
    verify(key, result)
    return {
        "worst_case": trace,
        "integer_hundredths": z.tolist(),
        "two_decimals": applied,
        "spellings": [s.decode("ascii") for s in result],
    }


def main():
    data = {"levels": [117, 213, 117], "radius": str(RADIUS)}
    for name, key in [("Solstice", SHORT), ("Cranmer", CRANMER)]:
        data[name] = study(key)
        print(name, data[name]["spellings"], flush=True)
    Path(__file__).with_name("certificate.json").write_text(
        json.dumps(data, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
