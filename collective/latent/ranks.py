"""Exact lower bounds for translated score-difference ranks via finite reduction.

Use only integer powers already wrapped by the classifier. Cosines and sines
live in the 756th cyclotomic field. A nonzero minor after reducing a primitive
root modulo a prime certifies a nonzero characteristic-zero minor.
"""

import json
from functools import cache
from itertools import product
from math import isqrt
from pathlib import Path

import numpy as np

from seed import CRANMER, PRINTABLE, SHORT, weights

from .model import COS, L, M, P, Q, coordinates, design

HERE = Path(__file__).parent
GRID = list(product(range(-1, 2), repeat=2))
EIGHT = GRID[1:-1] + [(0, 2)]
THREE = [(0, 1), (1, 0), (1, 2)]
PRIME = 999433
ROOT = 155565
PERIOD = 756


@cache
def tables():
    p = PRIME
    assert all(p % i for i in range(2, isqrt(p) + 1))
    assert pow(ROOT, PERIOD, p) == 1
    assert all(pow(ROOT, PERIOD // q, p) != 1 for q in (2, 3, 7))
    roots = np.array([pow(ROOT, i, p) for i in range(PERIOD)], dtype=np.int64)
    c = (roots + roots[-np.arange(PERIOD)]) * pow(2, -1, p) % p
    s = c[(np.arange(PERIOD) - 189) % PERIOD]
    assert np.all((c * c + s * s) % p == 1)
    return c, s


@cache
def response(length, dy, dx):
    """One independent 54/57 by 66/72 feature response, without weights."""
    c, s = tables()
    (k, d, r), _ = coordinates(length)
    phase = (14 * (k // 3) * dx + 27 * (k % 3) * dy) % PERIOD
    cr = np.where(r == COS, c[phase], -s[phase])
    sr = np.where(r == COS, s[phase], c[phase])
    out = []
    for i in range(length):
        group, off = divmod(i, 6)
        turn = 252 * (off % 3)
        if off < 3:
            row = 2 * (d == L) * cr + c[turn] * (d == P) * cr - s[turn] * (d == Q) * sr
        else:
            row = c[turn] * (d == Q) * cr - s[turn] * (d == M) * sr
        out.append(np.where(k == group, row, 0) % PRIME)
    return np.array(out)


def reduced(key, shifts):
    w = weights(key) % PRIME
    contrasts = (w[:9] - w[9]) % PRIME
    return np.vstack(
        [contrasts @ response(len(key), dy, dx) % PRIME for dy, dx in shifts]
    )


def rank(matrix):
    a = np.asarray(matrix, dtype=np.int64) % PRIME
    row = 0
    for i in range(a.shape[1]):
        pivots = np.flatnonzero(a[row:, i])
        if not len(pivots):
            continue
        j = row + int(pivots[0])
        a[[row, j]] = a[[j, row]]
        a[row, i:] = a[row, i:] * pow(int(a[row, i]), -1, PRIME) % PRIME
        a[row + 1 :, i:] = (
            a[row + 1 :, i:] - a[row + 1 :, i, None] * a[row, i:]
        ) % PRIME
        row += 1
    return row


def fitted_keys():
    data = json.loads((HERE.parent / "refit" / "keys.json").read_text())
    return {
        str(r["seed"]): r["key"].encode("ascii")
        for r in data["fits"]
        if r["book"] == "powers"
    }


def analyze(key):
    _, hidden = coordinates(len(key))
    repeated = [j + 1 for j in range(10, 54, 6) if key[j] == key[j + 1]]
    # Identical odd letters annihilate both quadratures of M under translation.
    # A zero first letter in a partial final even triple removes a complex channel.
    dropped = len(repeated) + int(len(key) == 57 and key[54] == 64)
    upper = len(hidden) - 2 * dropped
    visible = upper - int(hidden.sum()) + dropped
    hidden_upper = int(hidden.sum()) - dropped
    grid = rank(reduced(key, GRID))
    eight = rank(reduced(key, EIGHT))
    three = rank(reduced(key, THREE)[:, hidden])
    one = rank(reduced(key, [(1, 1)])[:, hidden])
    assert eight == upper and three == hidden_upper and one == 9
    # The shared first column on harmonics one and two forces the grid failure.
    x_alias = key[18] == key[36] and key[18] != 64
    assert grid == upper - int(x_alias)
    s = np.linalg.svd(design(key, EIGHT), compute_uv=False)
    return {
        "equal_odd_positions": repeated,
        "grid_rank": grid,
        "eight_rank": eight,
        "after_one_diagonal_at_fixed_F": one,
        "after_three_at_fixed_F": three,
        "visible_effective": visible,
        "eight_condition_on_active_subspace": float(s[0] / s[eight - 1]),
    }


def substitution_test(key):
    """Challenge the single-slot rule against all 95 symbols at position 19."""
    # At positions 19,37 one letter controls each pure-horizontal first
    # even phase. The rank test *must* attain the stated upper bounds.
    assert all(key[j] != 64 for j in (18, 36))
    rivals = {key[36]}
    if len(key) == 57:
        assert key[54] == 64
        rivals.update(key[55:57])
    baseline = rank(reduced(key, EIGHT))
    aliased = []
    for code in PRINTABLE:
        new = key[:18] + bytes([code]) + key[19:]
        orbit = rank(reduced(new, EIGHT))
        grid = rank(reduced(new, GRID))
        assert orbit == baseline - 2 * int(code == 64)
        assert grid == orbit - int(code in rivals)
        if grid < orbit:
            aliased.append(chr(code))
    return {
        "evaluated": len(PRINTABLE),
        "alias_symbols": aliased,
        "special_zero": "@",
        "full_rank_except_zero": baseline,
    }


def run():
    keys = {
        "Cranmer": CRANMER,
        "Solstice": SHORT,
        "Cranmer19K": CRANMER[:18] + b"K" + CRANMER[19:],
        "Solstice19&": SHORT[:18] + b"&" + SHORT[19:],
        **fitted_keys(),
    }
    report = {name: analyze(key) for name, key in keys.items()}
    return {
        "prime": PRIME,
        "primitive_root": ROOT,
        "grid": GRID,
        "eight": EIGHT,
        "three": THREE,
        "keys": report,
        "position_19": {
            name: substitution_test(key)
            for name, key in keys.items()
            if name not in ["Cranmer19K", "Solstice19&"]
        },
    }


if __name__ == "__main__":
    result = run()
    (HERE / "ranks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
