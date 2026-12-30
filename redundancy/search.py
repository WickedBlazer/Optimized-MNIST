"""Exhaustive train-only control for the 52–54 block. All indices in the code start at 0."""

import ctypes as ct
import json
import subprocess
import tempfile
from functools import cache
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

from golf.features import features
from seed import CRANMER, PRINTABLE, weights

HERE = Path(__file__).parent
BOOK = weights(PRINTABLE).T / float(2**63)
PHASES = np.array([[1, 0], [0, 1], [-1, -1]])


def contexts(f, labels, start=51):
    """Keep 54 of the 57 characters fixed. Select a rival once per image."""
    w = weights(CRANMER).T / float(2**63)
    target = w[start : start + 3].copy()
    w[start : start + 3] = 0
    base = f @ w
    t = f[:, start : start + 3]
    np.testing.assert_allclose(t[:, :2] @ PHASES.T, t, atol=2e-11, rtol=0)
    s = base + t @ target
    rows = np.arange(len(labels))
    s[rows, labels] = np.inf
    rival = s.argmin(1)
    return t[:, :2], base, labels, rival


def error_tables(ctx, q):
    """For each true digit and fixed competitor, count guaranteed losses on a grid."""
    x, base, labels, rival = ctx
    grid = {}
    # A slope sums at most three differences of numbers between -1 and 1.
    z = np.arange(-6 * q, 6 * q + 1) / q
    for i, j in combinations(range(10), 2):
        rows = np.flatnonzero(
            ((labels == i) & (rival == j)) | ((labels == j) & (rival == i))
        )
        if not len(rows):
            continue
        # Use j minus i for both orders, flipping the features when truth is j.
        a, b = (x[rows] * np.where(labels[rows, None] == i, 1, -1)).T
        v = (
            base[rows, rival[rows]]
            - base[rows, labels[rows]]
            + (abs(a) + abs(b)) / (2 * q)
            + 1e-8
        )
        # For fixed first slope losses on the second grid form a prefix or
        # suffix. Histogram the change points, then take one cumulative sum.
        changes = np.zeros((len(z), len(z) + 1), dtype=np.int32)
        tiny = abs(b) < 1e-12
        if tiny.any():
            changes[:, 0] += (
                v[tiny] + z[:, None] * a[tiny] + 6 * abs(b[tiny]) < 0
            ).sum(1)
        for sign in (1, -1):
            select = b * sign >= 1e-12
            cut = (-v[select] - z[:, None] * a[select]) / b[select]
            index = np.searchsorted(z, cut, side="left" if sign == 1 else "right")
            if sign == 1:
                changes[:, 0] += int(select.sum())
            np.add.at(changes, (np.arange(len(z))[:, None], index), -sign)
        grid[i, j] = changes[:, :-1].cumsum(axis=1, dtype=np.int32)
    return grid


@cache
def accumulator():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "grid.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(HERE / "grid.cpp"),
                "-o",
                str(path),
            ],
            check=True,
        )
        call = ct.CDLL(str(path)).accumulate
    real = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    integer = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    call.argtypes = [ct.c_int] * 3 + [real] * 3 + [integer] * 2
    call.restype = None
    return call


def lower_bound(layout, grid, q, book=BOOK):
    """Return one lower bound on the training error count for each string."""
    n = len(book)
    assert len(layout) in (2, 3) and layout.shape[1] == 2
    errors = np.zeros((n,) * len(layout), dtype=np.int32)
    add = accumulator()
    for (i, j), table in grid.items():
        assert table.shape == (12 * q + 1, 12 * q + 1)
        delta = q * (book[:, j] - book[:, i])
        terms = [np.ascontiguousarray(delta[:, None] * v) for v in layout]
        if len(terms) == 2:
            terms.append(np.zeros((1, 2)))
        add(n, len(terms[2]), 6 * q, *terms, table, errors)
    return errors


def optimize(ctx, layout, grid, q, book=BOOK, minimum=0):
    """Check all candidates that can tie or beat the best seen so far."""
    lower = lower_bound(layout, grid, q, book)
    x, base, labels, _ = ctx
    best = len(labels) - minimum
    ties = []
    n = 0
    eligible = np.flatnonzero(lower <= best)
    for flat in eligible[np.argsort(lower.ravel()[eligible], kind="stable")]:
        if lower.flat[flat] > best:
            break
        ids = np.array(np.unravel_index(flat, lower.shape))
        scores = base + x @ (layout.T @ book[ids])
        errors = int(np.count_nonzero(scores.argmin(1) != labels))
        assert lower.flat[flat] <= errors
        n += 1
        if errors < best:
            ties = []
            best = errors
        if errors == best:
            ties.append(bytes((ids + 32).tolist()).decode("ascii"))
    if ties:
        return {
            "layout": layout.tolist(),
            "strings": lower.size,
            "fully_scored": n,
            "correct": len(labels) - best,
            "keys": ties,
        }
    return {
        "layout": layout.tolist(),
        "strings": lower.size,
        "fully_scored": n,
        "correct_below": minimum,
    }


def layouts():
    yield "shared", PHASES
    for i, j in combinations(range(3), 2):
        yield f"two_{i + 52}_{j + 52}", PHASES[[i, j]]
    for i, j in permutations(range(3), 2):
        for sign in [-1, 1]:
            label = "minus" if sign == -1 else "plus"
            yield (
                f"{label}_{i + 52}_{j + 52}",
                np.array([PHASES[i], PHASES[j], sign * PHASES[i]]),
            )
    # Offer the duplicated-feature family every independent sign for free.
    # Swapping the two letters on i allows the mixed case to start positive.
    for i, j in permutations(range(3), 2):
        for a, b, c in [(1, -1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, -1)]:
            yield (
                f"signed_{a * (52 + i):+}_{b * (52 + j):+}_{c * (52 + i):+}",
                np.array([a * PHASES[i], b * PHASES[j], c * PHASES[i]]),
            )


def run(f, y, q=16):
    ctx = contexts(f, y)
    grid = error_tables(ctx, q)
    rows = {}
    best = 0
    for name, layout in layouts():
        entry = optimize(
            ctx, layout, grid, q, minimum=best if name.startswith("signed") else 0
        )
        rows[name] = entry
        if name.split("_")[0] in ("minus", "plus", "signed"):
            best = max(best, entry.get("correct", 0))
        print(name, entry.get("correct"), entry.get("keys"), flush=True)
    return {
        "dataset": "MNIST training",
        "size": len(y),
        "grid_steps_per_unit": q,
        "results": rows,
    }


if __name__ == "__main__":
    with np.load("data/mnist.npz") as data:
        result = run(features(data["x_train"], length=57), data["y_train"])
    (HERE / "search.json").write_text(json.dumps(result, indent=2) + "\n")
