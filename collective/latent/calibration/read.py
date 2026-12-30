"""Decode a 19 x 9 table of signed integer hundredths, without the intensities."""

import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from collective.latent.inverse.bar import INTEGER, PAIRS
from collective.latent.precision.certify import DUAL, dual, verify
from seed import CRANMER, SHORT

from . import alternate, levels

HERE = Path(__file__).parent


def decode(length, hundredths):
    if hundredths.shape != (19, 9) or not all(
        isinstance(x, (int, np.integer)) for x in hundredths.flat
    ):
        raise ValueError("Expected 19 by 9 integer hundredths")
    h = np.array([int(i) for i in hundredths.flat], dtype=object).reshape(19, 9)
    # An interval for the second sine coefficient, in units of 1/100000.
    row = dual(length)[2, True]
    y = ((row.weights @ h) * levels.Q + 50 * DUAL) // (100 * DUAL)
    assert np.max(abs(y)) < 24 * levels.Q
    tol = levels.Q * (row.norm / 200 + 54 * row.error) + Fraction(7, 2)
    u, v = PAIRS.T
    d = levels.nearest(INTEGER[v] - INTEGER[u], 2**63)
    book = np.vstack([d, -d, np.zeros((1, 9), dtype=np.int64)])
    guesses = levels.scan(book, y, int(tol) + 1)
    counts = Counter()
    results = []
    center = h * (alternate.L * alternate.Q**2 // 100)
    for a, b in guesses:
        for key in alternate.visit(length, a, b, {}, counts, center, alternate.TOL / 2):
            results.append((a, b, key))
    return sorted(results), {"options": guesses, "branches": dict(counts)}


if __name__ == "__main__":
    data = json.loads((HERE.parent / "precision/certificate.json").read_text())
    out = {}
    for name, target in [("Solstice", SHORT), ("Cranmer", CRANMER)]:
        table = np.array(data[name]["integer_hundredths"])
        result, trace = decode(len(target), table)
        assert {(a, b) for a, b, _ in result} == {(117, 213)}
        verify(target, [s for _, _, s in result])
        out[name] = {
            **trace,
            "decoded": [[a, b, k.decode("ascii")] for a, b, k in result],
        }
        print(name, len(trace["options"]), result, flush=True)
    (HERE / "read.json").write_text(json.dumps(out, indent=2) + "\n")
