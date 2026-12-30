"""Exclude other byte levels even if the bar scores are slightly inaccurate."""

import ctypes
import json
import subprocess
from fractions import Fraction
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from collective.latent.inverse.bar import INTEGER, PAIRS, columns
from collective.latent.precision.certify import amplification
from seed import CRANMER, SHORT

HERE = Path(__file__).parent
Q = 100000
N = 255**2


@cache
def library():
    with TemporaryDirectory() as temp:
        dll = Path(temp) / "levels.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(HERE / "levels.cpp"),
                "-o",
                str(dll),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(dll))
    array = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    bitmap = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    lib.candidates.argtypes = [ctypes.c_int, array, array, ctypes.c_int64, bitmap]
    lib.candidates.restype = None
    return lib


def scan(table, y, tol):
    table = np.ascontiguousarray(table, dtype=np.int64)
    y = np.ascontiguousarray(y, dtype=np.int64)
    assert table.shape == (len(table), 9) and 0 < len(table) < 10000
    assert y.shape == (9,) and 0 <= tol <= Q
    assert table.min() >= -4 * Q and table.max() <= 4 * Q
    assert y.min() >= -24 * Q and y.max() <= 24 * Q
    bitmap = np.zeros((256, 256), np.uint8)
    library().candidates(len(table), table, y, tol, bitmap)
    return np.argwhere(bitmap).tolist()


def nearest(v, den):
    return np.asarray((2 * Q * v + den) // (2 * den), dtype=np.int64)


def possible(key, delta=Fraction(55, 10000)):
    """Superset for y_2 residual <= delta, all unrounded targets exact."""
    assert isinstance(delta, Fraction)
    a, b = 117, 213
    u, v = PAIRS.T
    diffs = nearest(INTEGER[v] - INTEGER[u], 2**63)
    table = np.vstack([diffs, -diffs, np.zeros((1, 9), dtype=np.int64)])
    _, _, d, h, _ = columns(key[12:18], INTEGER)
    target = nearest((2 * b * b + 3 * a * a) * d + a * a * h, N * 2**63)
    # Round one response to 1/(2Q), and two columns with multipliers <=5 and <=1.
    tol = Q * delta + Fraction(7, 2)
    return scan(table, target, tol.numerator // tol.denominator + 1)


def run():
    rows = {}
    for name, key in [("Solstice", SHORT), ("Cranmer", CRANMER)]:
        gain = amplification(len(key), 2, True)
        assert gain < Fraction(11, 2)
        levels = possible(key)
        assert levels == [[117, 213]]

        print(name, len(levels), levels[:10], flush=True)
        rows[name] = {"gain_bound": str(gain), "gap_radius": "1/2000", "levels": levels}
    return rows


if __name__ == "__main__":
    (HERE / "levels.json").write_text(json.dumps(run(), indent=2) + "\n")
