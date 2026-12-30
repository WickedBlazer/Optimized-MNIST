"""Evaluate every one-character replacement in the final 49-byte key on train."""

import ctypes as ct
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from folding.fold import PRINTABLE, ROOT, columns
from golf.features import features, key
from reduction.fit import normalize


def scan():
    with np.load("data/mnist.npz") as d:
        x = normalize(features(d["x_train"])[:, 5:].copy())
        y = np.ascontiguousarray(d["y_train"], dtype=np.uint8)
    code = key((ROOT / "entries/rivals146.py").read_bytes())
    alphabet = columns(PRINTABLE)
    w = columns(code)
    delta = np.ascontiguousarray(alphabet[None] - w[:, None])
    scores = x @ w
    xt = np.ascontiguousarray(x.T)
    n, dims = x.shape
    hits = np.zeros((dims, len(PRINTABLE)), dtype=np.int32)
    gap = np.empty_like(hits, dtype=float)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "scan.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-march=native",
                "-shared",
                "-fPIC",
                str(ROOT / "scan.cpp"),
                "-o",
                str(path),
            ],
            check=True,
        )
        run = ct.CDLL(str(path)).one
        run.restype = None
        args = [ct.c_void_p(b.ctypes.data) for b in (scores, xt, delta, y, hits, gap)]
        run(n, dims, len(PRINTABLE), *args)
    baseline = int((scores.argmin(1) == y).sum())
    ids = np.arange(dims), np.array(list(code)) - 32
    assert np.all(hits[ids] == baseline)
    assert gap.min() > 1e-12
    hits[ids] = -1
    top = np.unravel_index(np.argsort(hits.ravel())[-8:][::-1], hits.shape)
    for i, j in zip(*top, strict=True):
        neighbor = bytearray(code)
        neighbor[i] = j + 32
        rebuilt = x @ columns(bytes(neighbor))
        assert int((rebuilt.argmin(1) == y).sum()) == hits[i, j]
    i, j = np.unravel_index(hits.argmax(), hits.shape)
    return {
        "original": baseline,
        "alternatives": int((hits >= 0).sum()),
        "better": int((hits > baseline).sum()),
        "same": int((hits == baseline).sum()),
        "worse": int(((hits < baseline) & (hits >= 0)).sum()),
        "best_position_one_based": int(i + 1),
        "best_replacement": chr(j + 32),
        "best_correct": int(hits[i, j]),
        "min_abs_gap": float(gap.min()),
    }


if __name__ == "__main__":
    print(json.dumps(scan(), indent=2))
