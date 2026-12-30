"""Evaluate the actual ASCII programs on raw uint8 inputs in fresh namespaces."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from golf.entries import DIR, sources


def run_one(pair):
    name, raw = pair
    file = DIR / (name + ".py")
    assert file.read_bytes() == raw
    assert len(raw) == int(name[-3:])
    assert all(c == 10 or 32 <= c < 127 for c in raw)
    program = compile(raw, str(file), "exec")
    with np.load("data/mnist.npz") as d:
        x = d["x_test"]
    assert x.dtype == np.uint8 and x.shape == (10000, 28, 28)
    out = []
    for image in x:
        ns = {"X": image}
        exec(program, ns)  # noqa: S102 - only byte-checked copies of bundled programs
        pred = ns["p"]
        assert np.ndim(pred) == 0 and int(pred) == pred and 0 <= pred <= 9
        out.append(int(pred))
    return name, np.array(out, dtype=np.uint8)


def paired(a, b, y):
    fixed = np.sum((a == y) & (b != y))
    lost = np.sum((a != y) & (b == y))
    return {
        "changed": int(np.sum(a != b)),
        "fixed": int(fixed),
        "lost": int(lost),
        "net": int(fixed - lost),
    }


def evaluate():
    with np.load("data/mnist.npz") as d:
        y = d["y_test"]
    files = sources()
    with ProcessPoolExecutor(max_workers=3) as pool:
        p = dict(pool.map(run_one, files.items()))
    report = {}
    for name, raw in files.items():
        a = p[name]
        report[name] = {
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "correct": int(np.sum(y == a)),
            "prediction_sha256": hashlib.sha256(a.tobytes()).hexdigest(),
            "vs": {
                ref: paired(a, p[ref], y)
                for ref in ["cranmer154", "solstice147", "ajanraj147", "control151"]
            },
        }
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
