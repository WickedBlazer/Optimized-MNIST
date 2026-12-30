"""Replay the selected training runs. No test images are loaded.

The C++ implementation runs only during training. The deployed weights are
portable even when the optimizer's exact trajectory is platform dependent.
"""

import ctypes as ct
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import softmax

from reduction import binary, compact
from reduction.basis import expansion
from reduction.fit import fit, normalize
from reduction.measure import collect


def anneal(lib, c, h, f, initial, schedule, seed):
    n = len(initial)
    out = np.empty((len(schedule), n), np.int32)
    c, h, f, schedule = [
        np.ascontiguousarray(z, dtype="f") for z in (c, h, f, schedule)
    ]
    a = np.array(initial, np.int32, copy=True)

    def addr(x):
        return ct.c_void_p(x.ctypes.data)

    lib.run(
        n,
        len(c),
        addr(c),
        addr(h),
        addr(f),
        addr(a),
        addr(schedule),
        len(schedule),
        int(seed),
        addr(out),
    )
    return out


def teacher(x, y):
    # Preserve both normalizations of the exploratory run for numerical replay.
    x = normalize(x)
    w = fit(x, y, reg=0.02, iterations=48)
    q = softmax(x @ w / 1.6, axis=1)
    h = np.empty((42, 10, 42, 10))
    for a in range(10):
        for b in range(a + 1):
            wt = q[:, a] * ((a == b) - q[:, b])
            h[:, a, :, b] = h[:, b, :, a] = x.T @ (x * wt[:, None])
    h = h.reshape(420, 420)
    # Allow the first row to vary freely while rounding the remaining signs.
    h = h[10:, 10:] - h[10:, :10] @ np.linalg.pinv(h[:10, :10]) @ h[:10, 10:]
    return w[1:], h


def dc_row(x, y, weights, den, limit):
    """Fit the first ten coefficients by Newton steps, then quantize."""
    x, y = x[::6], y[::6]
    scores = (x / (-x[:, 0, None]))[:, 1:] @ weights
    b = np.zeros(10)
    for _ in range(14):
        q = softmax((scores + b) * 5.0, axis=1)
        g = np.bincount(y, minlength=10) - q.sum(0)
        h = np.diag(q.sum(0)) - q.T @ q
        step = np.linalg.solve(h + np.eye(10) * 1.0e-3, g) / 5.0
        b += step / max(1, np.max(abs(step)) * 2)
        if np.max(abs(step)) < 1e-4:
            break
    return np.rint((b[1] - b) * den).clip(-limit, limit - 1).astype(int)


def quantize(lib, x, y, w, h, size):
    # Each configuration locates one selected run in the exploratory sweep.
    seed, parity, mult, start, steps, den, limit = {
        42: (7, 1, 0.53, 8, 180, 5, 8),
        52: (101, 0, 0.62, 9, 135, 8, 16),
    }[size]
    t = compact.projection(size)[expansion(42)[0][1:], 1:]
    d = np.kron(t, np.eye(10))
    hn = d.T @ h @ d
    cross = d.T @ h @ w.ravel()
    reference = (
        np.linalg.lstsq(hn, cross, rcond=1e-9)[0].reshape(-1, 10) if size == 42 else w
    )
    amplitude = mult * np.mean(reference.std(1))
    f = -cross / amplitude
    patterns = ((np.arange(1024)[:, None] >> np.arange(10)) % 2) * 2.0 - 1
    c = patterns[((patterns == 1).sum(1) % 2) == parity]
    centered = c - c.mean(1, keepdims=True)
    rng = np.random.default_rng(seed)
    for _ in range(start + 1):
        z = rng.integers(len(c), size=t.shape[1])
        key = rng.integers(1 << 30)
    sched = np.median(hn.diagonal()) * np.r_[np.geomspace(0.7, 0.002, steps), 0.0, 0.0]
    paths = anneal(lib, centered, hn, f, z, sched, key)[-50:]
    v = centered[paths].reshape(len(paths), -1)
    energy = np.einsum("ij,ij->i", v, 0.5 * (v @ hn) + f)
    signs = c[paths[energy.argmin()]]
    dc = dc_row(x, y, t @ signs, den, limit)
    return compact.pack(signs, dc, den)


def replay():
    with np.load("data/mnist.npz") as src:
        images, y = src["x_train"], src["y_train"]
    results = {}
    for shear, scale, buf in [
        (False, 4.0, binary.TWO_BIT),
        (True, 3.75, binary.TWO_BIT_SHEAR),
    ]:
        features = collect(images, shear)
        w = binary.train_two_bit(features, y, (scale,))[scale]
        results["shear105" if shear else "raw105"] = binary.pack_two_bit(w) == buf
    x = normalize(features[:, expansion(42)[0]])[:50000]
    y = y[:50000]
    weights, metric = teacher(x, y)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "anneal.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-march=native",
                "-Ofast",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("anneal.cpp")),
                "-o",
                str(path),
            ],
            check=True,
        )
        lib = ct.CDLL(str(path))
        lib.run.restype = None
        for size in (42, 52):
            buf = quantize(lib, x, y, weights, metric, size)
            results[f"signs{size}"] = buf == compact.payload(size)
    return results


if __name__ == "__main__":
    results = replay()
    print("Byte-for-byte matches", results)
    if not all(results.values()):
        raise SystemExit(
            "At least one training trajectory differs. Check the compiler, BLAS thread count, and package versions."
        )
