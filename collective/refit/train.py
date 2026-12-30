"""Refit discrete classifiers on training rows 0..39999 with a common optimizer."""

import ctypes
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import softmax

from folding.train import pair_metric
from golf.features import features
from reduction.fit import fit, normalize
from reduction.train import anneal

OUTPUT = Path(__file__).with_name("keys.json")
N = 40000
CODES = np.array([v for v in range(32, 127) if v not in (34, 92)])
BOOK_SEED = 207717
SEEDS = list(range(8141, 8151))
STARTS = 24
ITERATIONS = 110


def books():
    ascii_codes = np.arange(32, 127, dtype=np.int64)[:, None]
    powers = (ascii_codes ** np.arange(11, 21, dtype=np.int64)).astype(float) / float(
        2**63
    )
    # Keep each column's histogram intact but permute its digit identities independently.
    shuffled = np.random.default_rng(BOOK_SEED).permuted(powers, axis=1)
    return {"powers": powers, "shuffled": shuffled}


def dataset():
    with np.load("data/mnist.npz", allow_pickle=False) as d:
        x = features(d["x_train"][:N])
        y = d["y_train"][:N]
    return normalize(x), y


def teacher(x, y):
    """Fit a continuous readout and approximate its loss by a quadratic."""
    w = fit(x, y, reg=0.008, iterations=85)
    probabilities = softmax(x @ w / 1.8, axis=1)
    # A temporary intercept decouples the choice of weights from the mean input.
    data = np.column_stack([x, np.ones(len(x))])
    d = data.shape[1]
    h = np.empty((d, 10, d, 10))
    for i in range(10):
        for j in range(i + 1):
            p = probabilities[:, i] * ((i == j) - probabilities[:, j])
            h[:, i, :, j] = h[:, j, :, i] = data.T @ (data * p[:, None])
    h = h.reshape(10 * d, 10 * d)
    projection = h[:-10, -10:] @ np.linalg.pinv(h[-10:, -10:]) @ h[-10:, :-10]
    return w, h[:-10, :-10], projection


def library(directory):
    path = Path(directory) / "anneal.so"
    src = Path(__file__).resolve().parents[2] / "reduction" / "anneal.cpp"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-ffp-contract=off",
            "-fPIC",
            "-shared",
            str(src),
            "-o",
            str(path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(path))
    lib.run.restype = None
    return lib


def quantize(lib, c, teach, rng):
    """Start at a new random string and anneal the teacher approximation."""
    w, h, p = teach
    scale = rng.uniform(11, 22)
    z = rng.integers(len(c), size=len(w))
    # Gradually withdraw the unrestricted intercept.
    for beta, temp, steps in [
        (0, 5, 260),
        (0.04, 0.12, 50),
        (0.22, 0.09, 40),
        (0.65, 0.09, 30),
        (1, 0.04, 20),
    ]:
        a = h - (1 - beta) * p + np.eye(len(h)) * 0.014
        linear = -a @ w.ravel() / scale
        schedule = np.r_[np.geomspace(temp, 0.001, steps), 0.0, 0.0]
        z = anneal(lib, c, a, linear, z, schedule, rng.integers(1 << 30))[-1]
    return z


def measure(x, y, c, z):
    # A correct answer with a narrow margin receives less credit here.
    s = x @ c[z]
    rows = np.arange(len(y))
    gap = -s[rows, y]
    s[rows, y] = -np.inf
    gap += s.max(1)
    cost = np.mean(gap / np.sqrt(gap * gap + 0.022**2) + 0.24 * gap.clip(0))
    return float(cost), int(np.count_nonzero(gap < 0))


def local_metric(x, y, s0, c, z, rng, *, canonical_scale=False):
    """A new, local quadratic for two noisy rivals per sampled image."""
    data = np.column_stack([x, np.ones(len(y))])
    scores = x @ c[z]
    sigma = rng.choice([0.045, 0.065, 0.09, 0.14])
    alpha = rng.uniform(0, 0.35)
    noisy = (1 - alpha) * (
        scores + rng.normal(0, sigma * 0.6, scores.shape)
    ) + alpha * s0 / 20
    noisy[np.arange(len(y)), y] = -np.inf
    rival = noisy.argsort(axis=1)[:, -2:].ravel()
    rows = np.arange(len(y)).repeat(2)
    actual = y[rows]
    gap = scores[rows, rival] - scores[rows, actual]
    desired = (s0[rows, rival] - s0[rows, actual]) / 24
    weight = (1 + (gap / (sigma * 1.8)) ** 2) ** (-1.2)
    target = -sigma * rng.uniform(0.55, 1.65) + rng.uniform(0, 0.45) * desired.clip(
        -0.35, 0.12
    )
    step = (gap - target).clip(0, 2 * sigma) * weight
    contrast = np.eye(10)[rival] - np.eye(10)[actual]
    grad = (data[rows].T @ (contrast * step[:, None])).ravel()
    h = pair_metric(data[rows], actual, rival, weight)
    if canonical_scale:
        # With canonical unit rows and squared label contrast 2, the weighted
        # feature Gram trace is twice the total weight. Fix the temperature
        # near the development median without using a layout-dependent median.
        scale = 2 * weight.sum() / (3 * 10 * x.shape[1])
    else:
        scale = np.median(h.diagonal())
    h += np.eye(len(h)) * scale * 0.001
    left = h[:-10, -10:] @ np.linalg.inv(h[-10:, -10:])
    return h[:-10, :-10], left @ h[-10:, :-10], grad[:-10], left @ grad[-10:], scale


def propose(lib, x, y, s0, c, z, rng, *, canonical_scale=False):
    ix = rng.choice(len(y), 6200, replace=False)
    h, q, g, a, scale = local_metric(
        x[ix], y[ix], s0[ix], c, z, rng, canonical_scale=canonical_scale
    )
    for _ in range(4):
        trial = z
        temp = 10 ** rng.uniform(-2.2, -0.4)
        for j, beta in enumerate((10 ** rng.uniform(-1.5, -0.25), 0.35, 1)):
            mat = h - (1 - beta) * q
            linear = g - (1 - beta) * a - mat @ c[z].ravel()
            schedule = (
                scale * np.r_[np.geomspace(temp / (1 + 3 * j), temp / 40, 16), 0.0, 0.0]
            )
            trial = anneal(lib, c, mat, linear, trial, schedule, rng.integers(1 << 30))[
                -1
            ]
        yield trial


def trial(lib, x, y, teach, book, seed, iterations=ITERATIONS):
    rng = np.random.default_rng(seed)
    # The optimizer maximizes scores, the original classifier minimizes them.
    c = -book[CODES - 32]
    c -= c.mean(1, keepdims=True)
    s0 = x @ teach[0]
    started = []
    for _ in range(STARTS):
        z = quantize(lib, c, teach, rng)
        started.append((*measure(x, y, c, z), z))
    pool = sorted(started, key=lambda r: r[0])[:3]
    initial = pool[0]
    best = initial
    for it in range(iterations):
        i = it % len(pool)
        if it % 24 == 0:
            pool[0] = best
        prior = pool[i]
        candidates = np.unique(
            np.stack(list(propose(lib, x, y, s0, c, prior[2], rng))), axis=0
        )
        for z in candidates:
            if np.array_equal(z, prior[2]):
                continue
            cost, hits = measure(x, y, c, z)
            if cost < pool[i][0] + 0.0013 * i * rng.exponential():
                pool[i] = cost, hits, z
            if cost < best[0]:
                best = cost, hits, z

    def encode(z):
        return bytes(CODES[z].tolist()).decode("ascii")

    key = encode(best[2])
    scores = x @ book[CODES[best[2]] - 32]
    assert best[1] == np.count_nonzero(scores.argmin(1) == y)
    return {
        "seed": seed,
        "key": key,
        "hits": best[1],
        "initial_key": encode(initial[2]),
        "initial_hits": initial[1],
    }


def save(output, result):
    staging = output.with_suffix(".tmp")
    staging.write_text(json.dumps(result, indent=2) + "\n")
    staging.replace(output)


def run(output=OUTPUT):
    x, y = dataset()
    teach = teacher(x, y)
    tables = books()
    summary = {
        "train_range": [0, N],
        "book_seed": BOOK_SEED,
        "starts": STARTS,
        "iterations": ITERATIONS,
        "seeds": SEEDS,
        "teacher_hits": int(((x @ teach[0]).argmax(1) == y).sum()),
        "books": {k: v.tolist() for k, v in tables.items()},
        "fits": [],
    }
    with TemporaryDirectory() as tmp:
        lib = library(tmp)
        for seed in SEEDS:
            for name, book in tables.items():
                entry = {"book": name, **trial(lib, x, y, teach, book, seed)}
                summary["fits"].append(entry)
                save(output, summary)
                print(
                    name,
                    seed,
                    entry["initial_hits"],
                    entry["hits"],
                    repr(entry["key"]),
                    flush=True,
                )
    return summary


if __name__ == "__main__":
    run()
