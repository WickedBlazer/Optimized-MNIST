"""Replay the selected 49-symbol training trajectory. No test images are read."""

import ctypes
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from folding.fold import ROOT, columns
from golf.entries import DIR
from golf.features import key
from reduction.basis import extract
from reduction.fit import fit, normalize
from reduction.train import anneal

ALPHABET = bytes(i for i in range(32, 127) if i not in (34, 92))
TABLE = columns(ALPHABET)
# Maximization convention. Centering preserves pairwise score differences.
C = -(TABLE - TABLE.mean(axis=1, keepdims=True))


def decode(raw):
    return np.array([ALPHABET.index(b) for b in raw])


def encode(row):
    return bytes(ALPHABET[j] for j in row)


def pair_metric(x, a, b, coef):
    """Sum outer products of feature vectors times pairwise class contrasts."""
    d = x.shape[1]
    mat = np.zeros((10, 10, d, d))
    groups = np.minimum(a, b) * 10 + np.maximum(a, b)
    order = groups.argsort()
    end = np.cumsum(np.bincount(groups, minlength=100))
    feats = x[order]
    wt = coef[order]
    for i in range(10):
        for j in range(i + 1, 10):
            index = i * 10 + j
            block = slice(end[index - 1], end[index])
            u = feats[block]
            v = u.T @ (u * wt[block, None])
            mat[i, j] = mat[j, i] = -v
            mat[i, i] += v
            mat[j, j] += v
    return mat.transpose(2, 0, 3, 1).reshape(d * 10, d * 10)


def approximation(x, t, teacher, z, rng, second):
    """Local quadratic in the code vectors and a temporary intercept."""
    x0 = np.column_stack((x, np.ones(len(t))))
    scores = x @ C[z]
    sig = rng.choice([0.05, 0.08, 0.12, 0.19])
    softness = rng.uniform(0, 0.38)
    perturbed = scores + rng.normal(0, sig * 0.65, size=scores.shape)
    blend = (1 - softness) * perturbed + softness * teacher / rng.uniform(16, 25)
    blend[np.arange(len(t)), t] = -10
    rivals = blend.argsort(axis=1)[:, -2:].ravel()
    rows = np.repeat(np.arange(len(t)), 2)
    actual = t[rows]
    gap = scores[rows, rivals] - scores[rows, actual]
    desired = (teacher[rows, rivals] - teacher[rows, actual]) / rng.uniform(20, 32)
    weight = (1 + (gap / (sig * 1.8)) ** 2) ** (-1.2)
    factor = rng.uniform(0.45 if second else 0.5, 1.55 if second else 1.6)
    target = -factor * sig + rng.uniform(0, 0.5) * desired.clip(-0.35, 0.12)
    diff = (gap - target).clip(0, 2.0 * sig) * weight
    contrast = np.eye(10)[rivals] - np.eye(10)[actual]
    grad = (x0[rows].T @ (contrast * diff[:, None])).ravel()
    h = pair_metric(x0[rows], actual, rivals, weight)
    scale = np.median(h.diagonal())
    h += np.eye(len(h)) * scale * 0.001
    # Schur complement eliminates the intercept when unconstrained.
    left = h[:-10, -10:] @ np.linalg.inv(h[-10:, -10:])
    return h[:-10, :-10], left @ h[-10:, :-10], grad[:-10], left @ grad[-10:], scale


def train_stage(lib, x, y, teacher, initial, iterations, second):
    rng = np.random.default_rng(1427 if second else 13421)
    width, penalty, jitter = (0.013, 0.16, 0.0011) if second else (0.022, 0.24, 0.0017)
    batch = 4300 if second else 8000

    def loss(z):
        s = x @ C[z]
        g = -s[np.arange(len(y)), y]
        s[np.arange(len(y)), y] = -20
        g += s.max(1)
        return np.mean(g / np.sqrt(g * g + width**2) + penalty * g.clip(0))

    pop = np.stack([decode(raw) for raw in initial])
    energies = np.array([loss(z) for z in pop])
    for it in range(iterations):
        i = it % len(pop)
        if it % 45 == 0:
            best = energies.argmin()
            pop[::3] = pop[best]
            energies[::3] = energies[best]
        z = pop[i]
        ix = rng.choice(len(x), batch, replace=False)
        h, q, g, a, scale = approximation(x[ix], y[ix], teacher[ix], z, rng, second)
        candidates = []
        for _ in range(5):
            trial = z
            temp = 10.0 ** rng.uniform(-2.2, -0.35)
            damp = 10.0 ** rng.uniform(-1.3, 0.0)
            for phase, beta in enumerate((damp, 0.26, 0.65, 1.0)):
                mat = h - (1.0 - beta) * q
                linear = g - (1.0 - beta) * a - mat @ C[z].ravel()
                times = (
                    scale
                    * np.r_[
                        np.geomspace(temp / (1.0 + phase * 3), temp / 40, 15), 0.0, 0.0
                    ]
                )
                trial = anneal(
                    lib, C, mat, linear, trial, times, rng.integers(1 << 30)
                )[-1]
                if phase >= 2:
                    candidates.append(trial)
        # Score the true model without any temporary intercept.
        moves = [
            (loss(v), v)
            for v in np.unique(np.stack(candidates), axis=0)
            if np.any(v != z)
        ]
        if moves:
            cost, v = min(moves, key=lambda r: r[0])
            if cost < energies[i] + jitter * (i % 3) * rng.exponential():
                pop[i] = v
                energies[i] = cost
    return encode(pop[energies.argmin()])


def train():
    with np.load("data/mnist.npz") as d:
        images, y = d["x_train"], d["y_train"]
    f = np.vstack([extract(batch / 255.0) for batch in np.array_split(images, 150)])
    x = normalize(f[:, 5:].copy())
    teacher = x @ fit(normalize(f[:, 5:])[:50000], y[:50000], reg=0.002)
    prior = key((ROOT.parent / "reduction/entries/bytes146.py").read_bytes())
    edited = key((DIR / "pair146.py").read_bytes())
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
                str(ROOT.parent / "reduction/anneal.cpp"),
                "-o",
                str(path),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(path))
        lib.run.restype = None
        one = train_stage(
            lib,
            x[:50000],
            y[:50000],
            teacher[:50000],
            [edited, prior, prior] * 3,
            244,
            False,
        )
        print("First stage", one, flush=True)
        return train_stage(lib, x, y, teacher, [one] * 12, 181, True)


if __name__ == "__main__":
    final = train()
    print("Final key", final, flush=True)
    if final != key((ROOT / "entries/rivals146.py").read_bytes()):
        raise SystemExit("Training path changed. Check the compiler and BLAS settings.")
