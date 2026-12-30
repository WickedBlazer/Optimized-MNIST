"""Whole-digit interventions and a matched random sign experiment."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import affine_transform, maximum_filter, minimum_filter

from collective.cuts import blocks
from collective.margins import POWER, ids, unit
from collective.mask import KEYS
from collective.refit.train import books

HERE = Path(__file__).parent
AMPLITUDES = {"shear": 0.23, "rotate": 0.17, "width": 0.16, "thicken": 0.43}


def warp(x, kind, h):
    """Apply opposite inverse maps around the pixel center, no reshaping."""
    if kind == "thicken":
        extreme = (minimum_filter if h < 0 else maximum_filter)(x, (1, 3, 3))
        return (1 - abs(h)) * x + abs(h) * extreme
    a = np.eye(3)
    if kind == "shear":
        a[2, 1] = h
    elif kind == "rotate":
        a[1:, 1:] = [[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]]
    elif kind == "width":
        a[2, 2] = np.exp(h)
    else:
        raise ValueError(kind)
    center = np.array([0, 13.5, 13.5])
    return affine_transform(x.astype(float), a, (np.eye(3) - a) @ center, order=1)


def endpoints(x, kind, h):
    from golf.features import features

    rows = []
    for sign in (-1, 1):
        rows.append(
            np.vstack(
                [
                    features(warp(x[i : i + 512], kind, sign * h), length=57)
                    for i in range(0, len(x), 512)
                ]
            )
        )
    return rows


def fields(a, b, w, scale="separate"):
    a = a[:, : len(w)]
    b = b[:, : len(w)]
    if scale == "separate":
        a = unit(a)
        b = unit(b)
    elif scale == "common":
        size = (np.linalg.norm(a, axis=1) + np.linalg.norm(b, axis=1))[:, None] / 2
        size = np.maximum(size, 1e-15)
        a = a / size
        b = b / size
    elif scale != "raw":
        raise ValueError(scale)
    # Project out the common class shift. Sum of squared class-pair differences
    # is ten times squared norm in this subspace.
    centered = w - w.mean(1, keepdims=True)
    x = blocks((b - a) / 2, centered)
    return (a + b) @ centered / 2, x


def energies(x):
    coherent = (x.sum(0) ** 2).sum(1)
    independent = (x * x).sum((0, 2))
    return np.stack((coherent, independent))


def ratio(x):
    a, b = energies(x).sum(1)
    return float(a / b)


def row_hits(mean, delta, y):
    return 0.5 * ((mean + delta).argmin(1) == y) + 0.5 * ((mean - delta).argmin(1) == y)


def trial(a, b, y, w, scale, seed=7139, draws=8):
    mean, x = fields(a, b, w, scale)
    score = row_hits(mean, x.sum(0), y)
    rng = np.random.default_rng(seed)
    incoherent = []
    for _ in range(draws):
        signs = rng.choice([-1, 1], size=(*x.shape[:2], 1))
        incoherent.append(row_hits(mean, (x * signs).sum(0), y))
    random = np.mean(incoherent, axis=0)
    return {
        "ratio": ratio(x),
        "coherent": float(score.mean()),
        "random": float(random.mean()),
    }, score - random


def matched(a, b, keys, scale):
    """Only second moments are needed to compute the energy ratios for many keys."""
    a = a[:, :54]
    b = b[:, :54]
    if scale == "separate":
        d = (unit(b) - unit(a)) / 2
    elif scale == "common":
        d = (b - a) / np.maximum(
            (np.linalg.norm(a, axis=1) + np.linalg.norm(b, axis=1))[:, None], 2e-15
        )
    else:
        d = (b - a) / 2
    gram = d.T @ d
    g = np.arange(len(gram)) // 6
    block = gram * (g[:, None] == g[None, :])
    ratios = {}
    for k, values in keys.items():
        table = books()["shuffled"] if k == "shuffled" else POWER
        w = table[np.stack([ids(code) for code in values])]
        w -= w.mean(axis=2, keepdims=True)
        ratios[k] = (
            ((gram @ w) * w).sum((1, 2)) / ((block @ w) * w).sum((1, 2))
        ).tolist()
    return ratios


def learned():
    files = [("synthesis", "kind"), ("refit/keys", "book"), ("motion", "kind")]
    keys = {}
    for file, tag in files:
        for r in json.loads((HERE / (file + ".json")).read_text())["fits"]:
            keys.setdefault(r[tag], []).append(r["key"])
    assert all(len(values) == 10 for values in keys.values())
    return keys


def run(x, y, groups=None):
    from collective.uncertainty import interval

    keys = learned()
    result = {}
    for kind, h in AMPLITUDES.items():
        a, b = endpoints(x, kind, h)
        result[kind] = {}
        for mode in ("separate", "common", "raw"):
            stats = matched(a, b, keys, mode)
            rows = {}
            for name, code in KEYS.items():
                r, delta = trial(a, b, y, POWER[ids(code)], mode)
                r["paired_accuracy"] = interval(delta, groups)
                rows[name] = r
            result[kind][mode] = {"ratios": stats, **rows}
            print(
                kind,
                mode,
                *(round(rows[k]["ratio"], 3) for k in KEYS),
                {k: round(float(np.mean(z)), 3) for k, z in stats.items()},
                flush=True,
            )
    return result
