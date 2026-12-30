"""Development stress tests. Neither experiment enters the locked audit."""

import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from collective.data import mnist
from collective.strokes.fields import Fourier
from collective.strokes.measure import cosine, panel, spectrum
from collective.strokes.predict import Edit, center, forecast
from seed import PRINTABLE, SHORT

HERE = Path(__file__).resolve().parent


def batches(x):
    for start in range(0, len(x), 200):
        yield x[start : start + 200].astype(float) / 255


def position(e):
    u, v = np.indices((3, 3)).reshape(2, -1)
    a = 2 * np.pi * (e.col[:, None] * u / 54 + e.row[:, None] * v / 28)
    return np.column_stack([np.cos(a), np.sin(a[:, 1:])])


def example_batch(x, m):
    e = Edit.choose(x)
    s = center(m.scores(x))
    p = forecast(e, m, (1,))[1]
    tensor = e.tensor().reshape(len(x), 4, 49)
    return {
        "phase": position(e),
        "total_ink_edge": tensor[:, :2].sum(-1),
        "total_direction": tensor[:, 2:].sum(-1),
        "edge_map": tensor[:, 1],
        "ink_map": tensor[:, 0],
        "scalar": p["scalar"],
        "analytic_direction": p["two_plus_scalar"],
        "transport": p["transport"],
        "clean": s,
        "truth": center(m.scores(e.apply(1))),
    }


def ridge(design, target, n):
    """Learn edit responses on a separate development prefix. No digit labels."""
    x = design[:n]
    scale = np.maximum(np.sqrt((x * x).mean(0)), 1e-12)
    x = x / scale
    gram = x.T @ x
    gram[np.diag_indices_from(gram)] += 1e-3 * n
    w = solve(gram, x.T @ target[:n], assume_a="pos")
    return (design[n:] / scale) @ w


def fitted(x, n):
    """Strong scalar alternatives matched for dimension, location and coupling."""
    m = Fourier.build(SHORT)
    records = [example_batch(a, m) for a in batches(x)]
    values = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    y = values["truth"] - values["clean"] - values["scalar"]
    pred = {k: values[k][n:] for k in ["scalar", "analytic_direction", "transport"]}
    for name in ("total_ink_edge", "total_direction", "edge_map", "ink_map"):
        design = np.einsum("ni,nj->nij", values["phase"], values[name]).reshape(
            len(x), -1
        )
        pred["fit_" + name] = pred["scalar"] + ridge(design, y, n)
    return panel(values["clean"][n:], pred, values["truth"][n:])


def untrained(x, y, key):
    """Measure the effect of the architecture in the absence of a good fit."""
    m = Fourier.build(key)
    preds = []
    answers = []
    patches = []
    for a in batches(x):
        e = Edit.choose(a)
        p = forecast(e, m, (1,))[1]
        preds.append([p["two_only"], p["transport"]])
        answers.append(
            np.stack([center(m.scores(e.apply(t))) for t in range(4)], axis=1)
        )
        patches.append(
            np.stack([e.moved(t).reshape(len(a), -1) for t in range(4)], axis=1)
        )
    s = np.concatenate(answers)
    orbit = spectrum(s, np.concatenate(patches), np.arange(len(x)))
    true = s[:, 1] - s[:, 0]
    low, full = np.concatenate(preds, axis=1)
    return {
        "clean_accuracy": float(np.mean(s[:, 0].argmin(1) == y)),
        "score_fraction": orbit["score_alternating_fraction"]["mean"],
        "pixel_fraction": orbit["pixel_alternating_fraction"]["mean"],
        "two_only_cosine": cosine(low, true),
        "transport_cosine": cosine(full, true),
    }


def random_keys(x, y):
    rng = np.random.default_rng(20087)
    out = {"solstice": [untrained(x, y, SHORT)], "random": [], "scrambled": []}
    for _ in range(12):
        key = bytes(rng.choice(np.frombuffer(PRINTABLE, np.uint8), size=len(SHORT)))
        out["random"].append(untrained(x, y, key))
        key = bytes(rng.permutation(np.frombuffer(SHORT, np.uint8).reshape(9, 6)))
        out["scrambled"].append(untrained(x, y, key))
    return out


if __name__ == "__main__":
    x, y = mnist(0, 30000)
    result = {
        "fitted": fitted(x, 20000),
        "untrained": random_keys(x[20000:22000], y[20000:22000]),
    }
    (HERE / "challenge.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
