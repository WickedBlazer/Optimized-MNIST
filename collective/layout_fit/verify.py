"""Replay all saved training keys by direct FFT and scalar signed powers."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from collective.layout_fit.alphabet import PLAIN, power
from seed import features

HERE = Path(__file__).resolve().parent
FORECAST = HERE.parent / "layout" / "predictions.json"
REPORT = HERE / "checks.json"
N = 50000


def transform(f, layout):
    """Literal expression used by the uniform 57-byte readout."""
    x = f.copy()
    t = x[:, :54].reshape(len(x), 9, 6)[:, 1:, 3:]
    a = int(layout["degrees"]) * np.pi / 180
    selected = list(map(int, layout["selection"]))
    t[:] = (
        np.cos(a) * t + np.sin(a) / np.sqrt(3) * (np.roll(t, -1, 2) - np.roll(t, 1, 2))
    )[:, :, selected]
    return x


def replay(x, labels, norm, key):
    codes = key.encode("ascii")
    assert len(codes) == 57 and set(codes).issubset(PLAIN)
    w = np.array(
        [[power(a, k) for k in range(10)] for a in codes], dtype=float
    ) / float(2**63)
    scores = x @ w
    hits = int(np.count_nonzero(scores.argmin(1) == labels))
    best_two = np.partition(scores, 1)[:, :2]
    margin = float(np.min(best_two[:, 1] - best_two[:, 0]))
    assert margin > 0
    rows = np.arange(len(x))
    truth = scores[rows, labels]
    scores[rows, labels] = np.inf
    gap = (truth - scores.min(1)) / norm
    loss = np.mean(gap / np.hypot(gap, 0.022) + 0.24 * np.maximum(0, gap))
    return hits, float(loss), margin


def verify():
    fits = json.loads((HERE / "fits.json").read_text())
    raw = FORECAST.read_bytes()
    forecast = json.loads(raw)
    assert hashlib.sha256(raw).hexdigest() == fits["prediction_sha256"]
    assert fits["seeds"] == forecast["seeds"] == list(range(10031, 10041))
    assert fits["train_range"] == [0, N]
    expected = {
        (name, seed) for name in forecast["layouts"] for seed in forecast["seeds"]
    }
    observed = {(r["layout"], r["seed"]) for r in fits["fits"]}
    assert observed == expected and len(fits["fits"]) == len(expected) == 190

    with np.load("data/mnist.npz", allow_pickle=False) as data:
        f = np.stack([features(im) for im in data["x_train"][:N]])
        y = data["y_train"][:N]
    norm = np.linalg.norm(f, axis=1)
    group = defaultdict(list)
    for row in fits["fits"]:
        group[row["layout"]].append(row)
    errors = []
    margins = []
    roster = []
    for name, rows in group.items():
        x = transform(f, forecast["layouts"][name])
        for r in rows:
            assert (r["n"], r["d"], r["rank"]) == (N, 57, 46)
            assert (r["starts"], r["rounds"], r["polish_passes"]) == (56, 120, 4)
            assert r["span_residual"] < 1e-7 and r["smooth_loss"] <= r["initial_loss"]
            path = [r["smooth_hits"], *r["polish_hits"]]
            assert len(path) == 5 and path == sorted(path) and path[-1] == r["hits"]
            for stage in ("initial_", "smooth_", ""):
                key = r[stage + "key"]
                hits, loss, margin = replay(x, y, norm, key)
                assert hits == r[stage + "hits"]
                errors.append(abs(loss - r[stage + "loss"]))
                margins.append(margin)
                roster.append([name, r["seed"], stage, key, hits])
    assert max(errors) < 1e-11
    return {
        "prediction_sha256": fits["prediction_sha256"],
        "key_hits_sha256": hashlib.sha256(
            json.dumps(sorted(roster)).encode()
        ).hexdigest(),
        "training_rows": len(y),
        "fits": len(observed),
        "replayed": len(roster),
        "min_top_two_gap": min(margins),
        "max_loss_error": max(errors),
        "teacher_hits": sorted({r["teacher_hits"] for r in fits["fits"]}),
    }


if __name__ == "__main__":
    result = verify()
    REPORT.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
