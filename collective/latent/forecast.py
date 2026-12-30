"""Predict previously unqueried score traces under translation from margins alone.

Choose the third sampling design by an output noise criterion on the fixed
decoder before reading any images. Evaluate all 9,651 four-layer interior
training images in development and a border stress control. No fitting.
"""

import json
from itertools import product

import numpy as np

from golf.features import features
from model import shift
from seed import CRANMER, SHORT, weights
from seed import features as literal

from .model import design, moments, pack
from .ranks import EIGHT, GRID, HERE, rank, reduced
from .witness import alias

MODELS = {"Cranmer": CRANMER, "Solstice": SHORT}
WINDOW = list(product(range(-2, 3), repeat=2))
TARGETS = [(0, -2), (2, 0), (2, -2)]
SEED = 803
TRIALS = 512


def select():
    """Minimize the larger RMS prediction gain across the two published keys."""
    rng = np.random.default_rng(SEED)
    cases = [WINDOW.index(t) for t in WINDOW if t not in TARGETS and t != (0, 0)]
    full = [design(key, WINDOW).reshape(25, 9, -1) for key in MODELS.values()]
    ranks = [np.linalg.matrix_rank(a.reshape(225, -1)) for a in full]
    best = np.inf
    for _ in range(TRIALS):
        pos = [WINDOW.index((0, 0)), *rng.choice(cases, 7, replace=False)]
        worst = 0.0
        for a, n in zip(full, ranks):
            o = a[pos].reshape(72, -1)
            if np.linalg.matrix_rank(o) != n:
                worst = np.inf
                break
            lift = a.reshape(225, -1) @ np.linalg.pinv(o, rcond=1e-11)
            worst = max(worst, np.linalg.norm(lift) / 15)
        if worst < best:
            best = worst
            sample = [WINDOW[i] for i in pos]
    for key in MODELS.values():
        assert rank(reduced(key, sample)) == rank(reduced(key, EIGHT))
    return sample, float(best)


def arrays(images, positions):
    """Physically move the raster and recompute features independent of the model."""
    result = {n: {} for n in MODELS}
    for dy, dx in positions:
        moved = shift(images, dy, dx)
        f = features(moved, length=57)
        # Separate literal per-image FFT check on a deterministic subsample.
        sampled = (
            np.stack([literal(x) for x in moved[::101]]) * 9072 / (255**2 * np.sqrt(3))
        )
        np.testing.assert_allclose(f[::101], sampled, rtol=0, atol=1e-10)
        for name, key in MODELS.items():
            out = f[:, : len(key)] @ (weights(key).T / float(2**63))
            result[name][dy, dx] = out[:, :9] - out[:, 9, None]
    return result


def metrics(pred, truth, center):
    def winners(x):
        return np.concatenate([x, np.zeros_like(x[:, :, :1])], axis=2).argmin(2)

    err = pred - truth
    hit = winners(pred) == winners(truth)
    changed = winners(truth) != winners(center)
    return {
        "n": int(hit.size),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "maximum": float(np.max(np.abs(err))),
        "correct_winners": int(hit.sum()),
        "target_differs_from_center": int(changed.sum()),
        "correct_on_changed": int(hit[changed].sum()),
        "rmse_by_target": np.sqrt(np.mean(err**2, axis=(0, 2))).tolist(),
    }


def evaluate(arrays, designs, interior, latent):
    report = {}
    for name, key in MODELS.items():
        outputs = arrays[name]
        y = np.stack([outputs[delta] for delta in TARGETS], axis=1)
        center = outputs[0, 0][:, None, :]
        aim = design(key, TARGETS)
        result = {}
        for group, positions in designs.items():
            x = np.hstack([outputs[d] for d in positions])
            o = design(key, positions)
            gain = aim @ np.linalg.pinv(o, rcond=1e-11)
            row = {
                "rank": rank(reduced(key, positions)),
                "target_noise_gain": float(np.linalg.norm(gain) / np.sqrt(len(aim))),
            }
            for step in [0, 0.001, 0.1]:
                inputs = x.copy() if not step else step * np.rint(x / step)
                pred = (inputs @ gain.T).reshape(y.shape)
                row[str(step)] = {
                    "interior": metrics(pred[interior], y[interior], center[interior]),
                    "stress": metrics(pred[~interior], y[~interior], center[~interior]),
                }
                if step:
                    continue
                if name == "Cranmer" and group == "grid":
                    h = alias()
                    # h is orthogonal to the two channels which never appear.
                    expected = -(latent @ h)[:, None] * (aim @ h)[None, :] / (h @ h)
                    actual = (pred - y)[interior].reshape(len(latent), -1)
                    row["alias_prediction_error"] = float(
                        np.max(abs(expected - actual))
                    )
                    assert row["alias_prediction_error"] < 1e-8
                else:
                    assert row[str(step)]["interior"]["maximum"] < 1e-8
            result[group] = row
        result["reuse_center"] = metrics(
            np.broadcast_to(center, y.shape)[interior], y[interior], center[interior]
        )
        report[name] = result
    return report


def run():
    sample, objective = select()
    designs = {"grid": GRID, "eight": EIGHT, "spread": sample}
    positions = sorted(set(GRID + EIGHT + sample + TARGETS))
    with np.load("data/mnist.npz") as data:
        x = data["x_train"][:40000]
    edge = np.ones((28, 28), dtype=bool)
    edge[4:-4, 4:-4] = False
    interior = ~x[:, edge].any(1)
    # Include every fourth stress row to limit runtime. All interior rows enter.
    mask = interior | (np.arange(len(x)) % 4 == 0)
    x = x[mask]
    interior = interior[mask]
    latent = pack(moments(x[interior] / 255.0))
    result = evaluate(arrays(x, positions), designs, interior, latent)
    return {
        "seed": SEED,
        "trials": TRIALS,
        "designs": designs,
        "targets": TARGETS,
        "objective": objective,
        "interior": int(interior.sum()),
        "stress": int((~interior).sum()),
        "models": result,
    }


if __name__ == "__main__":
    report = run()
    (HERE / "forecast.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["interior"], report["stress"], report["designs"]["spread"])
    for name, r in report["models"].items():
        for layout in report["designs"]:
            x = r[layout]
            print(
                name,
                layout,
                x["target_noise_gain"],
                [
                    (
                        x[step]["interior"]["rmse"],
                        x[step]["interior"]["correct_winners"],
                    )
                    for step in ["0", "0.001", "0.1"]
                ],
            )
