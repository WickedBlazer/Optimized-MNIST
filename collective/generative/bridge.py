"""Predict which two-donor partitions will damage the published classifiers."""

import json
import time

import numpy as np
from scipy.stats import spearmanr

from collective.cuts import predict
from collective.data import mnist
from collective.generative.donors import exact_ranks
from collective.generative.stress import smooth
from collective.generative.study import HERE, estimates, interventions, wrong_digit
from collective.generative.white import jacobian, noise_covariance
from collective.margins import POWER, Moments, ids, unit
from collective.strokes.normalization import recolor
from golf.features import features
from seed import CRANMER, SHORT


def project(stats, seed=None):
    """Regress on six class PCs or twelve fixed random linear measurements."""
    c = stats.cov
    if seed is None:
        _, v = np.linalg.eigh(c)
        proj = v[:, :, -6:]
    else:
        proj = np.random.default_rng(seed).standard_normal((1, c.shape[-1], 12))
    g = c @ proj
    cov = g @ np.linalg.pinv(proj.swapaxes(1, 2) @ g) @ g.swapaxes(1, 2)
    i = np.arange(c.shape[-1]) // 6
    return Moments(stats.mu, np.where(i[:, None] == i[None], c, cov))


def controls(raw, idx, base, random, images, d):
    # Only k=3. Eight endpoints per prototype, plus the exact sensitivity models.
    selected = {"original", "real8", "geometry_within", "random_within"}
    for name, c in estimates(raw, base, random, idx, d):
        if name.startswith("3_") and name[2:] in selected:
            yield name[2:], c
    x = images.reshape(10, 10, 28, 28)[:, :3].reshape(30, 28, 28) / 255.0
    _, white, motion = noise_covariance(x, d)
    additive = smooth(jacobian(x, d), 4)
    for name, a in [("white", white), ("smooth", motion), ("additive", additive)]:
        m = Moments(np.zeros((10, d)), a.reshape(10, 3, d, d).mean(1))
        yield name, m
        if name == "smooth":
            yield "misassigned", wrong_digit(m)


def forecasts(images, raw, y):
    tasks = {}
    results = {}
    for code in (SHORT, CRANMER):
        d = len(code)
        real = Moments.fit(unit(raw[:, :d]), y)
        w = POWER[ids(code)]
        tasks[d] = real, w
        full = predict(real, w)["ranks"]
        results[d] = {
            "size": [full["size"]],
            "energy": [full["energy"]],
            "full": [full["normal"]],
            "pc6_blocks": [predict(project(real), w)["ranks"]["normal"]],
        }
    for seed in range(3881, 3889):
        rng = np.random.default_rng(seed)
        idx = np.array(
            [rng.choice(np.flatnonzero(y == j), 80, replace=False) for j in range(10)]
        )
        x0 = images[idx[:, :10].reshape(-1)].astype(float)
        base, random, _ = interventions(x0, rng)
        for d, (real, w) in tasks.items():
            stats = {
                k: recolor(real, c) for k, c in controls(raw, idx, base, random, x0, d)
            }
            stats["random_projection12"] = project(real, seed)
            for name, m in stats.items():
                results[d].setdefault(name, []).append(predict(m, w)["ranks"]["normal"])
    return results


def assess(predicted, actual, sizes, calibrated):
    result = []
    for row in predicted:
        p = np.asarray(row)
        corr = float(spearmanr(p, actual).statistic)
        same = [
            float(spearmanr(p[sizes == i], actual[sizes == i]).statistic)
            for i in np.unique(sizes)
            if np.ptp(p[sizes == i]) > 1e-12
        ]
        result.append(
            {
                "spearman": corr,
                "mean_within_size": float(np.mean(same)) if same else None,
                "mae": float(np.mean(np.abs(p - actual))) if calibrated else None,
                "worst_partition_index": int(np.argmax(p)),
            }
        )
    return result


def main():
    start = time.process_time()
    x, y = mnist(0, 20000)
    pred = forecasts(x, features(x, length=57), y)
    print("Forecast CPU seconds", round(time.process_time() - start, 1), flush=True)
    future, labels = mnist(20000, 40000)
    z = features(future, length=57)
    out = {}
    for code in (SHORT, CRANMER):
        d = len(code)
        truth = exact_ranks(unit(z[:, :d]), labels, POWER[ids(code)])
        sizes = np.asarray(pred[d]["size"][0])
        out[d] = {
            "actual": truth.tolist(),
            "methods": {
                k: assess(a, truth, sizes, k not in ("energy", "size"))
                for k, a in pred[d].items()
            },
        }
        print(
            "Finished",
            d,
            "CPU seconds",
            round(time.process_time() - start, 1),
            flush=True,
        )
    (HERE / "bridge.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
