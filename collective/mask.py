"""Conditional letter completion and forecasts from development moments."""

import json
from pathlib import Path

import numpy as np

from collective.cuts import predict
from collective.data import mnist
from collective.geometry import CLUSTERS, condition, descriptors
from collective.margins import POWER, Decoder, Moments, ids, letters, unit
from golf.features import features
from seed import CRANMER, SHORT

HERE = Path(__file__).parent
KEYS = {"cranmer": CRANMER, "solstice": SHORT}
STYLES = (
    "full",
    "frequency",
    "diagonal",
    "triple",
    "pooled",
    "isotropic",
    "wrong_labels",
    "pc1",
    "pc2",
    "pc3",
    "pc4",
    "pc5",
    "pc6",
    "pc8",
    "pc10",
    "pc18",
)
FIT_STYLES = ("full", "frequency", "pc6")


def report(cost, idx):
    # Deterministic tie break by the first printable candidate.
    order = np.argsort(cost, axis=1, kind="stable")
    ranks = 1 + (order == idx[:, None]).argmax(1)
    return {
        "predicted": letters(cost.argmin(1)),
        "hits": int((cost.argmin(1) == idx).sum()),
        "top5": int((ranks <= 5).sum()),
        "ranks": ranks.tolist(),
    }


def mean_only(m, idx):
    book = POWER - POWER.mean(axis=1, keepdims=True)
    mu = m.mu.mean(0)
    scores = []
    for j in range(len(idx)):
        w = book[idx]
        w[j] = 0
        scores.append(((mu @ w + mu[j] * book) ** 2).sum(1))
    return report(np.asarray(scores), idx)


def repair(stats, idx):
    # Keep the same nine complete groups for both keys.
    rng = np.random.default_rng(20287)
    masks = [("frequency", np.arange(j, j + 6)) for j in range(0, 54, 6)]
    masks += [("dispersed", g) for g in rng.permutation(54).reshape(9, 6)]
    masks += [("half", g) for _ in range(3) for g in rng.permutation(54).reshape(2, 27)]
    results = []
    for method in FIT_STYLES:
        model = Decoder(stats.ablate(method), POWER)
        for i, (kind, mask) in enumerate(masks):
            visible = idx.copy()
            visible[mask] = -1
            p = model.repair(visible, mask, seed=101 + 6 * i, restarts=3)
            results.append(
                {
                    "model": method,
                    "kind": kind,
                    "mask0": mask.tolist(),
                    "key": letters(p),
                    "retrieved": int((p[mask] == idx[mask]).sum()),
                }
            )
    return results


def learn(x, y, z, code):
    idx = ids(code)
    w = POWER[idx]
    stats = Moments.fit(x, y)
    singles = {"mean": mean_only(stats, idx)}
    predictions = predict(stats, w)
    for variant in STYLES:
        dec = Decoder(stats.ablate(variant), POWER)
        singles[variant] = report(dec.singles(idx), idx)
        if variant == "pc6":
            predictions["ranks"][variant] = predict(dec.moments, w)["ranks"]["normal"]
    # Six class-specific PCs with the complete within-frequency residual
    # restored. In contrast, pc6 above only restores marginal variances.
    _, pcs = np.linalg.eigh(stats.cov)
    coords = np.empty((len(y), 6))
    for g in range(10):
        coords[y == g] = x[y == g] @ pcs[g, :, -6:]
    hidden = condition(x, y, coords)
    singles["pc6_blocks"] = report(Decoder(hidden, POWER).singles(idx), idx)
    predictions["ranks"]["pc6_blocks"] = predict(hidden, w)["ranks"]["normal"]
    exp = {}
    for label, sub in CLUSTERS.items():
        model = condition(x, y, z[:, sub])
        dec = Decoder(model, POWER)
        singles[label] = report(dec.singles(idx), idx)
        p = predict(model, w)
        exp[label] = p["intact"]
        predictions["ranks"][label] = p["ranks"]["normal"]
    # Matched-dimensional linear projection controls. Projections of features
    # contain orientation and frequency information themselves.
    random = {}
    for d in (2, 4, 5, 6, 13):
        controls = []
        for i in range(12):
            rng = np.random.default_rng(2991 + i)
            model = condition(x, y, x @ rng.normal(size=(len(idx), d)))
            dec = Decoder(model, POWER)
            controls.append([report(dec.singles(idx), idx)["hits"], float(dec.loss(w))])
        random[str(d)] = controls
    return {
        "singles": singles,
        "cuts": predictions,
        "proxy_loss": exp,
        "random_controls": random,
        "repair": repair(stats, idx),
    }


def run():
    images, y = mnist()
    f = features(images, length=57)
    z = descriptors(images)
    results = {}
    for name, code in KEYS.items():
        row = learn(unit(f[:, : len(code)]), y, z, code)
        results[name] = row
        print(name, {k: r["hits"] for k, r in row["singles"].items()}, flush=True)
    (HERE / "masked.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    run()
