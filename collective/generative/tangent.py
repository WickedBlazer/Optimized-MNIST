"""Explore the norm derivative and gradient signs while preserving calibration."""

import json
from pathlib import Path

import numpy as np

from collective.cuts import predict
from collective.data import mnist
from collective.generative.bridge import assess
from collective.generative.motion import prototype_rows
from collective.generative.polarity import AXES, signs
from collective.generative.report import summary, table
from collective.generative.stress import smooth
from collective.generative.study import HERE, evaluate
from collective.generative.white import jacobian
from collective.margins import Moments, ids, unit
from collective.strokes.normalization import keys, recolor
from golf.features import features


def tangent(block, normals, condition):
    """Return the pre-matching covariance averaged over normals for each digit.

    block is a Moments object with all cross-frequency terms removed.
    normals has shape (digits, prototypes, features).
    """
    d = block.cov[:, None]
    x = normals[..., None]
    if condition:
        u = d @ x
        var = x.swapaxes(-2, -1) @ u
        c = d - (u @ u.swapaxes(-2, -1)) / np.where(var > 0, var, np.inf)
    else:
        unit_x = x / np.linalg.norm(x, axis=-2, keepdims=True)
        p = np.eye(x.shape[-2]) - unit_x @ unit_x.swapaxes(-2, -1)
        c = p @ d @ p
    return Moments(block.mu, c.mean(axis=1))


def variants(x, d):
    normal = jacobian(x, d)
    frozen = jacobian(x, d, freeze_norm=True)
    z = unit(features(x * 255, length=d))[:, :, None, None]
    np.testing.assert_allclose(
        frozen - z * (z * frozen).sum(1, keepdims=True), normal, atol=1e-13
    )
    g = np.gradient(x, axis=(1, 2))
    for j, label in ((normal, "unit"), (frozen, "frozen")):
        for axis in ("signed", *AXES):
            s = 1 if axis == "signed" else signs(*g, *AXES[axis])
            c = sum(smooth(j * (s * h)[:, None], 4) for h in g)
            yield (
                label + "_" + axis,
                Moments(np.zeros((10, d)), c.reshape(10, 3, d, d).mean(1)),
            )


def run_length(images, y, raw, training, bridge, result, d):
    """Evaluate one feature family with the same supplied moments throughout."""
    runs = result["runs"]
    z = unit(raw[:, :d])
    real = Moments.fit(z[:20000], y[:20000]).ablate("frequency")
    truth = Moments.fit(z[20000:], y[20000:])
    cases = keys(training, d)
    _, key, book = cases[0]
    w = book[ids(key)]
    target = np.asarray(bridge[str(d)]["actual"])
    sizes = np.asarray(predict(real, w)["ranks"]["size"])
    cuts = result["cuts"][str(d)] = {}

    def record(row, name, source):
        model = recolor(real, source)
        np.testing.assert_array_equal(model.ablate("frequency").cov, real.cov)
        row[name] = evaluate(model, truth, cases)
        p = predict(model, w)["ranks"]["normal"]
        cuts.setdefault(name, []).extend(assess([p], target, sizes, True))

    constraints = [(True, "condition"), (False, "project")]
    for condition, label in constraints:
        source = tangent(real, real.mu[:, None], condition)
        record(result[str(d)], label + "_mean", source)
    for seed, run in runs.items():
        idx = prototype_rows(y[:20000], int(seed))
        row = run[str(d)] = {}
        for condition, label in constraints:
            source = tangent(real, z[idx], condition)
            record(row, label + "_three", source)
        x = images[idx.ravel()].astype(float) / 255
        for name, source in variants(x, d):
            record(row, name, source)


def main():
    images, y = mnist(0, 40000)
    raw = features(images, length=57)
    training = json.loads((HERE.parent / "refit" / "keys.json").read_text())
    bridge = json.loads((HERE / "bridge.json").read_text())
    runs = {str(seed): {} for seed in range(3881, 3889)}
    result = {"54": {}, "57": {}, "runs": runs, "cuts": {}}
    for d in (54, 57):
        run_length(images, y, raw, training, bridge, result, d)
    out = Path(__file__).with_suffix(".json")
    out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    table(summary(result))


if __name__ == "__main__":
    main()
