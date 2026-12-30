"""Change signs only in the covariance of pixel motion, a development diagnostic."""

import json
import time

import numpy as np

from collective.data import mnist
from collective.generative.motion import prototype_rows
from collective.generative.stress import smooth
from collective.generative.study import HERE, evaluate
from collective.generative.white import jacobian
from collective.margins import Moments, unit
from collective.strokes.normalization import keys, recolor
from golf.features import features

AXES = {
    "vertical": (1, 0),
    "horizontal": (0, 1),
    "down_right": (1, 1),
    "up_right": (-1, 1),
}


def signs(y, x, a, b):
    """Flip each vector into the chosen half-plane, breaking perpendicular ties."""
    dot = a * y + b * x
    return np.where(np.where(np.abs(dot) > 1e-12, dot, -b * y + a * x) < 0, -1.0, 1.0)


def variants(images, d):
    j = jacobian(images, d)
    y, x = np.gradient(images, axis=(1, 2))
    for name, axis in AXES.items():
        s = signs(y, x, *axis)
        np.testing.assert_array_equal(signs(-y, -x, *axis) * (-y), s * y)
        np.testing.assert_array_equal(signs(-y, -x, *axis) * (-x), s * x)
        # Pixel-pair multiplier becomes s_i*s_j in {-1,+1}. Hence each
        # absolute dot product and each absolute covariance are unchanged.
        c = sum(smooth(j * (s * g)[:, None], 4) for g in (y, x))
        yield (
            "3_fold_" + name,
            Moments(np.zeros((10, d)), c.reshape(10, 3, d, d).mean(1)),
        )


def main():
    start = time.process_time()
    images, labels = mnist(0, 40000)
    f = features(images, length=57)
    training = json.loads((HERE.parent / "refit" / "keys.json").read_text())
    result = {"54": {}, "57": {}, "runs": {}}
    for d in (54, 57):
        z = unit(f[:, :d])
        real = Moments.fit(z[:20000], labels[:20000])
        truth = Moments.fit(z[20000:], labels[20000:])
        cases = keys(training, d)
        for seed in range(3881, 3889):
            idx = prototype_rows(labels[:20000], seed)
            x = images[idx.ravel()].astype(float) / 255
            row = {
                name: evaluate(recolor(real, m), truth, cases)
                for name, m in variants(x, d)
            }
            result["runs"].setdefault(str(seed), {})[str(d)] = row
        print(
            d, round(time.process_time() - start, 1), "CPU seconds elapsed", flush=True
        )
    (HERE / "polarity.json").write_text(
        json.dumps(result, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
