"""Does the predictive covariance need orientation and gradient polarity?"""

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


def directions(y, x):
    norm = np.hypot(y, x)
    scale = np.where(norm > 0, norm, 1.0)
    return {
        "signed": (y, x),
        "magnitude": (norm,),
        "absolute": (np.abs(y), np.abs(x)),
        "doubled": ((y * y - x * x) / scale, 2 * y * x / scale),
    }


def variants(images, d):
    j = jacobian(images, d)
    y, x = np.gradient(images, axis=(1, 2))
    for name, vectors in directions(y, x).items():
        np.testing.assert_allclose(
            sum(v * v for v in vectors), y * y + x * x, atol=1e-12
        )
        c = sum(smooth(j * v[:, None], 4) for v in vectors)
        yield "3_" + name, Moments(np.zeros((10, d)), c.reshape(10, 3, d, d).mean(1))


def main():
    start = time.process_time()
    images, labels = mnist(0, 40000)
    f = features(images, length=57)
    training = json.loads((HERE.parent / "refit" / "keys.json").read_text())
    check = json.loads((HERE / "white.json").read_text())["runs"]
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
            original = check[str(seed)][str(d)]["3_jacobian_smooth"]
            for name, entry in original["keys"].items():
                assert row["3_signed"]["keys"][name]["hits"] == entry["hits"]
            result["runs"].setdefault(str(seed), {})[str(d)] = row
        print(
            d, round(time.process_time() - start, 1), "CPU seconds elapsed", flush=True
        )
    (HERE / "alignment.json").write_text(
        json.dumps(result, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
