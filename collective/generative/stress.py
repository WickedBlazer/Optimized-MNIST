"""Does smoothing help for any perturbation, or specifically motion of ink?"""

import json
import time

import numpy as np
from scipy.ndimage import gaussian_filter

from collective.data import mnist
from collective.generative.study import HERE, evaluate, wrong_digit
from collective.generative.white import gram, jacobian
from collective.margins import Moments, unit
from collective.strokes.normalization import keys, recolor
from golf.features import features


def smooth(z, sigma, remove_mean=True):
    if remove_mean:
        z = z - z.mean((-2, -1), keepdims=True)
    return gram(gaussian_filter(z, (0, 0, sigma, sigma)))


def alternatives(x, d):
    j = jacobian(x, d)
    g = np.gradient(x, axis=(1, 2))

    def displacement(sigma, remove_mean=True):
        return sum(smooth(j * u[:, None], sigma, remove_mean) for u in g)

    return {
        "additive": smooth(j, 4),
        "motion2": displacement(2),
        "motion4": displacement(4),
        "motion8": displacement(8),
        "uncentered": displacement(4, False),
    }


def variants(x, d):
    parts = [alternatives(images, d) for images in np.array_split(x, 3)]
    choices = {}
    for mode in parts[0]:
        c = np.concatenate([p[mode] for p in parts]).reshape(10, 3, d, d).mean(1)
        choices["3_" + mode] = Moments(np.zeros((10, d)), c)
    choices["3_misassigned"] = wrong_digit(choices["3_motion4"])
    return choices


def main():
    start = time.process_time()
    x, y = mnist(0, 40000)
    f = features(x, length=57)
    training = json.loads((HERE.parent / "refit" / "keys.json").read_text())
    tasks = {}
    for d in (54, 57):
        z = unit(f[:, :d])
        tasks[d] = (
            Moments.fit(z[:20000], y[:20000]),
            Moments.fit(z[20000:], y[20000:]),
            keys(training, d),
        )
    check = json.loads((HERE / "white.json").read_text())["runs"]
    assert len(check) == 8
    report = {"54": {}, "57": {}, "runs": {}}
    for seed in range(3881, 3889):
        rng = np.random.default_rng(seed)
        ids = np.array(
            [
                rng.choice(np.flatnonzero(y[:20000] == j), 80, replace=False)
                for j in range(10)
            ]
        )
        originals = x[ids[:, :3].reshape(-1)].astype(float) / 255
        row = {}
        for d, (real, truth, cases) in tasks.items():
            row[str(d)] = {
                k: evaluate(recolor(real, v), truth, cases)
                for k, v in variants(originals, d).items()
            }
            duplicate = check[str(seed)][str(d)]["3_jacobian_smooth"]
            for name, entry in duplicate["keys"].items():
                assert row[str(d)]["3_motion4"]["keys"][name]["hits"] == entry["hits"]
        report["runs"][str(seed)] = row
        print(
            seed,
            round(time.process_time() - start, 1),
            "CPU seconds elapsed",
            flush=True,
        )
    (HERE / "stress.json").write_text(
        json.dumps(report, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
