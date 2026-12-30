"""Does the smooth-motion explanation help construct whole keys?"""

from tempfile import TemporaryDirectory

import numpy as np

from collective.data import mnist
from collective.generative.motion import build, prototype_rows
from collective.margins import Moments, unit
from collective.mask import HERE
from collective.refit.train import library, save
from collective.synthesize import Hinge
from golf.features import features


def run():
    images, y = mnist()
    real = Moments.fit(unit(features(images)), y)
    result = {
        "seeds": list(range(6301, 6311)),
        "starts": 24,
        "steps": 70,
        "target": 0.22,
        "jitter": 0.015,
        "fits": [],
    }
    i = np.arange(54) // 6
    mask = i[:, None] == i[None, :]
    with TemporaryDirectory() as work:
        lib = library(work)
        for seed in result["seeds"]:
            trial = seed + 90000
            models = build(images, y, real, trial)
            locations = prototype_rows(y, trial).tolist()
            for kind, m in zip(("motion", "wrong"), models, strict=True):
                np.testing.assert_allclose(m.mu, real.mu, atol=1e-12)
                np.testing.assert_allclose(
                    m.cov[:, mask], real.cov[:, mask], atol=1e-12
                )
                assert np.linalg.eigvalsh(m.cov).min() > -1e-9
                model = Hinge(m, target=0.22)
                key, loss = model.optimize(
                    lib, seed, starts=result["starts"], steps=result["steps"]
                )
                result["fits"].append(
                    {
                        "kind": kind,
                        "seed": seed,
                        "prototypes": locations,
                        "key": key,
                        "loss": loss,
                    }
                )
                print(kind, seed, loss, flush=True)
                save(HERE / "motion.json", result)


if __name__ == "__main__":
    run()
