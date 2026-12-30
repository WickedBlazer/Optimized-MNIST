"""A deliberate near-tie, sensitive to the numerical library and accumulation order."""

import json
from pathlib import Path

import numpy as np

from collective.data import mnist
from seed import CRANMER, SHORT


def scores(image, k):
    d = np.gradient
    raw = np.fft.irfftn(image * d(d(image))).T
    data = raw[:3, :3].flat if len(k) == 54 else raw[:, :3].flat[:57]
    return ([*k] ** np.c_[11:21] @ data) / float(2**63)


def run():
    z = mnist(0, 2)[0].astype(float)
    result = {}
    for key, t in [(CRANMER, 0.33117218525085), (SHORT, 0.3713576670342844)]:
        swap = key[:1] + key[2:3] + key[1:2] + key[3:]
        image = z[0] + t * (z[1] - z[0])
        a, b = scores(image, key), scores(image, swap)
        result[str(len(key))] = {
            "t": t,
            "winners": [int(a.argmin()), int(b.argmin())],
            "five_minus_three": [float(a[5] - a[3]), float(b[5] - b[3])],
            "max_absolute_difference": float(np.abs(a - b).max()),
        }
    return result


if __name__ == "__main__":
    Path(__file__).with_suffix(".json").write_text(json.dumps(run(), indent=2) + "\n")
