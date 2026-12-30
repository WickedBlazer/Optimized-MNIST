"""Independent coordinates of the 54 features and full-image projections."""

import numpy as np

from model import W, fields, maps
from reduction.engine import expansion


def encode(f, size):
    idx, E = expansion(size)
    return f[..., idx], W @ E


def extract(images, block=256):
    return np.vstack(
        [maps_feature(images[i : i + block]) for i in range(0, len(images), block)]
    )


B = fields(np.eye(54)).reshape(54, -1)


def maps_feature(x):
    return maps(x)[0].reshape(len(x), -1) @ B.T
