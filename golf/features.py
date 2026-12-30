"""Independent spatial evaluation of the fixed entries and training sweeps."""

import numpy as np

from golf.entries import MIDDLE, PREFIX
from reduction.engine import fields
from seed import weights


def key(source):
    return source.removeprefix(PREFIX).split(MIDDLE)[0]


def basis(length):
    if length == 54:
        return fields(np.eye(54)).reshape(54, -1)
    if length == 57:
        # Three extra phase outputs at horizontal frequency 3.
        _, x = np.indices((28, 28))
        p = 2 * np.pi * x / 18
        h = np.where((x == 0) | (x == 27), 1, 2) / np.sqrt(3)
        r = np.arange(3)[:, None, None]
        a, b, c = [h * np.cos(p + j * r * 2 * np.pi / 3) for j in range(3)]
        extra = np.stack([2 * a, b, b + c, c], axis=1)
        return np.vstack([basis(54), extra.reshape(3, -1)])
    raise ValueError("Expected 54 or 57 coefficients")


def features(images, power=1.0, length=54, block=256):
    transform = basis(length)
    out = []
    for start in range(0, len(images), block):
        x = images[start : start + block].astype(float) / 255.0
        q = x if power == 1.0 else x**power
        dy, dx = np.gradient(q, axis=(1, 2))
        yy, yx = np.gradient(dy, axis=(1, 2))
        xx = np.gradient(dx, axis=2)
        terms = np.stack([dx - dy, yy, yx, xx], axis=1) * x[:, None]
        out.append(terms.reshape(len(x), -1) @ transform.T)
    return np.vstack(out)


def predict(source, f):
    w = weights(key(source)).T / float(2**63)
    z = f[:, 5:54] if len(w) == 49 else f[:, : len(w)]
    return (z @ w).argmin(axis=1).astype(np.uint8)
