"""Alternate proof via evaluations at 108 reduced conjugates, prime 757."""

from math import gcd
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def rank(a):
    a = a.copy() % 757
    k = 0
    for j in range(a.shape[1]):
        loc = np.flatnonzero(a[k:, j])
        if not loc.size:
            continue
        a[[k, k + loc[0]]] = a[[k + loc[0], k]]
        t = pow(int(a[k, j]), -1, 757)
        a[k] = (a[k] * t) % 757
        a[k + 1 :] = (a[k + 1 :] - a[k + 1 :, j, None] * a[k]) % 757
        k += 1
    return k


def conjugate_rows(im):
    y, x = np.indices(im.shape)
    on = im.nonzero()
    cols = []
    # Use NumPy gradient on exactly representable dyadic inputs,
    # not the integer-difference implementation in the study.
    stack = np.gradient(np.gradient(im.astype(float)))
    j = np.where((x == 0) | (x == 27), 1, 2)
    m = np.asarray([4 * im * t * j for t in stack], dtype=np.int64)
    cop = [t for t in range(378) if gcd(t, 756) == 1]
    cs = np.array([(pow(2, t, 757) + pow(2, -t, 757)) % 757 for t in range(756)])
    omega = cs[(np.array(cop)[:, None] * np.arange(756)) % 756]
    for i in range(57):
        u, v = i // 18, (i // 6) % 3
        a, b = (i // 3) % 2, i % 3
        col = 0
        for c in range(3):
            phase = 14 * u * x + 27 * v * y + 252 * b * c
            t = m[c, 0] + (-1) ** a * m[c, 1]
            col += omega[:, phase[on] % 756] @ t[on]
        cols.append(col % 757)
    return np.stack(cols, axis=1)


D = np.load(ROOT / "data/mnist.npz")["x_train"][[0, 1, 71]]
a = np.stack([conjugate_rows(im) for im in D])
for d in (54, 57):
    z = a[:, :, :d]
    first = rank(z[:2].reshape(-1, d))
    all3 = rank(z.reshape(-1, d))
    two = rank(z[[0, 2]].reshape(-1, d))
    print("ranks", d, first, all3, two)
    assert [first, all3, two] == [d - 12, d - 11, d - 12]
