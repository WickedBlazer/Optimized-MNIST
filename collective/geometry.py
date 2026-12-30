"""Give shared within-digit variation a physical interpretation using simple statistics."""

import numpy as np

from collective.margins import Moments


def descriptors(images):
    """Intensity moments, axis-aligned extents, gradient energy, two orientation moments."""
    y, x = np.indices((28, 28))
    out = []
    for i in range(0, len(images), 512):
        z = images[i : i + 512].astype(float) / 255
        r = z.reshape(len(z), -1)
        mass = r.sum(axis=1)
        denom = mass.clip(min=1.0e-12)
        cx = r @ x.ravel() / denom
        cy = r @ y.ravel() / denom
        wx = r @ (x * x).ravel() / denom - cx**2
        wy = r @ (y * y).ravel() / denom - cy**2
        sl = r @ (x * y).ravel() / denom - cx * cy
        rows = z.sum(axis=2) > 0
        cols = z.sum(axis=1) > 0
        height = 28 - rows.argmax(1) - rows[:, ::-1].argmax(1)
        width = 28 - cols.argmax(1) - cols[:, ::-1].argmax(1)
        ink = (r * r).sum(axis=1)
        dy, dx = np.gradient(z, axis=(1, 2))
        gxx = (dx * dx).sum((1, 2))
        gyy = (dy * dy).sum((1, 2))
        gxy = (dy * dx).sum((1, 2))
        eng = (gxx + gyy).clip(min=1.0e-12)
        out.append(
            np.column_stack(
                [
                    cx,
                    cy,
                    wx,
                    wy,
                    sl,
                    width,
                    height,
                    mass,
                    ink,
                    eng,
                    ink / eng,
                    (gxx - gyy) / eng,
                    2 * gxy / eng,
                ]
            )
        )
    return np.vstack(out)


CLUSTERS = {
    "position": [0, 1],
    "shape": [2, 3, 4, 5, 6],
    "ink": [7, 8, 9, 10],
    "orientation": [11, 12],
    "all": list(range(13)),
}


def condition(x, y, z):
    """Keep shared linear regression on z, drop only between-frequency residuals."""
    stats = Moments.fit(x, y)
    i = np.arange(x.shape[1]) // 6
    same = i[:, None] == i[None, :]
    for digit in range(10):
        a = x[y == digit] - stats.mu[digit]
        b = z[y == digit]
        b = (b - b.mean(0)) / np.maximum(b.std(0), 1e-10)
        approx = b @ np.linalg.lstsq(b, a, rcond=1e-8)[0]
        shared = approx.T @ approx / len(a)
        stats.cov[digit] = np.where(same, stats.cov[digit], shared)
    return stats
