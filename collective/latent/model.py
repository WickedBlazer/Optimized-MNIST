"""Four spatial fields and the exact interior translation law.

Images have shape (n, 28, 28), scaled to [0, 1]. Positive (dy, dx) moves
ink down and right. Positions in a feature array are zero-based in code.
"""

import numpy as np

from seed import weights

Y, X = np.indices((28, 28))
U, V = np.divmod(np.arange(10), 3)
PHASE = 2 * np.pi * (U[:, None, None] * X / 54 + V[:, None, None] * Y / 28)
WINDOW = np.where((X == 0) | (X == 27), 1, 2) / np.sqrt(3)
WAVES = np.stack([np.cos(PHASE), np.sin(PHASE)], axis=1) * WINDOW
# In order L, P, Q, M with coordinate pair (cosine, sine) for each field.
L, P, Q, M = range(4)
COS, SIN = range(2)


def moments(images, block=256):
    """Return (n,10,4,2) real moments, scaled to match golf.features."""
    images = np.asarray(images, dtype=float)
    assert images.ndim == 3 and images.shape[1:] == (28, 28)
    result = np.empty((len(images), 10, 4, 2))
    for start in range(0, len(images), block):
        sl = slice(start, start + block)
        x = images[sl]
        dy, dx = np.gradient(x, axis=(1, 2))
        yy, yx = np.gradient(dy, axis=(1, 2))
        xx = np.gradient(dx, axis=2)
        fields = x[:, None] * np.stack(
            [dx - dy, yy + xx + 2 * yx, yy - xx, yy + xx - 2 * yx], axis=1
        )
        z = fields.reshape(len(x), 4, -1) @ WAVES.reshape(20, -1).T
        result[sl] = z.reshape(len(x), 4, 10, 2).transpose(0, 2, 1, 3)
    return result


def rotate(z, dy, dx):
    """Exact for translations retaining two blank border layers in both images."""
    phi = 2 * np.pi * (U * dx / 54 + V * dy / 28)
    c, s = np.cos(phi)[:, None], np.sin(phi)[:, None]
    a, b = z[..., COS], z[..., SIN]
    return np.stack([a * c - b * s, a * s + b * c], axis=-1)


def project(z, dy=0, dx=0, length=57):
    """Map moments to FFT features. Zero displacement works for all borders."""
    if length not in (54, 57):
        raise ValueError("length must be 54 or 57")
    z = rotate(z, dy, dx) if dy or dx else z
    t = np.sqrt(3) / 2
    l, p, q = z[:, :, L, COS], z[:, :, P, COS], z[:, :, Q, COS]
    r, m = z[:, :, Q, SIN], z[:, :, M, SIN]
    phases = np.stack(
        [
            2 * l + p,
            2 * l - p / 2 - t * r,
            2 * l - p / 2 + t * r,
            q,
            -q / 2 - t * m,
            -q / 2 + t * m,
        ],
        axis=-1,
    )
    return phases.reshape(len(z), 60)[:, :length]


def scores(z, key, dy=0, dx=0):
    return project(z, dy, dx, len(key)) @ (weights(key).T / float(2**63))


def coordinates(length=57):
    """Indices for DC, 8 full frequencies and optional partial frequency 9."""
    if length not in (54, 57):
        raise ValueError("length must be 54 or 57")
    indices = [(0, P, COS), (0, Q, COS)]
    hidden = [False, False]
    for k in range(1, 9):
        indices.extend(
            (k, d, r)
            for d, r in (
                (L, COS),
                (P, COS),
                (Q, COS),
                (Q, SIN),
                (M, SIN),
                (L, SIN),
                (P, SIN),
                (M, COS),
            )
        )
        hidden.extend([False] * 5 + [True] * 3)
    if length == 57:
        indices.extend(
            (9, d, r)
            for d, r in ((L, COS), (P, COS), (Q, SIN), (L, SIN), (P, SIN), (Q, COS))
        )
        hidden.extend([False] * 3 + [True] * 3)
    return np.array(indices).T, np.array(hidden)


def pack(z, length=57):
    """Coordinates needed for all shifted features on the interior support."""
    (k, d, r), _ = coordinates(length)
    return z[:, k, d, r]


def unit_moments(length=57):
    """One basis vector for each packed moment coordinate."""
    (k, d, r), _ = coordinates(length)
    z = np.zeros((len(k), 10, 4, 2))
    z[np.arange(len(k)), k, d, r] = 1
    return z


def design(key, shifts):
    """Stack nine contrasts per shift, digit 0..8 score minus digit 9.

    On interior images, pack(z,len(key)) @ design(key, shifts).T yields
    these contrasts stacked in rows, with digit changing fastest.
    """
    units = unit_moments(len(key))
    pieces = []
    for dy, dx in shifts:
        out = scores(units, key, dy, dx)
        pieces.append((out[:, :9] - out[:, 9, None]).T)
    return np.vstack(pieces)
