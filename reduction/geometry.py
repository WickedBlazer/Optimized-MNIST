"""Optional horizontal shear to compensate for handwriting slant."""

import numpy as np

U = np.arange(28)
CENTER = U - 13.5
ROWS = 30 * U[:, None]


def deskew(images, amount=1.0):
    """Sample a horizontal shear. Zero-fill from outside the image."""
    images = np.asarray(images, dtype=float)
    if images.shape[-2:] != (28, 28) or images.ndim not in (2, 3):
        raise ValueError("Expected (28,28) or (N,28,28)")
    if images.ndim == 2:
        row = images.sum(axis=1)
        cy = (row @ CENTER) / max(row.sum(), 1e-10)
        xy = (images @ CENTER) @ CENTER - (images.sum(0) @ CENTER) * cy
        yy = row @ (CENTER * CENTER) - row.sum() * cy**2
        dx = (amount * xy / max(yy, 1e-8)) * (CENTER - cy)
        j = np.floor(dx).astype(int)
        q = (dx - j)[:, None]
        padded = np.zeros((28, 30))
        padded[:, 1:-1] = images
        # A sample outside either boundary uses the zero in column 0 or 29.
        idx = U + j[:, None] + 1
        left = padded.ravel()[ROWS + idx.clip(0, 29)]
        right = padded.ravel()[ROWS + (idx + 1).clip(0, 29)]
        return left + (right - left) * q
    a = images.reshape(-1, 28, 28)
    col = a.sum(axis=1)
    row = a.sum(axis=2)
    mass = np.maximum(row.sum(axis=1), 1e-10)
    cy = (row @ CENTER) / mass
    xy = (a @ CENTER) @ CENTER - (col @ CENTER) * cy
    yy = row @ (CENTER * CENTER) - mass * cy**2
    slope = amount * xy / np.maximum(yy, 1e-8)
    dx = slope[:, None] * (CENTER[None, :] - cy[:, None])
    j = np.floor(dx).astype(int)
    q = (dx - j)[..., None]
    index = U + j[..., None]
    padded = np.zeros((len(a), 28, 30))
    padded[:, :, 1:-1] = a
    left = np.take_along_axis(padded, (index + 1).clip(0, 29), axis=2)
    right = np.take_along_axis(padded, (index + 2).clip(0, 29), axis=2)
    return (left + (right - left) * q).reshape(images.shape)
