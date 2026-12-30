"""White and smooth sensitivity models, exploratory follow-up to confirmation."""

import numpy as np
from scipy.ndimage import gaussian_filter

from collective.generative.study import DRAWS, HERE, run
from collective.margins import Moments
from golf.features import basis


def jacobian(x, d, *, freeze_norm=False):
    """Differentiate normalized features. freeze_norm holds the denominator fixed."""
    a, b, c, e = basis(d).reshape(d, 4, 28, 28).transpose(1, 0, 2, 3)
    D = np.gradient(np.eye(28), axis=0)
    D2 = D @ D
    z = x[:, None]
    forward = a * (z @ D.T - D @ z) + b * (D2 @ z) + c * (D @ z @ D.T) + e * (z @ D2.T)
    adjoint = (
        (z * a) @ D - D.T @ (z * a) + D2.T @ (z * b) + D.T @ (z * c) @ D + (z * e) @ D2
    )
    f = (z * forward).sum((-1, -2))
    length = np.linalg.norm(f, axis=1, keepdims=True)
    unit = (f / length)[:, :, None, None]
    h = forward + adjoint
    if freeze_norm:
        return h / length[:, :, None, None]
    return (h - unit * (h * unit).sum(1, keepdims=True)) / length[:, :, None, None]


def gram(z):
    a = z.reshape(len(z), z.shape[1], 784)
    return a @ a.transpose(0, 2, 1)


def noise_covariance(x, d):
    j = jacobian(x, d)
    ink = gram(j)
    white = np.zeros_like(ink)
    smooth = np.zeros_like(ink)
    for gradient in np.gradient(x, axis=(1, 2)):
        z = j * gradient[:, None]
        white += gram(z)
        z -= z.mean((-1, -2), keepdims=True)
        smooth += gram(gaussian_filter(z, (0, 0, 4, 4)))
    return np.stack([ink, white, smooth])


def variants(previous, x, d):
    out = {}
    cov = np.concatenate(
        [noise_covariance(x[i : i + 10] / 255.0, d) for i in range(0, len(x), 10)],
        axis=1,
    )
    for k in DRAWS:
        for mode in ("within", "all"):
            out[f"{k}_white_{mode}"] = previous[f"{k}_random_{mode}"]
        for name, z in zip(("ink", "white", "smooth"), cov):
            c = z.reshape(10, 10, d, d)[:, :k].mean(1)
            out[f"{k}_jacobian_{name}"] = Moments(np.zeros((10, d)), c)
    return out


if __name__ == "__main__":
    run(range(3881, 3889), HERE / "white.json", True, extra=variants)
