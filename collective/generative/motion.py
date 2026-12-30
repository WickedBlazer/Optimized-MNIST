"""Fit matched smooth-motion and wrong-class covariance controls, without labels at inference."""

import numpy as np

from collective.generative.study import wrong_digit
from collective.generative.white import noise_covariance
from collective.margins import Moments
from collective.strokes.normalization import recolor


def prototype_rows(labels, seed):
    """Use the first three of the same 80 draws as the 8k-observation control."""
    rng = np.random.default_rng(seed)
    return np.array(
        [
            rng.choice(np.flatnonzero(labels == j), 80, replace=False)[:3]
            for j in range(10)
        ]
    )


def build(images, labels, real, seed):
    """Return (correct, wrong) Moments for the supplied corpus of uint8 images.

    real must contain the actual digit means and within-frequency covariances
    of unit-normalized rows on that corpus. Labels define the sampling pool.
    Internally each prototype is represented by the full covariance induced
    by mean-removed smooth displacements with Gaussian sigma four pixels.
    """
    if images.dtype != np.uint8 or images.shape != (len(labels), 28, 28):
        raise ValueError("Expected uint8 images with shape (N, 28, 28)")
    d = real.mu.shape[1]
    rows = prototype_rows(labels, seed)
    x = images[rows.ravel()].astype(float) / 255
    _, _, smooth = noise_covariance(x, d)
    source = Moments(np.zeros_like(real.mu), smooth.reshape(10, 3, d, d).mean(1))
    return recolor(real, source), recolor(real, wrong_digit(source))
