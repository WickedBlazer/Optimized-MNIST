"""Synthetic checks, including noncommuting covariance and tangent projection."""

import unittest

import numpy as np
from scipy.ndimage import gaussian_filter

from collective.generative.polarity import AXES, signs
from collective.generative.tangent import tangent
from collective.generative.white import jacobian, noise_covariance
from collective.margins import Moments, unit
from collective.strokes.normalization import recolor
from seed import features as literal_fft


class TangentTest(unittest.TestCase):
    def test_geometry(self):
        rng = np.random.default_rng(1939)
        x = rng.normal(size=(600, 15))
        x[:, 3] = -x[:, 4] - x[:, 5]
        x = unit(x)
        y = np.repeat(np.arange(10), 60)
        real = Moments.fit(x, y)
        block = real.ablate("frequency")
        delta = x - real.mu[y]
        residual = (delta * delta).sum(1)[:, None] * delta
        third = residual.reshape(10, 60, 15).mean(1)
        np.testing.assert_allclose(
            (real.cov @ real.mu[..., None])[..., 0], -third / 2, atol=1e-15
        )
        for condition in (True, False):
            source = tangent(block, block.mu[:, None], condition)
            np.testing.assert_allclose(source.cov @ block.mu[..., None], 0, atol=1e-14)
            np.testing.assert_allclose(
                source.cov,
                tangent(block, -3 * block.mu[:, None], condition).cov,
                atol=1e-14,
            )
            matched = recolor(block, source)
            np.testing.assert_array_equal(matched.ablate("frequency").cov, block.cov)
            self.assertGreater(np.linalg.eigvalsh(matched.cov).min(), -1e-12)
            sv = np.linalg.svd(matched.cov[:, :6, 6:], compute_uv=False)
            self.assertLess(sv[:, 1 if condition else 2].max(), 1e-12)
            normals = x.reshape(10, 60, 15)[:, :3]
            individual = [
                tangent(block, n[:, None], condition).cov
                for n in normals.transpose(1, 0, 2)
            ]
            np.testing.assert_allclose(
                tangent(block, normals, condition).cov, np.mean(individual, 0)
            )

    def test_partition(self):
        rng = np.random.default_rng(3847)
        g = rng.normal(size=(23, 2))
        a = rng.normal(size=(23, 5))
        k = a @ a.T
        cov = k * (g @ g.T)
        h = rng.normal(size=23)
        for axis in AXES.values():
            s = signs(*g.T, *axis)
            left = s < 0
            folded = g * s[:, None]
            changed = k * (folded @ folded.T)
            np.testing.assert_allclose(
                np.linalg.eigvalsh(cov), np.linalg.eigvalsh(changed), atol=1e-12
            )
            cross = h[left] @ cov[left][:, ~left] @ h[~left]
            self.assertAlmostEqual(h @ (changed - cov) @ h, -4 * cross, places=11)

    def test_literal_fft_and_spatial_covariance(self):
        # A quadratic map has derivative along h equal to the centered
        # difference at unit step. Recover every column in literal FFT units.
        x = np.random.default_rng(123).random((28, 28))
        base = literal_fft(x)
        pixels = np.eye(784).reshape(784, 28, 28)
        derivative = np.column_stack(
            [(literal_fft(x + h) - literal_fft(x - h)) / 2 for h in pixels]
        )

        # Blur and subtract the mean on 784 input impulses. Compute the
        # complete pixel covariance before applying the feature Jacobian.
        a = gaussian_filter(pixels, (0, 4, 4)).reshape(784, 784)
        a -= a.mean(1, keepdims=True)
        g = np.stack(np.gradient(x), -1).reshape(784, 2)
        pixel_cov = (a.T @ a) * (g @ g.T)

        for d in (54, 57):
            f = base[:d]
            z = f / np.linalg.norm(f)
            frozen = derivative[:d] / np.linalg.norm(f)
            j = (np.eye(d) - np.outer(z, z)) @ frozen
            np.testing.assert_allclose(
                jacobian(x[None], d, freeze_norm=True)[0].reshape(d, 784),
                frozen,
                atol=1e-13,
            )
            np.testing.assert_allclose(
                jacobian(x[None], d)[0].reshape(d, 784), j, atol=1e-13
            )
            np.testing.assert_allclose(z @ j, 0, atol=1e-13)
            np.testing.assert_allclose(j @ x.ravel(), 0, atol=1e-13)
            actual = noise_covariance(x[None], d)[2, 0]
            expected = j @ pixel_cov @ j.T
            np.testing.assert_allclose(
                actual, expected, rtol=0, atol=1e-11 * np.max(np.abs(expected))
            )


if __name__ == "__main__":
    unittest.main()
