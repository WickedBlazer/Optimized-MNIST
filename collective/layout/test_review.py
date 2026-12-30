"""Synthetic cross-checks of curvature, logit-noise propagation and clustering."""

import unittest

import numpy as np
from scipy.special import ndtr, softmax

from collective.layout import forecast as f
from collective.layout.evaluate import resample
from collective.layout.maps import LAYOUTS


class ForecastReview(unittest.TestCase):
    def test_fisher(self):
        rng = np.random.default_rng(8021)
        x = rng.normal(size=(21, 57))
        triples = x[:, :54].reshape(-1, 9, 6)[:, 1:, 3:]
        triples -= triples.mean(-1, keepdims=True)
        teacher = rng.normal(size=(57, 10))
        z = x @ teacher
        h = f.fisher(x, z)
        s = softmax(z / 1.8, axis=1)
        expected = np.mean(
            [
                np.kron(
                    np.outer(xi, xi),
                    f.BASIS @ (np.diag(si) - np.outer(si, si)) @ f.BASIS.T,
                )
                for xi, si in zip(x, s, strict=True)
            ],
            axis=0,
        )
        np.testing.assert_allclose(h, expected, atol=1e-12)
        w = rng.normal(size=(57, 9))
        for layout in LAYOUTS:
            r = layout.change(x)
            t = f.lift(layout, teacher)
            a = layout.change(np.eye(57))
            np.testing.assert_allclose(r @ t, z, atol=1e-10)
            projection = (a @ w).ravel()
            energies = projection @ (h @ projection)
            candidate = r @ w @ f.BASIS
            centered = candidate - (candidate * s).sum(1, keepdims=True)
            np.testing.assert_allclose(
                np.mean((s * centered**2).sum(1)), energies, atol=1e-10
            )

    def test_joint(self):
        rng = np.random.default_rng(8021)
        # Reuse the same stream offset as in the original review calculation.
        rng.normal(size=(21 + 10 + 9, 57))
        z = rng.normal(size=(120, 10)) * 1.4
        y = z.argmax(1)
        sigma = rng.uniform(0.3, 1.4, len(z))
        expected = f.iid_error(z, y, sigma)
        m = z @ f.BASIS.T
        cov = sigma[:, None, None] ** 2 * np.eye(9)
        estimated = np.mean(
            [f.margin_error(m, cov, y, seed=i, power=12) for i in range(4)]
        )
        np.testing.assert_allclose(expected, estimated, atol=0.001)
        scores = np.full((50, 10), -100.0)
        scores[:, :2] = [1.0, 0.0]
        yc = np.zeros(len(scores), int)
        r = np.array([1, -1] + [0] * 8) @ f.BASIS.T
        means = scores @ f.BASIS.T
        cv = np.tile(np.outer(r, r), (len(yc), 1, 1))
        np.testing.assert_allclose(
            ndtr(-0.5), f.margin_error(means, cv, yc, power=12), atol=0.001
        )

    def test_resample(self):
        rng = np.random.default_rng(8021)
        g = np.array([0, 1, 1, 1, 2, 3, 3, 4, 4])
        D = rng.integers(2, size=(3, 4, len(g))).astype(bool)
        n = 20
        stat = resample(D, g, draws=n)
        matching = np.random.default_rng(523901)
        s = matching.integers(4, size=(n, 4))
        w = matching.integers(5, size=(n, 5))
        direct = np.array(
            [
                D[:, si][:, :, np.concatenate([np.where(g == h)[0] for h in wi])].mean(
                    (1, 2)
                )
                for si, wi in zip(s, w, strict=True)
            ]
        )
        np.testing.assert_array_equal(stat, direct)


if __name__ == "__main__":
    unittest.main()
