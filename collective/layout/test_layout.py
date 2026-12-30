"""Tests independent of benchmark downloads."""

import unittest

import numpy as np
from scipy.special import softmax

from collective.layout.forecast import BASIS, Approximation, State, lift, score_stats
from collective.layout.maps import LAYOUTS, program
from seed import CRANMER, features, weights


class LayoutTests(unittest.TestCase):
    def test_render_and_lift(self):
        rng = np.random.default_rng(5351)
        images = rng.integers(256, size=(8, 28, 28), dtype=np.uint8)
        f = np.stack([features(i) for i in images])
        w = rng.standard_normal((57, 10))
        for layout in LAYOUTS:
            z = layout.change(f)
            np.testing.assert_allclose(z @ lift(layout, w), f @ w, atol=1e-10)
            for common in (True, False):
                src = program(layout, CRANMER.decode(), common)
                self.assertEqual(len(src) if common else 276, 276)
                if not common and layout.name == "r000_012":
                    self.assertEqual(len(src), 154)
                for X, row in zip(images, z):
                    variables = {"X": X}
                    exec(src, variables)  # noqa: S102 - render from the fixed key and local layout constants.
                    if "f" in variables:
                        np.testing.assert_allclose(variables["f"], row, atol=1e-10)
                    self.assertEqual(variables["p"], (weights(CRANMER) @ row).argmin())

    def test_factorized_cavity(self):
        rng = np.random.default_rng(814)
        target = rng.normal(size=(3, 2))
        codes = rng.normal(size=(19, 2))
        H = np.eye(6)
        beta = 2.0
        approx = Approximation(H, target, codes)
        result = approx.solve(beta, tol=1e-10)
        e = ((target[:, None, :] - codes) ** 2).sum(-1) / (target**2).sum()
        p = softmax(-beta * e, axis=1)
        m = p @ codes
        c = codes - m[:, None, :]
        np.testing.assert_allclose(result.mean, m, atol=3e-9)
        full = result.cov.reshape(3, 2, 3, 2)
        for i in range(3):
            np.testing.assert_allclose(
                full[i, :, i, :], (c[i].T * p[i]) @ c[i], atol=2e-7
            )
            np.testing.assert_allclose(full[i, :, i - 1, :], 0, atol=1e-12)
        self.assertAlmostEqual(result.distortion, np.sum(p * e), places=5)

    def test_project_covariance(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(3, 5))
        a = rng.normal(size=(45, 36))
        state = State(rng.normal(size=(5, 9)), a @ a.T, 1, 1, 1, 1, 0)
        m, c = score_stats(x, state)
        np.testing.assert_allclose(BASIS @ BASIS.T, np.eye(9), atol=1e-14)
        for i, row in enumerate(x):
            J = np.kron(row, np.eye(9))
            np.testing.assert_allclose(c[i], J @ state.cov @ J.T)
            np.testing.assert_allclose(m[i], J @ state.mean.ravel())


if __name__ == "__main__":
    unittest.main()
