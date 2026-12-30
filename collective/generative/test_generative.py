"""Checks on finite rank and singular covariance, independent of the images."""

import unittest

import numpy as np

from collective.generative.motion import build, prototype_rows
from collective.generative.polarity import AXES, signs
from collective.generative.stress import variants
from collective.generative.study import empirical, match_pixels, noise_warp, top_choices
from collective.generative.white import jacobian
from collective.margins import POWER, Decoder, ids, unit
from collective.strokes.normalization import recolor
from golf.features import features
from seed import SHORT


class Tests(unittest.TestCase):
    def test_sign_only(self):
        g = np.indices((9, 9)).reshape(2, -1).T - 4
        for axis in AXES.values():
            folded = signs(*g.T, *axis)[:, None] * g
            np.testing.assert_array_equal(abs(folded @ folded.T), abs(g @ g.T))
            np.testing.assert_array_equal(folded, folded[::-1])

    def test_motion_matches_experiment(self):
        rng = np.random.default_rng(123)
        labels = np.repeat(np.arange(10), 82)
        x = rng.integers(256, size=(len(labels), 28, 28), dtype=np.uint8)
        reference = empirical(rng.standard_normal((10, 22, 54)))
        seed = 3882
        idx = prototype_rows(labels, seed)
        test = variants(x[idx.ravel()].astype(float) / 255, 54)
        items = build(x, labels, reference, seed)
        for model, key in zip(items, ("3_motion4", "3_misassigned")):
            expected = recolor(reference, test[key])
            np.testing.assert_allclose(model.cov, expected.cov, atol=2e-10)
            np.testing.assert_array_equal(model.mu, reference.mu)
            np.testing.assert_array_equal(
                model.ablate("frequency").cov, reference.ablate("frequency").cov
            )

    def test_derivative(self):
        rng = np.random.default_rng(3219)
        x = rng.random((8, 28, 28))
        v = rng.standard_normal(x.shape)
        eps = 1e-6
        for n in (54, 57):
            f, g = [unit(features(255 * (x + h * v), length=n)) for h in (eps, -eps)]
            actual = np.einsum("nkhw,nhw->nk", jacobian(x, n), v)
            np.testing.assert_allclose((f - g) / (2 * eps), actual, atol=2e-9)

    def test_transport(self):
        rng = np.random.default_rng(790)
        x = rng.standard_normal((10, 24, 54)).reshape(10, 24, 9, 6)
        x[:, :, :, 5] = -x[:, :, :, 3] - x[:, :, :, 4]
        x = x.reshape(10, 24, 54)
        real = empirical(x)
        np.testing.assert_allclose(recolor(real, real).cov, real.cov, atol=1e-11)
        block = real.ablate("frequency").cov
        np.testing.assert_array_equal(recolor(real, empirical(x[:, :1])).cov, block)
        matched = recolor(real, empirical(x[:, :4]))
        np.testing.assert_array_equal(matched.ablate("frequency").cov, block)
        self.assertGreater(np.linalg.eigvalsh(matched.cov).min(), -1e-10)
        key = ids(SHORT)
        np.testing.assert_equal(
            top_choices(matched, POWER, key),
            Decoder(matched, POWER).singles(key).argmin(1),
        )

    def test_match(self):
        rng = np.random.default_rng(1258)
        x = np.zeros((8, 28, 28))
        x[:, 6:22, 8:20] = rng.random((8, 16, 12))
        field = noise_warp(x, rng)
        z, err = match_pixels(x, field, np.roll(x, 1, axis=-1))
        self.assertLess(err, 1e-3)
        self.assertEqual(x.shape, z.shape)


if __name__ == "__main__":
    unittest.main()
