"""Independent checks including nonblank borders, arbitrary patches and every rival."""

import unittest

import numpy as np

from collective.strokes.bounds import Certificate
from collective.strokes.fields import Fourier
from collective.strokes.nines import enact, gap, predict_cut
from collective.strokes.predict import Edit, center, forecast
from collective.strokes.study import borders
from collective.strokes.transfer import load_models
from seed import CRANMER, SHORT


class StrokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sol = Fourier.build(SHORT)
        cls.cranmer = Fourier.build(CRANMER)
        cls.pooled, cls.pixel = load_models()
        cls.x = np.random.default_rng(624).random((16, 28, 28))
        cls.edit = Edit.choose(cls.x)

    def test_borders_and_maps(self):
        checks = borders({"sol": self.sol, "cranmer": self.cranmer})
        self.assertEqual(checks["n"], 134)
        for m in [self.sol, self.cranmer]:
            a = m.scores(self.x)
            for k in range(10):
                v, b = m.lattice.gap_maps(self.x[k], k, (k + 1) % 10)
                self.assertAlmostEqual(
                    (v + b).sum(), a[k, (k + 1) % 10] - a[k, k], places=10
                )

    def test_seam(self):
        e = self.edit
        z = e.x.copy()
        z[e.index] = 0
        for m in [self.sol, self.cranmer, self.pooled]:
            g, h = e.gradients(m)
            for x, k in [(e.x, g), (z, h)]:
                np.testing.assert_allclose(
                    k, m.gradient(x).transpose(0, 2, 3, 1)[e.index], atol=2e-12
                )
            for t, p in forecast(e, m).items():
                moved = e.apply(t)
                true = center(m.scores(moved) - m.scores(e.x))
                local = center(m.scores(moved - z) - m.scores(e.x - z))
                np.testing.assert_allclose(p["seam"], true - local, atol=2e-12)
                if m is self.pooled:
                    np.testing.assert_allclose(p["transport"], true, atol=2e-12)
                if t == 2:
                    np.testing.assert_array_equal(p["two_plus_scalar"], p["scalar"])

    def test_derivatives(self):
        d = self.x[::-1]
        for m in [self.sol, self.pooled, self.pixel]:
            eps = 1e-7
            numeric = (m.scores(self.x + eps * d) - m.scores(self.x - eps * d)) / (
                2 * eps
            )
            actual = np.einsum("nkhw,nhw->nk", m.gradient(self.x), d)
            np.testing.assert_allclose(actual, numeric, atol=5e-6)

    def test_lower_bounds(self):
        # Exercise all 324 allowed centers, all ordered class pairs and all
        # three polynomial degrees on inputs with nonblank borders.
        row, col = np.indices((18, 18)).reshape(2, -1) + 5
        x = np.random.default_rng(881).normal(size=(len(row), 28, 28))
        e = Edit.choose(x, 5, row, col)
        for m, t in [(self.sol, 1), (self.cranmer, 3)]:
            cert = Certificate.build(m, turn=t)
            p = center(m.scores(x)) + forecast(e, m, (t,))[t]["transport"]
            valid = dict(cert.certify(e, p))
            actual = center(m.scores(e.apply(t)))
            error = actual - p
            gap = error[:, :, None] - error[:, None, :]
            for count, low in cert.error_lower(e):
                self.assertGreaterEqual((gap - low).min(), -1e-10)
                ok = valid[count]
                np.testing.assert_array_equal(actual[ok].argmin(1), p[ok].argmin(1))

    def test_mechanism(self):
        with np.load("data/mnist.npz") as data:
            x = data["x_train"][3770:3771].astype(float) / 255
        e, s, _, b, p = predict_cut(x, self.sol)
        self.assertEqual((s + p["transport"]).argmin(), 7)
        self.assertGreater(gap(s + p["scalar"])[0], 0.0)
        _, _, scores = enact(e, self.sol, s, b)
        self.assertEqual(scores["original"].argmin(), 9)
        for name in ("zero_T", "freeze_T", "cut"):
            self.assertEqual(scores[name].argmin(), 7)
        shifted = scores["transplant_T"]
        self.assertGreater(gap(shifted - s)[0], 0.0)
        np.testing.assert_allclose(
            shifted + scores["freeze_T"], s + scores["cut"], atol=1e-12
        )


if __name__ == "__main__":
    unittest.main()
