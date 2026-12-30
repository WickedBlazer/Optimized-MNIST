"""Independent checks against the literal gradient and FFT implementation."""

import unittest

import numpy as np

from seed import CRANMER, SHORT, features, weights

from ..ranks import rank, tables
from .bar import (
    CENTERS,
    INTEGER,
    WEIGHTS,
    coefficients,
    design,
    observe,
    scaled_bar,
    spectrum,
)
from .decode import decode
from .exact import calibrate, certify_block


class TestInverse(unittest.TestCase):
    def test_stencil_formula(self):
        for key in [CRANMER, SHORT]:
            n = len(key)
            self.assertEqual(rank(design(n, tables=tables())), 19 if n == 57 else 17)
            for a, b in [(117, 213), (74.3, 96.2), (0, 255), (153, 0)]:
                x, y = spectrum(n, observe(key, a, b))
                for k in range(len(x)):
                    block = key[6 * k : 6 * k + 6]
                    r, s, t = coefficients(k, a / 255, b / 255)
                    expected = scaled_bar(block, k, r, s, t, WEIGHTS)
                    np.testing.assert_allclose(
                        [x[k], y[k]], expected, atol=3e-11, rtol=0
                    )

    def test_dc_borders_and_counterfactual(self):
        rng = np.random.default_rng(7129)
        f = np.stack([features(x) for x in rng.random((10, 28, 28))])
        for key in [CRANMER, SHORT]:

            def scores(k):
                return f[:, : len(k)] @ (weights(k).T / float(2**63))

            alt = key[:1] + key[1:3][::-1] + key[3:]
            np.testing.assert_allclose(scores(key), scores(alt), rtol=0, atol=1e-15)

            def edit(k):
                return k[:1] + b"@" + k[2:]

            self.assertGreater(np.max(abs(scores(edit(key)) - scores(edit(alt)))), 1e-4)

    def test_certificate_and_float(self):
        for key in [CRANMER, SHORT]:
            for a, b in [(117, 213), (79, 198)]:
                y = scaled_bar(key[12:18], 2, 2 * b * b + 3 * a * a, a * a, 0, INTEGER)[
                    1
                ]
                self.assertEqual(calibrate(y), (a, b))
            blocks, levels, errors = decode(len(key), observe(key))
            np.testing.assert_allclose(levels, [117, 213], atol=1e-8, rtol=0)
            self.assertLess(errors.max(), 1e-9)
            self.assertEqual(len(blocks[0]), 4)
            self.assertTrue(all(len(g) == 1 for g in blocks[1:]))
            for k, group in enumerate(blocks):
                block = key[6 * k : 6 * k + 6]
                self.assertIn(block, group)
                if k in (0, 3, 9):
                    self.assertEqual(
                        [v.decode("ascii") for v in group],
                        certify_block(block, k, 117, 213),
                    )

    def test_free_columns_hide_the_ff_effect(self):
        # Break the equal-letter restriction while preserving all responses on
        # the symmetric bar. Contrast with a one-pixel input off that family.
        r, s, _ = coefficients(3, 117 / 255, 213 / 255)
        delta = np.array([0, r / 2, -r / 2, 0, -s / 2, s / 2])

        def effect(y, x, values):
            image = np.zeros((28, 28))
            image[y, x - 1 : x + 2] = values
            return features(image)[18:24] @ delta

        for y, x in CENTERS:
            self.assertLess(abs(effect(y, x, [117, 213, 117])), 1e-12)
        self.assertGreater(abs(effect(14, 13, [0, 213, 0])), 0.01)


if __name__ == "__main__":
    unittest.main()
