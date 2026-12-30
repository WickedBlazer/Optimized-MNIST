"""Finite alphabet and score decoding checks on generated data."""

import unittest

import numpy as np

from collective.layout_fit.alphabet import ALL, PLAIN, coefficient, feature_rows, power
from collective.layout_fit.probe import Decoder, canonical, design, multiplicity
from seed import features, weights


class Tests(unittest.TestCase):
    def test_arbitrary_border(self):
        images = np.random.default_rng(25).integers(
            256, size=(8, 28, 28), dtype=np.uint8
        )
        f = feature_rows(images, np.cos(2 * np.pi * np.arange(756) / 756)) / (4 * 9072)
        np.testing.assert_allclose(
            f, np.stack([features(i) for i in images]), atol=1e-10, rtol=0
        )
        w = weights(ALL)
        self.assertEqual(w.tolist(), [[power(k, j) for k in ALL] for j in range(10)])
        np.testing.assert_array_equal(
            weights([32, 96])[1:, 0], weights([32, 96])[1:, 1]
        )
        self.assertNotEqual(power(32, 0), power(96, 0))

    def test_dictionary(self):
        rng = np.random.default_rng(18635)
        for d in (54, 57):
            rows = rng.choice(PLAIN, size=(13, d)).astype(np.uint8)
            rows[0, :] = ord("z")
            rows[1, 9:12] = ord("k")
            rows[2, 4:6] = ord("r")
            rows[3, 1:3] = ord("y")
            for j in (0, 1, 9):
                w = np.array([[coefficient(a, j) / 2**63 for a in r] for r in rows])
                u = np.stack(
                    [w[:, 0], w[:, 1] + w[:, 2], 2 * w[:, 3] - w[:, 4] - w[:, 5]],
                    axis=1,
                )
                pieces = [u]
                for k in range(6, 54, 6):
                    pieces.extend(
                        (w[:, k : k + 3], w[:, k + 3 : k + 5] - w[:, k + 5, None])
                    )
                packed = np.column_stack([*pieces, w[:, 54:]])
                got = Decoder(j=j).decode(packed)
                np.testing.assert_array_equal(got, canonical(rows))
                f = np.stack([features(i)[:d] for i in rng.normal(size=(5, 28, 28))])
                np.testing.assert_allclose(
                    design(f) @ packed.T, f @ w.T, atol=1e-11, rtol=0
                )
        self.assertEqual(multiplicity(b"z" * 57, 93), 93**9)


if __name__ == "__main__":
    unittest.main()
