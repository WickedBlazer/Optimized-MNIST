import json
import unittest

import numpy as np

from collective.symbolic.check import HERE, N, cyclotomic, run, solve, twice_cosines


class SymbolicTests(unittest.TestCase):
    def test_monomials(self):
        root = np.exp(2j * np.pi / N)
        p = cyclotomic(N)
        self.assertEqual(len(p), 217)
        self.assertLess(
            abs(complex(np.polynomial.polynomial.polyval(root, p))), 1.0e-10
        )
        np.testing.assert_allclose(
            twice_cosines() @ root ** np.arange(216),
            2 * np.cos(2 * np.pi * np.arange(N) / N),
            atol=1.0e-11,
        )

    def test_eliminate(self):
        a = np.array([[1, 4], [2, 4], [4, -2]])
        t = np.array([[0, 12], [-1, 3], [2, 8]])
        y = a @ t.T
        np.testing.assert_array_equal(solve(a, y), t.T)

    def test_real_probes(self):
        live = run()["ordinary_images"]
        saved = json.loads((HERE / "check.json").read_text())["ordinary_images"]
        for key in ("arbitrary", "two_images", "precision", "dc_intercept_zero"):
            self.assertEqual(live[key], saved[key])
        self.assertEqual(live["precision"]["57"][0]["necessary_bits_per_score"], 186)


if __name__ == "__main__":
    unittest.main()
