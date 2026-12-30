"""Check the stability proof against literal observations and tiny exhaustive searches."""

import json
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np

from seed import CRANMER, SHORT

from ..inverse.bar import observe
from . import certify as proof


class TestPrecision(unittest.TestCase):
    def test_literal(self):
        rng = np.random.default_rng(470)
        for key in (
            SHORT,
            CRANMER,
            *(
                rng.integers(32, 127, length, dtype=np.uint8).tobytes()
                for length in (54, 57)
            ),
        ):
            literal = observe(key)
            g = proof.observations(key)
            self.assertTrue(all(type(v) is int for v in g.flat))
            np.testing.assert_allclose(
                g.astype(float) / proof.OBS, literal, atol=1e-11, rtol=0
            )
            np.testing.assert_array_equal(
                proof.rounded(g, len(key)), np.rint(literal * 100)
            )

    def test_certificates(self):
        saved = json.loads(Path(__file__).with_name("certificate.json").read_text())
        self.assertEqual(Fraction(saved["radius"]), Fraction(1, 200))
        for name, key in [("Solstice", SHORT), ("Cranmer", CRANMER)]:
            data = proof.study(key)
            self.assertEqual(data, saved[name])
            self.assertEqual(len(data["spellings"]), 4)
            self.assertLess(proof.amplification(len(key), 2, True), Fraction(539, 100))
            self.assertEqual(
                [
                    r["frequency"]
                    for r in data["two_decimals"]
                    if len(r["matches"]) != 1
                ],
                [0],
            )

    def test_boundary(self):
        table = np.zeros((19, 9), dtype=object)
        table[0, 0] = proof.OBS // 200
        with self.assertRaises(ValueError):
            proof.rounded(table, 54)
        with self.assertRaises(ValueError):
            proof.decode(54, np.zeros((19, 9)))

    def test_range_search(self):
        # Duplicate first coordinates, ties at both ends and a partial triple.
        data = np.zeros((8, 9), dtype=np.int64)
        data[:, 0] = [-3, -2, -2, -1, 0, 0, 1, 2]
        data[:, 6] = [-1, -1, 1, 1, 0, 0, 1, 1]
        r, s = 7, 3
        target = np.zeros(9, dtype=np.int64)
        with patch.object(proof, "vectors", return_value=data):
            for k in (2, 9):
                for tol in (0, 3, 7, 10):
                    other = [(None, 0)] if k == 9 else list(enumerate(data))
                    expected = {
                        (i, j)
                        for i, x in enumerate(data)
                        for j, y in other
                        if abs(r * x + s * y - target).max() <= tol
                    }
                    rows = list(proof.enumerate_real(k, target, r, s, tol))
                    self.assertEqual(set(rows), expected)
                    self.assertEqual(len(rows), len(expected))


if __name__ == "__main__":
    unittest.main()
