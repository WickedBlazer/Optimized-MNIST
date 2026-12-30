"""Compare the integer rejection step to an independent exhaustive toy search."""

import unittest

import numpy as np

from .levels import N, scan


class TestCalibration(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(87)
        t = rng.integers(-5000, 5000, (3, 9))
        t = np.vstack((t, -t, np.zeros(9, dtype=int)))
        ab = np.arange(1, 256, dtype=np.int64) ** 2
        for a, b, d, h, r in [
            (117, 213, 1, 0, 4),
            (12, 254, -1, 2, 7),
            (255, 1, 5, 3, 1),
            (40, 40, -1, -1, 0),
        ]:
            y = ((2 * b * b + 3 * a * a) * t[d] + a * a * t[h] + N // 2) // N
            truth = np.zeros((255, 255), dtype=bool)
            for x in t:
                for z in t:
                    allowed = np.ones_like(truth)
                    for i in range(9):
                        err = (3 * x[i] + z[i]) * ab[:, None] + 2 * x[i] * ab - y[i] * N
                        allowed &= np.abs(err) <= r * N
                        if not allowed.any():
                            break
                    truth |= allowed
            self.assertTrue(truth[a - 1, b - 1])
            found = scan(t, y, r)
            self.assertEqual(found, (np.argwhere(truth) + 1).tolist())
