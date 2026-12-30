import unittest

import numpy as np

from collective.layout.local import ORIGINAL, changes, variants
from collective.margins import POWER


class Local(unittest.TestCase):
    def test_same_plane_and_motion(self):
        g = np.random.default_rng(9789)
        x = g.normal(size=(150, 57))
        blocks = x[:, :54].reshape(-1, 9, 6)[:, :, 3:]
        blocks -= blocks.mean(2, keepdims=True)
        keys = {k: v for k, v, _ in variants()}
        self.assertEqual(len(keys), 8)
        np.testing.assert_allclose(x @ keys["22"], x @ ORIGINAL, atol=1e-12)
        np.testing.assert_allclose(
            x @ (keys["40"] - ORIGINAL),
            (x[:, 40] - x[:, 41])[:, None] * POWER[0],
            atol=1e-12,
        )
        self.assertEqual(np.flatnonzero(POWER[0]).tolist(), [0, 1])

    def test_transitions(self):
        u = -np.eye(10)[[0, 3, 4, 5]]
        v = -np.eye(10)[[1, 2, 3, 5]]
        r = changes(u, np.array([0, 2, 1, 5]), u, v, None)
        self.assertEqual(
            [r[k] for k in ["switched", "fixed_by_repeat", "broken_by_repeat", "net"]],
            [3, 1, 1, 0],
        )
