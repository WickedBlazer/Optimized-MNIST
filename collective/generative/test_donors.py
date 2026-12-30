"""Compare the sorted threshold count to the full finite Cartesian product."""

import unittest

import numpy as np

from collective.cuts import cuts
from collective.generative.bridge import project
from collective.generative.donors import exact_ranks
from collective.geometry import condition
from collective.margins import Moments


class TestDonors(unittest.TestCase):
    def test_projection_control(self):
        rng = np.random.default_rng(777)
        y = np.repeat(np.arange(10), 40)
        x = rng.standard_normal((len(y), 18))
        m = Moments.fit(x, y)
        pcs = np.linalg.eigh(m.cov)[1][:, :, -6:]
        z = np.einsum("ni,nij->nj", x, pcs[y])
        a = np.random.default_rng(23).standard_normal((18, 12))
        for seed, coords in [(None, z), (23, x @ a)]:
            np.testing.assert_allclose(
                project(m, seed).cov, condition(x, y, coords).cov, atol=1e-11
            )

    def test_all_pairs(self):
        rng = np.random.default_rng(381)
        for n in (15, 18):
            y = np.repeat(np.arange(10), [2, 4, 1, 4, 7, 3, 1, 1, 8, 4])
            x = rng.integers(-2, 3, size=(len(y), n)).astype(float)
            w = rng.integers(-1, 2, size=(n, 10)).astype(float)
            w[:, 9] = w[:, 2]
            result = exact_ranks(x, y, w)
            for i, mask in enumerate(cuts((n + 5) // 6)):
                m = mask[np.arange(n) // 6]
                for left in (m, ~m):
                    scores = []
                    for digit in range(10):
                        z = x[y == digit]
                        merged = np.where(left, z[:, None, :], z[None, :, :])
                        value = merged @ w
                        scores.append((value < value[:, :, digit, None]).sum(2).mean())
                    self.assertAlmostEqual(result[i], np.mean(scores), places=12)


if __name__ == "__main__":
    unittest.main()
