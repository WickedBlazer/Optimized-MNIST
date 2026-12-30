"""Direct permutation and scale tests using only toy logits."""

import itertools
import unittest

import numpy as np

try:
    from .alignment import diagnose, success_counts
except ImportError:
    from alignment import diagnose, success_counts


def brute(T, d, y):
    # At each position choose one of the remaining donor indices.
    total = fixed = 0
    it = itertools.permutations(range(10))
    while block := list(itertools.islice(it, 16000)):
        perm = np.asarray(block, dtype=np.int8)
        pred = (T + d[perm]).argmax(1)
        total += int((pred == y).sum())
        fixed += int(np.sum((pred == y) & (perm[:, y] == y)))
    return [total, fixed]


class AlignmentTests(unittest.TestCase):
    def test_brute(self):
        rng = np.random.default_rng(89)
        for int_scores in (False, True):
            t, d = rng.normal(size=(2, 10))
            y = 4
            if int_scores:
                t = np.rint(t)
                d = np.rint(d)
            t[y] = t.max() - 0.5 if not int_scores else t.max()
            exact = success_counts(t[None], d[None], np.array([y]))[0]
            np.testing.assert_equal(exact, brute(t, d, y))

    def test_ties(self):
        z = np.zeros((10, 10))
        y = np.arange(10)
        expected = np.zeros((10, 2), dtype=int)
        expected[0] = [3628800, 362880]
        np.testing.assert_equal(success_counts(z, z, y), expected)
        d = np.tile(np.arange(10), (10, 1))
        v = success_counts(z, d, y)
        self.assertTrue(np.all(v[:, 0] == 362880))
        self.assertTrue(np.all(v[:9, 1] == 0))
        self.assertEqual(v[9, 1], 362880)

    def test_scale(self):
        rng = np.random.default_rng(6781)
        t = rng.standard_normal((100, 10))
        z = t + rng.standard_normal((3, 100, 10)) * 0.2
        y = t.argmax(1)
        a = diagnose(t, z, y, 1.0)
        b = diagnose(t, z, y, 32.0)
        for mode in a:
            self.assertEqual(a[mode]["actual_error"], b[mode]["actual_error"])
        self.assertEqual(a["unit_norm"], b["unit_norm"])
        self.assertLess(
            a["forecast_gain"]["all_permuted_error"],
            b["forecast_gain"]["all_permuted_error"],
        )


if __name__ == "__main__":
    unittest.main()
