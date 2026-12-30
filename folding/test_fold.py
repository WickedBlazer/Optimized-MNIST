"""Independent tests on synthetic inputs and the original integer decoder."""

import unittest

import numpy as np

from folding.fold import ROOT, check, columns, compact_key, entry
from folding.train import pair_metric
from golf.features import key
from seed import SHORT, features


class FoldTests(unittest.TestCase):
    def test_integer_code(self):
        integer = [((32**p + 2**63) % 2**64) - 2**63 for p in range(11, 21)]
        self.assertEqual(integer, [2**55, 2**60] + [0] * 8)
        np.testing.assert_array_equal(columns(b" ")[0], np.array(integer) / 2.0**63)
        folded, stats = compact_key()
        self.assertEqual(folded, b"u" + SHORT[3:])
        self.assertLess(stats["centered_error"], stats["runner_up_error"] / 9)
        self.assertEqual(entry(folded), (ROOT / "entries/fold149.py").read_bytes())

    def test_arbitrary_border(self):
        rng = np.random.default_rng(9102)
        x = rng.random((64, 28, 28))
        x[32:, :, :2] = 0
        x[32:, :, -2:] = 0
        x[32:, :2, :] = 0
        x[32:, -2:, :] = 0
        f = np.stack([features(a)[:54] for a in x])
        np.testing.assert_allclose(f[:, 1], f[:, 2], rtol=0, atol=1e-14)
        np.testing.assert_allclose(f[32:, :3].sum(1), 0, rtol=0, atol=1e-14)
        self.assertGreater(abs(f[:32, :3].sum(1)).max(), 1e-5)
        check(f, np.zeros(len(x), int))

    def test_bytes(self):
        for name in ("fold149", "naive146", "rivals146"):
            raw = (ROOT / "entries" / (name + ".py")).read_bytes()
            self.assertEqual(len(raw), int(name[-3:]))
            self.assertEqual(raw, entry(key(raw)))
            self.assertTrue(all(32 <= b <= 126 or b == 10 for b in raw))
            compile(raw, name, "exec")

    def test_rival_curvature(self):
        rng = np.random.default_rng(9103)
        x = rng.normal(size=(50, 6))
        a = rng.integers(0, 10, 50)
        b = (a + rng.integers(1, 10, 50)) % 10
        w = rng.random(50)
        jac = (x[:, :, None] * (np.eye(10)[a] - np.eye(10)[b])[:, None, :]).reshape(
            50, -1
        )
        np.testing.assert_allclose(
            pair_metric(x, a, b, w), jac.T @ (jac * w[:, None]), atol=1e-12
        )


if __name__ == "__main__":
    unittest.main()
