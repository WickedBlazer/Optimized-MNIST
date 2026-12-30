"""Independent identity checks and numerical regression tests. Run after the notebook."""

import itertools
import json
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

import model
import seed
from diagnostics import components
from precision import intervals, partition
from study import SEED, auc


class Checks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(SEED)

    def test_integer_codebook(self):
        self.assertEqual(model.CODE, seed.SHORT)
        n = 2**63
        expected = np.array(
            [
                [(pow(b, k) + n) % (2 * n) - n for b in model.CODE]
                for k in range(11, 21)
            ],
            dtype=np.int64,
        )
        np.testing.assert_array_equal(seed.weights(model.CODE), expected)
        np.testing.assert_array_equal(model.W, expected / float(n))
        self.assertEqual((model.BETA.argmin(), model.BETA.argmax()), (3, 9))

    def test_full_field_and_triplet_including_borders(self):
        images = self.rng.random((12, 28, 28))
        features = np.stack([seed.features(i)[:54] for i in images]) * 9072 / np.sqrt(3)
        e, g, t = model.maps(images)
        decoded = model.score(e, model.fields(np.eye(54)))
        np.testing.assert_allclose(decoded, features, atol=1e-12)
        np.testing.assert_allclose(model.score(e), features @ model.W.T, atol=1e-12)
        np.testing.assert_allclose(
            t, (features[:, 53] - features[:, 52]) / 2, atol=1e-12
        )
        swap = model.W.copy()
        swap[:, [52, 53]] = swap[:, [53, 52]]
        np.testing.assert_allclose(
            features @ swap.T, model.score(e) - 2 * t[:, None] * model.BETA, atol=1e-12
        )
        # Directly run the inverse FFT on modified derivative fields.
        for i, image in enumerate(images):
            y, x = np.gradient(image)
            prod = np.array([[(x - y) * image] * 2, [-y * y, -y * x], [-y * x, -x * x]])
            f = np.fft.irfftn(prod).T[:3, :3].ravel() * 9072 / np.sqrt(3)
            np.testing.assert_allclose(model.score(g)[i], model.W @ f, atol=1e-12)
        components(images)  # also verifies the double commutator

    def test_translation_without_edges(self):
        a = np.zeros((10, 28, 28))
        a[:, 8:20, 8:20] = self.rng.random((10, 12, 12))
        m = model.moments(a)
        for y, x in [(2, -4), (2, 4), (-2, 0), (1, -2)]:
            n = model.moments(model.shift(a, y, x))
            phase = np.exp(2j * np.pi * (y / 14 + x / 27))
            for k in ("v", "z"):
                np.testing.assert_allclose(m[k] * phase, n[k], atol=1e-12)

    def test_greedy_versus_all_partitions(self):
        for _ in range(100):
            n = 8
            t = np.sort(self.rng.normal(size=n))
            lo, hi = t - self.rng.random(n), t + self.rng.random(n)
            blocks, _ = partition(t, lo, hi)
            for k in range(n):
                if any(
                    all(
                        max(lo[i:j]) < min(hi[i:j])
                        for i, j in zip((0,) + cuts, cuts + (n,))
                    )
                    for cuts in itertools.combinations(range(1, n), k)
                ):
                    self.assertEqual(len(blocks), k + 1)
                    break

    def test_intervals(self):
        s = self.rng.normal(size=(10000, 10))
        t, q = self.rng.normal(size=(2, len(s)))
        lo, hi = intervals(s, t)
        direct = (s + (q - t)[:, None] * model.BETA).argmin(1) == s.argmin(1)
        np.testing.assert_array_equal(direct, (q > lo) & (q < hi))

    def test_auc_ties(self):
        x = np.arange(101) % 7
        y = np.where(x % 3, 3, 9)
        u = mannwhitneyu(x[y == 3], x[y == 9]).statistic
        self.assertAlmostEqual(
            auc(x, y)["value"], u / ((y == 3).sum() * (y == 9).sum())
        )

    def test_regression(self):
        def read(k):
            return json.loads(Path("results", k + ".json").read_text())

        a, d, dev = map(read, ["audit", "diagnostics", "development"])
        self.assertEqual(read("seed")["endings"]["maximizers"], ["v~"])
        self.assertEqual(a["original"]["hits"], 18908)
        self.assertAlmostEqual(a["pair"]["relative_rms"], 0.04645726571976)
        self.assertEqual(a["mirror"]["7"]["predicted_winner_on_changes"]["hits"], 1009)
        self.assertEqual(a["mirror"]["7"]["edge_alone_on_changes"]["hits"], 909)
        self.assertEqual(a["quantization"]["min_cells"], 22)
        self.assertEqual(dev["quantization"]["min_cells"], 35)
        self.assertEqual(
            [
                a["quantization"][k]["agreement"]["hits"]
                for k in ["G", "G1", "G2", "G4"]
            ],
            [19965, 19651, 19830, 19946],
        )
        self.assertEqual(d["illustration"]["index"], 195)
        self.assertEqual(d["illustration"]["eligible"], 24)
        self.assertEqual(d["shifts"]["4"]["actual_opposite"]["hits"], 275)
        for dx, val in [("-4", 0.9968210667104), ("4", 0.0241782645452)]:
            self.assertAlmostEqual(a["shift"][dx]["observed"]["value"], val)
            self.assertLess(abs(a["shift"][dx]["forecast"]["value"] - val), 0.02)


if __name__ == "__main__":
    unittest.main()
