"""Small independent checks for the moment, intervention and inference code."""

import json
import unittest

import numpy as np
from scipy.stats import spearmanr

from collective import cuts, deform
from collective.contrasts import describe, same_digit
from collective.geometry import condition
from collective.layout.evaluate import rank_corr, resample, writer_errors
from collective.margins import POWER, Decoder, Moments, ids, unit
from collective.mask import HERE
from collective.synthesize import Hinge
from seed import SHORT


class CollectiveTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7483)
        self.y = np.tile(np.arange(10), 19)
        self.x = unit(self.rng.normal(size=(len(self.y), 54)))
        self.idx = ids(SHORT)
        self.w = POWER[self.idx]
        self.m = Moments.fit(self.x, self.y)

    def test_single_slot(self):
        dec = Decoder(self.m, POWER)
        for j in (0, 7, 53):
            base = dec.table(self.w, j)
            for k in (0, 35, 62, 94):
                w = self.w.copy()
                w[j] = POWER[k]
                np.testing.assert_allclose(dec.table(w, j), base, atol=2e-12)
                self.assertAlmostEqual(dec.loss(w), base[k], places=10)
        visible = self.idx.copy()
        visible[3:7] = -1
        pred = dec.repair(visible, np.arange(3, 7), restarts=1)
        self.assertTrue((pred[visible >= 0] == visible[visible >= 0]).all())

    def test_grad_curvature(self):
        model = Hinge(self.m, target=0.22)
        _, g, h = model.eval(self.w, hessian=True)
        direction = self.rng.normal(size=self.w.shape)
        eps = 1e-6
        fp, gp = model.eval(self.w + eps * direction)
        fm, gm = model.eval(self.w - eps * direction)
        self.assertAlmostEqual(
            (fp - fm) / (2 * eps), np.sum(g[:-1] * direction), places=7
        )
        np.testing.assert_allclose(
            h[:-10, :-10] @ direction.ravel(),
            ((gp - gm) / (2 * eps)).ravel(),
            atol=1e-9,
        )
        self.assertGreater(np.linalg.eigvalsh(h)[0], -1e-10)

    def test_preserved_blocks(self):
        proxy = condition(self.x, self.y, self.rng.normal(size=(len(self.x), 4)))
        self.assertGreater(np.linalg.eigvalsh(proxy.cov).min(), -1e-9)
        for j in range(0, 54, 6):
            sl = slice(j, j + 6)
            np.testing.assert_allclose(proxy.cov[:, sl, sl], self.m.cov[:, sl, sl])
        shuffled = cuts.rearrange(self.x, self.y, self.rng)["independent"]
        mixed = Moments.fit(shuffled, self.y)
        np.testing.assert_allclose(self.m.mu, mixed.mu, atol=1e-10)
        np.testing.assert_allclose(
            self.m.ablate("frequency").cov, mixed.ablate("frequency").cov, atol=1e-10
        )

    def test_crossovers(self):
        pred = cuts.predict(self.m, self.w)
        donor = same_digit(self.y, self.rng)
        empirical = cuts.measure_cuts(self.x, self.y, self.w, donor)
        for k in (1, 6, 32, 74, 130, 255):
            mask = np.repeat(cuts.cuts(9)[k - 1], 6)
            same = mask[:, None] == mask[None, :]
            explicit = Decoder(Moments(self.m.mu, self.m.cov * same), POWER)
            self.assertAlmostEqual(
                pred["ranks"]["normal"][k - 1], explicit.loss(self.w)
            )
            a, b = self.x.copy(), self.x[donor].copy()
            a[:, mask], b[:, mask] = b[:, mask].copy(), a[:, mask].copy()
            expected = (
                cuts.score(a @ self.w, self.y) + cuts.score(b @ self.w, self.y)
            ) / 2
            np.testing.assert_allclose(expected, empirical[k - 1])
        self.assertAlmostEqual(
            np.array(pred["edges"]).sum() / 2, pred["independent"] - pred["intact"]
        )

    def test_transplants(self):
        rows = describe(self.x, self.y, SHORT)
        ff = [r for r in rows if r["letters"] == "ff"]
        self.assertEqual(len(rows), 9)
        self.assertEqual(ff[0]["steepest_slope"], 0.0)
        self.assertTrue(all(not v["changed"] for v in ff[0]["interventions"].values()))
        self.assertGreater(ff[1]["steepest_slope"], 1.0)
        for row in rows:
            for r in row["interventions"].values():
                self.assertEqual(r["first_misses_event"], 0)

    def test_public_replication(self):
        records = json.loads((HERE / "replication.json").read_text())["solstice"]
        signal = records[-1]
        self.assertEqual(signal["letters"], "v~")
        self.assertEqual(signal["best_pair"], "69")
        self.assertEqual(signal["steepest_pair"], "39")
        switches = signal["interventions"]["remove"]
        self.assertEqual(switches["changed"], 707)
        self.assertEqual(switches["moves"]["97"], 240)
        self.assertEqual(
            switches["moves"].get("39", 0) + switches["moves"].get("93", 0), 24
        )

    def test_deformation(self):
        a = self.x
        b = unit(self.rng.normal(size=a.shape))
        v, z = deform.fields(a, b, self.w)
        w = self.w - self.w.mean(1, keepdims=True)
        np.testing.assert_allclose(v - z.sum(0), a @ w, atol=1e-10)
        np.testing.assert_allclose(v + z.sum(0), b @ w, atol=1e-10)
        r = deform.matched(a, b, {"test": [SHORT]}, "separate")
        self.assertAlmostEqual(r["test"][0], deform.ratio(z))
        small = z[:4]
        signs = 2 * np.vstack((np.zeros(4), cuts.cuts(4))) - 1
        energy = np.mean(
            [np.sum((s[:, None, None] * small).sum(0) ** 2) for s in signs]
        )
        self.assertAlmostEqual(energy, deform.energies(small)[1].sum())

    def test_statistics(self):
        values = self.rng.uniform(size=(10, 120))
        e = np.stack((values < 0.1, values < 0.1, values < 0.25))
        ids = np.repeat(np.arange(20), 6)
        n, z = writer_errors(e, ids)
        np.testing.assert_allclose(z.sum(2) / n.sum(), e.mean(2))
        trials = resample(e, ids, draws=1000)
        np.testing.assert_array_equal(trials[:, 0], trials[:, 1])
        self.assertTrue((trials[:, 0] <= trials[:, 2]).all())
        np.testing.assert_allclose(trials.mean(0), e.mean((1, 2)), atol=0.01)
        x = np.array([1, 1, 1, 4, 5, 6])
        y = np.arange(6)
        self.assertAlmostEqual(rank_corr(x, y[None])[0], spearmanr(x, y).statistic)


if __name__ == "__main__":
    unittest.main()
