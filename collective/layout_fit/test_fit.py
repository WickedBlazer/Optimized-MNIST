"""Regression cases on generated arrays. No dataset files are opened."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.special import softmax

from collective.layout_fit import run
from collective.layout_fit import train as fit
from collective.layout_fit.verify import replay, transform
from collective.refit.train import local_metric
from golf.features import features as spatial
from seed import features


class Tests(unittest.TestCase):
    def test_independent_replay(self):
        rng = np.random.default_rng(1201)
        x = rng.integers(256, size=(16, 28, 28), dtype=np.uint8)
        y = rng.integers(10, size=len(x))
        f = np.stack([features(i) for i in x])
        s = spatial(x, length=57)
        z = rng.integers(len(fit.NEGATIVE), size=57)
        for layout in run.LAYOUTS:
            spec = {"degrees": layout.degrees, "selection": layout.selection}
            hits, loss, _ = replay(
                transform(f, spec), y, np.linalg.norm(f, axis=1), fit.encode(z)
            )
            u = layout.change(s) / np.linalg.norm(s, axis=1)[:, None]
            expected, correct = fit.measure(u, y, fit.NEGATIVE, z)
            self.assertEqual(hits, correct)
            self.assertAlmostEqual(loss, expected, places=11)

    def test_resume(self):
        rng = np.random.default_rng(2178)
        f = rng.normal(size=(37, 57))
        y = rng.integers(10, size=len(f))
        header = {"seeds": [31, 32, 33]}
        calls = []

        def mock_fit(x, labels, seeds, *, norm, target, callback):
            for seed in seeds:
                calls.append(seed)
                z = np.full(57, seed)
                callback(
                    {
                        "seed": seed,
                        "key": fit.encode(z),
                        "hits": int(((x @ fit.TABLE[z]).argmin(1) == labels).sum()),
                        "seconds": 0.0,
                    }
                )

        with (
            TemporaryDirectory() as tmp,
            patch.multiple(
                run, LAYOUTS=run.LAYOUTS[:2], SEEDS=header["seeds"], fit_layout=mock_fit
            ),
            patch("builtins.print"),
        ):
            path = Path(tmp) / "state.json"
            run.train_grid(f, y, None, None, header, path, 2)
            original = json.loads(path.read_text())
            self.assertEqual(sorted(calls), [31, 31, 32, 32, 33, 33])
            partial = {**original, "fits": original["fits"][:-1]}
            path.write_text(json.dumps(partial))
            calls.clear()
            run.train_grid(f, y, None, None, header, path, 1)
            self.assertEqual(calls, [33])
            self.assertEqual(json.loads(path.read_text()), original)
            original["fits"][2]["hits"] += 1
            path.write_text(json.dumps(original))
            with self.assertRaisesRegex(ValueError, "hit count"):
                run.resume(path, header, f, y)

    def test_candidate_counts(self):
        rng = np.random.default_rng(3648)
        x = rng.normal(size=(190, 57))
        x[0:6] = 0  # argmin breaks a ten-way tie in favor of digit zero
        y = rng.integers(10, size=len(x))
        y[:2] = 0
        z = rng.integers(len(fit.TABLE), size=x.shape[1])
        order = rng.permutation(len(z))
        got, trace = fit.polish(fit.library(), x, y, order, z)
        for step, j in enumerate(order):
            base = x @ fit.TABLE[z] - x[:, j, None] * fit.TABLE[z[j]]
            scores = base[:, None, :] + x[:, j, None, None] * fit.TABLE[None, :, :]
            counts = (scores.argmin(2) == y[:, None]).sum(0)
            np.testing.assert_array_equal(trace[step], counts)
            if counts.max() > counts[z[j]]:
                z[j] = counts.argmax()
        np.testing.assert_array_equal(got, z)

    def test_fisher_loss_with_intercept(self):
        rng = np.random.default_rng(1925)
        x = rng.normal(size=(91, 6))
        x[:, 5] = x[:, 0] + x[:, 3]
        target = x @ rng.normal(size=(6, 10))
        h, g, p, q = fit.target_metric(x, target)
        prob = softmax(target / 1.8, axis=1)
        a = prob[:, :, None] * (np.eye(10)[None] - prob[:, None, :])

        def direct(w, intercept):
            err = x @ w - target
            if intercept:
                rhs = -np.einsum("ijk,ik->j", a, err)
                err += np.linalg.lstsq(a.sum(0), rhs, rcond=1e-10)[0]
            return np.einsum("ij,ijk,ik->", err, a, err)

        for intercept in (False, True):
            w = rng.normal(size=(6, 10))
            z = w.ravel()
            expected = direct(w, intercept) - direct(w * 0, intercept)
            value = z @ (h - int(intercept) * p) @ z - 2 * z @ (g - int(intercept) * q)
            self.assertAlmostEqual(value, expected, places=10)

    def test_local_temperature(self):
        # Duplicate letter scores cause exactly equal logits after redistributing
        # a column between duplicates. The trace convention uses equal scales.
        rng = np.random.default_rng(987)
        x = rng.normal(size=(96, 12))
        x[:, 1] = 0
        u = x.copy()
        u[:, :2] = x[:, 0, None] * 0.5
        z = rng.integers(93, size=12)
        z[1] = z[0]
        target = rng.normal(size=(len(x), 10))
        y = rng.integers(10, size=len(x))

        def temperature(features):
            return local_metric(
                features,
                y,
                target,
                fit.NEGATIVE,
                z,
                np.random.default_rng(443),
                canonical_scale=True,
            )[-1]

        self.assertAlmostEqual(temperature(x), temperature(u), places=12)

    def test_fit(self):
        rng = np.random.default_rng(53099)
        f = rng.normal(size=(6201, 54))
        f[:, 43] = f[:, 44]
        norm = np.linalg.norm(f, axis=1)
        x = f / norm[:, None]
        target = x @ rng.normal(size=(54, 10))
        y = target.argmax(1)
        with self.assertRaisesRegex(ValueError, "not in the feature span"):
            fit.fit_layout(
                f, y, [32], norm=norm, target=target + rng.normal(size=target.shape)
            )

        recorded = []
        with patch.multiple(fit, STARTS=3, STEPS=2, PASSES=1):
            rows = fit.fit_layout(
                f, y, [32, 32], norm=norm, target=target, callback=recorded.append
            )
        self.assertEqual(rows, recorded)
        for row in rows:
            self.assertEqual(row["rank"], 53)
            self.assertEqual(row["teacher_hits"], len(y))
            self.assertEqual(len(row["key"]), 54)
            self.assertTrue(all(ord(c) in fit.CODES for c in row["key"]))
            literal = np.frombuffer(row["key"].encode("ascii"), dtype=np.uint8).astype(
                np.int64
            )
            table = literal[:, None] ** np.arange(11, 21)
            self.assertEqual(row["hits"], int(((f @ table).argmin(1) == y).sum()))
            self.assertGreaterEqual(row["hits"], row["smooth_hits"])
            self.assertEqual(row["hits"], row["polish_hits"][-1])
            del row["seconds"]
        self.assertEqual(*rows)


if __name__ == "__main__":
    unittest.main()
