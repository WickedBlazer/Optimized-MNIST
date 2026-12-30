"""Moment controls, training split, alphabet and score checks."""

import json
import unittest
from itertools import permutations

import numpy as np
from scipy.special import ndtr

from collective.margins import Decoder, Moments, unit
from collective.refit.disconnect import REPORT, assignment, disconnect
from collective.refit.train import OUTPUT, SEEDS, books
from collective.refit.verify import check_keys, reference_books


class RefitTests(unittest.TestCase):
    def test_books(self):
        exact = reference_books()
        tables = books()
        np.testing.assert_array_equal(
            np.sort(tables["powers"], axis=1), np.sort(tables["shuffled"], axis=1)
        )
        for name in tables:
            np.testing.assert_array_equal(tables[name], exact[name])
        check_keys(json.loads(OUTPUT.read_text()), exact)

    def test_masked_rank_without_hidden_value(self):
        # Directly combine all ordered within-class pairs, including self-pairs.
        # This realizes independent draws of the two sides and validates the
        # covariance cut without reusing its matrix formula.
        rng = np.random.default_rng(655)
        y = np.repeat(np.arange(10), np.arange(8, 18))
        x = unit(rng.normal(size=(len(y), 57)))
        book = reference_books()["powers"]
        key = rng.integers(len(book), size=57)
        groups = [x[y == digit] for digit in range(10)]
        for hidden, cut in [(3, 0), (47, 2), (50, 8)]:
            m = disconnect(Moments.fit(x, y), cut)
            dec = Decoder(m, book)
            w = book[key].copy()
            w[hidden] = np.nan
            losses = dec.table(w, hidden)
            split = np.arange(57) // 6 == cut
            for symbol in (0, 19, 32, 94):
                w[hidden] = book[symbol]
                expected = 0.0
                for digit, g in enumerate(groups):
                    src = g[:, split] @ w[split]
                    rest = g[:, ~split] @ w[~split]
                    scores = (src[:, None, :] + rest[None, :, :]).reshape(-1, 10)
                    gaps = scores - scores[:, digit, None]
                    others = np.arange(10) != digit
                    loss = ndtr(-gaps[:, others].mean(0) / gaps[:, others].std(0))
                    expected += loss.sum() / 10
                self.assertAlmostEqual(losses[symbol], expected, places=12)
            self.assertTrue(np.linalg.eigvalsh(m.cov).min() > -1e-12)

    def test_assignment(self):
        small = np.random.default_rng(808).integers(0, 7, size=(5, 5))
        sums = [
            sum(small[i, j] for i, j in enumerate(perm))
            for perm in permutations(range(5))
        ]
        info = assignment(small)
        self.assertEqual(info["assignments"], len(sums))
        self.assertEqual(info["at_most_own"], sum(s <= small.trace() for s in sums))
        self.assertEqual(info["min"], min(sums))
        self.assertEqual(info["max"], max(sums))

    def test_balanced_controls(self):
        report = json.loads(REPORT.read_text())
        self.assertEqual(len(report["entries"]), 2 + 2 * len(SEEDS))
        for r in report["entries"]:
            for version in ("ascii95", "literal93"):
                counts = r[version]
                matrix = np.array(counts["counts"])
                self.assertEqual(matrix.shape, (9, 9))
                self.assertTrue(np.all((matrix >= 0) & (matrix <= 6)))
                self.assertEqual(matrix.trace(), counts["own"])
                # Cyclic shifts use every other cut exactly once per group.
                off = [np.roll(matrix, j, axis=1).trace() for j in range(1, 9)]
                self.assertEqual(np.mean(off), counts["wrong_average"])


if __name__ == "__main__":
    unittest.main()
