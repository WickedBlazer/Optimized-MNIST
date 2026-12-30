"""Generated-data tests for pair enumeration and query selection."""

import unittest
from itertools import combinations

import numpy as np

from collective.labels.study import (
    KEYS,
    NK,
    adaptive,
    counts,
    isolate,
    margins,
    packed,
    pair_id,
    predict,
    teach,
    threshold,
)
from collective.labels.triples import strongest_three
from seed import PRINTABLE, SHORT, weights


class Tests(unittest.TestCase):
    def test_three_vs_brute_force(self):
        rng = np.random.default_rng(88472)
        for _ in range(8):
            gates = np.tile(np.eye(3, dtype=np.uint8), (6, 1))
            labels = np.zeros(len(gates), dtype=np.uint8)
            # Each of the first three alternatives requires a different row.
            pred = np.column_stack(
                [labels, gates, rng.integers(2, size=(len(gates), 12))]
            )
            margins = rng.random(len(labels))
            rows = np.arange(len(labels))
            bits = packed(pred, labels)
            valid = [
                min(margins[a], margins[b], margins[c])
                for a, b, c in combinations(rows, 3)
                if bits[a] & bits[b] & bits[c] == 1
            ]
            chosen = strongest_three(pred, labels, rows, margins, bits, 0)
            self.assertEqual(margins[chosen].min(), max(valid))

    def test_all_labels(self):
        rng = np.random.default_rng(7824)
        x = rng.normal(size=(32, 54))
        x[0] = 0
        x[1, 22:24] = 0
        mask = SHORT[:22] + b"@@" + SHORT[24:]
        guesses = predict(x, SHORT, 22)
        np.testing.assert_array_equal(guesses, predict(x, mask, 22))
        rest = x @ (weights(mask).T.astype(float) / float(2**63))
        w = weights(PRINTABLE).T.astype(float) / float(2**63)
        full = (
            rest[:, None, :]
            + x[:, 22, None, None] * w[KEYS // 95]
            + x[:, 23, None, None] * w[KEYS % 95]
        )
        np.testing.assert_array_equal(guesses, full.argmin(2))
        target = pair_id(SHORT, 22)
        obs = guesses[:, target]
        bits = packed(guesses, obs)
        np.testing.assert_array_equal(
            counts(guesses, obs), [b.bit_count() for b in bits]
        )
        np.testing.assert_allclose(
            margins(full[:, target]),
            np.diff(np.sort(full[:, target])[:, :2], axis=1).ravel(),
        )

    def test_queries(self):
        pred = np.stack([KEYS // 10**i % 10 for i in range(4)]).astype(np.uint8)
        track = adaptive(pred, lambda r: pred[r, 4573])
        self.assertEqual(track[-1][2], 1)
        self.assertEqual(len(track), 4)
        target = NK - 1
        keep = 1 << target
        bits = [keep | 3, keep | 6, keep | 5, keep | 8]
        margin = np.array([0.4, 0.5, 0.3, 0.2])
        rows = np.arange(4)
        self.assertEqual(isolate(bits, margin, rows, target), [1, 3])
        self.assertEqual(isolate(bits, margin, rows[:3], target), [])
        self.assertEqual(teach(bits, margin, rows), [3, 1])
        rank, alternative = threshold(bits, rows[np.argsort(-margin)], keep)
        self.assertEqual((rank, alternative), (2, 1))


if __name__ == "__main__":
    unittest.main()
