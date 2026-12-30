"""Independent numerical, combinatorial and brute-force regression checks."""

import json
import unittest
from itertools import product
from math import comb

import numpy as np

from redundancy.evidence import AXES, IDS, witness
from redundancy.geometry import counts, plane_incidence
from redundancy.search import (
    BOOK,
    HERE,
    PHASES,
    error_tables,
    layouts,
    lower_bound,
    optimize,
)
from seed import CRANMER, weights


class RedundancyTests(unittest.TestCase):
    def test_powers_and_difference_uniqueness(self):
        raw = weights(range(32, 127)).T.tolist()
        v = [tuple(x - r[-1] for x in r[:-1]) for r in raw]
        self.assertEqual(v[64 - 32], (0,) * 9)
        directions = {
            tuple(x - y for x, y in zip(a, b)) for a in v for b in v if a != b
        }
        self.assertEqual(len(directions), 95 * 94)
        self.assertEqual(counts(95)["triple_maps"], 857281)

    def test_planes(self):
        certificate = plane_incidence()
        self.assertEqual(certificate["pair_incidences"], comb(95, 2) * comb(93, 2))
        self.assertEqual(certificate["triples"], 138415)
        self.assertEqual(counts(95)["minimum_dictionary"], 4418)

    def test_normalized_span(self):
        theta = np.linspace(0, 2 * np.pi, 12001)
        unit = np.column_stack((np.cos(theta), np.sin(theta)))
        for directions, ratio in [(AXES, 1), (AXES[[0, 1, 0]], 0.5)]:
            span = abs(unit @ directions.T).sum(1)
            self.assertAlmostEqual(span.min(), ratio * np.sqrt(3))
        np.testing.assert_allclose(AXES.T @ AXES, 1.5 * np.eye(2), atol=1e-15)
        np.testing.assert_allclose(PHASES @ AXES[:2], AXES, atol=1e-15)

    def test_different_weights_same_information(self):
        x = np.random.default_rng(5).normal(size=(500, 2))
        for pos in range(9, 54, 6):
            w = weights(CRANMER[pos : pos + 3]).T.astype(float) / 2**63
            reduced = w[:2] - w[2]
            np.testing.assert_allclose((x @ PHASES.T) @ w, x @ reduced, atol=1e-13)
            self.assertEqual(
                np.linalg.matrix_rank(reduced - reduced[:, 9:]), 1 if pos == 21 else 2
            )

    def test_all_layouts_against_brute_force(self):
        rng = np.random.default_rng(127)
        x = rng.normal(size=(165, 2))
        x[:4, 1] = [0.0, 1e-15, -1e-16, 0.0]
        base = rng.normal(size=(len(x), 10))
        base[0] = 0
        x[0] = 0
        y = rng.integers(0, 10, size=len(x))
        ctx = x, base, y, (y + rng.integers(1, 10, size=len(x))) % 10
        grid = error_tables(ctx, 4)
        self.assertEqual(len(list(layouts())), 40)
        for _, layout in layouts():
            book = BOOK[:5]
            lower = lower_bound(layout, grid, 4, book)
            true = np.empty_like(lower)
            for triple in product(range(len(book)), repeat=len(layout)):
                s = base + (x @ layout.T) @ book[list(triple)]
                true[triple] = np.count_nonzero(s.argmin(1) != y)
            self.assertTrue(np.all(lower <= true))
            got = optimize(ctx, layout, grid, 4, book)
            self.assertEqual(got["correct"], len(y) - true.min())
            self.assertEqual(len(got["keys"]), int((true == true.min()).sum()))
            self.assertIn(
                "correct_below",
                optimize(ctx, layout, grid, 4, book, got["correct"] + 1),
            )

    def test_two_real_inputs(self):
        with np.load("data/mnist.npz") as data:
            item = witness(data["x_train"][IDS], data["y_train"][IDS])
        self.assertEqual(item["valid_pairs"], [[101, 0, 0], [0, 177, 67]])
        self.assertLess(np.max(np.min(item["best_rival_gaps"], axis=0)), -2.69)

    def test_every_nonzero_frequency(self):
        blocks = json.loads((HERE / "sweep.json").read_text())
        self.assertEqual(list(map(int, blocks)), list(range(10, 53, 6)))
        self.assertEqual(
            [row["advantage"] for row in blocks.values()],
            [171, 202, 0, 68, 70, -3, 79, 174],
        )
        for k, block in blocks.items():
            self.assertEqual(block["shared"]["correct"], 56731)
            self.assertIn(block["original"], block["shared"]["winners"][0]["keys"])
            j = int(k) - 1
            self.assertEqual(block["original"], CRANMER[j : j + 3].decode())
            self.assertEqual(56731 - block["repeat"]["correct"], block["advantage"])

    def test_reported_counts(self):
        results = json.loads((HERE / "search.json").read_text())["results"]
        self.assertEqual(results["shared"]["keys"], ["]Ho"])
        self.assertEqual(results["shared"]["correct"], 56731)
        maxima = []
        for group in [["two"], ["plus", "minus"], ["plus", "minus", "signed"]]:
            rows = [v for name, v in results.items() if name.split("_")[0] in group]
            best = max(r.get("correct", 0) for r in rows)
            self.assertTrue(all(r.get("correct_below", 0) <= best for r in rows))
            maxima.append(best)
        self.assertEqual(maxima, [56353, 56517, 56557])
        self.assertEqual(sum(r["strings"] for r in rows), 36 * 95**3)


if __name__ == "__main__":
    unittest.main()
