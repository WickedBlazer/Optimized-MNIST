"""Check literal FFT agreement independently of the rank and collision proofs."""

import json
import unittest
from itertools import product

import numpy as np

from model import shift
from seed import CRANMER, SHORT, features, weights

from .model import coordinates, design, moments, pack, project, unit_moments
from .ranks import (
    EIGHT,
    GRID,
    HERE,
    THREE,
    analyze,
    fitted_keys,
    rank,
    reduced,
    substitution_test,
)
from .witness import (
    DEN,
    SCALE,
    N,
    alias,
    certify,
    images,
    literal,
    load_image,
    score_num,
)


class TestLatent(unittest.TestCase):
    def test_at_arbitrary_borders_then_translate_interior(self):
        rng = np.random.default_rng(9121)
        images = rng.random((9, 28, 28))
        baseline = np.stack([features(x) for x in images]) * 9072 / np.sqrt(3)
        np.testing.assert_allclose(
            project(moments(images)), baseline, atol=1e-11, rtol=0
        )
        images = np.pad(images[:, 4:24, 4:24], ((0, 0), (4, 4), (4, 4)))
        z = moments(images)
        for dy, dx in product(range(-2, 3), repeat=2):
            moved = (
                np.stack([features(x) for x in shift(images, dy, dx)])
                * 9072
                / np.sqrt(3)
            )
            np.testing.assert_allclose(project(z, dy, dx), moved, atol=1e-11, rtol=0)
            for key in [SHORT, CRANMER]:
                s = moved[:, : len(key)] @ (weights(key).T / float(2**63))
                margins = pack(z, len(key)) @ design(key, [(dy, dx)]).T
                np.testing.assert_allclose(
                    s[:, :9] - s[:, 9, None], margins, atol=1e-11, rtol=0
                )

    def test_chart(self):
        for length, d in [(54, 42), (57, 45)]:
            _, hidden = coordinates(length)
            units = unit_moments(length)
            f = project(units, length=length)
            self.assertEqual(np.linalg.matrix_rank(f), d)
            np.testing.assert_array_equal(f[hidden], 0)
            moved = project(units, 1, 1, length)
            self.assertEqual(
                np.linalg.matrix_rank(np.column_stack([f, moved])), len(units)
            )
            interior = np.zeros((1, 28, 28))
            interior[0, 0, 4] = 1
            edge = project(moments(interior), length=length)
            self.assertEqual(np.linalg.matrix_rank(np.vstack([f, edge])), d + 1)

    def test_ranks(self):
        cases = [CRANMER, SHORT, *fitted_keys().values()]
        self.assertEqual(len(cases), 12)
        for key in cases:
            row = analyze(key)
            for subset, entry in [(EIGHT, "eight_rank"), (GRID, "grid_rank")]:
                self.assertEqual(np.linalg.matrix_rank(design(key, subset)), row[entry])
            _, hidden = coordinates(len(key))
            self.assertEqual(
                rank(reduced(key, THREE)[:, hidden]), row["after_three_at_fixed_F"]
            )
        self.assertEqual(substitution_test(CRANMER)["alias_symbols"], ["&", "9", "P"])
        self.assertEqual(substitution_test(SHORT)["alias_symbols"], ["&"])

    def test_ampersand_analytic(self):
        h = alias()
        v = weights(b"&")[:, 0] / float(2**63)
        theta = 2 * np.pi / 54
        shifts = list(product(range(-2, 3), repeat=2))
        gap = design(CRANMER, shifts) @ h
        gain = np.array(
            [
                np.sin(theta) * np.sin(2 * theta * x)
                - np.sin(2 * theta) * np.sin(theta * x)
                for _, x in shifts
            ]
        )
        np.testing.assert_allclose(
            gap.reshape(-1, 9), gain[:, None] * (v[:9] - v[9]), rtol=0, atol=1e-14
        )
        changed = CRANMER[:18] + b"K" + CRANMER[19:]
        self.assertGreater(np.max(abs(design(changed, GRID) @ h)), 0.01)

    def test_certificate(self):
        raw, mask = load_image()
        witness = json.loads((HERE / "endpoints.json").read_text())
        proof = certify(raw, mask, witness)
        self.assertLess(proof["full_75_defect_bound"], 1e-6)
        self.assertLess(proof["inverse_norm_bound"], 0.21)
        self.assertLess(proof["residual_bound"], 2e-8)
        replay = literal(raw, mask, witness)
        self.assertLess(replay["max_one_column_leak"], 1e-10)
        for x in images(raw, mask, witness):
            for dx in (0, 2):
                image = np.roll(x, dx, axis=1)
                scaled = np.array(score_num(image), float) / float(DEN**2 * SCALE * N)
                direct = (
                    weights(CRANMER)
                    @ features(np.asarray(image, float) / DEN)
                    * 4
                    * 9072
                    / float(2**63)
                )
                np.testing.assert_allclose(scaled, direct, rtol=1e-11, atol=1e-6)
        # Perturb one endpoint. The equality check should detect it.
        witness["plus"][0] += DEN // 100
        with self.assertRaises(AssertionError):
            certify(raw, mask, witness)


if __name__ == "__main__":
    unittest.main()
