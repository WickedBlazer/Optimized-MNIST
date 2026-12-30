"""Check the paired-image experiments from the repository root after generation."""

import csv
import itertools
import json
import unittest

import numpy as np
from scipy.ndimage import binary_propagation

import model
from pairs import dial, exact, handwriting, population, radius, switch, topology


def fft(image):
    """Use the short program directly, with the note's feature scale."""
    d = np.gradient
    return np.fft.irfftn(image * d(d(image))).T[:3, :3].ravel() * 9072 / np.sqrt(3)


class PairChecks(unittest.TestCase):
    def test_ten_label_family(self):
        with np.load("results/pairs/dial.npz") as z:
            images = z["images"]
            original = z["original"]
        labels = np.argsort(model.BETA)[::-1]
        first = np.rint(images[0])
        for img, k in zip(images, labels):
            np.testing.assert_array_equal(np.rint(img), first)
            np.testing.assert_array_equal(img > 127.5, original >= 128)
            np.testing.assert_array_equal(img > 0, original > 0)
            f = fft(img) * 4 * np.sqrt(3)
            g = model.W @ f
            self.assertEqual(g.argmin(), k)
            np.testing.assert_allclose(
                g - g.min(), 0.05 * (model.BETA - model.BETA[k]) ** 2, atol=1e-7, rtol=0
            )
            np.testing.assert_allclose(
                f[:52], (fft(images[0]) * 4 * np.sqrt(3))[:52], atol=1e-7, rtol=0
            )
            np.testing.assert_allclose(
                dial.expansion().astype(float) @ f[dial.KEEP] / 2, f, atol=2e-8, rtol=0
            )
        constants = dial.alphabet_constants()
        self.assertGreater(constants["outsider_lower"], constants["gamma_max"])
        self.assertAlmostEqual(constants["slope_gap"], model.BETA[0] - model.BETA[1])

    def test_quadratic_identity_with_active_borders(self):
        rng = np.random.default_rng(5736)
        m, u = rng.random((2, 28, 28))
        plus, minus = fft(m + u), fft(m - u)
        maps = model.maps(m[None])[0]
        decoded = model.score(maps, model.fields(np.eye(54)))[0]
        np.testing.assert_allclose(decoded, fft(m), atol=2e-12, rtol=0)
        np.testing.assert_allclose(
            (plus + minus) / 2, decoded + fft(u), atol=2e-12, rtol=0
        )
        jac = handwriting.gradient(m)
        np.testing.assert_allclose(
            (plus - minus) / 2, jac @ u.ravel(), atol=2e-12, rtol=0
        )

    def test_affine_minorant(self):
        # Include negative diagonal entries and ties in the sign choice.
        q = np.array([[4, -7, 1], [-7, -2, 3], [1, 3, 0]], dtype=object)
        h = np.array([2, -1, -2], dtype=object)
        slope = radius.envelope(h, q)
        np.testing.assert_array_equal(slope, [22, -20, -6])
        for z in itertools.product(range(-2, 3), repeat=3):
            z = np.array(z, dtype=object)
            # Evaluate at z/2 without converting to floating point.
            self.assertGreaterEqual(z @ q @ z, 2 * (slope @ z) - 4 * abs(q).sum())

    def test_saved_radius_certificate(self):
        with np.load("data/mnist.npz") as data:
            self.assertEqual(data["y_train"][5736], 3)
            m = data["x_train"][5736].astype(int)
        mask = (m > 0) & (m < 255)
        B, J = radius.constraints(m, mask)
        self.assertEqual(B.shape, (74, 144))
        c = (exact.WEIGHTS[9] - exact.WEIGHTS[3]) @ J
        with np.load(handwriting.OUT / "radius.npz") as z:
            np.testing.assert_array_equal(z["image"], m)
            self.assertEqual(z["denominator"], radius.L)
            # Deliberately pass stored int64 arrays. Sums of duals exceed int64.
            result = radius.verify(m, mask, B, c, z["h"], z["P"], z["dual"], z["dual2"])
            u = np.zeros_like(m, dtype=float)
            u[mask] = z["h"] / radius.L
        self.assertGreater(result["slack"], 0)
        self.assertGreaterEqual(result["radius_lower"], 0.2346)
        self.assertLess(result["radius_witness_bound"], 0.2367)
        self.assertGreater(min(result["certified_margin_lower"]), 0)
        a, b = (m - u) / 255, (m + u) / 255
        for image in (a, b):
            np.testing.assert_array_equal(np.rint(255 * image), m)
        for axis in (0, 1):
            np.testing.assert_allclose((a - b).sum(axis), 0, atol=1e-12)
        self.assertAlmostEqual(np.sum(a * a), np.sum(b * b), places=10)
        self.assertAlmostEqual(np.sum(model.X * model.Y * (a - b)), 0, places=9)
        f, g = fft(a), fft(b)
        np.testing.assert_allclose(f[:52], g[:52], atol=1e-11, rtol=0)
        self.assertEqual(((model.W @ f).argmin(), (model.W @ g).argmin()), (9, 3))

    def test_handwriting_counts(self):
        with (handwriting.OUT / "edits.csv").open() as f:
            rows = list(csv.DictReader(f))
        for budget, changes, rounded, direct in [
            ("quarter", 1, 0, 0),
            ("large", 52, 54, 2),
            ("control", 302, 304, 23),
        ]:
            r = [x for x in rows if x["budget"] == budget]
            self.assertEqual(len(r), 3983)
            self.assertEqual(len({x["index"] for x in r}), len(r))
            self.assertEqual(sum(x["minus"] != x["plus"] for x in r), changes)
            self.assertEqual(
                sum(x["rounded_minus"] != x["rounded_plus"] for x in r), rounded
            )
            self.assertEqual(
                sum(x["minus"] == "9" and x["plus"] == "3" for x in r), direct
            )
            if budget != "control":
                self.assertLess(max(float(x["leak"]) for x in r), 2e-9)
                self.assertEqual(sum(float(x["change_T"]) > 1e-7 for x in r), 3798)
                self.assertEqual(sum(x["variables"] == "0" for x in r), 1)

    def test_population_exceptions(self):
        report = json.loads((handwriting.OUT / "population.json").read_text())
        with np.load("data/mnist.npz") as data:
            labels = data["y_train"]
            indices = np.flatnonzero(np.isin(labels[40000:], (3, 9))) + 40000
            images = data["x_train"][[41507, 52994]].astype(int)
        self.assertEqual(report["total"], len(indices))
        self.assertEqual(len(indices), 3983)
        examples = dict(zip((41507, 52994), images))
        for profiles, expected in [(True, {41507: 5}), (False, {41507: 5, 52994: 9})]:
            section = report if profiles else report["feature_only"]
            self.assertEqual(section["stable"], len(indices) - len(expected))
            self.assertEqual(len(section["hard"]), 19)
            self.assertEqual(
                {s["index"] for s in section["hard"] if s["lower"] <= 0}, set(expected)
            )
            self.assertEqual(
                [
                    (s["index"], s["winner_minus"], s["winner_plus"])
                    for s in section["switches"]
                ],
                [(idx, 3, base) for idx, base in expected.items()],
            )
            for idx, base in expected.items():
                self.assertIn(idx, indices)
                self.assertEqual((model.W @ fft(examples[idx])).argmin(), base)
                proof = population.check_switch(examples[idx], base, 3, profiles)
                self.assertLess(proof["radius"], 0.25)

    def test_45_uint8_switches(self):
        table = json.loads(switch.TABLE.read_text())
        order = np.argsort(model.W[:, 53] - model.W[:, 52])
        self.assertEqual(
            set(table), {f"{i}{j}" for i, j in itertools.combinations(order, 2)}
        )
        change = switch.signed_change()
        self.assertEqual(np.count_nonzero(change), 48)
        self.assertEqual(abs(change).max(), 1)
        expected = np.zeros(54)
        expected[-2:] = [-416.7571060222379, 416.7571060222379]
        for key, levels in table.items():
            with self.subTest(key=key):
                a, b = switch.make_pair(levels)
                np.testing.assert_array_equal(a.astype(int) - b, change)
                for axis in (0, 1):
                    np.testing.assert_array_equal(np.sort(a, axis), np.sort(b, axis))
                f, g = fft(a), fft(b)
                np.testing.assert_allclose(f - g, expected, atol=1e-8, rtol=0)
                self.assertGreater((f[53] - f[52]) * (g[53] - g[52]), 0)
                scores = np.stack([f, g]) @ model.W.T
                np.testing.assert_array_equal(scores.argmin(1), list(map(int, key)))
                self.assertGreater(np.diff(np.sort(scores)[:, :2], axis=1).min(), 14)

    def test_topology_family(self):
        base = fft(topology.family(0) / 255)
        shapes = set()
        for bits in range(256):
            image = topology.family(bits)
            shapes.add(image.tobytes())
            np.testing.assert_allclose(fft(image / 255), base, atol=1e-11, rtol=0)
            # Independent hole count via Euler characteristic of the pixel grid.
            x = image > 0
            seed = np.zeros_like(x)
            seed.flat[x.argmax()] = True
            np.testing.assert_array_equal(binary_propagation(seed, mask=x), x)
            edges = (x[1:] & x[:-1]).sum() + (x[:, 1:] & x[:, :-1]).sum()
            faces = (x[1:, 1:] & x[:-1, 1:] & x[1:, :-1] & x[:-1, :-1]).sum()
            self.assertEqual(1 - x.sum() + edges - faces, 4 * bits.bit_count())
        self.assertEqual(len(shapes), 256)
        self.assertEqual((model.W @ base).argmin(), 9)


if __name__ == "__main__":
    unittest.main()
