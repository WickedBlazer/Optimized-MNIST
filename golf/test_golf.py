"""Check the complete entry bytes, scores and arithmetic of the paired results."""

import hashlib
import json
import unittest

import numpy as np

from golf.entries import DIR, ROOT, sources
from golf.features import features, predict


class GolfChecks(unittest.TestCase):
    def test_files(self):
        records = json.loads((ROOT / "results.json").read_text())
        for name, raw in sources().items():
            with self.subTest(name=name):
                self.assertEqual((DIR / (name + ".py")).read_bytes(), raw)
                self.assertEqual(len(raw), int(name[-3:]))
                self.assertTrue(all(32 <= v < 127 or v == 10 for v in raw))
                self.assertFalse(raw.endswith(b"\n"))
                self.assertEqual(
                    hashlib.sha256(raw).hexdigest(), records[name]["sha256"]
                )
                self.assertEqual(len(raw), records[name]["bytes"])

    def test_spatial(self):
        x = np.random.default_rng(19).integers(0, 256, (12, 28, 28), dtype=np.uint8)
        x[0] = 0
        x[1] = 255
        x[2, 1:-1, 1:-1] = 0
        plain = features(x, length=57)
        gamma = features(x, power=0.8)
        for name, raw in sources().items():
            with self.subTest(name=name):
                expected = predict(raw, gamma if b"X**.8" in raw else plain)
                actual = []
                for a in x:
                    env = {"X": a}
                    exec(raw, env)  # noqa: S102 - frozen constant examples
                    actual.append(env["p"])
                np.testing.assert_array_equal(actual, expected)

    def test_paired_totals(self):
        report = json.loads((ROOT / "results.json").read_text())
        for item in report.values():
            for ref, pair in item["vs"].items():
                self.assertGreaterEqual(pair["changed"], pair["fixed"] + pair["lost"])
                self.assertEqual(pair["net"], pair["fixed"] - pair["lost"])
                self.assertEqual(pair["net"], item["correct"] - report[ref]["correct"])


if __name__ == "__main__":
    unittest.main()
