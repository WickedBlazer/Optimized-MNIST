"""Cross-check stored results across independent implementations and summaries."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np

from collective.layout.evaluate import METHODS, locked
from collective.layout.maps import LAYOUTS
from seed import CRANMER, SHORT

ROOT = Path(__file__).parent


def load(name):
    return json.loads((ROOT / f"{name}.json").read_text())


class Reports(unittest.TestCase):
    def test_inventory(self):
        forecast, rows = locked()
        self.assertEqual(len(rows), 190)
        checks = load("layout_fit/checks")
        self.assertEqual(checks["replayed"], 3 * len(rows))
        programs = load("layout/programs")["layouts"]
        self.assertEqual(set(programs), set(forecast))
        with (ROOT / "layout/sizes.csv").open() as f:
            sizes = {r["layout"]: r for r in csv.DictReader(f)}
        for row in rows:
            name = row["layout"]
            run = programs[name][str(row["seed"])]
            for form, column in [
                ("uniform", "common"),
                ("direct", "direct"),
                ("compact", "compact"),
            ]:
                src = run[form]["code"].encode("ascii")
                self.assertEqual(len(src), int(sizes[name][column]))
                self.assertEqual(len(src), run[form]["length"])
                self.assertLess(run[form]["max_absolute_error"], 2e-9)

    def test_all_pair_rankings(self):
        pred, _ = locked()
        for split in ("validation", "qmnist"):
            report = load("layout/" + split)
            r = report["layouts"]
            n = report["n"]
            for rec in r.values():
                self.assertAlmostEqual(np.mean(rec["misses"]) / n, rec["key_error"])
            with (ROOT / "layout" / (split + "_pairs.csv")).open() as f:
                pairs = list(csv.DictReader(f))
            self.assertEqual(len(pairs), 171)
            self.assertEqual(len({(p["a"], p["b"]) for p in pairs}), 171)
            for pair in pairs:
                a, b = pair["a"], pair["b"]
                d = sum(r[a]["misses"]) - sum(r[b]["misses"])
                self.assertAlmostEqual(float(pair["a_minus_b"]), d / (n * 10))
                for m in METHODS:
                    gap = pred[a][m + "_rank"] - pred[b][m + "_rank"]
                    expected = (
                        "forecast_tie"
                        if not gap
                        else "observed_tie"
                        if not d
                        else "agrees"
                        if gap * d > 0
                        else "inversion"
                    )
                    self.assertEqual(pair[m], expected)
            self.assertEqual(len(r), len(LAYOUTS))

    def test_compatible_implementations(self):
        plain = load("latent/precision/certificate")
        hidden = load("latent/calibration/read")
        wide = load("latent/calibration/alternate")
        for key, name in [(SHORT, "Solstice"), (CRANMER, "Cranmer")]:
            self.assertEqual(
                plain[name]["spellings"], [s for _, _, s in hidden[name]["decoded"]]
            )
            self.assertEqual(
                {(a, b) for a, b, _ in hidden[name]["decoded"]}, {(117, 213)}
            )
            self.assertEqual(len(plain[name]["spellings"]), 4)
            self.assertIn(key.decode("ascii"), plain[name]["spellings"])
            self.assertIn([117, 213], wide[name]["possible_after_y2"])
            self.assertEqual(
                wide[name]["branches"]["passed_0"], wide[name]["branches"]["direct"]
            )

    def test_cohort_and_switches(self):
        for split, stroke, n in [
            ("validation", "mnist", 10000),
            ("qmnist", "qmnist", 50000),
        ]:
            wave = load("results/" + split + "_contrasts")
            result = load("strokes/" + stroke)
            self.assertEqual(wave["n"], n)
            self.assertEqual(result["n"], n)
            self.assertEqual(result["groups"], load("layout/" + split)["groups"])
            for k, nblocks in [("solstice", 9), ("cranmer", 10)]:
                main = load("results/" + split + "_" + k)
                self.assertEqual(len(main["all"]), 2 ** (nblocks - 1) - 1)
                self.assertEqual(len(main["all"]), len(main["exact_mean_rank"]))
                for slot in wave[k]:
                    for item in slot["interventions"].values():
                        self.assertEqual(sum(item["moves"].values()), item["changed"])
                        self.assertEqual(
                            item["before_correct"], round(n * main["untouched"][1])
                        )
                        if slot["steepest_slope"] == 0:
                            self.assertEqual(item["changed"], 0)
            self.assertEqual(len(wave["solstice"]), 9)
