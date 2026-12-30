"""Prospective rankings for 19 layouts. This module never trains a discrete key."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from collective.layout.forecast import fisher, forecast
from collective.layout.maps import LAYOUTS, SEEDS, program
from collective.margins import unit
from golf.features import features
from reduction.fit import fit

HERE = Path(__file__).parent


def data():
    with np.load("data/mnist.npz") as d:
        return features(d["x_train"], length=57), d["y_train"]


def main():
    f, y = data()
    x = unit(f)
    fit_x, val_x = x[:50000], x[50000:]
    w = fit(fit_x, y[:50000], reg=0.008, iterations=85)
    h = fisher(fit_x, fit_x @ w)
    rows = {}
    teacher = float(np.mean((val_x @ w).argmax(1) != y[50000:]))
    for layout in LAYOUTS:
        row = forecast(fit_x, w, val_x, y[50000:], layout, h)
        row.update(
            minimum_width=layout.width,
            common_bytes=len(program(layout, "x" * 57, True)),
            direct_bytes=len(program(layout, "x" * 57)),
            degrees=layout.degrees,
            selection=layout.selection,
        )
        rows[layout.name] = row
        print(layout.name, row, flush=True)
    for metric in (
        "minimum_width",
        "expected_squared_gap",
        "quadratic",
        "scalar_noise",
        "image_noise",
        "margin",
    ):
        direction = -1 if metric == "minimum_width" else 1
        order = rankdata([direction * r[metric] for r in rows.values()])
        for row, rank in zip(rows.values(), order):
            row[metric + "_rank"] = float(rank)
    results = {"seeds": SEEDS, "teacher_validation_error": teacher, "layouts": rows}
    (HERE / "predictions.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
