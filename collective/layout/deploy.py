"""Materialize all fitted programs and test their three equivalent renderings."""

import json
from pathlib import Path

import numpy as np

from collective.data import mnist
from collective.layout.compact import compact
from collective.layout.evaluate import locked
from collective.layout.maps import LAYOUTS, program
from seed import features, weights

HERE = Path(__file__).parent


def verify(layout, key, images, f):
    row = {}
    forms = {
        "uniform": program(layout, key, True),
        "direct": program(layout, key),
        "compact": compact(layout, key),
    }
    expected = layout.change(f) @ (weights(key.encode()).T / float(2**63))
    for style, src in forms.items():
        assert all(32 <= s <= 126 or s == 10 for s in src)
        actual_key = src.split(b'[*b"')[1][:57]
        w = weights(actual_key).T / float(2**63)
        code = compile(src, "<rendered>", "exec")
        discrepancy = 0.0
        for i, x in enumerate(images):
            ns = {"X": x}
            exec(code, ns)  # noqa: S102 - validated ASCII key inside a fixed local renderer.
            z = ns.get("f", f[i]) @ w
            assert int(ns["p"]) == expected[i].argmin()
            discrepancy = max(discrepancy, np.max(np.abs(expected[i] - z)))
        assert discrepancy < 2.0e-9
        row[style] = {
            "length": len(src),
            "code": src.decode("ascii"),
            "max_absolute_error": float(discrepancy),
        }
    return row


def run():
    _, fits = locked()
    rng = np.random.default_rng(2090)
    raw = mnist()[0]
    sample = rng.choice(len(raw), size=20, replace=False)
    images = np.concatenate(
        [raw[sample], rng.integers(0, 256, size=(5, 28, 28), dtype=np.uint8)]
    )
    f = np.array([features(x) for x in images])
    rows = {l.name: {} for l in LAYOUTS}
    layouts = {l.name: l for l in LAYOUTS}
    for entry in fits:
        name = entry["layout"]
        rows[name][entry["seed"]] = verify(layouts[name], entry["key"], images, f)
    result = {
        "images": len(images),
        "layer": "training and synthetic",
        "rows": sample.tolist(),
        "layouts": rows,
    }
    (HERE / "programs.json").write_text(json.dumps(result, indent=1) + "\n")
    print("Validated", len(fits) * 3, "rendered source programs")


if __name__ == "__main__":
    run()
