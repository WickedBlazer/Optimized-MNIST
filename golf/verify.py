"""Recompute predictions without the FFT, then check literal result hashes."""

import hashlib
import json

import numpy as np

from golf.entries import ROOT, sources
from golf.features import features, predict


def verify():
    recorded = json.loads((ROOT / "results.json").read_text())
    counts = {}
    with np.load("data/mnist.npz") as d:
        for split in ("train", "test"):
            x, y = d["x_" + split], d["y_" + split]
            plain = features(x, length=57)
            gamma = features(x, power=0.8)
            for name, raw in sources().items():
                p = predict(raw, gamma if b"X**.8" in raw else plain)
                if split == "test":
                    assert (
                        hashlib.sha256(p.tobytes()).hexdigest()
                        == recorded[name]["prediction_sha256"]
                    ), name
                    assert int((p == y).sum()) == recorded[name]["correct"]
                else:
                    ok = p == y
                    counts[name] = {
                        "first50000": int(ok[:50000].sum()),
                        "last10000": int(ok[50000:].sum()),
                        "total": int(ok.sum()),
                    }
    return counts


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
