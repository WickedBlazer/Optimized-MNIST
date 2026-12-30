"""Check frozen files on raw uint8 MNIST and separately via spatial projections."""

import hashlib
import json

import numpy as np

from folding.fold import ROOT, check, columns, compact_key, entry
from golf.benchmark import paired
from golf.entries import CRANMER, SHORT
from golf.features import features, key


def literal(source, x):
    program = compile(source, "<frozen entry>", "exec")
    out = []
    for image in x:
        env = {"X": image}
        exec(program, env)  # noqa: S102 - only fixed programs checked against their templates
        out.append(env["p"])
    return np.array(out, dtype=np.uint8)


def verify():
    target, _ = compact_key()
    sources = {}
    for name in ("fold149", "rivals146", "naive146"):
        raw = (ROOT / "entries" / f"{name}.py").read_bytes()
        k = key(raw)
        assert len(raw) == int(name[-3:]) and all(c == 10 or 32 <= c < 127 for c in raw)
        assert raw == entry(k) and b'"' not in k and b"\\" not in k
        sources[name] = raw
    assert key(sources["fold149"]) == target
    assert key(sources["naive146"]) == SHORT[5:]
    report = {"selection": compact_key()[1]}
    previous = json.loads((ROOT.parent / "golf/results.json").read_text())
    with np.load("data/mnist.npz") as d:
        for split in ("train", "test"):
            x, y = d["x_" + split], d["y_" + split]
            assert x.dtype == np.uint8
            f = features(x, length=57)
            report[split] = {"fold_check": check(f[:, :54], y)}
            base = (f[:, :54] @ columns(SHORT)).argmin(1).astype(np.uint8)
            original = (f @ columns(CRANMER)).argmin(1).astype(np.uint8)
            if split == "test":
                for ref, p in [("solstice147", base), ("cranmer154", original)]:
                    assert (
                        hashlib.sha256(p.tobytes()).hexdigest()
                        == previous[ref]["prediction_sha256"]
                    )
            predictions = {}
            for name, raw in sources.items():
                k = key(raw)
                p = (f[:, 54 - len(k) : 54] @ columns(k)).argmin(1).astype(np.uint8)
                if split == "test":
                    np.testing.assert_array_equal(literal(raw, x), p)
                predictions[name] = p
                report[split][name] = {
                    "correct": int((p == y).sum()),
                    "n": len(y),
                    "vs_cranmer": paired(p, original, y),
                    "vs_solstice": paired(p, base, y),
                    "code_bytes": len(raw),
                    "weight_bytes": len(k),
                    "source_sha256": hashlib.sha256(raw).hexdigest(),
                    "predictions_sha256": hashlib.sha256(p.tobytes()).hexdigest(),
                }
            report[split]["rivals_vs_naive"] = paired(
                predictions["rivals146"], predictions["naive146"], y
            )
    return report


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
