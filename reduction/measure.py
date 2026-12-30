"""Evaluate frozen readouts, literal programs, and the two basis reductions."""

import json
from pathlib import Path

import numpy as np

import seed
from model import W
from reduction import binary, compact, fast
from reduction.basis import expansion, extract
from reduction.engine import SCALE
from reduction.fit import fit, normalize
from reduction.geometry import deskew

ROOT = Path(__file__).parent


def collect(images, shear):
    batches = []
    for i in range(0, len(images), 640):
        q = images[i : i + 640] / 255.0
        batches.append(extract(deskew(q, 0.75) if shear else q))
    return np.vstack(batches)


def run_source(n, images):
    """Use the actual program files under entries/, with X as the only input."""
    path = ROOT / "entries" / f"bytes{n}.py"
    raw = path.read_bytes()
    assert len(raw) == n and all(c == 10 or 32 <= c <= 126 for c in raw)
    program = compile(raw, str(path), "exec")
    env = {}
    preds = []
    for a in images:
        env["X"] = a
        exec(program, env)  # noqa: S102 - only the three bundled classifiers
        preds.append(env["p"])
    return np.array(preds)


def evaluate():
    with np.load("data/mnist.npz") as src:
        train, y = src["x_train"], src["y_train"]
        test, truth = src["x_test"] / 255.0, src["y_test"]
    f = [collect(train, flag) for flag in (False, True)]
    idx = expansion(42)[0]
    z = [a[:, idx] for a in f]
    readouts = {}
    for j, suffix in enumerate(["", "_shear"]):
        w = fit(normalize(z[j][:50000]), y[:50000], reg=0.002)
        readouts["float" + suffix] = (w, j)
        buf = binary.TWO_BIT_SHEAR if j else binary.TWO_BIT
        readouts["two_bit" + suffix] = (compact.unpack_two_bit(buf), j)
    readouts["mixed54"] = (binary.decode(), 0)
    raw = np.array([seed.features(x) for x in test])
    rt = raw[:, :54] * SCALE
    np.testing.assert_allclose(rt, extract(test), rtol=0, atol=1e-10)
    ft = [rt, extract(deskew(test, 0.75))]
    preds = {
        "bytes154": (raw @ seed.weights(seed.CRANMER).T).argmin(1),
        "bytes147": (raw[:, :54] @ seed.weights(seed.SHORT).T).argmin(1),
    }
    baseline = preds["bytes147"]
    validation = {}

    def training(k, p):
        correct = p == y
        validation[k] = [int(correct[:50000].sum()), int(correct[50000:].sum())]

    training("bytes147", (f[0] @ W.T).argmin(1))
    reductions = {}
    for size in (43, 42):
        ix, E = expansion(size)
        for key, features in [("train", f[0]), ("test", rt)]:
            z0 = features[:, ix]
            err = np.abs(z0 @ E.T - features).max(1)
            p = (z0 @ (W @ E).T).argmin(1)
            changed = int(np.sum(p != (features @ W.T).argmin(1)))
            reductions[f"{size}_{key}"] = {
                "max_error": float(err.max()),
                "error_over_1e_9": int(sum(err > 1.0e-9)),
                "changed": changed,
            }
            if key == "test":
                preds[f"coords{size}"] = p
            else:
                training(f"coords{size}", p)
    compiled = fast.scores(test)
    np.testing.assert_allclose(compiled, rt @ W.T, rtol=0, atol=2e-10)
    preds["bands"] = compiled.argmin(1)
    np.testing.assert_array_equal(baseline, preds["bands"])
    for n in (42, 52, 105):
        name = f"signs{n}" if n != 105 else "two_bit_shear"
        buf = compact.payload(n)
        w = compact.decode(buf)
        training(name, (f[1] @ w).argmax(1))
        g = compact.build(buf)
        s = g(test)
        expected = ft[1] @ w
        np.testing.assert_allclose(s, expected - expected[:, 1:2], rtol=0, atol=2e-10)
        preds[name] = s.argmax(1)
        np.testing.assert_array_equal(preds[name], expected.argmax(1))
        np.testing.assert_array_equal(
            preds[name], g(np.rint(255 * test).astype("uint8")).argmax(1)
        )
        np.testing.assert_array_equal(
            preds[name], [compact.literal(x, buf).argmax() for x in test]
        )
    for name, (w, j) in readouts.items():
        if name in preds:
            np.testing.assert_array_equal(preds[name], (ft[j][:, idx] @ w).argmax(1))
        training(name, (z[j] @ w).argmax(1))
        preds[name] = (ft[j][:, idx] @ w).argmax(1)
    for n in (132, 144, 146):
        preds[f"bytes{n}"] = run_source(n, test)
    base_ok = baseline == truth
    results = {}
    for name, p in preds.items():
        ok = p == truth
        results[name] = {
            "correct": int(ok.sum()),
            "changed_vs_147": int(sum(p != baseline)),
            "fixed": int(sum(ok & ~base_ok)),
            "lost": int(sum(base_ok & ~ok)),
        }
    return {
        "test_size": len(test),
        "test": results,
        "fit_and_validation_correct": validation,
        "fit_size": 50000,
        "validation_size": 10000,
        "reconstruction": reductions,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
