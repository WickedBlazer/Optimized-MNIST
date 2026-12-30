"""Could dividing by one shared norm explain letter recovery across frequencies?

Development only. Destroy the relationship between frequencies first and then
normalize, to allow the denominator to induce correlations on its own. A
moment-matched version keeps every original within-frequency covariance.
"""

import json
from pathlib import Path

import numpy as np

from collective.contrasts import same_digit
from collective.cuts import score
from collective.data import mnist
from collective.geometry import descriptors
from collective.margins import POWER, Decoder, Moments, ids, unit
from golf.features import features
from seed import CRANMER, SHORT

HERE = Path(__file__).resolve().parent
SEEDS = range(1258, 1266)


def shuffle(x, y, seed):
    rng = np.random.default_rng(seed)
    return np.column_stack(
        [x[same_digit(y, rng), i : i + 6] for i in range(0, x.shape[1], 6)]
    )


def symmetric_root(c, invert=False):
    eig, v = np.linalg.eigh(c)
    keep = eig > eig.max() * 1e-10
    factor = np.zeros_like(eig)
    factor[keep] = eig[keep] ** (-0.5 if invert else 0.5)
    return (v * factor) @ v.T


def recolor(real, null):
    """Preserve null cross-correlations and real block covariances and means.

    Whiten each group separately and map onto the real covariance's square
    root. Residual variance in directions unsupported by the null is assigned
    independently within groups. Solve on the support of singular covariances.
    """
    out = np.empty_like(real.cov)
    n = real.mu.shape[1]
    for k in range(10):
        t = np.zeros((n, n))
        slices = [slice(j, j + 6) for j in range(0, n, 6)]
        for s in slices:
            t[s, s] = symmetric_root(real.cov[k, s, s]) @ symmetric_root(
                null.cov[k, s, s], invert=True
            )
        out[k] = t @ null.cov[k] @ t.T
        for s in slices:
            residual = real.cov[k, s, s] - out[k, s, s]
            assert np.linalg.eigvalsh(residual).min() > -1e-10
            out[k, s, s] = real.cov[k, s, s]
        assert np.linalg.eigvalsh(out[k]).min() > -1e-10
    return Moments(real.mu, out)


def keys(training, length):
    if length == 57:
        return [("cranmer", CRANMER, POWER)]
    cases = [("solstice", SHORT, POWER)]
    for f in training["fits"]:
        name = f["book"] + "_" + str(f["seed"])
        cases.append((name, f["key"], np.asarray(training["books"][f["book"]])))
    return cases


def completion(stats, book, idx):
    return {
        mode: int(
            np.sum(Decoder(stats.ablate(mode), book).singles(idx).argmin(1) == idx)
        )
        for mode in ("full", "frequency")
    }


def control(f, y, z, training):
    out = {}
    for length in (54, 57):
        raw = f[:, :length]
        cases = keys(training, length)
        clean = Moments.fit(unit(raw), y)
        for name, key, book in cases:
            out[name] = {"n": len(key), "scales": {}, "norm_null": []}
        for regime, x in [
            ("raw", raw),
            ("unit", unit(raw)),
            ("mass", raw / z[:, 7:8]),
            ("ink_squared", raw / z[:, 8:9]),
            ("edge", raw / z[:, 9:10]),
            ("abs_first", raw / abs(raw[:, :1])),
        ]:
            stats = Moments.fit(x, y)
            mixed = shuffle(x, y, SEEDS[0])
            for name, key, book in cases:
                idx = ids(key)
                w = book[idx]
                out[name]["scales"][regime] = {
                    **completion(stats, book, idx),
                    "clean_accuracy": float(score(x @ w, y)[1]),
                    "mixed_accuracy": float(score(mixed @ w, y)[1]),
                }
        for seed in SEEDS:
            mixed = shuffle(raw, y, seed)
            base = Moments.fit(mixed, y)
            closed = Moments.fit(unit(mixed), y)
            matched = recolor(clean, closed)
            np.testing.assert_array_equal(
                matched.ablate("frequency").cov, clean.ablate("frequency").cov
            )
            for name, key, book in cases:
                idx = ids(key)
                out[name]["norm_null"].append(
                    {
                        "seed": seed,
                        "raw": completion(base, book, idx),
                        "unit": completion(closed, book, idx),
                        "matched": completion(matched, book, idx),
                    }
                )
    return out


def summarize(results):
    report = {}
    for stem in ("cranmer", "solstice", "powers", "shuffled"):
        rows = [v for name, v in results.items() if name.startswith(stem)]
        n = sum(r["n"] for r in rows)
        scales = {}
        for name in rows[0]["scales"]:
            a = [r["scales"][name] for r in rows]
            scales[name] = {
                "full": sum(v["full"] for v in a),
                "frequency": sum(v["frequency"] for v in a),
                "positive_keys": sum(v["full"] > v["frequency"] for v in a),
                "clean_accuracy": float(np.mean([v["clean_accuracy"] for v in a])),
                "mixed_accuracy": float(np.mean([v["mixed_accuracy"] for v in a])),
            }
        null = {}
        for mode in ("raw", "unit", "matched"):
            a = np.array(
                [
                    [
                        sum(r["norm_null"][i][mode][m] for r in rows)
                        for m in ("full", "frequency")
                    ]
                    for i in range(len(SEEDS))
                ]
            )
            null[mode] = {
                "mean_full": float(a[:, 0].mean()),
                "mean_frequency": float(a[:, 1].mean()),
                "range_gain": [
                    int(np.min(a[:, 0] - a[:, 1])),
                    int(np.max(a[:, 0] - a[:, 1])),
                ],
            }
        report[stem] = {"n": n, "scales": scales, "norm_null": null}
    return report


if __name__ == "__main__":
    training = json.loads((HERE.parent / "refit" / "keys.json").read_text())
    images, labels = mnist(0, 40000)
    results = control(
        features(images, length=57), labels, descriptors(images), training
    )
    summary = summarize(results)
    (HERE / "normalization.json").write_text(
        json.dumps({"summary": summary, "keys": results}, indent=1, allow_nan=False)
        + "\n"
    )
    print(json.dumps(summary))
