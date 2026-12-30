"""Score all frozen keys and report every pair using matched draws."""

import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from collective.data import extra, mnist
from collective.layout.alignment import diagnose
from collective.layout.forecast import BASIS
from collective.layout.maps import LAYOUTS, SEEDS, program
from collective.margins import POWER, ids, unit
from collective.uncertainty import interval
from golf.features import features
from reduction.fit import fit

HERE = Path(__file__).resolve().parent
METHODS = (
    "minimum_width",
    "expected_squared_gap",
    "scalar_noise",
    "image_noise",
    "quadratic",
    "margin",
)
NAMES = [l.name for l in LAYOUTS]
SUBSETS = {"all": slice(None), "phases": slice(0, 7), "repetitions": slice(7, None)}


def locked():
    pred = (HERE / "predictions.json").read_bytes()
    forecasts = json.loads(pred)
    saved = json.loads((HERE.parent / "layout_fit/fits.json").read_text())
    assert saved["prediction_sha256"] == hashlib.sha256(pred).hexdigest()
    assert list(forecasts["layouts"]) == NAMES
    expect = [(name, s) for name in NAMES for s in SEEDS]
    assert [(r["layout"], r["seed"]) for r in saved["fits"]] == expect
    rows = saved["fits"]
    for r, (layout, _) in zip(rows, [(l, s) for l in LAYOUTS for s in SEEDS]):
        k = r["key"]
        for common, cost in [(True, "common_bytes"), (False, "direct_bytes")]:
            assert (
                len(program(layout, k, common))
                == forecasts["layouts"][r["layout"]][cost]
            )
    return forecasts["layouts"], rows


def writer_errors(err, groups):
    if groups is None:
        return np.ones(err.shape[2]), err
    _, which, n = np.unique(groups, return_inverse=True, return_counts=True)
    flat = err.reshape(-1, len(which))
    values = np.stack([np.bincount(which, r) for r in flat])
    return n, values.reshape(*err.shape[:2], -1)


def resample(err, groups, draws=3000, seed=523901):
    """Paired, crossed bootstrap of initialization seeds and writers (rows for validation).

    Resample clusters and seeds independently and evaluate their Cartesian product.
    Retain original pairing over layouts. A cluster's denominator is its row count.
    """
    counts, z = writer_errors(err, groups)
    rng = np.random.default_rng(seed)
    ns, nw = z.shape[1:]

    def sample(n, b):
        a = rng.integers(n, size=(b, n)) + n * np.arange(b)[:, None]
        return np.bincount(a.ravel(), minlength=b * n).reshape(b, n).astype(float)

    obs = []
    for i in range(0, draws, 125):
        b = min(draws - i, 125)
        u = sample(ns, b)
        v = sample(nw, b)
        chunk = (v @ z.reshape(-1, nw).astype(float).T).reshape(b, len(z), ns)
        obs.append((chunk * u[:, None]).sum(2) / ns / (v @ counts)[:, None])
    return np.vstack(obs)


def quantile(x):
    return np.quantile(x, [0.025, 0.975], axis=0).tolist()


def rank_corr(forecast, sample):
    """Spearman on the observed row followed by each bootstrap draw."""
    r = rankdata(forecast)
    if np.ptp(r) == 0:
        return None
    y = rankdata(sample, axis=1)
    r -= r.mean()
    y -= y.mean(1, keepdims=True)
    # A tied observation vector has undefined correlation, omitted in intervals.
    with np.errstate(invalid="ignore"):
        return y @ r / (np.linalg.norm(y, axis=1) * np.linalg.norm(r))


def rho_summary(x):
    if x is None:
        return None
    return {
        "point": float(x[0]),
        "paired_interval": quantile(x[1:][np.isfinite(x[1:])]),
    }


def pairs(err, groups, boot, forecasts):
    rows = []
    for i, j in combinations(range(len(err)), 2):
        delta = err[i].astype(float) - err[j]
        diff = int(delta.sum())
        lo, hi = quantile(boot[:, i] - boot[:, j])
        a, b = NAMES[i], NAMES[j]
        entry = {"a": a, "b": b, "a_minus_b": float(delta.mean()), "lo": lo, "hi": hi}
        for label, ci in [
            ("seed", interval(delta.mean(1))),
            ("data", interval(delta.mean(0), groups)),
        ]:
            entry[label + "_lo"], entry[label + "_hi"] = ci["ci"]
        for method in METHODS:
            gap = forecasts[a][method + "_rank"] - forecasts[b][method + "_rank"]
            entry[method] = (
                "forecast_tie"
                if gap == 0
                else "observed_tie"
                if diff == 0
                else "inversion"
                if gap * diff < 0
                else "agrees"
            )
        rows.append(entry)
    return rows


def family(err, groups, boot, sl=None):
    left = np.arange(7) if sl is None else np.array([sl])
    right = (
        np.arange(7, 19)
        if sl is None
        else (np.arange(7, 13) if sl == 0 else np.arange(13, 19))
    )
    delta = err[right].mean(0) - err[left].mean(0)
    effect = boot[:, right].mean(1) - boot[:, left].mean(1)
    return {
        "repeat_minus_equilateral": float(delta.mean()),
        "paired_interval": quantile(effect),
        "seed": interval(delta.mean(1)),
        "data": interval(delta.mean(0), groups),
    }


def summary(err, groups, boot, forecasts):
    obs = err.mean((1, 2))
    sample = np.vstack((obs, boot))
    result = {}
    for name, sl in SUBSETS.items():
        values = {
            k: np.array([r[k + "_rank"] for r in forecasts.values()]) for k in METHODS
        }
        cors = {k: rank_corr(v[sl], sample[:, sl]) for k, v in values.items()}
        stats = {k: rho_summary(v) for k, v in cors.items()}
        d = cors["margin"] - cors["expected_squared_gap"]
        stats["margin_minus_distortion"] = rho_summary(d)
        result[name] = stats
    result["effects"] = {
        "all": family(err, groups, boot),
        "0": family(err, groups, boot, 0),
        "30": family(err, groups, boot, 2),
    }
    return result


def gains(z, t):
    # Positive logits in nine class contrasts. z has shape (seed,image,9).
    scale = (z * t).sum() / (z * z).sum()
    assert scale > 0
    square = ((scale * z - t) ** 2).sum(2)
    return float(scale), float(square.mean())


def table(x, y, teacher, forecasts, fits, groups=None):
    t = x @ teacher @ BASIS.T
    results = {}
    errors = []
    for layout in LAYOUTS:
        name = layout.name
        records = [r for r in fits if r["layout"] == name]
        f = layout.change(x)
        rec = {}
        for field in ("initial_key", "smooth_key", "key"):
            w = -POWER[np.stack([ids(r[field]) for r in records])]
            logits = f @ w
            misses = logits.argmax(2) != y
            if field == "key":
                errors.append(misses)
                scale, mse = gains(logits @ BASIS.T, t)
                analysis = diagnose(
                    x @ teacher,
                    logits,
                    y,
                    forecasts[name]["gain"],
                    groups,
                    observed_gain=scale,
                )
                np.testing.assert_allclose(
                    analysis["least_squares"]["distortion"], mse, rtol=1e-10
                )
                rec.update(
                    alignment=analysis,
                    observed_scale=scale,
                    observed_squared_gap=mse,
                    misses=misses.sum(1).tolist(),
                )
            rec[field + "_error"] = float(misses.mean())
        rec["train_error"] = 1 - sum(r["hits"] for r in records) / (
            50000 * len(records)
        )
        results[name] = rec
    return np.array(errors), results


def run(split, x, y, teacher, forecasts, fits, groups=None):
    errors, rows = table(x, y, teacher, forecasts, fits, groups)
    obs = errors.mean((1, 2))
    boot = resample(errors, groups)
    ranks = rankdata(obs)
    for i, row in enumerate(rows.values()):
        row.update(
            rank=float(ranks[i]),
            interval=quantile(boot[:, i]),
            first_fraction=float(np.mean(boot[:, i] == boot.min(1))),
        )
    stats = summary(errors, groups, boot, forecasts)

    def omit(i):
        m = [r["margin_rank"] for j, r in enumerate(forecasts.values()) if j != i]
        d = [
            r["expected_squared_gap_rank"]
            for j, r in enumerate(forecasts.values())
            if j != i
        ]
        sample = np.delete(obs, i)[None]
        return float((rank_corr(m, sample) - rank_corr(d, sample))[0])

    stats["margin_minus_distortion_excluding"] = {
        name: omit(i) for i, name in enumerate(NAMES)
    }
    for key in (
        "observed_squared_gap",
        "initial_key_error",
        "smooth_key_error",
        "train_error",
    ):
        companion = np.array([r[key] for r in rows.values()])
        stats[key] = {
            "vs_observed": float(rank_corr(companion, obs[None, :])[0]),
            "vs_margin": float(
                rank_corr(
                    companion, np.array([[r["margin"] for r in forecasts.values()]])
                )[0]
            ),
            "vs_distortion": float(
                rank_corr(
                    companion,
                    np.array([[r["expected_squared_gap"] for r in forecasts.values()]]),
                )[0]
            ),
        }
    comparisons = pairs(errors, groups, boot, forecasts)
    for pair in comparisons:
        a, b = (forecasts[pair[k]] for k in ("a", "b"))
        diff = np.subtract(a["margin_replicates"], b["margin_replicates"])
        pair["scrambles_favor_a"] = int((diff < 0).sum())
        pair["predictors_disagree"] = int(
            (a["margin_rank"] - b["margin_rank"])
            * (a["expected_squared_gap_rank"] - b["expected_squared_gap_rank"])
            < 0
        )
    stats["inversions"] = {
        k: sum(r[k] == "inversion" for r in comparisons) for k in METHODS
    }
    with (HERE / (split + "_pairs.csv")).open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=list(comparisons[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(comparisons)
    out = {
        "n": len(y),
        "groups": len(y) if groups is None else len(np.unique(groups)),
        "teacher_error": float(np.mean((x @ teacher).argmax(1) != y)),
        "layouts": rows,
        "stats": stats,
    }
    (HERE / (split + ".json")).write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(split, stats["all"], stats["effects"]["all"], flush=True)


def main():
    forecasts, fits = locked()
    images, y = mnist(0, 60000)
    x = unit(features(images, length=57))
    teacher = fit(x[:50000], y[:50000], reg=0.008, iterations=85)
    run("validation", x[50000:], y[50000:], teacher, forecasts, fits)
    images, y, writers = extra()
    run(
        "qmnist",
        unit(features(images, length=57)),
        y,
        teacher,
        forecasts,
        fits,
        writers,
    )


if __name__ == "__main__":
    main()
