"""Run the locked investigation. No test-set tuning or fitting on audit labels."""

import json
from pathlib import Path

import numpy as np

from model import BETA, maps, mirror, moments, shift
from precision import encode, fit, intervals, inversion, partition

OUT = Path("results")
MOVES = [(2, -4), (2, 4)]
SEED = 1729  # tests only; analysis is deterministic


def rate(ok):
    """Point estimate and Wilson 95% interval (image as sampling unit)."""
    n = len(ok)
    a = 1.96**2 / n
    p = np.mean(ok)
    d = np.sqrt(a * (p * (1 - p) + a / 4))
    return {
        "hits": int(np.sum(ok)),
        "n": n,
        "value": p,
        "ci95": [(p + a / 2 - d) / (1 + a), (p + a / 2 + d) / (1 + a)],
    }


def placements(x, y):
    """Two sets of AUC influence values. Ties get half credit."""

    def win(a, b):
        b = np.sort(b)
        return (np.searchsorted(b, a, "left") + np.searchsorted(b, a, "right")) / (
            2 * len(b)
        )

    a, b = x[y == 3], x[y == 9]
    return win(a, b), win(-b, -a)


def auc(x, y, reference=None):
    a, b = placements(x, y)
    if reference is not None:
        c, d = placements(reference, y)
        a, b = a - c, b - d
    value = a.mean()
    err = 1.96 * np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return {"value": value, "ci95": [value - err, value + err]}


def rel(x, ref):
    return np.linalg.norm(x - ref) / np.linalg.norm(ref)


def evaluate(x, fn=moments, step=256):
    chunks = [fn(x[i : i + step]) for i in range(0, len(x), step)]
    return {k: np.concatenate([row[k] for row in chunks]) for k in chunks[0]}


def decision(q, t, s, lab):
    pred = (s + (q - t)[:, None] * BETA).argmin(1)
    return {"agreement": rate(pred == s.argmin(1)), "accuracy": rate(pred == lab)}


def quantization(data, lab, start, books):
    t, g, s = data["z"].imag, data["v"].imag, data["scores"]
    lo, hi = intervals(s, t)
    cells, q = partition(t, lo, hi)
    assert decision(q, t, s, lab)["agreement"]["value"] == 1
    pair = inversion(g, lo, hi)

    def row(i):
        return {
            "index": start + i,
            "T": t[i],
            "G": g[i],
            "winner": int(s[i].argmin()),
            "lower": lo[i] if np.isfinite(lo[i]) else None,
            "upper": hi[i] if np.isfinite(hi[i]) else None,
        }

    result = {
        "min_cells": len(cells),
        "min_bits": int(np.ceil(np.log2(len(cells)))),
        "conflict": [row(i) for i in pair] if pair else None,
    }
    r = np.minimum(t - lo, hi - t)
    for name, val in [("zero", np.zeros_like(t)), ("T", t), ("G", g)]:
        for bit in [None] if name == "zero" else [None, 1, 2, 4]:
            key = name if bit is None else f"{name}{bit}"
            q = val if bit is None else encode(val, books[key])
            result[key] = decision(q, t, s, lab)
            ok = (lo < q) & (q < hi)
            assert np.all(
                ok == ((s + (q - t)[:, None] * BETA).argmin(1) == s.argmin(1))
            )
            result[key]["certified_symmetric"] = rate(abs(q - t) < r)
            result[key]["rmse"] = np.sqrt(np.mean((q - t) ** 2))
            if key == "G4":
                result["G4_radius_bins"] = [
                    {
                        "lower": a,
                        "n": int(mask.sum()),
                        "errors": int((~ok & mask).sum()),
                    }
                    for a, b in [(0, 1), (1, 4), (4, np.inf)]
                    if (mask := (r >= a) & (r < b)).any()
                ]
    return result


def baseline(data, lab):
    t, g, s = data["z"].imag, data["v"].imag, data["scores"]
    return {
        "n3": int((lab == 3).sum()),
        "n9": int((lab == 9).sum()),
        "auc": {
            k: auc(v, lab)
            for k, v in {
                "T": t,
                "G": g,
                "trace": data["trace"],
                "cross": data["cross"],
                "other": data["trace"] - data["cross"],
                "ink": data["ink"],
            }.items()
        },
        "G_minus_trace": auc(g, lab, data["trace"]),
        "relative_rms": rel(g, t),
        "sign_agreement": rate((t > 0) == (g > 0)),
        "sign_accuracy": rate((g > 0) == (lab == 3)),
        "mean_V": {
            str(k): [data["v"][lab == k].real.mean(), g[lab == k].mean()]
            for k in [3, 9]
        },
        "mean_margin": {
            str(k): [
                (s[:, 9] - s[:, 3])[lab == k].mean(),
                (BETA[9] - BETA[3]) * t[lab == k].mean(),
            ]
            for k in [3, 9]
        },
    }


def patch(im, lab, data, w):
    def edit(a):
        b, r, c = mirror(a, w)
        np.testing.assert_allclose(b.sum((1, 2)), a.sum((1, 2)), atol=1e-11)
        return dict(**moments(b), row=r, col=c)

    edited = evaluate(im, edit)

    def change(k):
        return edited[k] - data[k]

    dt, dg = change("z").imag, change("v").imag
    s, ds, de = data["scores"], change("scores"), change("edge_scores")
    pred = (s + de).argmin(1)
    actual = edited["scores"].argmin(1)
    changed = s.argmin(1) != actual

    def margin(x):
        return x[:, 9] - x[:, 3]

    return {
        "relative_rms": {
            k: rel(v, dt)
            for k, v in {
                "G": dg,
                "trace": change("trace"),
                "ink": change("ink"),
                "cross": change("cross"),
            }.items()
        },
        "direction": rate(np.sign(dt) == np.sign(dg)),
        "margin_rms": rel(margin(de), margin(ds)),
        "change_rate": rate(changed),
        "predicted_winner": rate(pred == actual),
        "edge_alone_on_changes": rate(
            edited["edge_scores"].argmin(1)[changed] == actual[changed]
        ),
        "predicted_winner_on_changes": rate(pred[changed] == actual[changed]),
    }


def translation(im, lab, data, sweep):
    t, s, v, z = data["z"].imag, data["scores"], data["v"], data["z"]
    dv = v[lab == 3].mean() - v[lab == 9].mean()
    retained = np.ones(len(im), bool)
    results, hist, measures = {}, [], []
    grid = [(y, x) for y in range(-2, 3) for x in range(-4, 5)] if sweep else MOVES

    def shifted(block):
        b = shift(block, y, x)
        if (y, x) in MOVES:
            return {"t": maps(b)[2], "s": moments(b)["scores"], "mass": b.sum((1, 2))}
        return {"t": maps(b)[2]}

    for y, x in grid:
        phi = 2 * np.pi * (y / 14 + x / 27)
        rotation = np.exp(1j * phi)
        q = (v * rotation).imag
        obs = evaluate(im, shifted)
        u = obs["t"]
        hist.append(
            [
                y,
                x,
                phi,
                auc(q, lab)["value"],
                auc(u, lab)["value"],
                (dv * rotation).imag,
                u[lab == 3].mean() - u[lab == 9].mean(),
            ]
        )
        if (y, x) not in MOVES:
            continue
        retained &= abs(obs["mass"] - im.sum((1, 2))) < 1e-9
        measures.append(u)
        transplanted = (s + (u - t)[:, None] * BETA).argmin(1)
        forecast = (s + (q - t)[:, None] * BETA).argmin(1)
        results[str(x)] = {
            "phi": phi,
            "forecast": auc(q, lab),
            "observed": auc(u, lab),
            "forecast_minus_observed": auc(q, lab, u),
            "forecast_sign": rate((q > 0) == (u > 0)),
            "rms_G": rel(q, u),
            "rms_exact_rotation": rel((z * rotation).imag, u),
            "retained_mass": obs["mass"].sum() / im.sum(),
            "sign_accuracy": rate((u > 0) == (lab == 3)),
            "full_accuracy": rate(obs["s"].argmin(1) == lab),
            "channel_only": decision(u, t, s, lab),
            "channel_forecast": rate(forecast == transplanted),
        }
    results["paired_AUC_difference"] = auc(measures[0], lab, measures[1])
    results["no_crop"] = {
        "n3": int(np.sum(retained & (lab == 3))),
        "n9": int(np.sum(retained & (lab == 9))),
        "left": auc(measures[0][retained], lab[retained]),
        "right": auc(measures[1][retained], lab[retained]),
    }
    if sweep:
        np.savetxt(
            OUT / "translations.csv",
            hist,
            delimiter=",",
            fmt="%.12g",
            comments="",
            header="dy,dx,phi,forecast_auc,actual_auc,forecast_mean_gap,actual_mean_gap",
        )
        h = np.array(hist)
        results["grid"] = {
            "max_auc_error": abs(h[:, 3] - h[:, 4]).max(),
            "gap_rms": rel(h[:, 5], h[:, 6]),
        }
    return results


def run(images, labels, start, stop, books=None):
    audit = books is not None
    lab = labels[start:stop]
    data = evaluate(images[start:stop] / 255.0)
    if not audit:
        books = {
            f"{k}{bits}": fit(a, bits)
            for k, a in [("T", data["z"].imag), ("G", data["v"].imag)]
            for bits in (1, 2, 4)
        }
    s, sg = data["scores"], data["edge_scores"]
    result = {
        "rows": [start, stop],
        "original": rate(s.argmin(1) == lab),
        "edge_agreement": rate(s.argmin(1) == sg.argmin(1)),
        "edge_accuracy": rate(sg.argmin(1) == lab),
        "quantization": quantization(data, lab, start, books),
    }
    mask = np.isin(lab, [3, 9])
    im = images[start:stop][mask] / 255.0
    pair = {k: a[mask] for k, a in data.items()}
    result["pair"] = baseline(pair, lab[mask])
    print("Original images and precision checked", start, stop, flush=True)
    result["mirror"] = {str(w): patch(im, lab[mask], pair, w) for w in [5, 7, 9]}
    result["shift"] = translation(im, lab[mask], pair, audit)
    return result, books


def main():
    OUT.mkdir(exist_ok=True)
    with np.load("data/mnist.npz") as f:
        x, y = f["x_train"], f["y_train"]

    def save(name, data):
        (OUT / (name + ".json")).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )

    dev, books = run(x, y, 0, 40000)
    save("development", dev)
    save("books", books)
    audit, _ = run(x, y, 40000, 60000, books)
    save("audit", audit)
    print("Audit complete", audit["pair"]["auc"], audit["shift"]["grid"])


if __name__ == "__main__":
    main()
