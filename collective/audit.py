"""Audit the frozen predictions on the validation tail and QMNIST extra 50K."""

import json
from pathlib import Path

import numpy as np

from collective import contrasts, cuts, data, deform
from collective.margins import POWER, Moments, ids, unit
from collective.mask import KEYS
from collective.refit.train import books
from collective.synthesize import Hinge
from collective.uncertainty import interval
from golf.features import features

HERE = Path(__file__).resolve().parent


def read(file):
    return json.loads((HERE / file).read_text())


def mask_eval(f, y, models):
    """Score repaired keys. No selection, count every replacement and every key."""
    records = []
    for r in models:
        z = ids(r["key"])
        scores = f[:, : len(z)] @ POWER[z]
        records.append(
            {
                "kind": r["kind"],
                "model": r["model"],
                "correct": int(np.count_nonzero(scores.argmin(1) == y)),
                "retrieved": r["retrieved"],
                "hidden": len(r["mask0"]),
            }
        )
    means = {}
    for a in sorted({r["model"] for r in records}):
        means[a] = {}
        for b in sorted({r["kind"] for r in records}):
            sub = [r for r in records if r["model"] == a and r["kind"] == b]
            means[a][b] = {
                "total_hits": sum(r["retrieved"] for r in sub),
                "total_hidden": sum(r["hidden"] for r in sub),
                "accuracy": float(np.mean([r["correct"] for r in sub]) / len(y)),
            }
    return {"keys": records, "mean": means}


def outcomes(dataset, w, y):
    votes = dataset @ w.transpose(1, 0, 2).reshape(dataset.shape[1], -1)
    return (votes.reshape(len(y), len(w), 10).argmin(2) == y[:, None]).astype(float)


def synergy(f, y, groups, learned, draws=6, seed=52340):
    """Compare paired keys simultaneously on both joint and product distributions."""
    table = books()
    x = unit(f[:, :54])
    rng = np.random.default_rng(seed)
    weights = {}
    for k, keys in deform.learned().items():
        b = table.get(k, POWER)
        weights[k] = b[np.stack([ids(key) for key in keys])]
    weights.update({k: v[None] for k, v in learned.items()})
    w = np.concatenate(list(weights.values()))
    sizes = np.cumsum([len(a) for a in weights.values()])
    scores = {"intact": outcomes(x, w, y)}
    for mode in ("independent", "direction", "size"):
        scores[mode] = np.zeros_like(scores["intact"])
    for _ in range(draws):
        for name, z in cuts.rearrange(x, y, rng).items():
            hits = outcomes(z, w, y)
            if name == "coherent":
                np.testing.assert_equal(hits.sum(0), scores["intact"].sum(0))
            else:
                scores[name] += hits / draws
    out = {}
    for mode, matrix in scores.items():
        columns = dict(zip(weights, np.split(matrix, sizes[:-1], axis=1)))
        gap = columns["full"] - columns["frequency"]
        out[mode] = {
            "per_fit": {k: v.mean(0).tolist() for k, v in columns.items()},
            "mean": {k: float(v.mean()) for k, v in columns.items()},
            "intact_model_advantage_by_seed": interval(gap.mean(0)),
        }
        for a, b in [("motion", "wrong"), ("motion", "frequency"), ("full", "motion")]:
            effect = columns[a] - columns[b]
            out[mode][a + "_minus_" + b] = {"seeds": interval(effect.mean(0))}
            if mode == "intact":
                out[mode][a + "_minus_" + b]["data"] = interval(effect.mean(1), groups)
        # A writer bootstrap for mixtures would have to reconstruct the donors.
        if mode == "intact":
            out[mode]["intact_model_advantage_by_image_group"] = interval(
                gap.mean(1), groups
            )
    return out


def learn_continuous():
    f, y = data.dev()
    moments = Moments.fit(unit(f[:, :54]), y)
    return {
        kind + "_real": Hinge(moments.ablate(kind), target=0.22).teacher()
        for kind in ("full", "frequency")
    }


def scale_check(f, y, code, reps=4, seed=8912):
    f = f[:, : len(code)]
    w = POWER[ids(code)]
    rng = np.random.default_rng(seed)
    scales = {
        "unit": unit(f),
        "raw": f,
        "dc": f / np.linalg.norm(f[:, :6], axis=1, keepdims=True).clip(min=1e-15),
    }
    summary = {}
    for mode, x in scales.items():
        base = cuts.score(x @ w, y)
        trials = []
        state = rng.bit_generator.state
        for _ in range(reps):
            mixed = cuts.rearrange(x, y, rng)["independent"]
            trials.append(cuts.score(mixed @ w, y))
        rng.bit_generator.state = state
        summary[mode] = {
            "intact": base.tolist(),
            "independent": np.mean(trials, 0).tolist(),
        }
    return summary


def audit(images, y, groups, models, name):
    directory = HERE / "results"
    directory.mkdir(exist_ok=True)

    def save(stem, row):
        (directory / (name + "_" + stem + ".json")).write_text(
            json.dumps(row, indent=1, allow_nan=False) + "\n"
        )
        print(name, stem, flush=True)

    f = features(images, length=57)
    base = read("masked.json")
    save("repair", {k: mask_eval(f, y, base[k]["repair"]) for k in KEYS})
    save("synthesis", synergy(f, y, groups, models))
    save("scaling", {k: scale_check(f, y, code) for k, code in KEYS.items()})
    save("contrasts", contrasts.run(f, y))
    for k, code in KEYS.items():
        save(k, cuts.audit(f, y, code, base[k]["cuts"]))
    save("edits", deform.run(images, y, groups))


def main():
    models = learn_continuous()
    audit(*data.mnist(50000, 60000), None, models, "validation")
    audit(*data.extra(), models, "qmnist")


if __name__ == "__main__":
    main()
