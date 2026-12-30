"""Before-and-after audit of controlled stroke edits, with held-out model transfer.

run() consumes caller-supplied uint8 images. The module entry point reads only
a development slice of the training split. See README.md for the fixed protocol.
"""

import json
from pathlib import Path

import numpy as np

from collective.strokes import nines
from collective.strokes.bounds import Certificate
from collective.strokes.fields import Fourier
from collective.strokes.measure import margin, panel, restricted, rms, rows, spectrum
from collective.strokes.predict import Edit, center, erase, forecast
from collective.strokes.transfer import load_models
from reduction.engine import SCALE
from seed import CRANMER, SHORT, features

HERE = Path(__file__).resolve().parent
BATCH = 192


def family():
    """Preselected keys and fit-once, non-Fourier reference models."""
    pooled, pixel = load_models()
    config = json.loads((HERE.parent / "refit" / "keys.json").read_text())
    models = {"solstice": Fourier.build(SHORT), "cranmer": Fourier.build(CRANMER)}
    for book in ("powers", "shuffled"):
        key = next(f["key"] for f in config["fits"] if f["book"] == book)
        models["refit_" + book] = Fourier.build(key, config["books"][book])
    return {**models, "pooled": pooled, "pixel": pixel}


def scales(models):
    """RMS scale matching for unedited scores on the first 4k training examples."""
    with np.load("data/mnist.npz") as data:
        x = data["x_train"][:4000].astype(float) / 255
    scale = {k: rms(center(m.scores(x))) for k, m in models.items()}
    return {k: float(v / scale["solstice"]) for k, v in scale.items()}


def fft(x):
    """The reference irfftn, batched across images, never across examples."""
    d = np.stack(np.gradient(x, axis=(1, 2)), axis=1)
    dd = np.stack(np.gradient(d, axis=(1, 2, 3)), axis=1)
    f = np.fft.irfftn(x[:, None, None] * dd, axes=(1, 2, 3, 4))
    return f.transpose(0, 4, 3, 2, 1)[:, :, :3].reshape(len(x), -1)[:, :57] * SCALE


def check_scores(x, models, scores):
    f = fft(x)
    out = {}
    for name, m in models.items():
        if isinstance(m, Fourier):
            ref = f[:, : m.w.shape[1]] @ m.w.T
            err = float(np.max(np.abs(scores[name] - ref)))
            assert err < 1e-9, (name, err)
            out[name] = err
    return out


def borders(models):
    """Every boundary impulse, two constants and nonzero random borders."""
    mask = np.ones((28, 28), dtype=bool)
    mask[1:-1, 1:-1] = False
    impulses = np.eye(784)[mask.ravel()].reshape(-1, 28, 28)
    random = np.random.default_rng(942).normal(size=(24, 28, 28))
    x = np.concatenate([impulses, random, np.zeros((1, 28, 28)), np.ones((1, 28, 28))])
    literal = np.stack([features(a) for a in x]) * SCALE
    err = float(np.max(np.abs(literal - fft(x))))
    assert err < 1e-10
    return {
        "n": len(x),
        "literal_vs_batched_fft": err,
        "max_abs": check_scores(x, models, {k: v.scores(x) for k, v in models.items()}),
    }


def predict(edit, models, scale):
    """Return predictions before evaluating any of the rotated images."""
    source = forecast(edit, models["solstice"])
    p = {"solstice": source[1]}
    for name, m in models.items():
        if name == "solstice":
            continue
        if hasattr(m, "template"):
            own = forecast(edit, m, (1,))[1]
        else:
            linear = m.gradient(edit.x).transpose(0, 2, 3, 1)[edit.index]
            response = np.einsum("nhwk,nhw->nk", linear, edit.moved(1) - edit.patch)
            own = {"stay": np.zeros_like(response), "linear": center(response)}
        for method in ("edge", "scalar", "two_plus_scalar", "transport"):
            own["frozen_" + method] = source[1][method] * scale[name]
        own["permuted"] = np.roll(own["frozen_transport"], 1, axis=1)
        p[name] = own
    return p, source


def collect(images, offset, models, scale):
    """Use the same interventions, clean images and phase conventions throughout."""
    rng = np.random.default_rng(3768)
    pos = rng.integers(5, 23, size=(offset + len(images), 2))[offset:]
    batches = {}

    def add(key, value):
        batches.setdefault(key, []).append(value)

    def save(name, p):
        for method, delta in p.items():
            add((name, method), delta)

    check = {}
    sol = models["solstice"]
    certificate = Certificate.build(sol)
    for a in range(0, len(images), BATCH):
        sl = slice(a, a + BATCH)
        x = images[sl].astype(float) / 255
        e = Edit.choose(x)
        random = Edit.choose(x, 5, *pos[sl].T)
        before = {name: m.scores(x) for name, m in models.items()}
        predictions, source = predict(e, models, scale)
        for name, p in predictions.items():
            save(name, p)
        for t in (2, 3):
            save(t, source[t])
        alt = forecast(random, sol, (1,))[1]
        save("random", alt)
        cut = Edit.choose(x, 5, *[np.full(len(x), p) for p in nines.CUT])
        save("cut", erase(cut, sol))
        add("cut_active", cut.patch.max(axis=(1, 2)) > 0)
        initial = center(before["solstice"])
        for count, valid in certificate.certify(e, initial + source[1]["transport"]):
            add(("certificate", count), valid)
        add(
            "patches",
            np.stack([e.moved(t).reshape(len(x), -1) for t in range(4)], axis=1),
        )
        add("center", np.column_stack([e.row, e.col]))
        add("random_empty", random.patch.max(axis=(1, 2)) == 0)
        add("random_unchanged", np.all(random.patch == random.moved(1), axis=(1, 2)))

        # Open the answers only after all the forecasts have been made.
        for t in range(4):
            z = x if t == 0 else e.apply(t)
            values = (
                before if t == 0 else {name: m.scores(z) for name, m in models.items()}
            )
            if t in (0, 1):
                errs = check_scores(z, models, values)
                for name, err in errs.items():
                    check[name] = max(check.get(name, 0.0), err)
            for name, v in values.items():
                add(("score", name, t), center(v))
        add("random_obs", center(sol.scores(random.apply(1))))
        z = x.copy()
        z[cut.index] = 0
        add("cut_obs", center(sol.scores(z)))
    result = {k: np.concatenate(v, axis=0) for k, v in batches.items()}
    return result, {"n_clean_and_turned": 2 * len(images), "max_abs": check}


def assemble(data, models, scale, labels, groups, offset):
    def forecasts(name):
        return {
            k[1]: v for k, v in data.items() if isinstance(k, tuple) and k[0] == name
        }

    out = {}
    for name in models:
        s, obs, half, cw = (data[("score", name, t)] for t in range(4))
        p = forecasts(name)
        target = "transport" if name == "solstice" else "frozen_transport"
        controls = (
            ("scalar", "linear", "edge")
            if name == "solstice"
            else ("frozen_scalar", "linear", "permuted")
        )
        out[name] = {
            "clean_hits": int(np.sum(s.argmin(1) == labels)),
            "scale": scale[name],
            "quarter": panel(s, p, obs, groups, target, controls),
            "orbit": spectrum(
                np.stack([s, obs, half, cw], axis=1), data["patches"], groups
            ),
        }
    sol = out["solstice"]
    p = forecasts("solstice")
    s, obs, half, cw = (data[("score", "solstice", t)] for t in range(4))
    sol["half"] = panel(s, forecasts(2), half)
    sol["clockwise"] = panel(s, forecasts(3), cw)
    near = margin(s) <= 0.1 * np.std(s, axis=1)
    sol["near_boundary"] = restricted(near, s, p, obs)
    sol["by_digit"] = {str(k): restricted(labels == k, s, p, obs) for k in range(10)}
    cut = forecasts("cut")
    sol["fixed_cut"] = panel(s, cut, data["cut_obs"], groups)
    active = data["cut_active"]
    sol["fixed_cut_nonempty"] = restricted(active, s, cut, data["cut_obs"])
    sol["cut_by_digit"] = {
        str(k): restricted(labels == k, s, cut, data["cut_obs"]) for k in range(10)
    }
    sol["random"] = {}
    empty = data["random_empty"]
    fixed = data["random_unchanged"]
    rand = forecasts("random")
    for key, mask in [
        ("all", np.ones(len(s), bool)),
        ("empty", empty),
        ("nonempty", ~empty),
        ("invariant", fixed),
        ("moved", ~fixed),
    ]:
        sol["random"][key] = restricted(mask, s, rand, data["random_obs"])
    truth = rows(s, s + p["transport"], obs)
    switched = truth["switch"]
    hit = truth["hit"]
    sol["certified"] = {}
    for count, valid in forecasts("certificate").items():
        assert (hit | ~valid).all()
        sol["certified"][str(count)] = {
            "n": int(valid.sum()),
            "on_switches": int(np.sum(valid & switched)),
            "near_boundary": int(np.sum(valid & near)),
            "errors": int(np.sum(valid & ~hit)),
        }
    failures = {}
    for key, mask in [
        ("missed_switch", switched & ~truth["called"]),
        ("wrong_new_winner", switched & truth["called"] & ~hit),
        ("false_alarm", ~switched & truth["called"]),
    ]:
        failures[key] = [
            {
                "row": int(i + offset),
                "label": int(labels[i]),
                "center": data["center"][i].tolist(),
                "winners": [int(v[i].argmin()) for v in (s, s + p["transport"], obs)],
                "predicted": float(truth["gap_prediction"][i]),
                "observed": float(truth["gap_delta"][i]),
            }
            for i in np.flatnonzero(mask)[:3]
        ]
    sol["failures"] = failures
    return out


def run(images, labels, *, offset=0, models=None, split="audit", writers=None):
    """Use uint8 images, digit labels, and optional individual writer identifiers."""
    assert (
        images.dtype == np.uint8
        and images.shape == (len(labels), 28, 28)
        and len(labels)
    )
    assert labels.shape == (len(images),)
    groups = np.arange(len(images)) if writers is None else np.asarray(writers)
    assert groups.shape == labels.shape
    if models is None:
        models = family()
    scale = scales(models)
    edge = borders(models)
    data, check = collect(images, offset, models, scale)
    return {
        "split": split,
        "offset": offset,
        "n": len(images),
        "uncertainty": "rows" if writers is None else "writers",
        "groups": len(np.unique(groups)),
        "fft_border_check": edge,
        "fft_check": check,
        "models": assemble(data, models, scale, labels, groups, offset),
        "nines": nines.report(images, labels, groups, models["solstice"]),
    }


if __name__ == "__main__":
    with np.load("data/mnist.npz") as data:
        work = data["x_train"][20000:30000], data["y_train"][20000:30000]
    results = run(*work, offset=20000, split="development")
    (HERE / "development.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
