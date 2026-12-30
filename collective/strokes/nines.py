"""Does changing the ink have the same effect as disabling the final contrast?"""

import numpy as np
from scipy.ndimage import uniform_filter

from collective.strokes.measure import interval, panel
from collective.strokes.predict import Edit, center, erase
from reduction.engine import SCALE
from seed import direct_triplet

CUT = (14, 9)


def gap(scores):
    return scores[:, 7] - scores[:, 9]


def isolated(x, model):
    """Final pair contrast and its ten score contributions, in lattice units."""
    f = direct_triplet(x) * SCALE
    t = (f[:, 2] - f[:, 1]) / 2
    return t, t[:, None] * (model.w[:, 53] - model.w[:, 52])


def location(x, labels, model):
    """Pick the highest mean 9-over-7 map region on correct 9s, during development."""
    a = x[labels == 9]
    a = a[model.scores(a).argmin(1) == 9]
    maps = np.mean([sum(model.lattice.gap_maps(img, 9, 7)) for img in a], axis=0)
    local = uniform_filter(maps, 5)[5:23, 5:23]
    r, c = np.unravel_index(np.argmax(local), local.shape)
    return len(a), (int(r + 5), int(c + 5))


def predict_cut(x, model):
    """Fixed geometry, all images. No removal or subsequent rescore here."""
    edit = Edit.choose(x, 5, *[np.full(len(x), p) for p in CUT])
    before = model.scores(x)
    t0, b0 = isolated(x, model)
    predicted = erase(edit, model)
    return edit, before, t0, b0, predicted


def enact(edit, model, before, b0):
    z = edit.x.copy()
    z[edit.index] = 0
    after = model.scores(z)
    t1, b1 = isolated(z, model)
    return (
        z,
        t1,
        {
            "original": before,
            "cut": after,
            "zero_T": before - b0,
            "transplant_T": before + b1 - b0,
            "freeze_T": after + b0 - b1,
        },
    )


def report(images, labels, groups, model):
    subset = np.flatnonzero(labels == 9)
    if not len(subset):
        return {"n": 0}
    x = images[subset].astype(float) / 255
    e, s, _, b, pred = predict_cut(x, model)
    _, _, scores = enact(e, model, s, b)
    obs = scores["cut"]
    initial = s.argmin(1) == 9
    switched = initial & (obs.argmin(1) == 7)
    active = e.patch.max(axis=(1, 2)) > 0
    out = {
        "n": len(s),
        "correct": int(initial.sum()),
        "correct_nonempty": int(np.sum(initial & active)),
    }
    if not initial.any():
        return out
    p = {k: v[initial] for k, v in pred.items()}
    g = groups[subset]
    out["winner_and_leading_gap"] = panel(
        center(s[initial]), p, center(obs[initial]), g[initial]
    )
    out["seven_calls"] = {}
    out["gap_delta"] = {}
    for name, a in {**scores, **{k: s + d for k, d in pred.items()}}.items():
        seven = a.argmin(1) == 7
        out["seven_calls"][name] = {
            "total": int(np.sum(seven & initial)),
            "also_after_cut": int(np.sum(seven & switched)),
        }
        change = gap(a - s)
        out["gap_delta"][name] = {
            "mean": float(np.mean(change[initial])),
            "cut_delta_mae": float(np.abs(gap(obs - a)[initial]).mean()),
        }
    effects = gap(scores["transplant_T"] - s)
    out["cut_to_seven"] = interval(switched[initial], g[initial])
    out["T_favors_nine_after_switch"] = interval(effects[switched] > 1e-9, g[switched])
    out["T_alone_switches_to_seven"] = interval(
        scores["transplant_T"][switched].argmin(1) == 7, g[switched]
    )
    out["switch_to_seven_despite_frozen_T"] = interval(
        scores["freeze_T"][switched].argmin(1) == 7, g[switched]
    )
    return out
