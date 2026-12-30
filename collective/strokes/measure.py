"""Quantify the predictions without fitting them to the measured edits."""

import numpy as np


def rms(x):
    return np.sqrt(np.mean(x * x))


def cosine(x, y):
    denom = rms(x) * rms(y)
    return float(np.mean(x * y) / denom) if denom else None


def interval(x, groups):
    """Unweighted row mean and cluster sandwich, treating groups as independent."""
    if not len(x):
        return None
    est = np.mean(x, dtype=float)
    _, index = np.unique(groups, return_inverse=True)
    sums = np.bincount(index, weights=x.astype(float) - est)
    m = len(sums)
    ci = None
    if m > 1:
        se = np.linalg.norm(sums) / len(x) * np.sqrt(m / (m - 1))
        ci = [float(est - 1.96 * se), float(est + 1.96 * se)]
    return {"mean": float(est), "ci95": ci, "groups": m}


def margin(s):
    ordered = np.partition(s, 1, axis=1)
    return ordered[:, 1] - ordered[:, 0]


def rows(s, estimated, observed):
    """Clean leader vs clean runner, and best-two margin after re-sorting."""
    left, right = np.argsort(s, axis=1, kind="stable")[:, :2].T
    i = np.arange(len(s))
    truth = observed.argmin(1)
    called = estimated.argmin(1)

    def gap(delta):
        return delta[i, right] - delta[i, left]

    measured = gap(observed - s)
    predicted = gap(estimated - s)
    return {
        "hit": called == truth,
        "switch": truth != left,
        "called": called != left,
        "error": predicted - measured,
        "gap_delta": measured,
        "gap_prediction": predicted,
        "new_margin_error": margin(estimated) - margin(observed),
    }


def metrics(s, est, obs):
    r = rows(s, est, obs)
    changed = r["switch"]
    hit = r["hit"]
    non_tie = np.abs(r["gap_delta"]) > 1e-9
    agreed = r["gap_prediction"] * np.sign(r["gap_delta"]) > 1e-9
    return {
        "hits": int(hit.sum()),
        "called_switches": int(r["called"].sum()),
        "exact_switched_hits": int(np.sum(changed & hit)),
        "false_switches": int(np.sum(~changed & r["called"])),
        "delta_cosine": cosine(est - s, obs - s),
        "delta_relative_rms": float(rms(est - obs) / rms(obs - s))
        if rms(obs - s)
        else None,
        "gap_delta_mae": float(np.mean(np.abs(r["error"]))),
        "gap_delta_rmse": float(rms(r["error"])),
        "gap_direction_hits": int(np.sum(agreed & non_tie)),
        "resorted_margin_mae": float(np.mean(np.abs(r["new_margin_error"]))),
        "resorted_margin_rmse": float(rms(r["new_margin_error"])),
    }


def panel(
    s, pred, obs, groups=None, target="transport", controls=("scalar", "linear", "edge")
):
    """Predictions are centered score changes. Truth comes from full rescoring."""
    if not len(s):
        return {"n": 0}
    basic = rows(s, s, obs)
    out = {
        "n": len(s),
        "switches": int(basic["switch"].sum()),
        "nonzero_gap_changes": int(np.sum(np.abs(basic["gap_delta"]) > 1e-9)),
        "gap_delta_rms": float(rms(basic["gap_delta"])),
        "score_delta_rms": float(rms(obs - s)),
        "methods": {name: metrics(s, s + d, obs) for name, d in pred.items()},
    }
    if groups is None:
        return out
    base = rows(s, s + pred[target], obs)
    flip = base["switch"]
    out["paired_target"] = target
    out["target_winner_accuracy"] = interval(base["hit"], groups)
    out["target_on_switches"] = interval(base["hit"][flip], groups[flip])
    out["paired_gain"] = {}
    for name in controls:
        other = rows(s, s + pred[name], obs)
        gain = base["hit"].astype(float) - other["hit"]
        out["paired_gain"][name] = {
            "accuracy": interval(gain, groups),
            "on_switches": interval(gain[flip], groups[flip]),
            "reduction_in_gap_mae": interval(
                np.abs(other["error"]) - np.abs(base["error"]), groups
            ),
        }
    return out


def restricted(
    mask, s, pred, obs, keep=("transport", "scalar", "two_plus_scalar", "edge")
):
    p = {k: pred[k][mask] for k in keep}
    return panel(s[mask], p, obs[mask])


def alternating(z):
    """Per-row alternating energy and total variation about the four-turn mean."""
    alt = (z[:, 0] - z[:, 1] + z[:, 2] - z[:, 3]) / 4
    residual = z - z.mean(axis=1, keepdims=True)
    return (alt * alt).sum(1), (residual * residual).sum((1, 2)) / 4


def ratio(a, b):
    return float(a.sum() / b.sum()) if b.sum() else None


def spectrum(scores, patches, groups):
    """Test the twice-angle signature against the pixel orbit and a magnitude control."""

    def fraction(z, mask=slice(None)):
        a, b = alternating(z[mask])
        return ratio(a, b)

    def compare(z):
        a, b = alternating(z)
        if not b.sum():
            return None
        mean = a.sum() / b.sum()
        ci = interval((a - mean * b) / b.mean(), groups)["ci95"]
        return {
            "mean": float(mean),
            "ci95": [float(mean + t) for t in ci] if ci else None,
        }

    def sq(z):
        return ((z - z[:, :1]) ** 2).sum(-1)

    u = sq(patches)
    w = sq(scores)
    same = (u[:, 1] > 1e-12) & (u[:, 2] >= 0.95 * u[:, 1]) & (u[:, 2] <= 1.05 * u[:, 1])
    return {
        "score_alternating_fraction": compare(scores),
        "pixel_alternating_fraction": compare(patches),
        "cw_ccw_delta_cosine": cosine(
            scores[:, 1] - scores[:, 0], scores[:, 3] - scores[:, 0]
        ),
        "matched_displacements": {
            "n": int(same.sum()),
            "score_fraction": fraction(scores, same),
            "pixel_fraction": fraction(patches, same),
            "mean_square_half_over_quarter_scores": ratio(w[same, 2], w[same, 1]),
            "mean_square_half_over_quarter_pixels": ratio(u[same, 2], u[same, 1]),
        },
    }
