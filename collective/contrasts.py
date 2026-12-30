"""What a feature reveals, which scores it moves and where winners go.

The published keys minimize their ten scores. All comparisons are between
label pairs, except for switches, which are between model predictions.
"""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from collective.margins import POWER, ids
from seed import CRANMER, SHORT

HERE = Path(__file__).parent
PAIRS = list(combinations(range(10), 2))


def probes(t, y):
    """Return sign-free pair-ranking accuracy with average ranks on ties."""
    ranks = {}
    for i, j in PAIRS:
        a = (y == i) | (y == j)
        p = y[a] == i
        n = int(p.sum())
        u = rankdata(t[a])[p].sum() - 0.5 * n * (n + 1)
        auc = u / (n * (len(p) - n))
        ranks[str(i) + str(j)] = float(max(auc, 1 - auc))
    return ranks


def response(s, beta, delta, y, measured):
    """Given all baseline scores, compute the first crossing and final winner.

    Only 'measured' uses the intervened features. Compare against slopes alone,
    the original runner-up, and the first class that passes the old winner.
    """
    rows = np.arange(len(y))
    order = np.argsort(s, axis=1, kind="stable")
    p, runner = order[:, :2].T
    g = s - s[rows, p, None]
    gain = (beta[p, None] - beta) * delta[:, None]
    updated = g - gain
    first = np.divide(g, gain, out=np.full_like(g, np.inf), where=gain > 0)
    first_rival = first.argmin(1)
    enter = np.where(first[rows, first_rival] < 1, first_rival, p)
    via_runner = np.where(updated[rows, runner] < 0, runner, p)
    motion = gain.argmax(1)
    end = updated.argmin(1)
    after = measured.argmin(1)
    np.testing.assert_array_equal(end, after)
    final_gap = np.diff(np.sort(measured, axis=1)[:, :2], axis=1).ravel()
    np.testing.assert_allclose(
        np.diff(np.sort(updated, axis=1)[:, :2], axis=1).ravel(), final_gap, atol=2e-10
    )
    switches = p != after
    moves = np.bincount(10 * p[switches] + after[switches], minlength=100).reshape(
        10, 10
    )
    k = int(moves.argmax())
    # A single runner-up approximation can also miss changes in second place.
    return {
        "changed": int(switches.sum()),
        "before_correct": int((p == y).sum()),
        "after_correct": int((after == y).sum()),
        "common_move": f"{k:02d}" if moves.max() else None,
        "common_count": int(moves.max()),
        "only_motion_gets_destination": int((switches & (motion == after)).sum()),
        "runner_gets_destination": int((switches & (via_runner == after)).sum()),
        "first_gets_destination": int((switches & (enter == after)).sum()),
        "first_misses_event": int(((enter != p) != switches).sum()),
        "runner_misses_event": int(((via_runner != p) != switches).sum()),
        "runner_gap_mae": float(
            np.abs(np.abs(updated[rows, runner]) - final_gap).mean()
        ),
        "stay_gap_mae": float(np.abs(g[rows, runner] - final_gap).mean()),
        "gap_change_rms": float(np.sqrt(np.mean((g[rows, runner] - final_gap) ** 2))),
        "moves": {f"{a:02d}": int(c) for a, c in enumerate(moves.ravel()) if c},
    }


def same_digit(y, rng):
    ids = np.empty(len(y), int)
    for digit in range(10):
        g = np.flatnonzero(y == digit)
        ids[g] = rng.permutation(g)
    return ids


def describe(f, y, code, seed=8771):
    w = POWER[ids(code)]
    f = f[:, : len(w)]
    scores = f @ w
    rng = np.random.default_rng(seed)
    same = same_digit(y, rng)
    any_digit = rng.permutation(len(y))
    rows = []
    for j in range(10, 54, 6):
        # Features 11-12 through 53-54, plus the surviving common coordinate for ff and xx.
        for shared in (False, True):
            if shared and code[j] != code[j + 1]:
                continue
            if shared:
                direction = np.array([-2.0, 1.0, 1.0])
                coord = (f[:, j] + f[:, j + 1]) / 2
            else:
                direction = np.array([0.0, -1.0, 1.0])
                coord = (f[:, j + 1] - f[:, j]) / 2
            sl = slice(j - 1, j + 2)
            beta = direction @ w[sl]
            auc = probes(coord, y)
            spread = np.ptp(beta)
            pair = (
                "".join(map(str, sorted((beta.argmin(), beta.argmax()))))
                if spread > 0
                else None
            )
            slopes = {str(i) + str(k): float(abs(beta[i] - beta[k])) for i, k in PAIRS}
            details = {}
            replacements = {
                "remove": 0,
                "half": 0.5 * coord,
                "reverse": -coord,
                "within_digit": coord[same],
                "any_digit": coord[any_digit],
            }
            for name, replacement in replacements.items():
                delta = replacement - coord
                # Independent direct reevaluation in the original 54 or 57 inputs.
                copy = f.copy()
                copy[:, sl] += delta[:, None] * direction
                measured = copy @ w
                details[name] = response(scores, beta, delta, y, measured)
                if spread == 0:
                    assert details[name]["changed"] == 0
                if not shared and name == "reverse":
                    np.testing.assert_allclose(
                        copy[:, j : j + 2], f[:, [j + 1, j]], atol=1e-12
                    )
            top = max(auc, key=auc.get)
            rows.append(
                {
                    "positions": [j + 1, j + 2],
                    "component": "shared" if shared else "contrast",
                    "letters": code[j : j + 2].decode(),
                    "auc": auc,
                    "best_pair": top,
                    "best_auc": auc[top],
                    "beta": beta.tolist(),
                    "gap_slopes": slopes,
                    "steepest_pair": pair,
                    "steepest_slope": float(spread),
                    "interventions": details,
                }
            )
    return rows


def summary(data):
    for row in data:
        p = row["steepest_pair"]
        r = row["interventions"]["remove"]
        m = r["moves"]
        print(
            row["letters"],
            row["component"],
            row["best_pair"],
            round(row["best_auc"], 5),
            p,
            round(row["steepest_slope"], 4),
            r["common_move"],
            r["common_count"],
            r["changed"],
            0 if p is None else m.get(p, 0) + m.get(p[::-1], 0),
            [r[n + "_gets_destination"] for n in ("only_motion", "runner", "first")],
            flush=True,
        )


def run(f, y):
    return {
        "n": len(y),
        "solstice": describe(f, y, SHORT),
        "cranmer": describe(f, y, CRANMER),
    }


if __name__ == "__main__":
    from collective.data import mnist
    from golf.features import features

    x, y = mnist(40000, 60000)
    result = run(features(x, length=57), y)
    summary(result["solstice"])
    (HERE / "replication.json").write_text(json.dumps(result, indent=1) + "\n")
