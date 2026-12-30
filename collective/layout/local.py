"""Does the three-hit training exception at 40–42 transfer?

Run with no flags to record development diagnostics, then --audit to read
additional images and compare the eight already selected replacements.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from collective.data import extra, mnist
from collective.margins import POWER, Decoder, Moments, ids, unit
from collective.uncertainty import interval
from golf.features import features
from seed import CRANMER

HERE = Path(__file__).parent
ORIGINAL = POWER[ids(CRANMER)]
SWEEP = HERE.parents[1] / "redundancy/sweep.json"


def variants():
    for start, r in json.loads(SWEEP.read_text()).items():
        j = int(start) - 1
        assert CRANMER[j : j + 3].decode("ascii") == r["original"]
        maps = []
        for q in r["repeat"]["winners"]:
            for key in q["keys"]:
                w = ORIGINAL.copy()
                w[j : j + 3] = 0
                for v, k in zip(POWER[ids(key)], q["slots"], strict=True):
                    w[j + abs(k) - 1] += np.sign(k) * v
                maps.append(w)
        for z in maps[1:]:
            np.testing.assert_allclose(z, maps[0], atol=1e-15, rtol=0)
        yield start, maps[0], r


def changes(x, y, u, v, groups):
    one, two = u.argmin(1), v.argmin(1)
    diff = (one == y).astype(int) - (two == y)
    delta = v - u
    centered = delta - delta.mean(1, keepdims=True)
    moves = np.bincount((10 * one + two)[one != two], minlength=100)
    return {
        "n": len(x),
        "switched": int(moves.sum()),
        "fixed_by_repeat": int((diff < 0).sum()),
        "broken_by_repeat": int((diff > 0).sum()),
        "net": int(diff.sum()),
        "interval": interval(diff, groups),
        "moves": {f"{i:02d}": int(n) for i, n in enumerate(moves) if n},
        "centered_mse": float((centered**2).sum(1).mean()),
    }


def development():
    raw, y = mnist(0, 60000)
    x = unit(features(raw, length=57))
    u = x @ ORIGINAL
    decoder = Decoder(Moments.fit(x[:40000], y[:40000]), POWER)
    loss = decoder.loss(ORIGINAL)
    out = {}
    for start, w, r in variants():
        v = x @ w
        row = changes(x, y, u, v, None)
        assert row["net"] == r["advantage"]
        assert (v.argmin(1) == y).sum() == r["repeat"]["correct"]
        row["normal_delta"] = float(decoder.loss(w) - loss)
        if start == "22":
            np.testing.assert_allclose(u, v, atol=1e-12)
            row["normal_delta"] = row["centered_mse"] = 0.0
        if start == "40":
            # Only the space moves from phase 3 to phase 2.
            np.testing.assert_allclose(
                v - u, (x[:, 40] - x[:, 41])[:, None] * POWER[0], atol=1e-12
            )
        out[start] = row
    return out


def audit():
    base = json.loads((HERE / "local_train.json").read_text())
    raw, y, writers = extra()
    x = unit(features(raw, length=57))
    u = x @ ORIGINAL
    out = {}
    for start, w, r in variants():
        out[start] = changes(x, y, u, x @ w, writers)
        if start == "22":
            assert out[start]["switched"] == 0
    rankings = {}
    for metric in ("net", "switched", "normal_delta", "centered_mse"):
        rankings[metric] = {}
        for scope, keys in [
            ("all", list(out)),
            ("six", [k for k in out if k not in {"22", "40"}]),
        ]:
            a = [base[k][metric] for k in keys]
            rankings[metric][scope] = {
                m: float(spearmanr(a, [out[k][m] for k in keys]).statistic)
                for m in ("net", "switched")
            }
    return {"edits": out, "spearman": rankings}


def report():
    t = json.loads((HERE / "local_train.json").read_text())
    ext = json.loads((HERE / "local_qmnist.json").read_text())
    p = [
        "# The three-hit reversal on a second sample\n",
        (
            "Follow-up to [the original eight comparisons](../../redundancy/README.md) and [issue 2](https://github.com/WickedBlazer/Optimized-MNIST/issues/2). "
            "Each row replaces just one group of the original Cranmer string by the best repeated-axis fit from that earlier search. "
            "All other weights stay fixed. The local fits used all 60,000 training rows and allowed signs. The [joint search](RESULTS.md) uses a different budget and layout set.\n"
        ),
        (
            "Positive net means more correct predictions with the **original**. Fixes and new errors refer to switching to the repeated layout. "
            "Changes can also be wrong-to-wrong. The range is a paired writer-cluster t interval for net accuracy in percentage points on the additional 50,000 images.\n"
        ),
        "| Slots | Training net | Extra changes | Fixes | New errors | Extra net | Extra net (points) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, z in ext["edits"].items():
        ci = z["interval"]
        p.append(
            f"| {k}–{int(k) + 2} | {t[k]['net']:+} | {z['switched']} | {z['fixed_by_repeat']} | {z['broken_by_repeat']} | {z['net']:+} | {100 * ci['mean']:+.3f} [{100 * ci['ci'][0]:+.3f}, {100 * ci['ci'][1]:+.3f}] |"
        )
    p.extend(
        [
            "",
            (
                "At slots 22–24, Wxx is exactly equivalent to applying W minus x to the first phase alone. At 40–42 we move a space from phase 3 to 2. "
                "The entire change on a unit row is $(f_{41}-f_{42})w(32)$. Only digits 0 and 1 have nonzero entries in this vector. "
                "A switch between any two other digits is impossible. A near-zero effect on the original training set does not establish a reliable preference.\n"
            ),
            "## Can a small distortion predict the sign?\n",
            "Spearman correlations with external net counts and switch counts. The last two columns omit the algebraic tie and the known exceptional block.\n",
            "| Statistic recorded on training data | Net, 8 | Changes, 8 | Net, 6 | Changes, 6 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for m, title in [
        ("net", "Net hits"),
        ("switched", "Winner changes"),
        ("normal_delta", "Change in expected rival count"),
        ("centered_mse", "Centered squared score change"),
    ]:
        row = ext["spearman"][m]
        p.append(
            f"| {title} | "
            + " | ".join(
                f"{row[g][k]:.3f}" for g in ["all", "six"] for k in ["net", "switched"]
            )
            + " |"
        )
    p.extend(
        [
            "",
            "The existing train results were known when this check was designed. The [diagnostics](local_train.json) and [comparison rule](LOCAL_PLAN.md) were frozen before opening the external sample. The Gaussian statistic uses the first 40,000 training images and the other statistics use all 60,000. These eight overlapping alternatives were chosen by optimizing precisely those training examples. A correlation across them is descriptive. [Every transition](local_qmnist.json) is included.\n",
        ]
    )
    (HERE / "LOCAL.md").write_text("\n".join(p))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    path = HERE / ("local_qmnist.json" if args.audit else "local_train.json")
    path.write_text(
        json.dumps(audit() if args.audit else development(), indent=2, allow_nan=False)
        + "\n"
    )
    if args.audit:
        report()
