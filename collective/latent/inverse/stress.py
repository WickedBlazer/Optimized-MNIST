"""Test the boundaries of the symmetric-bar and full-margin assumptions."""

import json
from pathlib import Path

import numpy as np

from golf.features import features
from pairs.exact import F_ERR, SCALE, N, features_int
from seed import CRANMER, PRINTABLE, SHORT, weights

from ..witness import score_num
from .bar import CENTERS, observe
from .study import trial

HERE = Path(__file__).parent


def only_winners(key):
    """Certify all 95^2 replacements of positions 23 and 24, labels only."""
    assert key in (CRANMER, SHORT)
    table = weights(PRINTABLE).T.astype(object)
    w = weights(key).astype(object)
    budget = 2 * len(key) * F_ERR * N
    gap = None
    for y, x in CENTERS:
        image = np.zeros((28, 28), dtype=object)
        image[y, x - 1 : x + 2] = [117, 213, 117]
        f = features_int(image)
        base = score_num(image) if key == CRANMER else w @ f
        winner = base.argmin()
        rivals = np.arange(10) != winner

        def change(i, f=f, rivals=rivals, winner=winner):
            a = (table - w[:, i]) * f[i]
            return a[:, rivals] - a[:, winner, None]

        g = (base[rivals] - base[winner] + change(22)[:, None, :] + change(23)).min(
            axis=2
        )
        gap = g if gap is None else np.minimum(gap, g)
    # Every contender can be classified by the sign. The top two unequal pairs
    # are far enough apart to certify which one maximizes the worst margin.
    assert np.min(abs(gap)) > budget
    i = key[22] - 32
    assert i == key[23] - 32 and gap[i, i] > budget
    same = gap > 0
    singles = same[i].sum() + same[:, i].sum() - 2
    assert not singles
    unequal = np.where(~np.eye(95, dtype=bool), gap, -(10**100))
    first, second = sorted(unequal.ravel(), reverse=True)[:2]
    assert first > budget and first - second > 2 * budget
    a, b = np.unravel_index(unequal.argmax(), unequal.shape)
    pair = bytes([a + 32, b + 32])
    units = N * SCALE * 4 * 255**2 * np.sqrt(3)
    return key[:22] + pair + key[24:], {
        "single_changes_preserving_all_winners": int(singles),
        "unequal_pairs_preserving_all_winners": int((unequal > 0).sum()),
        "strongest_unequal_pair": pair.decode("ascii"),
        "original_min_gap": gap[i, i] / units,
        "replacement_min_gap": first / units,
    }


def run():
    report = {}
    reference = json.loads((HERE / "certificate.json").read_text())["keys"]
    with np.load("data/mnist.npz") as data:
        f = features(data["x_train"][:40000], length=57)

    def winners(key):
        return (f[:, : len(key)] @ (weights(key).T / float(2**63))).argmin(1)

    for name, key in [("Cranmer", CRANMER), ("Solstice", SHORT)]:
        rival, labels = only_winners(key)
        labels["new_training_winners"] = int((winners(key) != winners(rival)).sum())
        row = {"only_winners": labels}
        print(name, labels, flush=True)
        blocks = reference[name]["blocks"]
        # Keep the decoder and all tolerances unchanged.
        row["asymmetric_endpoints"] = {
            str(d): trial(len(key), observe(key, asymmetry=d), blocks)[0]
            for d in [1, 4, 16, 32]
        }
        row["rounded_to_0.001_by_endpoint"] = {
            str(a): trial(len(key), np.round(observe(key, a=a), 3), blocks)[0]
            for a in [10, 30, 60, 90, 117]
        }
        report[name] = row
        print(name, row, flush=True)
    return report


if __name__ == "__main__":
    (HERE / "stress.json").write_text(json.dumps(run(), indent=2) + "\n")
