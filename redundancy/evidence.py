"""Witnesses and checks for the 52, 53, 54 feature triple. Training images only."""

import json
from itertools import combinations

import numpy as np

from golf.features import features
from redundancy.search import BOOK, HERE, PHASES, contexts
from seed import CRANMER, weights
from seed import features as literal

IDS = [8488, 9346]
RIVALS = [5, 7]
SCALE = 9072 / (255**2 * np.sqrt(3))
AXES = np.array([[1, 0], [-0.5, -np.sqrt(3) / 2], [-0.5, np.sqrt(3) / 2]])


def witness(images, labels):
    f = np.stack([literal(x) * SCALE for x in images])
    np.testing.assert_allclose(f, features(images, length=57), atol=1e-11, rtol=0)
    t = f[:, 51:54]
    _, base, y, _ = contexts(f, labels)
    w = weights(CRANMER[51:54]).T / float(2**63)
    rows = np.arange(len(y))
    scores = base + t @ w
    assert np.array_equal(scores.argmin(1), y)
    diff = base[rows, RIVALS] - base[rows, y]
    effect = t * (w[:, RIVALS] - w[:, y]).T
    count, best = [], []
    for i, j in combinations(range(3), 2):
        # Sweep all 95 squared actual pairs for each of the two images.
        s = (
            base[:, None, None, :]
            + t[:, i, None, None, None] * BOOK[None, :, None, :]
            + t[:, j, None, None, None] * BOOK[None, None, :, :]
        )
        valid = s.argmin(3) == y[:, None, None]
        assert not valid.all(0).any()
        count.append(valid.sum(axis=(1, 2)))
        best.append((s[rows, :, :, RIVALS] - s[rows, :, :, y]).max(axis=(1, 2)))
    return {
        "train_indices": IDS,
        "labels": y.tolist(),
        "rivals": RIVALS,
        "features": t.tolist(),
        "base_gaps": diff.tolist(),
        "contributions": effect.tolist(),
        "full_gaps": (diff + effect.sum(1)).tolist(),
        "kept": [[52, 53], [52, 54], [53, 54]],
        "valid_pairs": np.array(count).T.tolist(),
        "best_rival_gaps": np.array(best).T.tolist(),
    }


def impossible_by_mask(f, y, book=BOOK):
    """For each mask count original hits having a rival that always beats the truth."""
    x, base, _, _ = contexts(f, y)
    t = x @ PHASES.T
    correct = (f @ (weights(CRANMER).T / float(2**63))).argmin(1) == y
    rows = np.arange(len(y))
    gap = book[:, None, :] - book[:, :, None]
    lo, hi = gap.min(0)[y], gap.max(0)[y]
    additions = np.maximum(
        t[:, :, None] * lo[:, None, :], t[:, :, None] * hi[:, None, :]
    )
    impossible = []
    for i, j in combinations(range(3), 2):
        upper = base - base[rows, y, None] + additions[:, i] + additions[:, j]
        impossible.append(correct & (upper.min(1) < -1e-8))
    masks = np.array(impossible)
    return {
        "original_correct": int(correct.sum()),
        "forced_losses": masks.sum(1).tolist(),
        "any_mask": int(masks.any(0).sum()),
        "all_masks": int(masks.all(0).sum()),
    }


def check_optima(images, y, search):
    """Recount every leading key with the three phases as computed, without folding."""
    f = features(images, length=57)
    _, base, _, _ = contexts(f, y)
    for name, row in search["results"].items():
        for key in row.get("keys", []):
            slots = (
                [52, 53, 54]
                if name == "shared"
                else [int(s) for s in name.split("_")[1:]]
            )
            if len(slots) == 2 and len(key) == 3:
                slots.append(slots[0] * (-1 if name.startswith("minus") else 1))
            values = [np.sign(k) * f[:, abs(k) - 1] for k in slots]
            scores = base + np.stack(values, axis=1) @ (
                weights(key.encode()).T / float(2**63)
            )
            assert (scores.argmin(1) == y).sum() == row["correct"]
    return impossible_by_mask(f, y)


def run():
    with np.load("data/mnist.npz") as data:
        images, y = data["x_train"], data["y_train"]
    search = json.loads((HERE / "search.json").read_text())
    return {
        "witness": witness(images[IDS], y[IDS]),
        "population": check_optima(images, y, search),
    }


if __name__ == "__main__":
    result = run()
    (HERE / "evidence.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
