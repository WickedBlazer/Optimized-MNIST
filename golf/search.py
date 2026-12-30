"""Replay the final local searches using only the 60,000 training images.

This is a condensed, deterministic replay of selected neighborhoods. It
does not repeat the stochastic searches that led to the three sets of edits.
The printable keys are from earlier classifiers, not random initializations.
"""

import json
from itertools import product
from pathlib import Path

import numpy as np

from golf.entries import AJAN, SHORT, sources
from golf.features import features, key
from seed import weights


def grid(x, y, base, positions, candidates):
    """Only recompute score contributions affected by each possible substitution."""
    positions = np.array(positions)
    w = weights(base) / float(2**63)
    w[:, positions] = 0
    constant = x @ w.T
    variable = x[:, positions]
    hits = []
    for row in candidates:
        score = constant + variable @ (weights(bytes(row)).T / float(2**63))
        correct = score.argmin(1) == y
        hits.append((int(correct.sum()), row))
    count, row = max(hits, key=lambda t: t[0])
    new = bytearray(base)
    for j, c in zip(positions, row, strict=True):
        new[j] = c
    return {"training_hits": count, "searched": len(hits), "key": new.decode("ascii")}


def replay():
    with np.load("data/mnist.npz") as d:
        images, y = d["x_train"], d["y_train"]
    plain = features(images)
    # The previous entry discards features 1 through 5. Keep the paired
    # symbols equal and examine all one-character printable replacements.
    prior = key(
        (Path(__file__).parents[1] / "reduction/entries/bytes146.py").read_bytes()
    )
    letters = (i for i in range(32, 127) if i not in (34, 92))
    pair = grid(plain[:, 5:], y, prior, [17, 18], ((a, a) for a in letters))
    triple = grid(
        plain,
        y,
        SHORT,
        [0, 2, 4, 21, 41, 51],
        product(b" @`", b" @`", b":L1", b"-OWI0", b"zs", b"S=}"),
    )
    # Replay using one-decimal source literals, without
    # using the cubic interpolation from the exploratory fine grid.
    sweep = {}
    for digit in [10, 9, 8, 7, 6, 5]:
        power = digit / 10
        x = plain if digit == 10 else features(images, power)
        sweep[str(power)] = {
            "solstice": int(((x @ weights(SHORT).T).argmin(1) == y).sum()),
            "ajanraj": int(((x @ weights(AJAN).T).argmin(1) == y).sum()),
        }
    return {"pair146": pair, "triple147": triple, "gamma": sweep}


if __name__ == "__main__":
    run = replay()
    print(json.dumps(run, indent=2), flush=True)
    for name in ("pair146", "triple147"):
        assert run[name]["key"].encode("ascii") == key(sources()[name])
    assert max(run["gamma"], key=lambda k: run["gamma"][k]["ajanraj"]) == "0.8"
