"""A single letter gives a worst-case measurement ambiguity with a real winner change."""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from collective.data import mnist
from collective.latent.inverse.bar import CENTERS, observe
from collective.latent.witness import score_num
from pairs.exact import F_ERR, SCALE, N, features_int
from seed import CRANMER, SHORT, weights

HERE = Path(__file__).parent


def witness(key, j, row):
    assert key[j] == 32
    other = key[:j] + bytes([96]) + key[j + 1 :]
    delta = weights(key)[:, j].astype(object) - weights(other)[:, j].astype(object)
    assert delta.tolist() == [3 * (N // 128)] + [0] * 9
    largest = 0
    for y, x in CENTERS:
        image = np.zeros((28, 28), dtype=object)
        image[y, x - 1 : x + 2] = [117, 213, 117]
        largest = max(largest, abs(features_int(image)[j]))
    # 2 * radius = sup gap difference = 3/128 * |F|/(4*255^2*sqrt(3)).
    # Bound sqrt(3) by consecutive rational endpoints and round outwards.
    assert 173205080**2 < 3 * 10**16 < 173205081**2
    den = 2 * 128 * 4 * 255**2 * SCALE
    lower = Fraction(3 * (largest - F_ERR) * 10**8, 173205081 * den)
    upper = Fraction(3 * (largest + F_ERR) * 10**8, 173205080 * den)
    lo = int(lower * 10**9)
    hi = int(upper * 10**9) + 1
    empirical = np.max(np.abs(observe(key) - observe(other))) / 2
    assert lo * 1e-9 < empirical < hi * 1e-9
    raw = mnist(row, row + 1)[0][0].astype(object)
    f = features_int(raw)
    base = score_num(raw) if key == CRANMER else weights(key).astype(object) @ f
    new = base - delta * f[j]
    winners = []
    for values in [base, new]:
        z = sorted(values)
        assert z[1] - z[0] > 2 * (58 * F_ERR + 480) * N
        winners.append(int(values.argmin()))
    assert winners[0] != winners[1]
    return {
        "slot": j + 1,
        "replacement_ascii": 96,
        "half_distance_bounds_times_1e9": [lo, hi],
        "training_row": row,
        "winners": winners,
    }


if __name__ == "__main__":
    results = {
        "Solstice": witness(SHORT, 2, 1121),
        "Cranmer": witness(CRANMER, 41, 3814),
    }
    print(results)
    (HERE / "limits.json").write_text(json.dumps(results, indent=2) + "\n")
