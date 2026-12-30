"""Recover class gaps from a single gap on training digits.

All logic in Decoder uses only the alphabet, layout and measured score gaps.
The two published strings supply simulated observations and ground truth.
"""

import json
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from scipy.linalg import qr

from collective.layout_fit.alphabet import (
    ALL,
    PLAIN,
    certify,
    certify_rank,
    coefficient,
    feature_rows,
    power,
)
from golf.features import features
from pairs.exact import SCALE, cosine
from seed import CRANMER, SHORT, weights
from seed import features as fft

N = 4096
RUNS = 64
RNG = 506375
NOISE = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
FRESH_RNG = 1071329
FRESH_RUNS = 128
FRESH_NOISE = [1e-6, 1e-5, 1e-4]
DEN = 2**63
HERE = Path(__file__).resolve().parent


def canonical(z):
    """Choose one representative of each exact global score-map equivalence."""
    x = z.copy()
    x[:, 1:3].sort(axis=1)
    x[:, 4:6].sort(axis=1)
    for j in range(3, 54, 6):
        group = x[:, j : j + 3]
        group[np.ptp(group, axis=1) == 0] = 32
    return x


def multiplicity(key, n):
    count = 1 if key[1] == key[2] else 2
    for j in range(3, 54, 6):
        if key[j] == key[j + 1] == key[j + 2]:
            count *= n
        elif j == 3 and key[4] != key[5]:
            count *= 2
    return count


def design(x):
    # Even DC has a duplicate. Odd DC also sums to zero. Each nonzero
    # odd triple sums to zero. These identities remove eleven columns.
    cols = [x[:, 0], x[:, 1], x[:, 3] / 2]
    for j in range(6, 54, 6):
        cols.extend(x[:, j : j + 5].T)
    cols.extend(x[:, 54:].T)
    return np.column_stack(cols)


def pack(w):
    """Substitute the zero-sum and duplication identities into a scalar readout."""
    pieces = [w[:, 0], w[:, 1] + w[:, 2], 2 * w[:, 3] - w[:, 4] - w[:, 5]]
    for k in range(6, 54, 6):
        pieces.extend((w[:, k : k + 3], w[:, k + 3 : k + 5] - w[:, k + 5, None]))
    return np.column_stack([*pieces, w[:, 54:]])


def nearest(sorted_values, query):
    hi = np.searchsorted(sorted_values, query).clip(1, len(sorted_values) - 1)
    lo = hi - 1
    return np.where(query - sorted_values[lo] <= sorted_values[hi] - query, lo, hi)


class Decoder:
    """Independent nearest letters or triples after a least-squares inversion."""

    def __init__(self, codes=PLAIN, j=1):
        def gap(b):
            return coefficient(b, j)

        order = sorted(codes, key=gap)
        self.chars = np.array(order, dtype=np.uint8)
        self.g = np.array([gap(b) / DEN for b in order])
        self.values = np.zeros(127)
        self.values[self.chars] = self.g
        pairs = sorted(
            combinations_with_replacement(codes, 2),
            key=lambda ab: gap(ab[0]) + gap(ab[1]),
        )
        self.pairs = np.array(pairs, dtype=np.uint8)
        self.sums = np.array([(gap(a) + gap(b)) / DEN for a, b in pairs])

    def decode(self, u):
        # u is one row of recovered real coefficients per noisy readout.
        d = u.shape[1] + 11
        pred = np.empty((len(u), d), dtype=np.uint8)
        rows = np.arange(len(u))
        pred[:, 0] = self.chars[nearest(self.g, u[:, 0])]
        pred[:, 1:3] = self.pairs[nearest(self.sums, u[:, 1])]
        delta = 2 * self.g[None, :] - u[:, 2, None]
        pair = nearest(self.sums, delta)
        first = np.abs(delta - self.sums[pair]).argmin(1)
        pred[:, 3] = self.chars[first]
        pred[:, 4:6] = self.pairs[pair[rows, first]]
        for k in range(8):
            a = 3 + 5 * k
            b = 6 + 6 * k
            pred[:, b : b + 3] = self.chars[nearest(self.g, u[:, a : a + 3])]
            # Try each third character. Conditional on that character the
            # other two nearest neighbors can be found independently.
            target = u[:, a + 3 : a + 5, None] + self.g[None, None, :]
            idx = nearest(self.g, target)
            last = ((target - self.g[idx]) ** 2).sum(1).argmin(1)
            pred[:, b + 3 : b + 5] = self.chars[idx[rows, :, last]]
            pred[:, b + 5] = self.chars[last]
        if d == 57:
            pred[:, 54:] = self.chars[nearest(self.g, u[:, 43:])]
        return canonical(pred)

    def staged(self, a, measured):
        """Round coarse slots first and subtract their fitted contributions."""
        # In order of increasing code density per axis, 93, sqrt(804265),
        # 4371 and 406411 choices. Every slot in a given block moves together.
        level = np.array([0, 2, 3] + [0, 0, 0, 1, 1] * 8 + [0] * (a.shape[1] - 43))
        residual = measured.copy()
        u = np.zeros((measured.shape[1], a.shape[1]))
        for stage in range(4):
            free = level >= stage
            lock = level == stage
            u[:, free] = (np.linalg.pinv(a[:, free]) @ residual).T
            key = self.decode(u)
            u[:, lock] = pack(self.values[key])[:, lock]
            residual -= a[:, lock] @ u[:, lock].T
        return key


def compare(a, obs, key):
    """A fresh, paired noise sample for both estimators of the 1-minus-0 gap."""
    truth = canonical(np.array([list(key)], dtype=np.uint8))
    dec = Decoder()
    z = np.random.default_rng(FRESH_RNG).normal(size=(len(obs), FRESH_RUNS))
    rms = np.sqrt(np.mean(obs**2))
    measured = np.column_stack(
        [
            obs,
            obs.astype(np.float32),
            obs.astype(np.float16),
            *[obs[:, None] + sigma * rms * z for sigma in FRESH_NOISE],
        ]
    )
    estimates = {
        "joint": dec.decode((np.linalg.pinv(a) @ measured).T),
        "staged": dec.staged(a, measured),
    }
    out = {}
    for name, got in estimates.items():
        wrong = (truth != got).sum(1)
        assert wrong[0] == 0
        restored = wrong[3:].reshape(len(FRESH_NOISE), FRESH_RUNS) == 0
        out[name] = {
            "wrong_slots_64_32_16": wrong[:3].tolist(),
            "exact_runs": restored.sum(1).tolist(),
        }
    return out


def recover(a, obs, key, j=1):
    truth = canonical(np.array([list(key)], dtype=np.uint8))
    rms = float(np.sqrt(np.mean(obs**2)))
    z = np.random.default_rng(RNG).normal(size=(len(obs), RUNS))
    pinv = np.linalg.pinv(a)
    dec = Decoder(j=j)

    def errors(measurements):
        got = dec.decode((pinv @ measurements).T)
        return (truth != got).sum(1)

    precision = np.column_stack([obs, obs.astype(np.float32), obs.astype(np.float16)])
    assert np.isfinite(precision).all()
    count = errors(precision)
    assert count[0] == 0
    result = []
    for sigma in NOISE:
        n = errors(obs[:, None] + sigma * rms * z)
        result.append(
            {
                "sigma": sigma,
                "exact_runs": int(np.sum(n == 0)),
                "median_wrong_slots": float(np.median(n)),
            }
        )
    return {
        "n": len(obs),
        "condition": float(np.linalg.cond(a)),
        "rms": rms,
        "wrong_slots_64_32_16": count.tolist(),
        "noise": result,
    }


def probe(images, f, key):
    d = len(key)
    f = f[:, :d]
    sc = f @ weights(key).T / float(DEN)
    obs = sc[:, 1] - sc[:, 0]
    a = design(f)
    piv = qr(a.T, pivoting=True, mode="economic")[2][: d - 11]
    rank = certify_rank(images[piv], d)
    assert all(v in PLAIN for v in key)
    return {
        "pivots": piv.tolist(),
        "certified_rank": rank,
        "first_rows_rank_float": int(np.linalg.matrix_rank(a[:rank])),
        "equivalent_strings": multiplicity(key, len(PLAIN)),
        "selected": recover(a[piv], obs[piv], key),
        "all": recover(a, obs, key),
        "raw_zero_selected": recover(a[piv], sc[piv, 0], key, j=0),
        "raw_zero_all": recover(a, sc[:, 0], key, j=0),
        "comparison_selected": compare(a[piv], obs[piv], key),
        "comparison_all": compare(a, obs, key),
    }


def certify_flip(image):
    """Integer lower bounds for both strict winners, allowing arbitrary borders."""
    # The scaled-cosine table has error <1. Each fourfold operator has
    # row l1 <=16 even at edges. The kernel error multipliers are 4,2,4,2.
    row = feature_rows(image[None], cosine())[0]
    bound = 2 * 57 * DEN * 192 * 784 * 255**2
    checks = []
    for symbol, winner in ((32, 0), (96, 6)):
        key = CRANMER[:41] + bytes([symbol]) + CRANMER[42:]
        s = [
            sum(int(x) * power(b, i) for x, b in zip(row, key, strict=True))
            for i in range(10)
        ]
        gap_num = min(s[i] - s[winner] for i in range(10) if i != winner)
        assert gap_num > bound
        checks.append(
            {
                "symbol": symbol,
                "winner": winner,
                "margin_floor": (gap_num - bound) / (DEN * SCALE * 4 * 9072),
            }
        )
    return checks


def boundary(images, labels):
    # Compare the single character substitution with the earlier phase change.
    f = features(images, length=57)
    base = f @ (weights(CRANMER).T / float(DEN))
    orig = base.argmin(1)
    assert CRANMER[41] == 32
    edits = {
        "space_to_backtick": f[:, 41, None]
        * ((weights(b"`").astype(float) - weights(b" ")).T / float(DEN)),
        "space_to_axis_two": (f[:, 40] - f[:, 41])[:, None]
        * (weights(b" ").T / float(DEN)),
    }
    rows = {"n": len(f), "witness": 3814, "certified_flip": certify_flip(images[3814])}
    for name, diff in edits.items():
        scores = base + diff
        got = scores.argmin(1)
        changed = got != orig
        if name == "space_to_backtick":
            assert not diff[:, 1:].any()
            assert orig[3814] == 0 and got[3814] == 6
        else:
            assert not diff[:, 2:].any()
        rows[name] = {
            "changed": int(changed.sum()),
            "fixed": int(np.sum(changed & (got == labels))),
            "broken": int(np.sum(changed & (orig == labels))),
            "witness_before": int(orig[3814]),
            "witness_after": int(got[3814]),
        }
    return rows


def run():
    with np.load("data/mnist.npz", allow_pickle=False) as data:
        images = data["x_train"][:50000]
        y = data["y_train"][:50000]
    f = np.stack([fft(i) for i in images[:N]])
    alt = feature_rows(images[:64], np.cos(2 * np.pi * np.arange(756) / 756)) / (
        4 * 9072
    )
    np.testing.assert_allclose(f[:64], alt, atol=1e-10, rtol=0)
    return {
        "counts": {str(len(c)): certify(c) for c in (PLAIN, ALL)},
        "train_range": [0, N],
        "runs": RUNS,
        "rng": RNG,
        "comparison": {"runs": FRESH_RUNS, "rng": FRESH_RNG, "sigma": FRESH_NOISE},
        "Cranmer": probe(images, f, CRANMER),
        "Solstice": probe(images, f, SHORT),
        "boundary": boundary(images, y),
    }


if __name__ == "__main__":
    result = run()
    (HERE / "probe.json").write_text(json.dumps(result, indent=2) + "\n")
