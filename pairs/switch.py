"""A single one-level uint8 edit with 45 different class transitions.

The background table is a constructive certificate. Search is optional.
Coordinates are zero-based. Label keys are (winner at higher T, winner at lower T).
"""

import itertools
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.optimize import linprog

from model import BETA, K, W, X, Y
from pairs.exact import F_ERR, SCALE, WEIGHTS, N, features_int, strict_margin
from pairs.handwriting import OUT, literal

TABLE = Path(__file__).with_name("backgrounds.json")
ORDER = np.argsort(BETA)


def tiles():
    p = np.zeros((2, 28, 28), np.uint8)
    for j, k, l in itertools.product(range(4), range(3), range(2)):
        y, x = 2 + 7 * j, 2 + 9 * k + 3 * l
        sign = (-1) ** (j + k + l)
        p[:, y + 1, x + 1] = 62
        p[:, y, x] = [16, 15] if sign > 0 else [15, 16]
        p[:, y + 2, x + 2] = p[::-1, y, x].copy()
    return p


def sites():
    # A Manhattan-distance-three code. The 35 singleton sites cannot
    # interact with one another or with any of the 24 triples.
    support = tiles()[0] > 0
    mask = ((X + 2 * Y) % 5 == 1) & (X >= 2) & (X <= 25) & (Y >= 2) & (Y <= 25)
    return mask & ~binary_dilation(support, iterations=2)


def make_pair(levels):
    images = tiles()
    assert len(levels) == 35 and all(
        isinstance(x, int) and 0 <= x <= 255 for x in levels
    )
    images[:, sites()] = levels
    return images


def design():
    """Recover backgrounds by a linear program in squared pixel values.

    Round the square roots and polish with one- and two-pixel moves.
    Different solver versions may return different successful witnesses.
    """
    S = -0.5 * (K[:, 1] + K[:, 3])[:, sites()]
    L = np.stack([literal(v) for v in tiles()])
    b = (L @ W.T).mean(0)
    t = (L[0, 53] - L[1, 53]) / 2
    n = S.shape[1]
    out = {}
    for i, j in itertools.combinations(ORDER, 2):
        other = [k for k in range(10) if k not in (i, j)]
        z = linprog(
            np.r_[np.zeros(n), -1],
            A_eq=[np.r_[S[i] - S[j], 0]],
            b_eq=[b[j] - b[i]],
            A_ub=np.c_[S[i] - S[other], np.ones(8)],
            b_ub=b[other] - b[i],
            bounds=(0, 255**2),
        )
        assert z.success
        r = linprog(
            np.ones(n),
            A_eq=[S[i] - S[j]],
            b_eq=[b[j] - b[i]],
            A_ub=S[i] - S[other],
            b_ub=b[other] - b[i] - min(z.x[-1] * 0.7, t * 15),
            bounds=(0, 255**2),
        )
        assert r.success
        p = np.rint(np.sqrt(r.x))

        def gaps(p, i=i, j=j):
            means = b + p**2 @ S.T
            gaps = []
            for sign, target in ((1, i), (-1, j)):
                val = means + sign * t * BETA
                g = val - val[..., target, None]
                g[..., target] = np.inf
                gaps.append(g.min(-1))
            return np.minimum(*gaps)

        limit = t * (BETA[j] - BETA[i])
        for _ in range(5):
            if gaps(p) > 0.8 * limit:
                break
            trial = (
                p[None, None, :]
                + np.eye(n)[:, None, :] * np.arange(-20, 21)[None, :, None]
            )
            trial = trial.reshape(-1, n).clip(0, 255)
            p = trial[gaps(trial).argmax()]
        if gaps(p) < 0.8 * limit:
            rows, cols = np.triu_indices(n, 1)
            s0, s1 = np.meshgrid(np.arange(-8, 9), np.arange(-8, 9))
            for _ in range(2):
                trial = (
                    p[None, None, :]
                    + np.eye(n)[rows, None, :] * s0.ravel()[None, :, None]
                    + np.eye(n)[cols, None, :] * s1.ravel()[None, :, None]
                )
                trial = trial.reshape(-1, n).clip(0, 255)
                p = trial[gaps(trial).argmax()]
                if gaps(p) > 0.8 * limit:
                    break
        assert gaps(p) > 0
        out[f"{i}{j}"] = p.astype(int).tolist()
    return out


def signed_change():
    a, b = tiles().astype(int)
    d = a - b
    assert np.max(abs(d)) == 1 and np.count_nonzero(d) == 48
    return d


def certify(table):
    assert set(table) == {f"{i}{j}" for i, j in itertools.combinations(ORDER, 2)}
    assert len(set(map(tuple, table.values()))) == 45
    d = signed_change()
    # Exact scale is 4*9072 throughout integer checks. The difference
    # image can be signed. The same error bounds hold for |pixel| <= 255.
    ds = WEIGHTS @ features_int(d)
    bend = F(max(ds) - min(ds), 4 * N * SCALE) + F(108 * F_ERR, 4 * SCALE)
    dt = 1984 * np.sin(41 * np.pi / 189) * np.sin(np.pi / 9) * np.sin(4 * np.pi / 7)
    records = {}
    for key, levels in table.items():
        i, j = map(int, key)
        pair = make_pair(levels)
        assert np.array_equal(pair[0].astype(int) - pair[1], d)
        for axis in (0, 1):
            assert np.array_equal(*np.sort(pair, axis=axis + 1))
        # Verify the analytic change in four times the pre-FFT field.
        products = np.stack(
            [4 * a.astype(float) * np.gradient(np.gradient(a)) for a in pair]
        )
        target = np.array([[0, 0], [-1, 1], [1, -1]])[:, :, None, None] * 62 * d
        assert np.array_equal(products[0] - products[1], target)
        for image, winner in zip(pair, [i, j]):
            strict_margin(image, winner)
            f = features_int(image)
            gap = f[53] - f[52]
            assert abs(gap) > 2 * F_ERR
            if winner == i:
                first = gap
            else:
                assert first * gap > 0
            scores = WEIGHTS @ f
            clearance = min(
                scores[k] - max(scores[i], scores[j])
                for k in range(10)
                if k not in (i, j)
            )
            assert F(clearance, N * SCALE) - F(108 * F_ERR, SCALE) > bend
        f = np.stack([literal(a) for a in pair])
        s = f @ W.T
        T = (f[:, 53] - f[:, 52]) / 2
        assert s.argmin(1).tolist() == [i, j]
        np.testing.assert_allclose(T[0] - T[1], dt, atol=1e-8, rtol=0)
        gaps = np.diff(np.sort(s, axis=1)[:, :2], axis=1).ravel()
        frac = min(gaps) / (0.5 * dt * (BETA[j] - BETA[i]))
        assert 0 < frac <= 1 + 1e-10
        records[key] = {
            "T": T.tolist(),
            "winner_gaps": gaps.tolist(),
            "fraction": frac,
            "leakage": float(abs(f[0, :52] - f[1, :52]).max()),
        }
    return {
        "order": ORDER.tolist(),
        "dT_raw": dt,
        "dT_unit": dt / 255**2,
        "min_fraction": min(z["fraction"] for z in records.values()),
        "min_gap": min(min(z["winner_gaps"]) for z in records.values()),
        "pairs": records,
    }


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    result = certify(json.loads(TABLE.read_text()))
    (OUT / "switches.json").write_text(json.dumps(result, indent=2) + "\n")
    print(len(result["pairs"]), "pairs verified. Minimum gap", result["min_gap"])


if __name__ == "__main__":
    main()
