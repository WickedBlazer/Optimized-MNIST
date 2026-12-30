"""Independent certificate for the one-gap bar theorem. Run at repository root.

No imports from the studies. The only shared inputs are the published programs,
the positions, the fitted strings, and (optional) development images.
"""

import json
import sys
from itertools import combinations_with_replacement
from math import gcd, isqrt
from pathlib import Path

import numpy as np

PUBLISHED = {
    "Cranmer": b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P",
    "Solstice": b" u (:&hIWY!Wra./QZK1I-ffSx{3*}skoQS+&zwO0z&SsG}].b%Sv~",
}
CENTERS = [
    (2, 3),
    (16, 12),
    (19, 16),
    (6, 9),
    (10, 23),
    (2, 22),
    (24, 4),
    (6, 4),
    (15, 24),
    (11, 18),
    (19, 3),
    (20, 23),
    (11, 3),
    (25, 24),
    (8, 14),
    (2, 15),
    (5, 24),
    (25, 12),
    (14, 5),
]
L = range(32, 127)
A, B = 117, 213
R, S = 2 * B * B + 3 * A * A, A * A


def raw(x, i):
    return (x ** (11 + i) + 2**63) % 2**64 - 2**63


G = {x: raw(x, 1) - raw(x, 0) for x in L}


def det_design():
    """Replace cos and sin columns by their unscaled sum and difference."""
    p, z = 757, 2
    assert all(p % i for i in range(2, isqrt(p) + 1))
    assert pow(z, 756, p) == 1 and all(pow(z, 756 // q, p) != 1 for q in (2, 3, 7))
    rows = []
    for y, x in CENTERS:
        v = [1]
        for k in range(1, 10):
            t = x * 14 * (k // 3) + y * 27 * (k % 3)
            v.extend(
                [(pow(z, t, p) + pow(z, -t, p)) % p, (pow(z, t, p) - pow(z, -t, p)) % p]
            )
        rows.append(v)
    det = 1
    for i in range(19):
        pivot = next(j for j in range(i, 19) if rows[j][i] % p)
        if pivot != i:
            det = -det
        rows[i], rows[pivot] = rows[pivot], rows[i]
        a = rows[i][i]
        det = det * a % p
        for j in range(i + 1, 19):
            r = rows[j][i] * pow(a, -1, p) % p
            rows[j] = [(x - r * b) % p for x, b in zip(rows[j], rows[i])]
    assert det == 338
    return det


def triple(a, b, c):
    return 2 * G[a] - G[b] - G[c]


def block(k):
    a, b, c, d, e, f = k
    return triple(a, b, c), triple(d, e, f), G[f] - G[e], G[c] - G[b]


def primitive(v):
    d = gcd(*v)
    assert d > 0
    return [x // d for x in v], d


def positive_scales(v, offset, table, limit):
    w, d = primitive(v)
    candidates = [
        n
        for n in range(1, limit // max(map(abs, w)) + 1)
        if all(n * x - o in table for x, o in zip(w, offset, strict=True))
    ]
    assert candidates == [d]
    return d


def check(key, table, bins, M):
    """Each target supplies exact observations. Assert no alternative fits."""
    terms = [block(key[j : j + 6]) for j in range(0, 54, 6)]
    low = [R * x + S * y for x, y, _, _ in terms[:3]] + [
        R * d + S * h for _, _, d, h in terms[1:3]
    ]
    direction, _ = primitive(low)
    height = max(map(abs, direction))
    assert height > 2**66
    X, Y, _, _ = zip(*terms[3:], strict=True)
    m = positive_scales(X, [0] * 6, table, M)
    n = positive_scales(
        [3 * x + y for x, y in zip(X, Y, strict=True)], [3 * x for x in X], table, 4 * M
    )
    for j in range(18, len(key), 3):
        a, b, c = key[j : j + 3]
        t = triple(a, b, c)
        assert t and table[t] == (a, *sorted((b, c)))
    # R*X+S*Y equality is enough to fix both unordered triples at u=0.
    reduced = gcd(R, S)
    p, q = R // reduced, S // reduced
    for j, (x, y, d, h) in enumerate(terms[:3]):
        target = p * x + q * y
        xs = [
            a
            for a in bins[target * pow(p, -1, q) % q]
            if (target - p * a) // q in table
        ]
        assert xs == [x] and x and y
        if j:
            orient = [
                (b, c)
                for b in {d, -d}
                for c in {h, -h}
                if p * b + q * c == p * d + q * h
            ]
            assert orient == [(d, h)]
    return {
        "height": height,
        "gcd_X": m,
        "gcd_3X_plus_Y": n,
        "equivalent_strings": (1 + (key[1] != key[2])) * (1 + (key[4] != key[5])),
    }


def literal(z):
    d = np.gradient
    return np.fft.irfftn(z * d(d(z))).T[:, :3].flat[:57]


def bar_check(key):
    """Real FFT vs scalar spectral equation for the original observations."""
    a, b = A / 255, B / 255
    w = np.array([G[x] / 2**63 for x in key])
    pred = np.zeros(len(CENTERS))
    seen = []
    for t, (row, col) in enumerate(CENTERS):
        z = np.zeros((28, 28))
        z[row, col - 1 : col + 2] = A, B, A
        seen.append(literal(z)[: len(key)] @ w * 9072 / (255**2 * np.sqrt(3)))
        for k, j in enumerate(range(0, len(key), 6)):
            u, v = divmod(k, 3)
            p, q, r, l, m, n = np.pad(w[j : j + 6], (0, max(0, j + 6 - len(w))))
            psi = np.pi * u / 27
            s = a * a * np.cos(psi)
            x = (2 * b * b + 3 * s) * (2 * p - q - r) + s * (2 * l - m - n)
            y = (
                (2 * b * b + 3 * s) * (n - m)
                + s * (r - q)
                - 8 * a * b * np.sin(psi) * (p + q + r) / np.sqrt(3)
            )
            phi = 2 * np.pi * (u * col / 54 + v * row / 28)
            pred[t] -= x * np.cos(phi) / (2 * np.sqrt(3)) + y * np.sin(phi) / 2
    err = float(np.max(np.abs(pred - seen)))
    assert err < 1e-12
    return err


def verify():
    fits = json.loads(Path("collective/refit/keys.json").read_text())["fits"]
    keys = {
        **PUBLISHED,
        **{
            str(r["seed"]): r["key"].encode("ascii")
            for r in fits
            if r["book"] == "powers"
        },
    }
    assert len(keys) == 12 and len(set(G.values())) == 95
    assert len({G[a] - G[b] for a in L for b in L}) == 95 * 94 + 1
    table = {
        triple(a, b, c): (a, b, c)
        for a in L
        for b, c in combinations_with_replacement(L, 2)
    }
    assert len(table) == 95 * 95 * 96 // 2 - 95 + 1
    q = S // gcd(R, S)
    bins = [[] for _ in range(q)]
    for v in table:
        bins[v % q].append(v)
    max_val = max(map(abs, table))
    out = {"det_mod_757": det_design(), "cases": {}}
    for name, key in keys.items():
        result = check(key, table, bins, max_val)
        result["bar_error"] = bar_check(key)
        out["cases"][name] = result
    return out


def check_edits():
    with np.load("data/mnist.npz") as d:
        dev = np.stack([literal(x) for x in d["x_train"][:40000]])
    out = {}
    for name, key in PUBLISHED.items():

        def winner(k):
            w = np.array([[raw(x, i) / 2**63 for i in range(10)] for x in k])
            return (dev[:, : len(k)] @ w).argmin(1)

        twin = key[:1] + key[2:3] + key[1:2] + key[3:]
        obs = winner(key)
        assert not (obs != winner(twin)).any()
        a, b = [winner(v[:1] + b"@" + v[2:]) for v in (key, twin)]
        c = winner(key[:22] + b"@" + key[23:])
        out[name] = [
            int((x != y).sum()) for x, y in ((obs, a), (obs, b), (a, b), (obs, c))
        ]
    assert out == {
        "Cranmer": [5511, 9825, 12884, 7850],
        "Solstice": [7728, 46, 7684, 8747],
    }
    return out


if __name__ == "__main__":
    answer = verify()
    if "--digits" in sys.argv:
        answer["edits"] = check_edits()
    print(json.dumps(answer, indent=2))
