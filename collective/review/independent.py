"""Standalone literal NumPy check using only development pixels and two published strings."""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
P = (
    b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P",
    b" u (:&hIWY!Wra./QZK1I-ffSx{3*}skoQS+&zwO0z&SsG}].b%Sv~",
)
C = [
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


def cnt(key):
    return np.array(
        [
            [((int(k) ** p + 2**63) % (2**64) - 2**63) / 2**63 for p in range(11, 21)]
            for k in key
        ]
    )


def literal(z):
    d = np.gradient
    return np.fft.irfftn(z * d(d(z))).T[:, :3].flat[:57]


def bar_pred(key, A=117, B=213):
    q = cnt(key)
    q = q[:, :9] - q[:, 9:]
    pred = np.zeros((len(C), 9))
    for k, ofs in enumerate(range(0, len(q), 6)):
        a, b, c, d, e, f = np.pad(
            q[ofs : ofs + 6], ((0, max(0, 6 + ofs - len(q))), (0, 0))
        )
        u, v = divmod(k, 3)
        psi = np.pi * u / 27
        # direct moments of the terms at the three positions
        l = -1j * A * B * np.sin(psi)
        p = -B * B - 1.5 * A * A * np.cos(psi)
        h = -A * A * np.cos(psi) * 0.5
        z = (4 * l * (a + b + c) + (2 * a - b - c) * p + (2 * d - e - f) * h) / np.sqrt(
            3
        )
        z -= 1j * ((c - b) * h + (f - e) * p)
        for t, (y, x) in enumerate(C):
            pred[t] += (z * np.exp(2j * np.pi * (u * x / 54 + v * y / 28))).real
    return pred / 255**2


def bar(A=117, B=213):
    F = []
    for y, x in C:
        z = np.zeros((28, 28))
        z[y, x - 1 : x + 2] = A, B, A
        F.append(literal(z))
    return np.stack(F) * 9072 / (255**2 * np.sqrt(3))


def compare():
    BOOK = cnt(bytes(range(32, 127)))
    D = np.load(ROOT / "data/mnist.npz")["x_train"][:40000]
    with_border = np.random.default_rng(304).integers(
        0, 256, (140, 28, 28), dtype=np.uint8
    )
    full = np.stack([literal(z) for z in with_border])
    print(
        "DC equality for arbitrary-border controls",
        np.abs(full[:, [1, 4]] - full[:, [2, 5]]).max(),
    )
    dev = np.stack([literal(z) for z in D])
    for k in P:
        print("key", k)

        def scores(f, key):
            return f[:, : len(key)] @ cnt(key)

        for A, B in [(117, 213), (1, 255), (72, 14)]:
            s = scores(bar(A, B), k)
            diff = (s[:, :9] - s[:, 9:]) - bar_pred(k, A, B)
            assert np.abs(diff).max() < 1e-12
            print("bar levels", A, B, "max error", np.abs(diff).max())
        twin = k[:1] + k[2:3] + k[1:2] + k[3:]
        after = lambda key, j: key[: j - 1] + b"@" + key[j:]
        winner = lambda key: scores(dev, key).argmin(1)
        assert not (winner(k) != winner(twin)).any()
        print(
            "slot2",
            *((winner(after(a, 2)) != winner(k)).sum() for a in [k, twin]),
            "between",
            (winner(after(k, 2)) != winner(after(twin, 2))).sum(),
            "slot23",
            (winner(k) != winner(after(k, 23))).sum(),
        )
        f = bar()
        target = scores(f, k).argmin(1)
        gaps = np.zeros((95, 95))
        for i in range(95):
            new = k[:22] + bytes([32 + i, 64]) + k[24:]
            ordered = scores(f, new)
            s = ordered[None, :, :] + f[:, 23, None] * BOOK[:, None, :]
            gap = s - np.take_along_axis(s, target[None, :, None], axis=2)
            gap[:, np.arange(len(f)), target] = np.inf
            gaps[i] = gap.min((1, 2))
        pos = k[22] - 32
        print("single", (gaps[pos] > 0).sum() - 1, (gaps[:, pos] > 0).sum() - 1)
        np.fill_diagonal(gaps, -np.inf)
        u, v = np.unravel_index(np.argmax(gaps), gaps.shape)
        pair = bytes([u + 32, v + 32])
        name = k[:22] + pair + k[24:]
        print(
            "unequal",
            (gaps > 0).sum(),
            pair,
            gaps.max(),
            (winner(k) != winner(name)).sum(),
        )


if __name__ == "__main__":
    compare()
