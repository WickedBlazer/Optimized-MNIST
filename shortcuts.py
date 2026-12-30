"""Development-only probes. Failures and sensitivity checks, outside the locked audit."""

import json

import numpy as np

from model import BETA, SINE, H, K, X, Y, derivatives, maps, mirror, score
from study import OUT, evaluate, rel


def flat_patch(a):
    # If h is constant and the patch is isolated, horizontal reflection
    # preserves the trace and negates sum I_x I_y. Both assumptions can fail.
    b, r, c = mirror(a, 7)
    inside = (
        (Y - r[:, None, None] >= 0)
        & (Y - r[:, None, None] < 7)
        & (X - c[:, None, None] >= 0)
        & (X - c[:, None, None] < 7)
    )
    py, px = derivatives(a * inside)
    flat = -4 * SINE[r + 3, c + 3] * (py * px).sum((1, 2))
    _, g, t = maps(a)
    _, g1, t1 = maps(b)
    diff = g1 - g
    full = ((diff[:, 1] + diff[:, 3] - 2 * diff[:, 2]) * H * SINE).sum((1, 2))
    return {"flat": flat, "expected": t1 - t, "spatial": full}


def pool(field, width):
    n = 28 // width
    coarse = field.reshape(-1, n, width, n, width).mean((2, 4))
    return coarse.repeat(width, 1).repeat(width, 2).reshape(field.shape)


def pooled(a):
    e, g, t = maps(a)
    s = score(e)
    out = {"original": s.argmin(1)}
    for w in (1, 2, 4, 7, 14, 28):
        q = (pool(H * SINE, w) * (g[:, 1] + g[:, 3] - 2 * g[:, 2])).sum((1, 2))
        out[f"T_only_{w}"] = (s + (q - t)[:, None] * BETA).argmin(1)
        out[f"all_{w}"] = score(g, pool(K, w)).argmin(1)
    return out


def main():
    with np.load("data/mnist.npz") as z:
        lab = z["y_train"][:40000]
        images = z["x_train"][:40000]
    i = np.flatnonzero(np.isin(lab, [3, 9]))[:2000]
    p = evaluate(images[i] / 255.0, flat_patch)
    coarse = evaluate(images[:6000] / 255.0, pooled)
    result = {
        "first_2000_dev_pair_relative_rms": {
            k: rel(p[k], p["expected"]) for k in ["flat", "spatial"]
        },
        "first_6000_dev_all_fidelity": {
            k: np.mean(v == coarse["original"]) for k, v in coarse.items()
        },
    }
    (OUT / "shortcuts.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
