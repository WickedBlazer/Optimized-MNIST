"""Symmetric edits of MNIST. Units here are [0,1] except where noted."""

import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import svd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, kron

from model import W, X, Y, fields
from seed import features

OUT = Path("results/pairs")
BASIS = fields(np.eye(54)).reshape(54, 4, -1)
D = csr_matrix(np.gradient(np.eye(28), axis=0))
DX, DY = kron(eye(28), D, format="csr"), kron(D, eye(28), format="csr")
OPS = (DX - DY, DY @ DY, DY @ DX, DX @ DX)
PROFILES = np.vstack(
    [np.eye(28)[Y.ravel()].T, np.eye(28)[X.ravel()].T, (X * Y / 784).ravel()]
)


def literal(m):
    return features(m)[:54] * 9072 / np.sqrt(3)


def gradient(m):
    """Product rule for the four quadratic terms, retaining one-sided edges."""
    x = m.ravel()
    return sum(
        BASIS[:, i] * (a @ x) + (a.T @ (BASIS[:, i] * x).T).T for i, a in enumerate(OPS)
    )


def basis(a):
    if a.shape[1] == 0:
        return np.zeros((0, 0))
    _, s, v = svd(a, full_matrices=False)
    return v[s > s[0] * 1e-11]


def maximize(c, rows, b):
    """Maximize c @ h on a symmetric box under homogeneous equalities."""
    if len(rows) == len(c):
        return np.zeros_like(c)
    # Normalize the variables so quarter-level budgets also have good scales.
    upper = b / b.max()
    r = linprog(
        -c,
        A_eq=rows,
        b_eq=np.zeros(len(rows)),
        bounds=np.stack([-upper, upper], 1),
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    if not r.success:
        raise RuntimeError(r.message)
    return b.max() * r.x


def constraints(m):
    active = (m.ravel() > 0) & (m.ravel() < 1)
    J = gradient(m)[:, active]
    shape = np.vstack([PROFILES, m.ravel()])[:, active]
    return active, (J[53] - J[52]) / 2, np.vstack([J[:52], shape]), shape


def response(a, b):
    diff = b - a
    return (
        float((diff[53] - diff[52]) / 2),
        float(abs(diff[:52]).max()),
        int((W @ a).argmin()),
        int((W @ b).argmin()),
    )


def examine(entry):
    idx, label, raw = entry
    m = raw / 255.0
    sel, c, A, S = constraints(m)
    R = basis(A)
    x = m.ravel()[sel]
    micro = np.full_like(x, 0.25 / 255)
    large = 0.99 * np.minimum.reduce([x, 1 - x, abs(x - 0.5), np.full_like(x, 0.15)])
    result = []
    for name, rows, box in [
        ("quarter", R, micro),
        ("large", R, large),
        ("control", basis(S), large),
    ]:
        h = np.zeros_like(m)
        h.ravel()[sel] = maximize(c, rows, box)
        u, v = m - h, m + h
        assert np.min([u, v]) >= 0 and np.max([u, v]) <= 1
        assert np.array_equal(u > 0.5, v > 0.5)
        err = float(abs(S @ h.ravel()[sel]).max())
        dt, leak, i, j = response(literal(u), literal(v))
        a, b = np.rint(np.array([u, v]) * 255)
        if name == "quarter":
            assert np.array_equal(a, raw) and np.array_equal(b, raw)
        dr, lr, ir, jr = response(literal(a / 255), literal(b / 255))
        result.append(
            {
                "index": idx,
                "label": int(label),
                "budget": name,
                "variables": len(c),
                "rank": len(rows),
                "change_T": dt,
                "leak": leak,
                "profile_residual": err,
                "minus": i,
                "plus": j,
                "rounded_T": dr,
                "rounded_leak": lr,
                "rounded_minus": ir,
                "rounded_plus": jr,
            }
        )
    return result


def summary(items):
    def tally(l, r):
        mat = np.zeros((10, 10), int)
        for row in items:
            mat[row[l], row[r]] += 1
        return {
            "flips": int(mat.sum() - mat.trace()),
            "nine_to_three": int(mat[9, 3]),
            "counts": mat.tolist(),
        }

    return {
        "n": len(items),
        "nonzero": sum(row["change_T"] > 1e-7 for row in items),
        "median_T_change": float(np.median([row["change_T"] for row in items])),
        "max_leak": max(row["leak"] for row in items),
        "max_profile_residual": max(row["profile_residual"] for row in items),
        "median_rounded_leak": float(np.median([row["rounded_leak"] for row in items])),
        "before": tally("minus", "plus"),
        "rounded": tally("rounded_minus", "rounded_plus"),
    }


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    with np.load("data/mnist.npz") as f:
        x, y = f["x_train"], f["y_train"]
    ids = np.flatnonzero(np.isin(y[40000:], [3, 9])) + 40000
    items = []
    with ProcessPoolExecutor(
        max_workers=int(os.environ.get("PAIR_WORKERS", "3"))
    ) as pool:
        entries = ((int(i), y[i], x[i]) for i in ids)
        for k, row in enumerate(pool.map(examine, entries, chunksize=10)):
            if k % 500 == 0:
                print(k, "/", len(ids), flush=True)
            items.extend(row)
    with (OUT / "edits.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=items[0].keys())
        writer.writeheader()
        writer.writerows(items)
    results = {
        b: summary([r for r in items if r["budget"] == b])
        for b in ("quarter", "large", "control")
    }
    (OUT / "handwriting.json").write_text(json.dumps(results, indent=2) + "\n")
    for b, r in results.items():
        print(
            b,
            r["nonzero"],
            r["before"]["flips"],
            r["before"]["nine_to_three"],
            r["max_leak"],
        )


if __name__ == "__main__":
    main()
