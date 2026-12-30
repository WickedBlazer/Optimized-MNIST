"""Certify stability or exhibit an isolated edit on the complete 3/9 audit.

All bounds use raw intensities, at most 1/4 gray level per endpoint.
Most images are stable even without equality constraints. The hard cases
use a dual bound. Classifier output here means the ideal real transform.
"""

import json
from fractions import Fraction as F

import numpy as np
from scipy.sparse import csr_matrix

from pairs.exact import J_ERR, SCALE, WEIGHTS, N, kernel, strict_margin
from pairs.handwriting import OPS, OUT
from pairs.radius import L, constraints, generate

# Sparse, symmetric score matrices, scaled by GRID and rounded.
GRID = 10**8


def stencil_entries():
    A = []
    for op in OPS:
        q = (4 * op).toarray()
        assert np.array_equal(q, q.astype(int)) and np.max(abs(q).sum(1)) <= 16
        A.append(q.astype(np.int64))
    A = np.stack(A)
    nz = np.any(A != 0, axis=0)
    i, j = np.where(nz | nz.T)
    return i, j, A[:, i, j], A[:, j, i]


def matrices():
    # L maps raw pixels to scores on the 4*9072 scale. Each directed
    # entry has error <= 54*256/SCALE. Symmetrizing cannot increase it.
    i, j, f, b = stencil_entries()
    C = [WEIGHTS @ v.reshape(54, -1) for v in kernel()]
    assert 54 * 256 * GRID * 2 < SCALE
    den = 2 * N * SCALE
    out = []
    for k in range(10):
        a = sum(
            v[k, i] * r.astype(object) + v[k, j] * s.astype(object)
            for v, r, s in zip(C, f, b)
        )
        value = (a * GRID + den // 2) // den
        assert max(abs(value)) < 10**11
        M = csr_matrix((value.astype(np.int64), (i, j)), shape=(784, 784))
        assert not (M - M.T).nnz
        out.append(M)
    # Each nonzero-site coefficient has error below 1/GRID, including
    # coefficients rounded to zero. Dot product and difference bounds.
    bound = max(int(abs(m).sum(1).max()) for m in out)
    assert 2 * bound * 784 * 255**2 < 2**62
    return out, len(i)


def hard_bound(m, p, k, gap, quadratic, uncertainty, profiles=True):
    # A projected linear coefficient can be arbitrarily chosen:
    # B h=0 makes c.h=(c-lambda B).h. Use least squares for a small residual.
    mask = (m > 0) & (m < 255)
    # Unlike the selected switch witnesses, some candidates touch a
    # boundary. Use the full one-sided stencil here. No rank assertion.
    J = np.zeros((54, 784), dtype=object)
    for op, C in zip(OPS, kernel()):
        a = (4 * op).astype(np.int64)
        C = C.reshape(54, 784)
        J += C * (a @ m.ravel()).astype(object)
        i, j = a.nonzero()
        # For the transpose product collect each shifted diagonal separately.
        for offset in np.unique(i - j):
            ii = i[(i - j) == offset]
            jj = ii - offset
            weight = np.asarray(a[ii, jj]).ravel() * m.ravel()[ii]
            J[:, jj] += C[:, ii] * weight.astype(object)
    J = J[:, mask.ravel()]
    y, x = np.nonzero(mask)
    rows = np.vstack(
        [np.unique(y)[:, None] == y, np.unique(x)[:, None] == x, x * y, m[mask]]
    ).astype(object)
    B = np.vstack([J[:52], rows * SCALE]) if profiles else J[:52]
    jerr = 8 * J_ERR  # one-sided first-difference row and column norms <=4

    c = (WEIGHTS[k] - WEIGHTS[p]) @ J
    w = np.linalg.lstsq(
        np.array(B.T / SCALE, float), np.array(c / (SCALE * N), float), rcond=1e-11
    )[0]
    u = np.array([round(float(x) * L) for x in w], object)
    resid = F(sum(abs(c * L - u @ B * N)), SCALE * N * L)
    resid += F(int(mask.sum()) * jerr, SCALE) * (108 + F(sum(abs(u)), L))
    return F(gap, GRID) - resid / 4 - F(quadratic, 16 * GRID) - uncertainty


def check_switch(m, p, k, profiles=True):
    mask = (m > 0) & (m < 255)
    B, J = constraints(m, mask)
    if not profiles:
        B = B[:41]
    c = (WEIGHTS[k] - WEIGHTS[p]) @ J
    h, P, _ = generate(B, c)
    # Use more of the quarter-level allowance than the development probe.
    h = np.array([round(F(int(v) * 2499, 2366)) for v in h], object)
    res = F(max(abs(B @ h)) + J_ERR * sum(abs(h)), L * SCALE)
    norm = F(max(abs(P).sum(1)), L)
    err = F(
        max(abs(B @ P - np.eye(len(B), dtype=int).astype(object) * (SCALE * L)).sum(1)),
        L * SCALE,
    )
    err += F(int(mask.sum()) * J_ERR, SCALE) * norm
    assert err < 1
    correction = res * norm / (1 - err)
    assert F(max(abs(h)), L) + correction < F(1, 4)
    u = np.zeros((28, 28), object)
    u[mask] = h
    lower = min(
        strict_margin(m.astype(object) * L + sign * u, w, L)
        for sign, w in [(-1, k), (1, p)]
    )
    assert lower > 108 * J_ERR * int(mask.sum()) * correction
    return {
        "radius": float(F(max(abs(h)), L) + correction),
        "winner_minus": int(k),
        "winner_plus": int(p),
        "correction": float(correction),
    }


def main():
    with np.load("data/mnist.npz") as z:
        ix = np.flatnonzero(np.isin(z["y_train"][40000:], (3, 9))) + 40000
        images = z["x_train"][ix].astype(np.int64)
    matrices_, count = matrices()
    # Uniform bound for score differences on the whole 0..255 box.
    uncertainty = F(2 * count * 255**2, GRID)
    m = images.reshape(len(ix), -1)
    mask = ((m > 0) & (m < 255)).astype(np.int64)
    values = np.column_stack([((H @ m.T).T * m).sum(1) for H in matrices_])
    pred = values.argmin(1)
    records = [{"hard": [], "switches": []} for _ in range(2)]
    for p, A in enumerate(matrices_):
        ids = np.flatnonzero(pred == p)
        for k, C in enumerate(matrices_):
            if k == p:
                continue
            D = C - A
            # |2*m.T D h| <= 1/2 sum_active |D m|, |h.T D h| <= sum_active |D| / 16
            gap = values[ids, k] - values[ids, p]
            lin = (abs(D @ m[ids].T).T * mask[ids]).sum(1)
            quad = ((abs(D) @ mask[ids].T).T * mask[ids]).sum(1)
            for j in range(len(ids)):
                a, b, q = map(int, (gap[j], lin[j], quad[j]))
                if F(16 * a - 8 * b - q, 16 * GRID) > uncertainty:
                    continue
                i = ids[j]
                for record, profiles in zip(records, [True, False]):
                    lb = hard_bound(images[i], p, k, a, q, uncertainty, profiles)
                    record["hard"].append(
                        {"index": int(ix[i]), "base": p, "rival": k, "lower": float(lb)}
                    )
                    if lb <= 0:
                        record["switches"].append(
                            dict(
                                index=int(ix[i]),
                                **check_switch(images[i], p, k, profiles),
                            )
                        )
    for record in records:
        record["stable"] = len(ix) - len({v["index"] for v in record["switches"]})
        print("Stable", record["stable"], "switches", record["switches"])
    result = dict(
        total=len(ix),
        matrix_sites=count,
        uncertainty=float(uncertainty),
        **records[0],
        feature_only=records[1],
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "population.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
