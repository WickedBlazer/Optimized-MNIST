"""Construct and rigorously bracket a 3/9 switch inside one quantization cell."""

import json
from fractions import Fraction as F

import numpy as np
from scipy.optimize import linprog

from model import W
from pairs.exact import (
    F_ERR,
    J_ERR,
    Q_ERR,
    SCALE,
    WEIGHTS,
    N,
    features_int,
    jac_int,
    quadratic_int,
    strict_margin,
)
from pairs.handwriting import OUT, literal

L = 10**14
R = F(2346, 10000)
INDEX = 5736


def constraints(m, mask):
    J = jac_int(m, mask)
    # 41 independent feature rows on blank-border data. At DC retain
    # one even and one odd. Non-DC retain all even, two odd except in last triple.
    keep = [0, 3] + [i for i in range(6, 52) if i % 6 != 5]
    y, x = np.nonzero(mask)
    Y = np.unique(y)
    X = np.unique(x)
    rows = np.vstack([Y[:, None] == y, X[:-1, None] == x, x * y, m[mask]]).astype(
        object
    )
    assert len(rows) == len(Y) + len(X) + 1 and len(keep) == 41
    return np.vstack([J[keep], rows * SCALE]), J


def envelope(h, Q):
    # d is the linear part of a global affine minorant for z.T Q z
    # on the unit cube. Form it exactly on the rounded coefficient matrix.
    sign = np.sign(Q)
    alpha = np.sign(h[:, None] + sign * h[None, :])
    return 2 * (abs(Q) * alpha).sum(1)


def generate(B, c):
    """Numerical search only. The verification below does not trust solver status."""
    A = np.array(B / SCALE, dtype=float)
    g = np.array(c / (N * SCALE), dtype=float)
    inv = np.linalg.pinv(A)
    sol = linprog(-g, A_eq=A, b_eq=np.zeros(len(A)), bounds=(-1, 1), method="highs")
    assert sol.success

    def fixed(arr):
        return np.array([round(float(x) * L) for x in arr.flat], object).reshape(
            arr.shape
        )

    h = fixed(0.2366 * sol.x)
    return h, fixed(inv), fixed(-sol.eqlin.marginals)


def major_dual(B, c, h, mask):
    Q = quadratic_int(WEIGHTS[9] - WEIGHTS[3], mask)
    g = np.array((c - envelope(h, Q) * R / 2) / (N * SCALE), dtype=float)
    A = np.array(B / SCALE, dtype=float)
    sol = linprog(-g, A_eq=A, b_eq=np.zeros(len(A)), bounds=(-1, 1))
    assert sol.success
    return np.array([round(-float(v) * L) for v in sol.eqlin.marginals], object)


def verify(m, mask, B, c, h, P, dual, dual2):
    # Stored int64 is safe per entry only. Use unbounded ints for sums.
    h, P, dual, dual2 = (np.asarray(v, dtype=object) for v in (h, P, dual, dual2))
    # B/SCALE is an entrywise J_ERR/SCALE approximation to the real matrix.
    # P/L is a candidate right inverse. The induced infinity norm
    # controls the correction to h/L required to satisfy all equalities.
    n = mask.sum().item()
    I = np.eye(len(B), dtype=int).astype(object)
    residual = F(max(abs(B @ h)) + J_ERR * sum(abs(h)), SCALE * L)
    pnorm = F(max(abs(P).sum(1)), L)
    err = (
        F(max(abs(B @ P - I * (SCALE * L)).sum(1)), SCALE * L)
        + F(n * J_ERR, SCALE) * pnorm
    )
    assert err < 1
    delta = pnorm * residual / (1 - err)
    radius = F(max(abs(h)), L) + delta
    assert radius < F(2367, 10000)
    # Pixels in the exact corrected endpoints are in [0,255] since the
    # original nonsaturated pixels are integers at least 1 from either bound.
    # Along the correction segment every pairwise score gradient entry is
    # bounded by 108*J_ERR (54 features, differences of weights <= 2).
    u = np.zeros((28, 28), dtype=object)
    u[mask] = h
    endpoints = [m.astype(object) * L + v * u for v in (-1, 1)]
    margins = [
        strict_margin(z, target, L) - 108 * J_ERR * n * delta
        for z, target in zip(endpoints, [9, 3])
    ]
    assert min(margins) > 0
    # Lower bound by a dual certificate and a conservative quadratic remainder.
    weights = WEIGHTS[9] - WEIGHTS[3]
    gap = F(weights @ features_int(m), N * SCALE) - F(108 * F_ERR, SCALE)
    coeff = c * L - (dual @ B) * N
    slope = F(sum(abs(coeff)), L * N * SCALE) + F(n * J_ERR, SCALE) * (
        108 + F(sum(abs(dual)), L)
    )
    Q = quadratic_int(weights, mask)
    curvature = F(abs(Q).sum(), 2 * N * SCALE) + F(108 * n * n * Q_ERR, SCALE)
    r = F(2259, 10000)
    assert gap > r * slope + r * r * curvature
    # For the tighter bound replace z^T Q z by d^T z minus the
    # entrywise 1-norm. Only the rounded Q is minorized, so its uncertainty
    # still enters curvature, never the slope.
    d = envelope(h, Q)
    reduced = c * L - dual2 @ B * N - R * d * L / 2
    tight_slope = F(sum(abs(reduced)), L * N * SCALE) + F(n * J_ERR, SCALE) * (
        108 + F(sum(abs(dual2)), L)
    )
    slack = gap - R * tight_slope - R * R * curvature
    assert slack > 0
    # The other eight labels cannot beat 3 anywhere in this whole box.
    outsider = []
    f = features_int(m)
    for j in set(range(10)) - {3, 9}:
        w = WEIGHTS[j] - WEIGHTS[3]
        g0 = F(w @ f, N * SCALE) - F(108 * F_ERR, SCALE)
        deriv = F(abs(w @ jac_int(m, mask)).sum(), N * SCALE) + F(
            n * 108 * J_ERR, SCALE
        )
        quadratic = F(abs(quadratic_int(w, mask)).sum(), 2 * N * SCALE) + F(
            108 * n * n * Q_ERR, SCALE
        )
        outsider.append(g0 - deriv / 4 - quadratic / 16)
    assert min(outsider) > 0

    def scaled(a):
        return float(a) / (4 * np.sqrt(3) * 255**2)

    assert all(np.array_equal(np.rint(z.astype(float) / L), m) for z in endpoints)
    feats = np.stack([literal(z.astype(float) / (255 * L)) for z in endpoints])
    scores = feats @ W.T
    return {
        "index": INDEX,
        "mutable_pixels": n,
        "constraints": len(B),
        "right_inverse_error": float(err),
        "linear_residual": float(residual),
        "correction_bound": float(delta),
        "radius_lower": float(R),
        "radius_upper": 0.2367,
        "linear_lower": float(r),
        "slack": scaled(slack),
        "tight_slope": scaled(tight_slope),
        "outsider_gap": scaled(min(outsider)),
        "radius_witness_bound": float(radius),
        "certified_margin_lower": list(map(scaled, margins)),
        "gap_lower": scaled(gap),
        "slope_upper": scaled(slope),
        "curvature_upper": scaled(curvature),
        "fft_scores": scores.tolist(),
        "T": ((feats[:, 53] - feats[:, 52]) / 2).tolist(),
        "max_fft_mismatch_first52": float(abs(feats[0, :52] - feats[1, :52]).max()),
    }


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    with np.load("data/mnist.npz") as z:
        m = z["x_train"][INDEX].astype(int)
        assert z["y_train"][INDEX] == 3
    mask = (m > 0) & (m < 255)
    B, J = constraints(m, mask)
    c = (WEIGHTS[9] - WEIGHTS[3]) @ J
    h, P, dual = generate(B, c)
    dual2 = major_dual(B, c, h, mask)
    result = verify(m, mask, B, c, h, P, dual, dual2)
    print(result)
    np.savez_compressed(
        OUT / "radius.npz",
        image=m,
        denominator=L,
        h=h.astype("int64"),
        P=P.astype("int64"),
        dual=dual.astype("int64"),
        dual2=dual2.astype("int64"),
    )
    (OUT / "radius.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
