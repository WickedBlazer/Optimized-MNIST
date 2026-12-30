"""A single continuous T-only family in one uint8 rounding cell.

No solver status enters the proof. The optional search reconstructs an
approximate center. The portable decimal center is the certificate input.
Raw pixel units and F=4*9072*FFT throughout the certificate.
"""

import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize

from model import BETA, W
from pairs.exact import F_ERR, J_ERR, SCALE, WEIGHTS, N, features_int, jac_int
from pairs.handwriting import OUT, gradient, literal

INDEX = 8709
L = 10**12
DEN = 10**15
R = F(1, 4000)
EPS = F(1, 20)
END = F(27, 20)
TAU = F(137, 1000)
KEEP = [0, 3] + [i for i in range(6, 52) if i % 6 != 5] + [53]
CENTER = Path(__file__).with_name("center.json")


def search(raw):
    """Fit a ten-way near-tie with the support and silhouette of raw."""
    mask = raw > 0

    def image(x):
        a = np.zeros((28, 28))
        a[mask] = x
        return a

    w = W[1:] - W[0]

    def gap(x):
        return w @ literal(image(x))

    def jac(x):
        return w @ gradient(image(x))[:, mask.ravel()]

    z = raw[mask] / 255.0
    a, b = np.where(z > 0.5, 0.503, 0.001), np.where(z > 0.5, 0.999, 0.497)
    start = least_squares(
        gap,
        z.clip(a, b),
        jac=jac,
        bounds=(a, b),
        max_nfev=130,
        gtol=1e-12,
        xtol=1e-14,
        ftol=1e-14,
        tr_solver="lsmr",
    )
    a, b = np.where(z > 0.5, 0.502, 0.002), np.where(z > 0.5, 0.998, 0.498)

    def obj(u):
        return ((u - z) ** 2).sum(), 2 * (u - z)

    sol = minimize(
        obj,
        start.x.clip(a, b),
        jac=True,
        constraints={"type": "eq", "fun": gap, "jac": jac},
        method="SLSQP",
        bounds=list(zip(a, b)),
        options={"maxiter": 200, "ftol": 1e-12},
    )
    assert max(abs(gap(sol.x))) < 1e-8
    return [round(x * 255 * L) for x in sol.x]


def expansion():
    """2E reconstructs twice the complete feature vector from KEEP."""
    E = np.zeros((54, 42), dtype=object)
    E[KEEP] = 2 * np.eye(42, dtype=int).astype(object)
    E[1, 0] = E[2, 0] = E[4, 1] = -1
    for i in range(5, 53, 6):
        E[i] = -E[i - 1] - E[i - 2]
    E[52] = -E[51] - E[53]
    return E


def norm(M):
    return max(abs(M).sum(axis=1))


def inverse(M, err=F(0)):
    """For true M' within operator infinity error err, A=M0 (M' M0)^-1.
    Return M0, upper bounds on ||A||, ||A-M0||, ||I-M'M0||.
    """
    n = len(M)
    guess = np.linalg.pinv(np.array(M, float))
    P = np.array([F(round(x * DEN), DEN) for x in guess.flat], object).reshape(
        guess.shape
    )
    rho = norm(M @ P - np.eye(n, dtype=int).astype(object)) + err * norm(P)
    assert rho < 1
    bound = norm(P) / (1 - rho)
    return P, bound, rho * bound, rho


def profiles(mask):
    y, x = np.nonzero(mask)
    return np.vstack(
        [
            512 * (np.unique(y)[:, None] == y),
            512 * (np.unique(x)[:-1, None] == x),
            x * y,
        ]
    )


def certify(raw, center):
    mask = raw > 0
    m = np.zeros((28, 28), object)
    m[mask] = center
    n = int(mask.sum())
    assert all(type(x) is int for x in center)
    assert all(
        R < F(x, L) < 255 - R and abs(F(x, L) - round(F(x, L))) < F(1, 2) - R
        for x in center
    )
    assert np.array_equal(m * 2 > 255 * L, raw >= 128)
    # Unit for all features and scores here is 4*9072*FFT on raw pixels.
    J = jac_int(m, mask)[KEEP] * F(1, L * SCALE)
    J = np.vstack([J, profiles(mask).astype(object), 2 * m[mask] * F(1, L)])
    P, p, ep, rho = inverse(J, F(n * J_ERR, SCALE))
    Wdiff = WEIGHTS[1:] - WEIGHTS[0]
    U = (Wdiff @ expansion()[:, :40]) * F(1, 2 * N)
    A, a, ea, sigma = inverse(U)
    # For the exact G offsets, the contributions of g(m) and errors
    # in A and P are bounded separately. Q is the true right inverse.
    f = features_int(m)
    gap = F(max(abs(Wdiff @ f)), L**2 * N * SCALE) + F(108 * F_ERR, SCALE)
    beta = (WEIGHTS[:, 53] - WEIGHTS[:, 52]) * F(1, N)
    v = beta[1:] ** 2 - beta[0] ** 2
    assert min(beta) > -END and max(beta) < END and len(set(beta)) == 10
    pva = max(abs(P[:, :40] @ (A @ v)))
    pva += (ep * a + norm(P) * ea) * max(abs(v))
    col = max(abs(P[:, 41])) + ep
    w = beta[1:] - beta[0]
    pwa = max(abs(P[:, :40] @ (A @ w))) + (ep * a + norm(P) * ea) * max(abs(w))
    assert not any(beta[1] < b < beta[0] for b in beta) and beta[1] < beta[0]
    assert 2 * END * EPS + EPS * abs(beta[0] + beta[1]) < TAU
    linear = p * a * gap + EPS * (pva + 2 * END * col) + TAU * pwa
    K = 64 * n
    total = linear + p * K * R**2
    contraction = 2 * p * K * R
    assert total < R and contraction < 1
    # Only F54 and F53 vary, with opposite changes. T is negative throughout.
    t = F(f[53] - f[52], 2 * L**2 * SCALE)
    assert t + F(F_ERR, SCALE) + 2 * END * EPS < 0
    # The full interval remains inside an open set by strict slack.
    lower = EPS * min((x - y) ** 2 for x in beta for y in beta if x != y)
    result = {
        "index": INDEX,
        "active": n,
        "coordinates": len(J),
        "right_norm": float(p),
        "inverse_error": float(rho),
        "score_right_norm": float(a),
        "score_inverse_error": float(sigma),
        "max_tie_residual": float(gap),
        "linear": float(linear),
        "quadratic": float(p * K * R**2),
        "radius": float(R),
        "image_bound": float(total),
        "lipschitz": float(contraction),
        "bound_bias": float(pva),
        "bound_dial": float(col),
        "bound_tilt": float(pwa),
        "tau": float(TAU),
        "epsilon": float(EPS),
        "endpoint": float(END),
        "min_gap_at_centers": float(lower),
        "T_mid": float(t) / (4 * np.sqrt(3) * 255**2),
        "T_span": float(4 * END * EPS) / (4 * np.sqrt(3) * 255**2),
        "changed_rounded": int((np.rint(m.astype(float) / L) != raw).sum()),
        "rms_active": float(
            np.sqrt(np.mean((m[mask].astype(float) / L - raw[mask]) ** 2))
        ),
        "rms_from_source": float(np.sqrt(np.mean((m.astype(float) / L - raw) ** 2))),
        "rounding_distance": min(
            float(F(1, 2) - abs(F(x, L) - round(F(x, L)))) for x in center
        ),
    }
    return result, np.asarray(P, float), np.asarray(A, float)


def examples(raw, center, P, A):
    """Floating approximations of the ten witnesses. External check by FFT."""
    mask = raw > 0
    m = np.zeros((28, 28))
    m[mask] = np.array(center, float) / L
    C = 4 * np.sqrt(3)
    f = literal(m) * C
    g = (W[1:] - W[0]) @ f
    v = BETA[1:] ** 2 - BETA[0] ** 2
    delta = np.zeros(P.shape[1])
    delta[:40] = A @ (float(EPS) * v - g)
    images = []
    for target in np.argsort(BETA)[::-1]:
        delta[41] = -2 * float(EPS) * BETA[target]
        h = np.zeros((28, 28))
        for _ in range(8):
            q = np.zeros_like(delta)
            q[:42] = C * literal(h)[KEEP]
            q[-1] = (h**2).sum()
            h[mask] = P @ (delta - q)
        assert abs(h).max() < float(R)
        images.append(m + h)
    images = np.stack(images)
    assert (np.rint(images) == np.rint(m)).all()
    fs = np.stack([literal(x) * C for x in images])
    scores = fs @ W.T
    order = np.argsort(BETA)[::-1]
    assert (scores.argmin(1) == order).all()
    predicted = float(EPS) * (BETA[None, :] - BETA[order, None]) ** 2
    err = abs(scores - scores.min(1, keepdims=True) - predicted).max()
    leak = np.ptp(fs[:, :52], axis=0).max()
    assert err < 1e-7 and leak < 1e-7
    return images, {
        "winners": order.tolist(),
        "max_fft_gap_error": float(err),
        "max_fft_leak": float(leak),
        "rounded_winner": int((W @ literal(np.rint(m))).argmin()),
        "max_pixel_range": float(np.ptp(images, axis=0).max()),
    }


def main():
    with np.load("data/mnist.npz") as z:
        raw = z["x_train"][INDEX]
        assert z["y_train"][INDEX] == 3
    center = json.loads(CENTER.read_text())
    result, P, A = certify(raw, center)
    images, stats = examples(raw, center, P, A)
    result.update(stats)
    result["alphabet"] = alphabet_constants()
    print(result, flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(OUT / "dial.npz", images=images, original=raw)
    (OUT / "dial.json").write_text(json.dumps(result, indent=2) + "\n")


def alphabet_constants():
    """Sharp margin-dependent alphabet on a restricted rectangle."""
    beta = (WEIGHTS[:, 53] - WEIGHTS[:, 52]) * F(1, N)
    half = F(6, 1000)
    d = beta[0] - beta[1]
    tau0 = -EPS * (beta[0] + beta[1])
    assert abs(tau0) + half < TAU and half < 2 * END * EPS
    # At z=lambda-threshold=0 the two candidates tie for first.
    # On each half of the interval the outsider gaps are affine.
    clearance = []
    for z, winner in [(-2 * half, 0), (0, 0), (2 * half, 1)]:
        scores = EPS * beta**2 + (z + tau0) * beta
        assert scores[winner] == min(scores)
        clearance.extend(scores[2:] - scores[winner])
    assert min(clearance) > half * d
    return {
        "half": float(half),
        "slope_gap": float(d),
        "gamma_max": float(half * d),
        "outsider_lower": float(min(clearance)),
    }


if __name__ == "__main__":
    main()
