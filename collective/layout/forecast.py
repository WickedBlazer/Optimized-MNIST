"""Predict difficulty before discrete fitting, using a Gaussian cavity approximation.

We model the finite alphabet and use entropy including the Gaussian dependence
correction. This research implementation does not return or search a weight key.
See PLAN.md for prior work, assumptions and calibration. Positive logits win.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import helmert
from scipy.linalg.lapack import dpotrf, dpotri
from scipy.special import softmax, xlogy

from collective.margins import POWER

BASIS = helmert(10)
ALPHABET = np.delete(-POWER, [2, 60], axis=0) @ BASIS.T
K = 9


def fisher(x, scores):
    """Softmax curvature in the class-contrast basis, evaluated at common scores."""
    p = softmax(scores / 1.8, axis=1)
    n = x.shape[1]
    h = np.empty((n, K, n, K))
    mean = p @ BASIS.T
    for i in range(K):
        for j in range(i + 1):
            weights = p @ (BASIS[i] * BASIS[j]) - mean[:, i] * mean[:, j]
            h[:, i, :, j] = h[:, j, :, i] = (x.T * weights) @ x
    return h.reshape(n * K, n * K) / len(x)


def lift(layout, teacher):
    # Project out the null directions BEFORE changing frames. Pseudoinverting
    # a repetition on R³ is wrong because the inputs occupy a 2D plane.
    n = len(teacher)
    p = np.eye(n)
    for j in range(9, 54, 6):
        p[j : j + 3, j : j + 3] -= 1 / 3
    G = layout.change(p)
    return np.linalg.pinv(G, rcond=1e-9) @ teacher


def inverse(A):
    l, info = dpotrf(A, lower=1, clean=False)
    if info:
        raise np.linalg.LinAlgError("precision lost positive definiteness")
    out, info = dpotri(l, lower=1, overwrite_c=True)
    if info:
        raise np.linalg.LinAlgError("singular precision")
    i, j = np.triu_indices(len(A), 1)
    out[i, j] = out[j, i]
    return out


@dataclass
class State:
    mean: np.ndarray
    cov: np.ndarray
    beta: float
    bits: float
    distortion: float
    iterations: int
    residual: float


class Approximation:
    def __init__(self, H, target, candidates=ALPHABET):
        self.n = len(target)
        self.k = target.shape[1]
        self.codes = candidates
        # Scale beta into units of teacher energy.
        a = target.ravel()
        self.J = H * (2 / (a @ H @ a))
        self.a = a
        self.field = self.J @ a
        self.jdiag = np.arange(self.n)
        self.block = self.jdiag[:, None] * self.k + np.arange(self.k)
        self.ridge = np.eye(self.k) * 1e-7
        initial_mean = candidates.mean(0)
        centered = candidates - initial_mean
        prior = np.linalg.inv(centered.T @ centered / len(centered) + self.ridge)
        self.L = np.tile(prior, (self.n, 1, 1))
        self.h = np.tile(prior @ initial_mean, (self.n, 1))

    def step(self, L, h, beta):
        """Match each exact one-letter tilted marginal with a Gaussian site."""
        precision = self.J * beta
        pos = self.block
        precision[pos[:, :, None], pos[:, None, :]] += L
        cov = inverse(precision)
        mean = (cov @ (h.ravel() + self.field * beta)).reshape(self.n, self.k)
        marg = cov[pos[:, :, None], pos[:, None, :]]
        P = np.linalg.inv(marg)
        # Divide out the current Gaussian site to form the cavity.
        cavity = P - L
        field = np.einsum("ijk,ik->ij", P, mean) - h
        scores = field @ self.codes.T - 0.5 * ((self.codes @ cavity) * self.codes).sum(
            axis=2
        )
        probabilities = softmax(scores, axis=1)
        mu = probabilities @ self.codes
        centered = self.codes[None] - mu[:, None]
        mcov = (
            centered.swapaxes(1, 2) * probabilities[:, None]
        ) @ centered + self.ridge
        update = np.linalg.inv(mcov)
        return (
            mu,
            mean,
            cov,
            marg,
            probabilities,
            update - cavity,
            np.einsum("ijk,ik->ij", update, mu) - field,
        )

    def solve(self, beta, tol=4e-4, maxiter=110):
        L, h = self.L, self.h
        damping = 0.48
        low = np.inf
        for it in range(maxiter):
            mu, m, S, V, p, nextL, nexth = self.step(L, h, beta)
            err = float(np.sqrt(np.mean((m - mu) ** 2)) / np.std(self.codes))
            if err < tol:
                break
            if err > low * 1.4:
                damping = max(0.075, damping * 0.60)
                low = err
            low = min(err, low)
            L, h = L + damping * (nextL - L), h + damping * (nexth - h)
        else:
            raise ArithmeticError(f"did not converge at {beta}, residual {err}")
        self.L, self.h = L, h
        categorical = -np.sum(xlogy(p, p))
        mutual = 0.5 * (np.linalg.slogdet(V)[1].sum() - np.linalg.slogdet(S)[1])
        entropy = (categorical - mutual) / self.n / np.log(2)
        d = m.ravel() - self.a
        D = 0.5 * (d @ self.J @ d + np.sum(S * self.J))
        return State(m, S, beta, float(entropy), float(D), it + 1, err)


def score_stats(x, state):
    """Marginal mean and covariance of each image's nine score contrasts."""
    n = x.shape[1]
    second = state.cov.reshape(n, K, n, K).transpose(0, 2, 1, 3).reshape(n * n, K * K)
    out = np.empty((len(x), K, K))
    for i in range(0, len(x), 512):
        z = x[i : i + 512]
        out[i : i + len(z)] = (
            (z[:, :, None] * z[:, None, :]).reshape(len(z), n * n) @ second
        ).reshape(len(z), K, K)
    return x @ state.mean, out


def iid_error(scores, labels, sigma):
    """Integrate over the true-digit Gaussian score, then over independent rivals."""
    from scipy.special import ndtr, roots_hermitenorm

    nodes, weights = roots_hermitenorm(64)
    gaps = scores[np.arange(len(labels)), labels, None] - scores
    keep = labels[:, None] != np.arange(10)
    G = gaps[keep].reshape(len(labels), 9) / np.asarray(sigma).reshape(-1, 1)
    return float(
        1
        - sum(
            a * np.mean(np.prod(ndtr(G + b), axis=1))
            for a, b in zip(weights / np.sqrt(2 * np.pi), nodes)
        )
    )


def margin_error(m, cov, y, seed=57129, power=8):
    """Scrambled Sobol draws in nine true-minus-rival margins per validation row."""
    from scipy.special import ndtri
    from scipy.stats import qmc

    rng = np.random.default_rng(seed)
    points = ndtri(qmc.Sobol(d=9, scramble=True, seed=seed).random_base2(power))
    # Each row has a different (orthogonal) digit reflection to reduce shared noise.
    signs = rng.choice([-1.0, 1.0], (len(y), 9))
    margin_map = (BASIS.T[:, None, :] - BASIS.T[None, :, :])[
        ~np.eye(10, dtype=bool)
    ].reshape(10, 9, 9)
    gap = margin_map[y]
    avg = (gap @ m[:, :, None])[:, :, 0]
    chol = np.linalg.cholesky(gap @ cov @ gap.swapaxes(1, 2) + 1e-12 * np.eye(9))
    wrong = 0
    for start in range(0, len(m), 256):
        sl = slice(start, start + 256)
        draws = chol[sl] @ (signs[sl, :, None] * points.T)
        wrong += np.count_nonzero(np.any(draws + avg[sl, :, None] < 0, axis=1))
    return float(wrong / (len(m) * len(points)))


def project_metrics(v, labels, teacher, state):
    mean, cov = score_stats(v, state)
    variance = np.trace(cov, axis1=1, axis2=2)
    # Compare in the teacher's logit units, excluding one free common positive gain.
    target = teacher @ BASIS.T
    gain = (target * mean).sum() / ((mean**2).sum() + variance.sum())
    assert gain > 0
    mse = ((target - gain * mean) ** 2).sum(axis=1) + gain**2 * variance
    loss = [
        margin_error(mean, cov, labels, seed=s) for s in (57129, 75883, 20201, 68760)
    ]
    return {
        "expected_squared_gap": float(mse.mean()),
        "gain": float(gain),
        "scalar_noise": iid_error(teacher, labels, np.sqrt(mse.mean() / 9)),
        "image_noise": iid_error(teacher, labels, np.sqrt(mse / 9)),
        "margin": float(np.mean(loss)),
        "margin_replicates": loss,
        "entropy": state.bits,
        "beta": state.beta,
        "quadratic": state.distortion,
        "residual": state.residual,
    }


def forecast(x, w, v, labels, layout, H):
    z = layout.change(v)
    t = lift(layout, w)
    np.testing.assert_allclose(z @ t, v @ w, atol=2e-9, rtol=0)
    M = np.kron(layout.change(np.eye(x.shape[1])), np.eye(9))
    approx = Approximation(M.T @ H @ M, t @ BASIS.T / 15)
    for beta in (80, 175, 350, 550, 725, 850):
        state = approx.solve(beta, tol=4e-4, maxiter=280)
    return project_metrics(z, labels, v @ w, state)
