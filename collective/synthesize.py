"""Learn digit classifiers with no rows after estimating the means and covariances.

The optimizer sees a deterministic loss, gradient and Hessian. The only randomness
is in the annealer, never used to generate pseudo-training samples.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

from collective.margins import POWER, RIVAL, TRUE, Moments
from collective.refit.train import CODES
from reduction.train import anneal

B = POWER[CODES - 32]
CENTERED = B - B.mean(axis=1, keepdims=True)
Q = np.eye(10)[RIVAL] - np.eye(10)[TRUE]


@dataclass
class Hinge:
    moments: Moments
    target: float = 0.105
    jitter: float = 0.015

    def __post_init__(self):
        self.n = self.moments.mu.shape[1]
        self.mu = self.moments.mu[TRUE]
        self.S = self.moments.cov[TRUE]

    def eval(self, w, hessian=False):
        d = Q @ w.T
        u = np.einsum("ijk,ik->ij", self.S, d)
        s = np.sqrt((u * d).sum(axis=1) + self.jitter**2)
        t = (self.target - (self.mu * d).sum(axis=1)) / s
        p = ndtr(t)
        r = np.exp(-0.5 * t**2) / np.sqrt(2 * np.pi)
        loss = (s * (t * p + r)).sum()
        a = u / s[:, None]
        grad = (a * r[:, None] - self.mu * p[:, None]).T @ Q
        if not hessian:
            return loss, grad
        # Hessian including a temporary digit-specific bias in the last row.
        offset = np.column_stack((self.mu + t[:, None] * a, np.ones(len(t))))
        h = offset[:, :, None] * offset[:, None, :]
        h[:, :-1, :-1] += self.S - a[:, :, None] * a[:, None, :]
        h *= (r / s)[:, None, None]
        gram = (Q[:, :, None] * Q[:, None, :]).reshape(len(Q), 100).T @ h.reshape(
            len(Q), -1
        )
        gram = gram.reshape(10, 10, self.n + 1, self.n + 1).transpose(2, 0, 3, 1)
        return loss, np.vstack([grad, -p @ Q]), gram.reshape(10 * (self.n + 1), -1)

    def teacher(self, reg=1.0e-4):
        m = self.moments
        h = m.mu.T @ m.mu + m.cov.sum(0) + reg * np.eye(self.n)
        a = np.linalg.inv(np.linalg.cholesky(h).T)

        def calc(z):
            w = a @ z.reshape(self.n, 10)
            loss, g = self.eval(w)
            return loss + 0.5 * reg * np.sum(w * w), (a.T @ (g + reg * w)).ravel()

        sol = minimize(
            calc,
            np.zeros(10 * self.n),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 300, "ftol": 1.0e-11},
        )
        return a @ sol.x.reshape(self.n, 10)

    def local(self, w):
        _, g, h = self.eval(w, hessian=True)
        scale = np.median(np.diag(h)[:-10])
        h += np.eye(len(h)) * scale * 0.001
        proj = h[:-10, -10:] @ np.linalg.inv(h[-10:, -10:])
        return (
            h[:-10, :-10],
            proj @ h[-10:, :-10],
            g[:-1].ravel(),
            proj @ g[-1],
            scale,
        )

    def proposal(self, lib, rng, w, metric, z, stages):
        h, q, g, b, scale = metric
        for bias, temp, steps in stages:
            a = h - q * bias
            linear = g - bias * b - a @ w.ravel()
            sch = scale * np.r_[np.geomspace(temp, 0.001, steps), 0, 0]
            z = anneal(lib, CENTERED, a, linear, z, sch, rng.integers(1 << 30))[-1]
        return z

    def optimize(self, lib, seed, starts=20, steps=60, reg=1e-4):
        rng = np.random.default_rng(seed)
        w = self.teacher(reg)
        initial = self.local(w)
        pool = []
        for _ in range(starts):
            z = rng.integers(len(CENTERED), size=self.n)
            z = self.proposal(
                lib,
                rng,
                w,
                initial,
                z,
                [(1, 1, 135), (0.95, 0.08, 36), (0.6, 0.06, 28), (0, 0.02, 25)],
            )
            pool.append((self.eval(CENTERED[z])[0], z))
        pool = sorted(pool, key=lambda t: t[0])[:3]
        best = pool[0]
        for it in range(steps):
            i = it % len(pool)
            if it % 24 == 0:
                pool[0] = best
            _, z = pool[i]
            c = CENTERED[z]
            L = self.local(c)
            for _ in range(4):
                temp = 10 ** rng.uniform(-2, -0.4)
                trial = self.proposal(
                    lib,
                    rng,
                    c,
                    L,
                    z,
                    [
                        (rng.uniform(0.7, 1), temp, 22),
                        (0.6, temp / 3, 12),
                        (0, temp / 5, 12),
                    ],
                )
                loss = self.eval(CENTERED[trial])[0]
                if loss < pool[i][0] + 0.0005 * i * rng.exponential():
                    pool[i] = loss, trial
                if loss < best[0]:
                    best = loss, trial
        return bytes(CODES[best[1]].tolist()).decode("ascii"), float(best[0])


def generate():
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from collective.data import dev
    from collective.margins import unit
    from collective.refit.train import library, save

    f, y = dev()
    m = Moments.fit(unit(f[:, :54]), y)
    models = {
        kind: Hinge(m.ablate(kind), target=0.22) for kind in ("full", "frequency")
    }
    result = {
        "seeds": list(range(6301, 6311)),
        "starts": 24,
        "steps": 70,
        "target": 0.22,
        "jitter": 0.015,
        "fits": [],
    }
    output = Path(__file__).parent / "synthesis.json"
    with TemporaryDirectory() as tmp:
        lib = library(tmp)
        for seed in result["seeds"]:
            for kind, model in models.items():
                key, loss = model.optimize(
                    lib, seed, starts=result["starts"], steps=result["steps"]
                )
                result["fits"].append(
                    {"kind": kind, "seed": seed, "key": key, "loss": loss}
                )
                print(kind, seed, loss, flush=True)
                save(output, result)


if __name__ == "__main__":
    generate()
