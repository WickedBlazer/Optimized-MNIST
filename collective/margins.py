"""Conditional letter prediction from first and second moments of normalized features."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from seed import PRINTABLE, weights

ROOT = Path(__file__).resolve().parent
POWER = weights(PRINTABLE).T / float(2**63)
TRUE, RIVAL = np.where(~np.eye(10, dtype=bool))


def ids(key):
    return (
        np.frombuffer(
            key if isinstance(key, bytes) else key.encode("ascii"), np.uint8
        ).astype(int)
        - 32
    )


def letters(index):
    return bytes(32 + int(v) for v in index).decode("ascii")


def unit(F):
    return F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-15)


@dataclass
class Moments:
    mu: np.ndarray
    cov: np.ndarray

    @classmethod
    def fit(cls, X, Y):
        groups = [X[Y == i] for i in range(10)]
        mu = np.array([g.mean(axis=0) for g in groups])
        cov = np.array([(g - m).T @ (g - m) / len(g) for g, m in zip(groups, mu)])
        return cls(mu, cov)

    def ablate(self, style):
        i = np.arange(self.mu.shape[1])
        if style == "full":
            return self
        if style == "pooled":
            return Moments(
                self.mu, np.broadcast_to(self.cov.mean(0), self.cov.shape).copy()
            )
        if style == "isotropic":
            cov = (
                np.trace(self.cov, axis1=1, axis2=2)[:, None, None]
                * np.eye(len(i))
                / len(i)
            )
            return Moments(self.mu, cov)
        if style == "wrong_labels":
            return Moments(np.roll(self.mu, 1, axis=0), np.roll(self.cov, 1, axis=0))
        if style.startswith("pc"):
            k = int(style[2:])
            vals, vecs = np.linalg.eigh(self.cov)
            vecs = vecs[:, :, -k:]
            cov = (vecs * vals[:, None, -k:]) @ vecs.transpose(0, 2, 1)
            diag = np.arange(len(i))
            cov[:, diag, diag] = self.cov[:, diag, diag]
            return Moments(self.mu, cov)
        length = {"diagonal": 1, "triple": 3, "frequency": 6}[style]
        mask = i[:, None] // length == i[None, :] // length
        return Moments(self.mu, self.cov * mask)


@dataclass
class Decoder:
    """Weights indexed by printable symbol, then by digit. Smaller scores win."""

    moments: Moments
    book: np.ndarray

    def __post_init__(self):
        self.m = self.moments.mu[TRUE]
        self.c = self.moments.cov[TRUE]
        self.u = np.ascontiguousarray(self.book[:, RIVAL] - self.book[:, TRUE])
        self.u2 = self.u**2

    def moments_for(self, w):
        d = (w[:, RIVAL] - w[:, TRUE]).T
        return np.sum(self.m * d, axis=1), np.einsum(
            "ij,ijk,ik->i", d, self.c, d, optimize=True
        )

    def masked(self, w, j):
        # No access to the omitted mode of the readout, even for an initial score.
        d = (w[:, RIVAL] - w[:, TRUE]).T
        d[:, j] = 0
        mean = np.sum(self.m * d, axis=1)
        v = np.einsum("ijk,ik->ij", self.c, d, optimize=False)
        var = np.sum(v * d, axis=1)
        return (
            mean + self.u * self.m[:, j],
            var + 2 * self.u * v[:, j] + self.u2 * self.c[:, j, j],
        )

    @staticmethod
    def expected_rank(mean, var):
        # Number of rivals ahead, plus half credit at a point mass on a tie.
        return ndtr(-mean / np.sqrt(np.maximum(var, 1e-24))).sum(axis=-1) / 10

    def loss(self, w):
        return self.expected_rank(*self.moments_for(w))

    def table(self, w, j):
        return self.expected_rank(*self.masked(w, j))

    def singles(self, key):
        w = self.book[key]
        return np.stack([self.table(w, j) for j in range(len(key))])

    def repair(self, visible, mask, seed=731, restarts=5, sweeps=10):
        # Only unmasked entries of visible are read. -1 denotes a hole.
        mask = np.asarray(mask, dtype=int)
        assert np.all(visible[mask] == -1)
        rng = np.random.default_rng(seed)
        best = np.inf
        for r in range(restarts):
            current = visible.copy()
            current[mask] = (
                32 if r == 0 else rng.integers(len(self.book), size=len(mask))
            )
            w = self.book[current].copy()
            for _ in range(sweeps):
                changed = False
                for j in rng.permutation(mask):
                    loss = self.table(w, j)
                    t = np.argmin(loss)
                    if loss[t] < loss[current[j]] - 1e-13:
                        current[j] = t
                        w[j] = self.book[t]
                        changed = True
                if not changed:
                    break
            obj = self.loss(w)
            if obj < best:
                result = current.copy()
                best = obj
        return result
