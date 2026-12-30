"""Independent non-Fourier models. Scores in every family are minimized."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from collective.strokes.bounds import transport_graph
from collective.strokes.fields import structure

HERE = Path(__file__).resolve().parent
CHECKPOINT = HERE / "models.npz"


@dataclass
class Pooled:
    """Linear logits on Gaussian-pooled local structure tensors and ink squares."""

    template: np.ndarray
    bias: np.ndarray

    @cached_property
    def lattice(self):
        return transport_graph(self.template)

    def scores(self, x):
        z = structure(x)
        return (
            z.reshape(len(x), -1)
            @ self.template.transpose(1, 0, 2, 3).reshape(10, -1).T
            + self.bias
        )

    def gradient(self, x):
        y, h = np.gradient(x, axis=(-2, -1))
        v, t, n, s = self.template
        d = np.gradient(np.eye(28), axis=0)
        a = (t + n) * y[:, None] + s * h[:, None]
        b = (t - n) * h[:, None] + s * y[:, None]
        return 2 * (x[:, None] * v + d.T @ a + b @ d)


@dataclass
class Pixel:
    """A one-hidden-layer ReLU network on 784 untransformed pixels."""

    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    d: np.ndarray

    def scores(self, x):
        hidden = x.reshape(len(x), -1) @ self.a + self.b
        return np.maximum(hidden, 0.0) @ self.c + self.d

    def gradient(self, x):
        active = x.reshape(len(x), -1) @ self.a + self.b > 0
        dh = active[:, None, :] * self.c.T
        return (dh @ self.a.T).reshape(len(x), 10, 28, 28)


def gaussian_cells():
    pos = np.linspace(3.5, 23.5, 6)
    basis = np.exp(-0.5 * ((pos[:, None] - np.arange(28)) / 2.5) ** 2)
    return np.einsum("ax,by->abxy", basis, basis).reshape(36, 28, 28)


def fit_pooled(x, y):
    """Fit 4 × 36 measurements by regularized multinomial regression."""
    basis = gaussian_cells()
    f = np.empty((len(x), 4, 36))
    for start in range(0, len(x), 250):
        sl = slice(start, start + 250)
        u = structure(x[sl]).reshape(len(x[sl]), 4, -1)
        f[sl] = u @ basis.reshape(36, -1).T
    f = f.reshape(len(x), -1)
    scale = np.maximum(f.std(axis=0), 0.05)
    f = np.column_stack([f / scale, np.ones(len(x))])
    rows = np.arange(len(y))

    def objective(z):
        w = z.reshape(f.shape[1], 10)
        a = f @ w
        norm = logsumexp(a, axis=1)
        loss = (norm - a[rows, y]).sum() + 0.5 * np.sum(w[:-1] ** 2)
        error = np.exp(a - norm[:, None])
        error[rows, y] -= 1
        dw = f.T @ error
        dw[:-1] += w[:-1]
        return loss, dw.ravel()

    result = minimize(
        objective,
        np.zeros(f.shape[1] * 10),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 160, "ftol": 1e-10},
    )
    w = -result.x.reshape(f.shape[1], 10)
    template = np.einsum(
        "fcd,chw->fdhw", (w[:-1] / scale[:, None]).reshape(4, 36, 10), basis
    )
    print(
        "pooled iterations",
        result.nit,
        "loss",
        round(result.fun / len(x), 6),
        "fit",
        np.mean((f @ w).argmin(1) == y),
        flush=True,
    )
    return Pooled(template, w[-1])


def fit_pixel(x, y, epochs=16, seed=4227):
    """Adam, batch size 200, cosine decay. No validation rows or augmentation."""
    rng = np.random.default_rng(seed)
    p = [
        rng.normal(0, np.sqrt(2 / 784), (784, 96)),
        np.zeros(96),
        rng.normal(0, 0.1, (96, 10)),
        np.zeros(10),
    ]
    m = [np.zeros_like(w) for w in p]
    v = [np.zeros_like(w) for w in p]
    a, b, c, d = p
    t = 0
    f = x.reshape(len(x), 784)
    for epoch in range(epochs):
        lr = 0.0003 + 0.0017 * 0.5 * (1 + np.cos(np.pi * epoch / epochs))
        count = 0
        perm = rng.permutation(len(x))
        for start in range(0, len(x), 200):
            ind = perm[start : start + 200]
            u = f[ind]
            hidden = np.maximum(0.0, u @ a + b)
            logits = hidden @ c + d
            count += int(np.sum(logits.argmax(1) == y[ind]))
            dz = np.exp(logits - logits.max(1, keepdims=True))
            dz /= dz.sum(1, keepdims=True)
            dz[np.arange(len(u)), y[ind]] -= 1
            dz /= len(u)
            dh = (dz @ c.T) * (hidden > 0)
            t += 1
            for j, g in enumerate([u.T @ dh, dh.sum(0), hidden.T @ dz, dz.sum(0)]):
                m[j] = 0.9 * m[j] + 0.1 * g
                v[j] = 0.999 * v[j] + 0.001 * g * g
                p[j] -= (
                    lr * (m[j] / (1 - 0.9**t)) / (np.sqrt(v[j] / (1 - 0.999**t)) + 1e-8)
                )
        if epoch in [0, 3, 7, epochs - 1]:
            print(
                "pixel epoch",
                epoch + 1,
                "online training accuracy",
                count / len(y),
                flush=True,
            )
    return Pixel(a, b, -c, -d)


def train(out=CHECKPOINT):
    with np.load("data/mnist.npz") as data:
        x = data["x_train"][:40000].astype(float) / 255
        y = data["y_train"][:40000]
    pooled = fit_pooled(x, y)
    net = fit_pixel(x, y)
    np.savez_compressed(
        out,
        template=pooled.template,
        bias=pooled.bias,
        a=net.a,
        b=net.b,
        c=net.c,
        d=net.d,
    )
    print("final pixel training hits", np.count_nonzero(net.scores(x).argmin(1) == y))


def load_models(path=CHECKPOINT):
    with np.load(path, allow_pickle=False) as p:
        return Pooled(p["template"], p["bias"]), Pixel(p["a"], p["b"], p["c"], p["d"])


if __name__ == "__main__":
    train()
