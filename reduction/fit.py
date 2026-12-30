"""Fit a free multiclass linear map, without any ASCII exponent decoder."""

import numpy as np
from scipy.optimize import minimize


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-20)


def fit(x, y, reg=0.05, iterations=70):
    """L2-regularized multinomial regression preconditioned by the Gram matrix."""
    n, d = x.shape
    gram = x.T @ x
    L = np.linalg.cholesky(gram + reg * np.eye(d))
    trans = np.linalg.inv(L.T)
    z = x @ trans

    def calc(t):
        t = t.reshape(d, 10)
        w = trans @ t
        logits = z @ t
        logits -= logits.max(axis=1, keepdims=True)
        a = np.exp(logits)
        q = a.sum(axis=1)
        loss = (np.log(q) - logits[np.arange(n), y]).sum() + reg * 0.5 * (w * w).sum()
        a /= q[:, None]
        a[np.arange(n), y] -= 1
        return loss, (z.T @ a + reg * trans.T @ w).ravel()

    res = minimize(
        calc,
        np.zeros(10 * d),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": iterations, "ftol": 1e-9},
    )
    return trans @ res.x.reshape(d, 10)
