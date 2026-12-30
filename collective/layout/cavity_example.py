"""A tiny correlated alphabet with a small convergence residual and a large model error."""

from itertools import product

import numpy as np
from scipy.special import softmax

from collective.layout.forecast import Approximation


def check():
    codes = np.array([[-1.0], [1.0]])
    target = np.array([[1.0], [-1.0]])
    H = np.array([[1.0, 0.9], [0.9, 1.0]])
    state = Approximation(H, target, codes).solve(1.0, tol=1e-8, maxiter=400)
    a = target.ravel()
    possible = np.array(list(product([-1.0, 1.0], repeat=2)))
    d = possible - a
    E = np.sum((d @ H) * d, axis=1) / (a @ H @ a)
    np.testing.assert_allclose(E, [20, 4, 0, 20])
    probs = softmax(-E)
    exact = float(probs @ E)
    print("Exact expected distortion", exact)
    print("Gaussian expected distortion", state.distortion)
    print("Mean matching residual", state.residual)
    assert exact > 0.071 and state.distortion < 0.001 and state.residual < 1e-8


if __name__ == "__main__":
    check()
