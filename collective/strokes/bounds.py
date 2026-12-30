"""Interval certificates using six nonnegative sums of squared patch differences."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from collective.strokes.fields import Lattice

DIRECTIONS = ((0, 1), (0, 2), (1, -1), (1, 0), (1, 1), (2, 0))


def transport_graph(template):
    """Exact graph of a gradient-energy model. Its site term is the ink weight."""
    potential, trace, normal, shear = template
    d = sparse.csr_matrix(np.gradient(np.eye(28), axis=0))
    y = sparse.kron(d, sparse.eye(28), format="csr")
    x = sparse.kron(sparse.eye(28), d, format="csr")
    links = [(28 * i + j, []) for i, j in DIRECTIONS]
    for t, n, s in zip(trace, normal, shear):
        m = (
            y.T @ sparse.diags((t + n).ravel()) @ y
            + x.T @ sparse.diags((t - n).ravel()) @ x
        )
        cross = y.T @ sparse.diags(s.ravel()) @ x
        m = m + cross + cross.T
        for k, rows in links:
            rows.append(-m.diagonal(k))
    return Lattice(
        potential.reshape(len(potential), 784),
        tuple((k, np.stack(rows)) for k, rows in links),
    )


def rotate(points, turn):
    """Act on vectors in row, column order as numpy.rot90."""
    z = points
    for _ in range(turn % 4):
        z = np.stack([-z[..., 1], z[..., 0]], axis=-1)
    return z


def starts(n, d):
    """All bonds in direction d with at least one endpoint inside the square."""
    p = np.indices((n, n)).reshape(2, -1).T - n // 2
    return np.unique(np.vstack([p, p - d]), axis=0)


def bonds(residual, grid, p, d):
    p, d = p.copy(), np.array(d)
    delta = 28 * d[0] + d[1]
    if delta < 0:
        p += d
        delta = -delta
    indices = grid[:, None] + 28 * p[:, 0] + p[:, 1]
    return residual[delta][:, indices].transpose(1, 0, 2)


def monomials(p, d):
    """Quadratic basis at each bond midpoint, in local pixels."""
    y, x = (p + np.array(d) / 2).T
    return np.stack([np.ones_like(y), y, x, y * y, y * x, x * x], axis=1)


@dataclass
class Certificate:
    """Bound the error of the transport prediction from local bond moments.

    At a fixed site, class and orientation, the residual of the predictor
    has one coefficient for each active bond. Fit polynomials to that finite
    list, then bound their defects by *all* list entries. A poor fit still
    gives a valid, possibly useless bound. No handwriting data enter the fit.
    """

    n: int
    turn: int
    # Tuples of (classes' polynomial coefficients, worst pairwise defects)
    # indexed by center in the original 28×28 image, then direction.
    approximations: dict

    @classmethod
    def build(cls, model, n=5, turn=1):
        graph = transport_graph(model.template)
        target = model.lattice
        np.testing.assert_allclose(graph.site, target.site, atol=0, rtol=0)
        assert [x[0] for x in graph.bonds] == [x[0] for x in target.bonds]
        residual = {k: b - g for (k, b), (_, g) in zip(target.bonds, graph.bonds)}
        r = np.arange(3 + n // 2, 25 - n // 2)
        grid = (28 * r[:, None] + r).ravel()
        approximations = {}
        for j in [1, 3, 6]:
            coeff = np.zeros((784, 6, 10, j))
            defects = np.zeros((784, 6, 10, 10))
            for i, d in enumerate(DIRECTIONS):
                p = starts(n, d)
                before = bonds(residual, grid, p, d)
                after = bonds(
                    residual, grid, rotate(p, turn), rotate(np.array(d), turn)
                )
                delta = after - before
                a = monomials(p, d)[:, :j]
                pol = delta @ np.linalg.pinv(a).T
                err = delta - pol @ a.T
                coeff[grid, i] = pol
                defects[grid, i] = (err[:, :, None, :] - err[:, None, :, :]).min(-1)
            approximations[6 * j] = (coeff, defects)
        return cls(n, turn, approximations)

    def moments(self, edit):
        h = self.n // 2 + 2
        assert edit.patch.shape[-1] == self.n
        a = np.pad(edit.patch, ((0, 0), (2, 2), (2, 2)))
        result = []
        for d in DIRECTIONS:
            p = starts(self.n, d)
            origin = p + h
            end = origin + d
            energy = (
                a[:, origin[:, 0], origin[:, 1]] - a[:, end[:, 0], end[:, 1]]
            ) ** 2
            result.append(energy @ monomials(p, d))
        return np.stack(result, axis=1)

    def error_lower(self, edit):
        # If p is the putative winner, lower[:, k, p] bounds the residual
        # change in the margin score[k] - score[p] from below.
        loc = edit.row * 28 + edit.col
        m = self.moments(edit)
        for count, (coeff, defects) in self.approximations.items():
            adjustment = np.einsum("ndij,ndj->ni", coeff[loc], m[:, :, : count // 6])
            bound = np.einsum("ndij,nd->nij", defects[loc], m[:, :, 0])
            yield count, adjustment[:, :, None] - adjustment[:, None, :] + bound

    def certify(self, edit, forecast):
        incumbent = forecast.argmin(1)
        rows = np.arange(len(forecast))
        ok = np.zeros(len(forecast), dtype=bool)
        for count, lower in self.error_lower(edit):
            gap = forecast - forecast[rows, incumbent, None] + lower[rows, :, incumbent]
            gap[rows, incumbent] = np.inf
            ok |= gap.min(1) > 1e-8
            yield count, ok.copy()
