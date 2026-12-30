"""Decode all class scores into sites and undirected bonds, with border effects."""

from dataclasses import dataclass

import numpy as np

from golf.features import basis
from reduction.engine import OFFSETS, compile_bands
from seed import weights


@dataclass
class Lattice:
    """score = sum V[p] X[p]² + sum E[p,q] (X[p]-X[q])².

    The arrays retain the uncentered scores so that the check covers all ten
    values, including any contribution common to all classes. Pixel indices
    use row-major order. Gaps always mean rival score minus incumbent score.
    """

    site: np.ndarray
    bonds: tuple

    @classmethod
    def from_kernel(cls, kernel):
        """Use the exact finite-difference operator, including one-sided rows."""
        products, offsets = compile_bands(kernel)
        site = products[:, :784].copy()
        bonds = []
        for shift, (p, q, b) in zip(OFFSETS[1:], offsets[1:]):
            coef = products[:, b] / 2
            site[:, p] += coef
            site[:, q] += coef
            bonds.append((shift, -coef))
        return cls(site, tuple(bonds))

    def values(self, x):
        """Evaluate site and edge terms separately for a batch."""
        z = x.reshape(len(x), 784)
        site = (z * z) @ self.site.T
        edge = sum((z[:, k:] - z[:, :-k]) ** 2 @ e.T for k, e in self.bonds)
        return site, edge

    def scores(self, x):
        return sum(self.values(x))

    def gradient(self, x):
        """Exact derivative of all ten scores, shape (batch,10,28,28)."""
        z = x.reshape(len(x), 1, 784)
        out = z * self.site
        for k, e in self.bonds:
            d = (z[:, :, :-k] - z[:, :, k:]) * e
            out[:, :, :-k] += d
            out[:, :, k:] -= d
        return (2 * out).reshape(len(x), 10, 28, 28)

    def patch_gradients(self, x, index):
        """Original and exterior-only gradient on a square inside the rim.

        Cross terms use only unedited neighboring sites outside the square.
        No edited image or score is needed.
        """
        row, r, c = index
        p = 28 * r + c
        z = x.reshape(len(x), 784)
        u = z[row, p, None]
        out = u * self.site.T[p]
        outside = np.ones_like(z, dtype=bool)
        outside[row, p] = False
        coupling = np.zeros_like(out)
        for k, e in self.bonds:
            for q, b in [(p + k, p), (p - k, p - k)]:
                edge = e.T[b]
                neighbor = z[row, q, None]
                out += (u - neighbor) * edge
                coupling -= np.where(outside[row, q, None], neighbor, 0.0) * edge
        return 2 * out, 2 * coupling

    def gap_maps(self, image, incumbent, rival):
        """Split each bond contribution equally between its two endpoints."""
        x = image.reshape(784)
        site = (self.site[rival] - self.site[incumbent]) * (x * x)
        bonds = np.zeros(784)
        for k, e in self.bonds:
            values = (e[rival] - e[incumbent]) * (x[:-k] - x[k:]) ** 2 / 2
            bonds[:-k] += values
            bonds[k:] += values
        return site.reshape(28, 28), bonds.reshape(28, 28)


@dataclass
class Fourier:
    """A printable key, including possible alternative training dictionaries."""

    lattice: Lattice
    template: np.ndarray
    kernel: np.ndarray
    w: np.ndarray

    @classmethod
    def build(cls, key, book=None):
        key = key.encode("ascii") if isinstance(key, str) else key
        w = (
            weights(key) / float(2**63)
            if book is None
            else np.asarray(book, dtype=float)[np.frombuffer(key, np.uint8) - 32].T
        )
        kernel = (w @ basis(len(key))).reshape(10, 4, 28, 28)
        lat = Lattice.from_kernel(kernel)
        _, yy, yx, xx = kernel.transpose(1, 0, 2, 3)
        # Fourier coefficient fields for ink density, isotropic energy,
        # and the two anisotropic components of the structure tensor.
        # The last three are a slowly varying approximation to the bonds.
        field = np.stack(
            [lat.site.reshape(10, 28, 28), -(yy + xx) / 2, (xx - yy) / 2, -yx / 2]
        )
        return cls(lat, field, kernel, w)

    def scores(self, x):
        return self.lattice.scores(x)

    def gradient(self, x):
        return self.lattice.gradient(x)


def structure(x):
    """Ink squared, total edge energy, and the two orientation coordinates."""
    y, d = np.gradient(x, axis=(-2, -1))
    return np.stack([x * x, y * y + d * d, y * y - d * d, 2 * y * d], axis=1)
