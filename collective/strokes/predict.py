"""Forecast patch turns before evaluating an edited image.

All forecasts use only the unedited patch, position, turn angle, unedited scores
and the indicated templates. A context correction uses the gradient at the
exterior image. For the quadratic models this computes exactly the terms
joining the patch to its surroundings. It cannot recover patch self-energy.
"""

from dataclasses import dataclass

import numpy as np

from collective.strokes.fields import structure


def center(s):
    return s - s.mean(axis=-1, keepdims=True)


@dataclass
class Edit:
    x: np.ndarray
    patch: np.ndarray
    row: np.ndarray
    col: np.ndarray
    index: tuple

    @classmethod
    def choose(cls, x, n=5, rows=None, cols=None):
        """The strongest gradient-energy square. Ties go to the first in row order."""
        if n % 2 != 1 or not 1 <= n <= 19:
            raise ValueError("Use an odd side from 1 to 19")
        if rows is None:
            dy, dx = np.gradient(x, axis=(1, 2))
            # Exact integer energies for input samples that are multiples of 1/255.
            energy = np.rint(510 * dy) ** 2 + np.rint(510 * dx) ** 2
            w = np.lib.stride_tricks.sliding_window_view(
                energy[:, 3:-3, 3:-3], (n, n), axis=(1, 2)
            )
            flat = w.sum(axis=(-2, -1)).reshape(len(x), -1)
            rows, cols = np.unravel_index(flat.argmax(1), w.shape[1:3])
            rows = rows + 3 + n // 2
            cols = cols + 3 + n // 2
        half = n // 2
        assert np.min([rows, cols]) >= 3 + half and np.max([rows, cols]) <= 24 - half
        q = np.arange(-half, half + 1)
        idx = (
            np.arange(len(x))[:, None, None],
            rows[:, None, None] + q[None, :, None],
            cols[:, None, None] + q[None, None, :],
        )
        return cls(x, x[idx], rows, cols, idx)

    def moved(self, turns):
        return np.rot90(self.patch, turns, axes=(1, 2))

    def apply(self, turns):
        result = self.x.copy()
        result[self.index] = self.moved(turns)
        return result

    def tensor(self):
        """Moments of the isolated original patch, including its one-pixel edge halo."""
        z = np.pad(self.patch, ((0, 0), (2, 2), (2, 2)))
        return structure(z)[:, :, 1:-1, 1:-1]

    def local(self, template):
        n = self.patch.shape[-1]
        q = np.arange(-n // 2, n // 2 + 2)
        r = self.row[:, None, None] + q[None, :, None]
        c = self.col[:, None, None] + q[None, None, :]
        return template[:, :, r, c].transpose(2, 0, 1, 3, 4)

    def gradients(self, model):
        """Local linear response at the original and at the exterior-only image."""
        return model.lattice.patch_gradients(self.x, self.index)


def forecast(edit, model, turns=(1, 2, 3)):
    """Predict centered score changes for specified counterclockwise turns."""
    gradients, coupling = edit.gradients(model)
    m = edit.tensor()
    fields = edit.local(model.template)
    half = fields.shape[-1] // 2
    axis = fields[:, 2:]
    m0 = m[:, 2:].sum((-1, -2))
    radial = np.einsum("nf,nfk->nk", m0, axis[:, :, :, half, half])
    averaged = np.einsum("nf,nfk->nk", m0, axis[:, :, :, 1:-1, 1:-1].mean((-1, -2)))
    predictions = {}
    for turn in turns:
        spin = (-1) ** turn
        delta = edit.moved(turn) - edit.patch
        seam = np.einsum("nhwk,nhw->nk", coupling, delta)
        linear = np.einsum("nhwk,nhw->nk", gradients, delta)
        pullback = np.rot90(fields, -turn, axes=(-2, -1))
        terms = np.einsum("nfkhw,nfhw->nfk", pullback - fields, m)
        ink = terms[:, 0]
        edge = terms[:, 1]
        transport = np.einsum("nfkhw,nfhw->nk", spin * pullback[:, 2:] - axis, m[:, 2:])
        scalar = seam + ink + edge
        predictions[turn] = {
            k: center(s)
            for k, s in {
                "stay": np.zeros_like(seam),
                "linear": linear,
                "seam": seam,
                "edge": edge,
                "scalar": scalar,
                "two_only": (spin - 1) * radial,
                "two_plus_seam": (spin - 1) * radial + seam,
                "two_plus_scalar": (spin - 1) * radial + scalar,
                "averaged": (spin - 1) * averaged + scalar,
                "transport": transport + scalar,
            }.items()
        }
    return predictions


def erase(edit, model):
    """Predict erasing the selected patch, retaining the same scalar controls."""
    gradients, coupling = edit.gradients(model)
    m = edit.tensor()
    fields = edit.local(model.template)
    seam = -np.einsum("nhwk,nhw->nk", coupling, edit.patch)
    linear = -np.einsum("nhwk,nhw->nk", gradients, edit.patch)
    terms = -np.einsum("nfkhw,nfhw->nfk", fields, m)
    scalar = seam + terms[:, 0] + terms[:, 1]
    h = fields.shape[-1] // 2
    radial = -np.einsum("nf,nfk->nk", m[:, 2:].sum((-1, -2)), fields[:, 2:, :, h, h])
    return {
        k: center(a)
        for k, a in {
            "stay": np.zeros_like(seam),
            "linear": linear,
            "seam": seam,
            "edge": terms[:, 1],
            "scalar": scalar,
            "two_plus_scalar": scalar + radial,
            "transport": terms.sum(1) + seam,
        }.items()
    }
