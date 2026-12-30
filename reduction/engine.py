"""Fixed spatial transforms for arbitrary linear readouts. NumPy only."""

import numpy as np

Y, X = np.indices((28, 28))
H = np.where((X == 0) | (X == 27), 0.5, 1.0)


def expansion(size):
    """F = E @ z. 43 works for any border, 42 for zero first-derivative DC."""
    assert size in (42, 43)
    keep = ([0, 1, 3] if size == 43 else [0, 3]) + [
        i for i in range(6, 54) if i % 6 != 5
    ]
    E = np.zeros((54, size))
    E[keep] = np.eye(size)
    if size == 42:
        E[1] = -0.5 * E[0]
    E[2] = E[1]
    E[4] = E[5] = -0.5 * E[3]
    for j in range(11, 54, 6):
        E[j] = -E[j - 1] - E[j - 2]
    return np.array(keep), E


def fields(weights):
    """Coefficients of I * (Dx-Dy)I, I*Dyy I, I*Dyx I, I*Dxx I."""
    u, v, b, r = np.indices((3, 3, 2, 3)).reshape(4, -1, 1, 1)
    phase = 2 * np.pi * (X * u / 54 + Y * v / 28)
    sign = (-1.0) ** b
    c0, c1, c2 = [
        2 * H / np.sqrt(3) * np.cos(phase + j * r * 2 * np.pi / 3) for j in range(3)
    ]
    basis = np.stack([(1 + sign) * c0, c1, sign * c1 + c2, sign * c2], axis=1)
    return np.einsum("ij,jabc->iabc", weights, basis, optimize=True)


# In row-major order these are self, one/two steps horizontally, two
# diagonals, and one/two steps vertically. Spurious row wraps get weight zero.
OFFSETS = (0, 1, 2, 27, 28, 29, 56)
BLOCK = 16
SCALE = 9072 / np.sqrt(3)


def compile_bands(fields):
    """Return packed coefficients C and the input/output slices for each band.

    D is exactly NumPy's 1D difference operator, including the one-sided
    boundary rows. Form only needed entries of the quadratic score matrices.
    """
    d = np.gradient(np.eye(28), axis=0)
    dd = d @ d

    def directed(p, q):
        y, x = divmod(p, 28)
        r, c = divmod(q, 28)
        a, b, g, h = fields[:, :, y, x].transpose(1, 0, 2)
        return (
            a * (d[x, c] * (y == r) - d[y, r] * (x == c))
            + b * dd[y, r] * (x == c)
            + g * d[y, r] * d[x, c]
            + h * dd[x, c] * (y == r)
        )

    pieces, slices, start = [], [], 0
    for offset in OFFSETS:
        n = 784 - offset
        p = np.arange(n)
        q = p + offset
        band = directed(p, q)
        if offset:
            band += directed(q, p)  # x_p x_q = x_q x_p
        pieces.append(band)
        slices.append((slice(0, n), slice(offset, 784), slice(start, start + n)))
        start += n
    return np.ascontiguousarray(np.concatenate(pieces, axis=1)), tuple(slices)


def evaluate(images, coefficients, slices):
    """One image (28,28) -> (C,), or a batch (N,28,28) -> (N,C).
    C counts the output coefficient rows.

    No transforms, powers or derivatives are evaluated per image. The largest
    temporary is BLOCK * 5345 doubles. Flat images give zero scores exactly,
    avoiding floating cancellation that would otherwise break the 10-way tie.
    """
    x = np.asarray(images, dtype=np.float64)
    if x.ndim not in (2, 3) or x.shape[-2:] != (28, 28):
        raise ValueError("Expected (28,28) or (N,28,28)")
    if x.ndim == 2:
        u = x.ravel()
        if np.all(u == u[0]):
            return np.zeros(len(coefficients))
        products = np.empty(coefficients.shape[1])
        for i, j, k in slices:
            np.multiply(u[i], u[j], out=products[k])
        return coefficients @ products
    x = x.reshape(len(x), 784)
    result = np.empty((len(x), len(coefficients)))
    workspace = np.empty((min(BLOCK, len(x)), coefficients.shape[1]))
    for start in range(0, len(x), BLOCK):
        u = x[start : start + BLOCK]
        products = workspace[: len(u)]
        for i, j, k in slices:
            np.multiply(u[:, i], u[:, j], out=products[:, k])
        np.matmul(products, coefficients.T, out=result[start : start + BLOCK])
        result[start : start + BLOCK][np.all(u == u[:, :1], axis=1)] = 0
    return result
