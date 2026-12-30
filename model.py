"""Decode all scores into spatial fields. Coordinates are (row y, column x)."""

import numpy as np

CODE = b" u (:&hIWY!Wra./QZK1I-ffSx{3*}skoQS+&zwO0z&SsG}].b%Sv~"
W = (np.array(list(CODE), dtype=np.int64) ** np.arange(11, 21)[:, None]) / float(2**63)
BETA = W[:, 53] - W[:, 52]
Y, X = np.indices((28, 28))
H = np.where((X == 0) | (X == 27), 0.5, 1.0)
PHASE = 2 * np.pi * (X / 27 + Y / 14)
SINE = np.sin(PHASE)


# Scores and features below scaled by 9072/sqrt(3), images on [0,1].
# Thus T = sum H sin(phase) image (Dy-Dx)^2 image.
def fields(weights=W):
    """Coefficients of I * (Dx-Dy)I, I*Dyy I, I*Dyx I, I*Dxx I."""
    u, v, b, r = np.indices((3, 3, 2, 3)).reshape(4, -1, 1, 1)
    phase = 2 * np.pi * (X * u / 54 + Y * v / 28)
    sign = (-1.0) ** b
    c0, c1, c2 = [
        2 * H / np.sqrt(3) * np.cos(phase + j * r * 2 * np.pi / 3) for j in range(3)
    ]
    basis = np.stack([(1 + sign) * c0, c1, sign * c1 + c2, sign * c2], axis=1)
    return np.einsum("ij,jabc->iabc", weights, basis, optimize=True)


K = fields()


def derivatives(a):
    return np.gradient(a, axis=(-2, -1))


def maps(a):
    """Batch of 4 exact fields, corresponding first derivative approximation, and T."""
    y, x = derivatives(a)
    yy, yx = derivatives(y)
    xy, xx = derivatives(x)
    exact = np.stack([a * (x - y), a * yy, a * (yx + xy) / 2, a * xx], axis=1)
    approx = np.stack([a * (x - y), -y * y, -y * x, -x * x], axis=1)
    t = (H * SINE * a * (yy - xy - yx + xx)).sum(axis=(-2, -1))
    return exact, approx, t


def score(m, kernel=K):
    return m.reshape(len(m), -1) @ kernel.reshape(len(kernel), -1).T


def moments(a):
    """Return Z (exact), V (edge), trace, cross, ink and scores."""
    exact, approx, t = maps(a)
    phase = H * np.exp(1j * PHASE)

    def project(q):
        return (q * phase).sum(axis=(-2, -1))

    z = project(exact[:, 1] + exact[:, 3] - 2 * exact[:, 2])
    np.testing.assert_allclose(z.imag, t, atol=2e-13)
    trace = approx[:, 1] + approx[:, 3]
    cross = -2 * approx[:, 2]
    v = project(trace + cross)
    return {
        "z": z,
        "v": v,
        "trace": project(trace).imag,
        "cross": project(cross).imag,
        "ink": -project(a * a).imag,
        "scores": score(exact),
        "edge_scores": score(approx),
    }


def shift(a, dy, dx):
    """Zero-fill integer shift in the original frame, no wraparound."""
    b = np.roll(a, (dy, dx), axis=(1, 2))
    if dy > 0:
        b[:, :dy] = 0
    if dy < 0:
        b[:, dy:] = 0
    if dx > 0:
        b[:, :, :dx] = 0
    if dx < 0:
        b[:, :, dx:] = 0
    return b


def mirror(a, width):
    """Reflect the most energetic interior square of each image horizontally."""
    from numpy.lib.stride_tricks import sliding_window_view

    y, x = derivatives(a)
    # Summed areas on integer pixel units avoid ties broken by roundoff.
    energy = np.rint((y * y + x * x) * (2 * 255) ** 2).astype(np.int64)
    windows = sliding_window_view(energy[:, 3:-3, 3:-3], (width, width), axis=(1, 2))
    strength = windows.sum(axis=(-2, -1))
    r, c = np.unravel_index(strength.reshape(len(a), -1).argmax(1), strength.shape[1:])
    i, j = np.indices((width, width))
    idx = (
        np.arange(len(a))[:, None, None],
        r[:, None, None] + 3 + i,
        c[:, None, None] + 3 + j,
    )
    b = a.copy()
    b[idx] = a[idx][:, :, ::-1]
    return b, r + 3, c + 3
