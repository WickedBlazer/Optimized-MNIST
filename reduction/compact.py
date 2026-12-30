"""A 42, 52 or 105 byte packed readout and a NumPy-only evaluator.

The byte count refers to one learned payload, excluding the fixed Python
code. The three formats share a feature transform and slant correction.
"""

from pathlib import Path

import numpy as np

from reduction.geometry import deskew

ROOT = Path(__file__).parent


def payload(n=42):
    filename = "two_bit105.bin" if n == 105 else f"signs{n}.bin"
    return (ROOT / "weights" / filename).read_bytes()


def _layout(size):
    if size == 42:
        return 33, 4, (3, 4, 5, 6)
    if size == 52:
        return 41, 5, (8, 12)
    raise ValueError("Expected 42 or 52 bytes")


def pack(signs, dc, den):
    """Pack 9 independent signs per row. Class 1 is the DC reference."""
    signs = np.asarray(signs)
    dc = np.asarray(dc)
    size = {33: 42, 41: 52}[len(signs)]
    rows, bits, dens = _layout(size)
    if signs.shape != (rows, 10) or not np.isin(signs, [-1, 1]).all():
        raise ValueError("Invalid sign matrix")
    prod = signs.prod(1)
    if np.any(prod != prod[0]):
        raise ValueError("Row parities must agree")
    if (
        dc.shape != (10,)
        or dc[1] != 0
        or not np.isin(dc, np.arange(-(1 << (bits - 1)), 1 << (bits - 1))).all()
    ):
        raise ValueError("Invalid DC grid")
    val = int(prod[0] < 0) * len(dens) + dens.index(den)
    for a in np.delete(dc, 1):
        val = (val << bits) + int(a) + (1 << (bits - 1))
    for flag in (signs[:, :9] > 0).ravel():
        val = 2 * val + int(flag)
    return val.to_bytes(size, "big")


def unpack(buf):
    rows, bits, dens = _layout(len(buf))
    v = int.from_bytes(buf, "big")
    z = np.empty((rows, 10), int)
    for i in reversed(range(rows)):
        for j in reversed(range(9)):
            z[i, j] = 2 * (v & 1) - 1
            v >>= 1
    dc = np.zeros(10, int)
    for i in reversed(range(10)):
        if i == 1:
            continue
        dc[i] = (v % (1 << bits)) - (1 << (bits - 1))
        v >>= bits
    parity, idx = divmod(v, len(dens))
    z[:, 9] = (1 - 2 * parity) * np.prod(z[:, :9], axis=1)
    return z, dc, dens[idx]


def projection(size):
    """Select and combine rows. Row vectors of length 54 multiply this on the right."""
    eye = np.eye(54)
    rows = [eye[0], eye[3]]
    for k in range(6, 54, 6):
        if size == 42:
            rows.extend([eye[k], eye[k + 1] - eye[k + 2], eye[k + 3], eye[k + 4]])
        elif size == 52:
            rows.extend(eye[k : k + 5])
        else:
            raise ValueError("Unknown payload length")
    return np.stack(rows, axis=1)


def unpack_two_bit(payload):
    if len(payload) != 105:
        raise ValueError("Expected 105 bytes")
    z = np.frombuffer(payload, dtype=np.uint8).astype(int)
    return 2 * ((z[:, None] >> np.array([6, 4, 2, 0])) & 3).reshape(42, 10) - 3


def decode(buf):
    if len(buf) == 105:
        return projection(52) @ unpack_two_bit(buf)
    signs, dc, den = unpack(buf)
    return projection(len(buf)) @ np.vstack([dc / den, signs])


def literal(image, buf):
    """Reference single-image path with explicit FFT. Input levels 0..1 or 0..255."""
    q = deskew(np.asarray(image, dtype=float), amount=0.75)
    d = np.gradient
    return np.fft.irfftn(q * d(d(q))).T[:3, :3].ravel() @ decode(buf)


def build(buf):
    """Return a callable. Its coefficients are computed once from the packed bytes."""
    from reduction.engine import compile_bands, evaluate, fields

    # Center by class 1 to remove a full row of coefficients.
    w = decode(buf).T
    weights = np.delete(w - w[1], 1, axis=0)
    compiled = compile_bands(fields(weights))

    def logits(image):
        g = evaluate(deskew(np.asarray(image, dtype=float), amount=0.75), *compiled)
        s = np.zeros((*g.shape[:-1], 10))
        s[..., 0] = g[..., 0]
        s[..., 2:] = g[..., 1:]
        return s

    logits.cache_bytes = compiled[0].nbytes
    return logits
