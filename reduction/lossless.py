"""Store any 54 printable characters in 45 bytes. NumPy-only inference."""

from pathlib import Path

import numpy as np

from reduction.engine import compile_bands, evaluate, expansion, fields


def pack(code):
    if len(code) != 54 or not all(32 <= c <= 126 for c in code):
        raise ValueError("Expected 54 printable bytes")
    v = 0
    for c in code:
        v = v * 95 + c - 32
    return v.to_bytes(45, "big")


def unpack(buf):
    if len(buf) != 45:
        raise ValueError("Expected 45 bytes")
    value = int.from_bytes(buf, "big")
    out = bytearray(54)
    for i in reversed(range(54)):
        value, k = divmod(value, 95)
        out[i] = k + 32
    if value:
        raise ValueError("Invalid base-95 payload")
    return bytes(out)


def build(buf=None):
    """Return the 147-byte model's scores. Smallest wins. Compile once."""
    if buf is None:
        buf = (Path(__file__).parent / "weights" / "printable45.bin").read_bytes()
    values = np.frombuffer(unpack(buf), dtype=np.uint8).astype(np.int64)
    # NumPy signed integer wraparound is part of the published model.
    w = values ** np.arange(11, 21, dtype=np.int64)[:, None] / float(2**63)
    idx, e = expansion(43)
    # Absorb the 11 dependent coordinates before making the spatial filters.
    reduced = np.zeros_like(w)
    reduced[:, idx] = w @ e
    compiled = compile_bands(fields(reduced))

    def scores(images):
        return evaluate(images, *compiled)

    scores.cache_bytes = compiled[0].nbytes
    return scores
