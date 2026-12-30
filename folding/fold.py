"""Reduce the first three measurements to one using their exact symmetry."""

import json
from pathlib import Path

import numpy as np

from golf.entries import SHORT, program
from seed import weights

ROOT = Path(__file__).parent
PRINTABLE = bytes(range(32, 127))


def columns(code):
    return weights(code).astype(float).T / 2**63


def compact_key():
    """Drop the common offset across digits, then quantize one folded column."""
    c = columns(SHORT[:3])
    target = c[1] + c[2] - 2 * c[0]
    delta = columns(PRINTABLE) - target
    errors = np.linalg.norm(delta - delta.mean(1, keepdims=True), axis=1)
    best, second = np.argsort(errors)[:2]
    selected = PRINTABLE[best]
    return bytes([selected]) + SHORT[3:], {
        "character": chr(selected),
        "centered_error": float(errors[best]),
        "runner_up": chr(PRINTABLE[second]),
        "runner_up_error": float(errors[second]),
    }


def entry(key):
    n = 54 - len(key)
    if n not in (2, 5):
        raise ValueError("Expected a 52- or 49-character key")
    return program(key, end=f"))).T[:3,:3].flat[{n}:])".encode())


def check(f, truth):
    """No assumptions about padding. Use the original score scale divided by 2**63."""
    short = columns(SHORT)
    key, _ = compact_key()
    assert key == b"u" + SHORT[3:]
    assert np.array_equal(short[0], short[2])
    assert np.count_nonzero(short[0, 2:]) == 0
    np.testing.assert_allclose(f[:, 1], f[:, 2], rtol=0, atol=2.0e-11)
    before = f @ short
    after = f[:, 2:] @ columns(key)
    diff = (f[:, 0] + f[:, 2])[:, None] * short[0]
    np.testing.assert_allclose(before - after, diff, rtol=0, atol=2.0e-10)
    p = before.argmin(1)
    q = after.argmin(1)
    changed = p != q
    assert np.all((p < 2) | (q < 2) | ~changed)
    return {
        "count": len(f),
        "different": int(changed.sum()),
        "lost": int(np.sum(changed & (p == truth))),
        "fixed": int(np.sum(changed & (q == truth))),
        "original_correct": int(np.sum(p == truth)),
        "folded_correct": int(np.sum(q == truth)),
        "max_score_identity_error": float(np.max(abs(before - after - diff))),
        "max_equal_feature_error": float(np.max(abs(f[:, 1] - f[:, 2]))),
        "nonzero_first_triple_sum": int((abs(f[:, :3].sum(1)) > 1.0e-9).sum()),
    }


if __name__ == "__main__":
    key, stats = compact_key()
    raw = entry(key)
    assert len(raw) == 149
    print(json.dumps(stats, indent=2))
    print(raw.decode())
