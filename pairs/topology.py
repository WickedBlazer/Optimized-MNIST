"""Integer counterexamples to decoding topology from all 54 features."""

import json

import numpy as np
from scipy.ndimage import generate_binary_structure, label

from model import W
from pairs.handwriting import OUT, literal
from pairs.population import GRID, matrices

A = 2 + 7 * np.arange(4)


def family(bits):
    """Eight independent choices of where to put four bridges in a slot."""
    x = np.zeros((28, 28), dtype=np.uint8)
    x[1:27, 2:26] = 255
    x[[6, 13, 20], 2:25] = 0
    for i, col in enumerate(range(3, 25, 3)):
        x[:, col] = 0
        x[A - 1, col] = 255
        x[A + 2 if bits & (1 << i) else A, col] = 255
    return x


def integer_tensor(img):
    """Return exactly 4 I grad(grad(I)), including one-sided borders."""

    def twice(v, axis):
        first = np.moveaxis(v, axis, 0)
        out = np.empty_like(first)
        out[1:-1] = first[2:] - first[:-2]
        out[0] = 2 * (first[1] - first[0])
        out[-1] = 2 * (first[-1] - first[-2])
        return np.moveaxis(out, 0, axis)

    x = img.astype(np.int64)
    dx = np.stack([twice(x, j) for j in range(2)])
    return x * np.stack([twice(dx, j) for j in range(3)])


def topology(x, fg=1):
    return (
        label(x, generate_binary_structure(2, fg))[1],
        label(x == 0, generate_binary_structure(2, 3 - fg))[1] - 1,
    )


def check():
    tensor0 = integer_tensor(family(0))
    base = literal(family(0) / 255)
    assert np.linalg.norm(base) > 0
    # The integer equality below propagates this one winner to all shapes.
    H, count = matrices()
    m = family(0).astype(np.int64).ravel()
    scores = [int(m @ (h @ m)) for h in H]
    gap = min(scores[:9]) - scores[9] - 2 * count * 255**2
    assert gap > 0
    shapes = set()
    leakage = 0.0
    for n in range(256):
        x = family(n)
        shapes.add(x.tobytes())
        tensor = integer_tensor(x)
        assert np.array_equal(tensor, 4 * x.astype(float) * np.gradient(np.gradient(x)))
        delta = tensor - tensor0
        # Seven-periodic changes eliminate vertical modes 1 and 2,
        # and zero column sums eliminate mode 0 before any other transform.
        assert np.array_equal(delta, np.roll(delta, 7, axis=2))
        assert not delta.sum(axis=2).any()
        for fg in (1, 2):
            assert topology(x, fg) == (1, 4 * n.bit_count())
        f = literal(x / 255)
        leakage = max(leakage, abs(f - base).max())
        assert (W @ f).argmin() == 9
    assert len(shapes) == 256 and leakage < 1e-11
    return {
        "unique": len(shapes),
        "prediction": 9,
        "margin_proof_scale_lower": gap / GRID,
        "max_fft_mismatch": float(leakage),
        "hole_counts": list(range(0, 33, 4)),
        "features": base.tolist(),
    }


if __name__ == "__main__":
    result = check()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "topology.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Verified all 256 shapes")
