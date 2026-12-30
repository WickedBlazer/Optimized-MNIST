"""Replicate the previously reported MNIST test-set observations from the prompt.

Run from the repository root with data/mnist.npz in place. No fitting, tuning,
or loading of training images. Feature numbers in text are one-based.
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

CRANMER = b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"
SHORT = b" u (:&hIWY!Wra./QZK1I-ffSx{3*}skoQS+&zwO0z&SsG}].b%Sv~"
PRINTABLE = bytes(range(32, 127))


def weights(code):
    """Class rows 0..9 correspond to exponents 11..20. Overflow is intentional."""
    return (
        np.asarray(list(code), dtype=np.int64)
        ** np.arange(11, 21, dtype=np.int64)[:, None]
    )


def features(image):
    """Literal 57-feature version. The shorter classifier takes the first 54."""
    x = np.asarray(image, dtype=np.float64)
    d = np.gradient
    return np.fft.irfftn(x * d(d(x))).T[:, :3].flat[:57]


def direct_triplet(images):
    """Evaluate f52, f53, f54 independently, without a Fourier transform.

    At output b=1, differencing the two input gradient channels removes
    the first (channel-derivative) slice. For the remaining two slices
    use cos(2π/3)=cos(4π/3)=-1/2 and sin(2π/3)=-sin(4π/3)=√3/2.
    NumPy's end columns have multiplicity one. Gradients use one-sided
    differences at each boundary, including in the second application.
    """
    x = np.asarray(images, dtype=np.float64)
    dy, dx = np.gradient(x, axis=(-2, -1))
    a, b = np.gradient(dy - dx, axis=(-2, -1))
    row, col = np.indices((28, 28))
    angle = 2 * np.pi * (col / 27 + row / 14)
    scale = np.where((col == 0) | (col == 27), 1, 2) / (3 * 2 * 28 * 54)
    c = (x * (a + b) * scale * np.cos(angle)).sum(axis=(-2, -1))
    t = np.sqrt(3) / 2 * (x * (a - b) * scale * np.sin(angle)).sum(axis=(-2, -1))
    return np.stack([c, -c / 2 - t, -c / 2 + t], axis=-1)


def ending_counts(f, labels, batch=1000):
    """Correct predictions for *every* pair of printable final bytes.

    Evaluate the constant prefix once. Within each image block, broadcast
    one variable byte over the other and take argmin over all ten classes.
    """
    prefix = f[:, :52] @ weights(SHORT[:52]).T
    table = weights(PRINTABLE).T.astype(np.float64)
    counts = np.zeros((95, 95), dtype=np.int64)
    for start in range(0, len(f), batch):
        sl = slice(start, start + batch)
        last = f[sl, 53, None] * table[:, None, :]
        for i, w in enumerate(table):
            head = prefix[sl] + f[sl, 52, None] * w
            pred = (head + last).argmin(axis=2)
            counts[i] += (pred == labels[sl]).sum(axis=1)
    return counts


def binary_summary(t, labels):
    """Mann–Whitney AUC with half-credit for ties, and plug-in MI in bits."""
    mask = (labels == 3) | (labels == 9)
    is3 = labels[mask] == 3
    score = t[mask]
    n = int(is3.sum())
    m = len(score) - n
    pairs = rankdata(score, method="average")[is3].sum() - n * (n + 1) / 2
    assert np.all(score != 0)
    # Rows true 3,9. Columns T>0,T<0.
    counts = np.zeros((2, 2), dtype=np.int64)
    np.add.at(counts, ((~is3).astype(int), (score < 0).astype(int)), 1)
    p = counts / counts.sum()
    independent = p.sum(axis=1, keepdims=True) * p.sum(axis=0, keepdims=True)
    nz = p > 0
    mi = np.sum(p[nz] * np.log2(p[nz] / independent[nz]))
    return {
        "n3": n,
        "n9": m,
        "auc_3_positive": float(pairs / (n * m)),
        "pairs": int(n * m),
        "pairs_credit": float(pairs),
        "sign_counts_rows_3_9_cols_pos_neg": counts.tolist(),
        "sign_accuracy": float(p.trace()),
        "sign_mi_bits": float(mi),
    }


def main():
    with np.load("data/mnist.npz", allow_pickle=False) as data:
        x, y = data["x_test"], data["y_test"]
    assert x.shape == (10000, 28, 28) and x.dtype == np.uint8
    assert y.shape == (10000,)
    assert (len(CRANMER), len(SHORT)) == (57, 54)
    # Cross-check machine overflow with explicit arithmetic, and use nonblank
    # borders to test both endpoint multiplicity and one-sided differences.
    signed = [
        [(pow(b, k, 2**64) + 2**63) % 2**64 - 2**63 for b in PRINTABLE]
        for k in range(11, 21)
    ]
    np.testing.assert_array_equal(weights(PRINTABLE), signed)
    check = np.random.default_rng(1998).random((20, 28, 28))
    np.testing.assert_allclose(
        direct_triplet(check), [features(a)[51:54] for a in check], rtol=0, atol=1e-15
    )
    f = np.stack([features(image) for image in x])

    def correct(code):
        pred = (f[:, : len(code)] @ weights(code).T).argmin(axis=1)
        return int((pred == y).sum())

    hits = {
        "cranmer_57": correct(CRANMER),
        "short_54": correct(SHORT),
        "swapped_54": correct(SHORT[:-2] + b"~v"),
    }
    assert hits == {"cranmer_57": 9511, "short_54": 9526, "swapped_54": 8529}, hits

    # Compare the DFT formula on the [0,1] scale with the literal expression.
    # Quadratic homogeneity makes dividing the features by 255² equivalent.
    observed = f[:, 51:54] / 255**2
    direct = np.vstack([direct_triplet(block / 255) for block in np.array_split(x, 40)])
    np.testing.assert_allclose(observed, direct, rtol=0, atol=1e-15)
    np.testing.assert_allclose(observed.sum(axis=1), 0, rtol=0, atol=1e-15)
    t = (observed[:, 2] - observed[:, 1]) / 2
    pair = binary_summary(t, y)
    assert round(pair["auc_3_positive"], 4) == 0.9979
    assert round(pair["sign_mi_bits"], 3) == 0.819

    # Cast before subtracting, since differences of signed weights can overflow.
    w = weights(SHORT).astype(np.float64)[:, -3:] / 2**63
    coeff = np.column_stack([w[:, 1] + w[:, 2] - 2 * w[:, 0], w[:, 2] - w[:, 1]])
    counts = ending_counts(f, y)
    i, j = (ch - 32 for ch in b"v~")
    assert counts[i, j] == hits["short_54"] and counts[j, i] == hits["swapped_54"]
    best = [chr(a + 32) + chr(b + 32) for a, b in np.argwhere(counts == counts.max())]
    assert best == ["v~"], best
    second = int(np.sort(counts.ravel())[-2])
    runners = [chr(a + 32) + chr(b + 32) for a, b in np.argwhere(counts == second)]
    assert all(
        correct(SHORT[:-2] + ending.encode("ascii")) == second for ending in runners
    )
    results = {
        "split": "canonical MNIST test",
        "n": len(y),
        "correct": hits,
        "triplet_max_abs_error_unit_inputs": float(np.abs(observed - direct).max()),
        "triplet_max_abs_sum_unit_inputs": float(np.abs(observed.sum(axis=1)).max()),
        "T_3_vs_9": pair,
        "last_3_weights_over_2pow63": w.tolist(),
        "MT_coefficients_over_2pow63": coeff.tolist(),
        "MT_score9_minus_score3_over_2pow63": (coeff[9] - coeff[3]).tolist(),
        "endings": {
            "count": int(counts.size),
            "max_correct": int(counts.max()),
            "maximizers": best,
            "runner_up_correct": second,
            "runners_up": runners,
            "table": "ending_counts.csv (row byte 53, column byte 54, ASCII 32..126)",
        },
    }
    out = Path("results")
    out.mkdir(exist_ok=True)
    np.savetxt(out / "ending_counts.csv", counts, fmt="%d", delimiter=",")
    (out / "seed.json").write_text(json.dumps(results, indent=2) + "\n")
    print("Test-set replication:", hits, pair, results["endings"])


if __name__ == "__main__":
    main()
