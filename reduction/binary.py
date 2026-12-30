"""Power-free readouts for the 42-coordinate basis. Predict by argmax.

Sizes count *all* weights and metadata. The extractor, algorithm and decoder
are fixed runtime code, excluded from these counts. No trained bias or scale
is loaded from an external file. The 54-byte readout is a selected witness,
with no search routine required for evaluation. Its original exploratory
optimizer is not part of this module. The two-bit trainer is included.

Mixed-precision search history (informational)
---------------------------------------------
The final search followed experiments with full binary and ternary rows,
alternative bases and DC precision. We dropped rows 15 and 20 and minimized
a quadratic teacher approximation, with metric below (ridge .02 instead of
.04). Eliminating the unrounded first row by a Schur complement leaves
39 rows of ten signs. In the last batch, 40 starts used scales 6.5, 7.5,
8.5 and 9 cyclically and heat-bath updates over 1024 row patterns, 140
sweeps cooling geometrically from 10 to .02. Among starts with DC span
below 3.9 we refined the nine most accurate on the training set. For each
class, search for beneficial one- and two-sign flips after centering the
columns against DC. Use a clipped margin loss, nine sweeps with the margin
decreasing from .18 to .04 and a small offset search. The selected start
(index 5, scale 7.5) had a class-independent row 16, removable for argmax.
Subtract the minimum first-row weight, round to multiples of one quarter
and clip to [0, 7/4]. The validation set informed the choice of model.
This history does not claim bitwise reproducibility of the exploratory fit.
"""
import numpy as np
from scipy.special import softmax
from reduction.basis import expansion
from reduction.fit import fit, normalize

# Starting from a regularized logistic teacher on training rows 0:50000,
# search signs on a quadratic approximation to its loss, then refine via
# single and paired flips within a class on a clipped multiclass hinge.
# The first coefficient relieves the score offset and is separately rounded.
# Two rows were pruned; a third all-equal row shifts every score identically.
# Selection used 50000:60000 (including tuning the DC quantization).
PAYLOAD = bytes.fromhex(
    "3d05117586a91cb6ac47ef13b2655dc25d1e5d7ad7a35520cafca4dd"
    "ade2872f70755e4db382ba92d2fa3f0aa17e69e1ff2e0654c483"
)


def decode(payload=PAYLOAD):
    """3 six-bit row indices, 4-bit denominator, 10 three-bit DC values,
    then 38×10 signs in row-major order. All indices are zero-based.
    """
    if len(payload) != 54:
        raise ValueError("Expected 54 bytes")
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8)).astype(int)
    omit = bits[:18].reshape(3, 6) @ [32, 16, 8, 4, 2, 1]
    denominator = bits[18:22] @ [8, 4, 2, 1]
    keep = np.setdiff1d(np.arange(1, 42), omit)
    if not denominator or len(keep) != 38:
        raise ValueError("Bad denominator or omitted rows")
    w = np.zeros((42, 10))
    w[0] = (bits[22:52].reshape(10, 3) @ [4, 2, 1]) / denominator
    w[keep] = 2 * bits[52:].reshape(38, 10) - 1
    return w


def pack_two_bit(q):
    """42×10 values from {-3,-1,1,3} in 105 bytes."""
    z = np.asarray(q)
    if z.shape != (42, 10) or not np.isin(z, [-3, -1, 1, 3]).all():
        raise ValueError("Expected a 42 by 10 two-bit weight matrix")
    a = (z.astype(int).reshape(-1, 4) + 3) // 2
    return (a @ [64, 16, 4, 1]).astype(np.uint8).tobytes()


def unpack_two_bit(payload):
    z = np.frombuffer(payload, dtype=np.uint8).astype(int)
    return 2 * ((z[:, None] >> np.array([6, 4, 2, 0])) & 3).reshape(42, 10) - 3


def metric(x, w):
    """Softened multinomial Fisher metric for quantization."""
    q = softmax(x @ w / 1.5, axis=1)
    h = np.empty((42, 10, 42, 10))
    for a in range(10):
        for b in range(a + 1):
            weight = q[:, a] * ((a == b) - q[:, b])
            h[:, a, :, b] = h[:, b, :, a] = x.T @ (x * weight[:, None])
    return h.reshape(420, 420) + 0.04 * np.eye(420)


def nearest(w, h, scale):
    """Nearest-plane rounding in descending teacher-magnitude order.

    L is lower triangular with H_permuted = L.T @ L. Given preceding
    errors, choose the nearest code to cancel the current entry of L e.
    """
    v = w.ravel() / scale
    order = np.random.default_rng(135).permutation(len(v))
    order = order[np.argsort(-abs(v[order]), kind="stable")]
    a = h[order][:, order]
    lower = np.linalg.cholesky(a[::-1, ::-1])[::-1, ::-1].T
    r = v[order]
    err = np.zeros_like(v)
    out = np.empty_like(v)
    for i, k in enumerate(order):
        target = r[i] - lower[i, :i] @ err[:i] / lower[i, i]
        out[k] = 2 * np.clip(np.rint((target + 1) / 2), -1, 2) - 1
        err[i] = out[k] - r[i]
    return out.reshape(42, 10)


def train_two_bit(features, labels, scales=(4.0,)):
    """Take the full 60k training feature matrix (54 columns), never test rows.

    Returns one 42×10 integer-valued float matrix per supplied scale.
    The global scale is relevant to fitting only and is not stored.
    """
    z = normalize(features[:, expansion(42)[0]])[:50000]
    w = fit(z, labels[:50000], reg=0.05)
    h = metric(z, w)
    return {float(s): nearest(w, h, s) for s in scales}


def pack_mixed(w, denominator=4):
    """Inverse of decode for a readout with three omitted rows."""
    w = np.asarray(w)
    omitted = np.flatnonzero((w[1:] == 0).all(axis=1)) + 1
    keep = np.setdiff1d(np.arange(1, 42), omitted)
    dc = w[0] * denominator
    if (w.shape != (42, 10) or len(omitted) != 3 or not np.isin(w[keep], [-1, 1]).all()
            or denominator not in range(1, 16) or not np.isin(dc, np.arange(8)).all()):
        raise ValueError("Not a mixed-precision matrix in the 54-byte format")
    bits = "".join(f"{k:06b}" for k in omitted) + f"{denominator:04b}"
    bits += "".join(f"{int(k):03b}" for k in dc)
    bits += "".join(str(int(k > 0)) for k in w[keep].ravel())
    return int(bits, 2).to_bytes(54, "big")


# Store the selected readouts as well as the training routine. Small changes
# in the solver or BLAS can change the order in which weights are rounded.
TWO_BIT = bytes.fromhex(
    "4614af0ceacdcfe013fa76f8536c34c253a1291e24e33971aaf23931b0ca96edd4a21b"
    "f4ce2e87ea6ab6ab6acdff48c137759b33e3dc71ad29816e5ebb27006c3712f824b34e"
    "fdc24c47ecc68c771e6a4a959d6fcd29431fe434c15d83f55e7c9d50342731b035840f"
)
TWO_BIT_SHEAR = bytes.fromhex(
    "d718bf0c8acd89a503aabaf4537c34c263a1690ea8e33971a9f33a36f5c9514895f15b"
    "b4862cc3edaab6d90989ef89852b358a3393d830bd7dd07f5ee73b043c3e42f869b28b"
    "bdc25d8bdcc6a4f72e7ada5e7d4fcd39433ff03cd3bd81f59eec9d80742321b437880f"
)
