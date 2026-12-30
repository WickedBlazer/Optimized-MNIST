"""Compile the published classifier into seven bands of local pixel products.

Use float64 images on [0,1]. Returned scores have the same scale as model.py
(smaller wins). Run the checks and timings from the repository root with
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m reduction.fast

The compilation is exact over the reals. As with other changes in floating
point evaluation order, extremely close decisions need an explicit tie policy.
"""

import json
import platform
from time import perf_counter

import numpy as np

from model import CODE, K, W
from reduction import compact, lossless
from reduction.basis import expansion
from reduction.engine import BLOCK, SCALE, compile_bands
from seed import CRANMER

scores = lossless.build()


def _literal(x):
    """Original scalar evaluator, retaining unnormalized scores for comparison."""
    d = np.gradient
    return [*CODE] ** np.c_[11:21] @ np.fft.irfftn(x * d(d(x))).T[:3, :3].flat


def _cranmer(x):
    d = np.gradient
    return [*CRANMER] ** np.c_[11:21] @ np.fft.irfftn(x * d(d(x))).T[:, :3].flat[:57]


_idx, E = expansion(43)
_reduced = W @ E


def _cached43(x):
    d = np.gradient
    f = np.fft.irfftn(x * d(d(x))).T[:3, :3].ravel()
    return _reduced @ f[_idx]


def _cached(x):
    d = np.gradient
    return W @ np.fft.irfftn(x * d(d(x))).T[:3, :3].ravel()


def _batched_fft(x):
    # Precomputed weights. No derivative or FFT along the batch axis.
    q = np.stack(np.gradient(x, axis=(1, 2)), axis=1)
    t = np.stack(np.gradient(q, axis=(1, 2, 3)), axis=1) * x[:, None, None]
    f = np.fft.irfftn(t, axes=(1, 2, 3, 4))[:, :, :, :3, :3]
    return f.transpose(0, 4, 3, 2, 1).reshape(len(x), 54) @ W.T


def _fields(x):
    # Alternative direct calculation retaining the four spatial fields.
    y, z = np.gradient(x, axis=(-2, -1))
    yy, yz = np.gradient(y, axis=(-2, -1))
    zz = np.gradient(z, axis=-1)
    q = np.stack([z - y, yy, yz, zz], axis=-3) * x[..., None, :, :]
    return q.reshape(x.shape[:-2] + (3136,)) @ K.reshape(10, -1).T


def verify(images, seed=4101):
    """Check all supplied training images and independent border-heavy inputs."""
    rng = np.random.default_rng(seed)
    edge = np.ones((28, 28), dtype=bool)
    edge[2:-2, 2:-2] = False
    impulses = np.eye(784)[edge.ravel()].reshape(-1, 28, 28)
    probes = np.concatenate(
        [
            impulses,
            rng.random((256, 28, 28)),
            rng.random((256, 28, 28)) * edge,
            np.zeros((1, 28, 28)),
            np.ones((1, 28, 28)),
        ]
    )
    out = {}
    for name, x in (("training", images), ("border_and_controls", probes)):
        ref = np.array([_literal(i) for i in x]) * (SCALE / 2**63)
        actual = scores(x)
        np.testing.assert_allclose(actual, ref, atol=2e-10, rtol=0)
        np.testing.assert_array_equal(actual.argmin(1), ref.argmin(1))
        for lo in range(0, len(x), 256):
            sel = slice(lo, lo + 256)
            np.testing.assert_allclose(_fields(x[sel]), ref[sel], atol=2e-10, rtol=0)
        n = min(128, len(x))
        np.testing.assert_allclose(
            _batched_fft(x[:n]) * SCALE, ref[:n], atol=2e-10, rtol=0
        )
        single = np.array([scores(i) for i in x[-n:]])
        np.testing.assert_allclose(single, ref[-n:], atol=2e-10, rtol=0)
        np.testing.assert_array_equal(single.argmin(1), ref[-n:].argmin(1))
        out[name] = {
            "n": len(x),
            "different_winners": int(np.sum(actual.argmin(1) != ref.argmin(1))),
            "max_score_error": float(np.max(np.abs(actual - ref))),
        }
    return out


def benchmark(images, repeats=11, n=512, batch=64, seed=4101):
    """Median wall time per decision and all repetitions, after warmup.

    Input normalization, imports, compilation and I/O are outside the timer.
    Each method sees the same preloaded float64 images in the same order.
    Scalar methods include one decision per call. Batch methods include one
    vectorized decision per block. No cost is assigned for score rescaling.
    """
    rng = np.random.default_rng(seed)
    if n > len(images) or n % batch or n < 1 or repeats < 1:
        raise ValueError("Use a positive multiple of batch with enough input images")
    x = np.ascontiguousarray(
        images[rng.choice(len(images), n, replace=False)], dtype=float
    )
    inputs = {1: list(x), batch: list(x.reshape(-1, batch, 28, 28))}
    methods = {
        "literal": (_literal, 1),
        "cached_fft": (_cached, 1),
        "cached43": (_cached43, 1),
        "fields": (_fields, 1),
        "bands": (scores, 1),
        "cached_fft_batch": (_batched_fft, batch),
        "fields_batch": (_fields, batch),
        "bands_batch": (scores, batch),
    }

    def run(fn, size, maximum=False):
        if maximum:
            return [fn(a).argmax(axis=-1) for a in inputs[size]]
        return [fn(a).argmin(axis=-1) for a in inputs[size]]

    reference = np.array(run(_literal, 1))
    for fn, size in methods.values():
        np.testing.assert_array_equal(np.asarray(run(fn, size)).ravel(), reference)
    methods["cranmer154"] = (_cranmer, 1)
    run(_cranmer, 1)
    compact_cache = {}
    for nb in (42, 52, 105):
        buf = compact.payload(nb)
        fn = compact.build(buf)
        key = "two_bit105" if nb == 105 else "signs" + str(nb)
        compact_cache[key] = fn.cache_bytes
        ref = np.array([compact.literal(a, buf).argmax() for a in x])
        for suffix, size in (("", 1), ("_batch", batch)):
            methods[key + suffix] = (fn, size, True)
            np.testing.assert_array_equal(np.asarray(run(fn, size, True)).ravel(), ref)
    times = {name: [] for name in methods}
    for _ in range(repeats):
        for key in rng.permutation(list(methods)):
            start = perf_counter()
            run(*methods[key])
            times[key].append((perf_counter() - start) * 1e6 / n)
    return {
        "platform": platform.machine(),
        "numpy": np.__version__,
        "n": n,
        "repeats": repeats,
        "batch": batch,
        "seed": seed,
        "block": BLOCK,
        "coefficient_bytes": scores.cache_bytes,
        "compact_cache": compact_cache,
        "unique_products": int(np.any(compile_bands(K)[0] != 0, axis=0).sum()),
        "median_us": {k: float(np.median(v)) for k, v in times.items()},
        "trials_us": times,
    }


if __name__ == "__main__":
    with np.load("data/mnist.npz", allow_pickle=False) as source:
        train = source["x_train"] / 255
    print(
        json.dumps(
            {"verification": verify(train), "benchmark": benchmark(train)}, indent=2
        )
    )
