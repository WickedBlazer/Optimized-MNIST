"""Joint fitting of all weight characters under matched optimization budgets."""

import ctypes as ct
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.special import softmax

from collective.refit.train import CODES, books, measure, propose
from reduction.fit import fit
from reduction.train import anneal

TABLE = np.ascontiguousarray(books()["powers"][CODES - 32])
# The optimizer uses logits to maximize. Deployment uses scores to minimize.
NEGATIVE = TABLE.mean(1, keepdims=True) - TABLE
STARTS = 56
STEPS = 120
PASSES = 4
RIDGE = 0.014
COOLING = (
    (0, 5, 200),
    (0.015, 0.15, 34),
    (0.125, 0.09, 26),
    (0.48, 0.08, 24),
    (1, 0.04, 14),
)


def data(f, labels, norm):
    raw = np.ascontiguousarray(f, dtype=float)
    y = np.asarray(labels)
    if raw.ndim != 2 or raw.shape[1] not in (54, 57) or y.shape != (len(raw),):
        raise ValueError("Expected one 54- or 57-column row per digit label.")
    if not np.isfinite(raw).all() or not np.array_equal(np.unique(y), np.arange(10)):
        raise ValueError("Supply finite features and all ten classes.")
    scale = (
        np.linalg.norm(raw, axis=1)
        if norm is None
        else np.asarray(norm, dtype=float).reshape(-1)
    )
    if scale.shape != y.shape or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Supply one positive finite scale per image.")
    return raw, raw / scale[:, None], np.ascontiguousarray(y, dtype=np.uint8)


def reference_logits(canonical, labels, *, norm=None):
    """Fit one unrestricted reference on the canonical layout. Higher wins."""
    _, x, y = data(canonical, labels, norm)
    return x @ fit(x, y, reg=0.008, iterations=85)


def target_metric(x, target):
    """Loss approximation around a common target in score space.

    Include an optional temporary intercept and compute its Schur complement.
    The linear term comes directly from target logits. We never regularize a
    particular choice of lifted target weights in redundant coordinates.
    """
    q = softmax(target / 1.8, axis=1)
    a = np.column_stack([x, np.ones(len(x))])
    d = a.shape[1]
    h = np.empty((d, 10, d, 10))
    for i in range(10):
        for j in range(i + 1):
            prob = q[:, i] * ((i == j) - q[:, j])
            h[:, i, :, j] = h[:, j, :, i] = a.T @ (a * prob[:, None])
    h = h.reshape(10 * d, 10 * d)
    linear = (a.T @ (q * (target - (q * target).sum(1, keepdims=True)))).ravel()
    left = h[:-10, -10:] @ np.linalg.pinv(h[-10:, -10:], rcond=1e-10)
    return h[:-10, :-10], linear[:-10], left @ h[-10:, :-10], left @ linear[-10:]


def schedule(metric):
    h, g, p, q = metric
    reg = np.eye(len(h)) * RIDGE
    return [
        (
            h - (1 - beta) * p + reg,
            g - (1 - beta) * q,
            np.r_[np.geomspace(temp, 0.001, steps), 0.0, 0.0],
        )
        for beta, temp, steps in COOLING
    ]


@lru_cache(maxsize=1)
def library():
    src = Path(__file__).resolve().parent
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "joint.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                str(src.parents[1] / "reduction" / "anneal.cpp"),
                str(src / "sweep.cpp"),
                "-o",
                str(path),
            ],
            check=True,
        )
        lib = ct.CDLL(str(path))
    lib.run.restype = None
    real = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    digit = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    integer = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    lib.sweep.argtypes = [
        ct.c_int,
        ct.c_int,
        real,
        digit,
        real,
        integer,
        integer,
        real,
        integer,
    ]
    lib.sweep.restype = None
    return lib


def polish(lib, x, y, order, z):
    """One pass accepting only strict improvements in training hits."""
    n, d = x.shape
    key = np.array(z, dtype=np.int32, order="C", copy=True)
    order = np.ascontiguousarray(order, dtype=np.int32)
    y = np.ascontiguousarray(y, dtype=np.uint8)
    if key.shape != (d,) or np.any((key < 0) | (key >= len(TABLE))):
        raise ValueError("Invalid code indices.")
    if (
        y.shape != (n,)
        or np.any(y >= 10)
        or not np.array_equal(np.sort(order), np.arange(d))
    ):
        raise ValueError("Invalid class labels or slot order.")
    columns = np.ascontiguousarray(x.T, dtype=float)
    scores = x @ TABLE[key]
    counts = np.empty((d, len(TABLE)), dtype=np.int32)
    lib.sweep(n, d, columns, y, TABLE, order, key, scores, counts)
    assert np.sum((x @ TABLE[key]).argmin(1) == y) == counts[-1].max()
    return key, counts


def start(lib, sched, d, rng):
    scale = rng.uniform(11.5, 17.5)
    z = rng.integers(len(TABLE), size=d)
    for h, g, temps in sched:
        z = anneal(lib, NEGATIVE, h, -g / scale, z, temps, rng.integers(1 << 30))[-1]
    return z


def encode(z):
    return bytes(CODES[z].tolist()).decode("ascii")


def solve(lib, raw, x, y, target, sched, seed):
    """A fixed random stream per step prevents diverging acceptance paths from
    changing the draw of the next mini-batch across layouts."""
    streams = np.random.SeedSequence(seed).spawn(STARTS + STEPS + PASSES)
    starts = []
    for stream in streams[:STARTS]:
        z = start(lib, sched, x.shape[1], np.random.default_rng(stream))
        starts.append((*measure(x, y, NEGATIVE, z), z))
    pool = sorted(starts, key=lambda r: r[0])[:3]
    initial = pool[0]
    best = initial
    for it, stream in enumerate(streams[STARTS : STARTS + STEPS]):
        i = it % len(pool)
        if it % 24 == 0:
            pool[0] = best
        rng = np.random.default_rng(stream)
        prior = pool[i]
        choices = list(
            propose(lib, x, y, target, NEGATIVE, prior[2], rng, canonical_scale=True)
        )
        # Draw in a fixed order, even if two proposals coincide.
        for z, noise in zip(choices, rng.exponential(size=len(choices)), strict=True):
            cost, hits = measure(x, y, NEGATIVE, z)
            if cost < pool[i][0] + 0.0013 * i * noise:
                pool[i] = cost, hits, z
            if cost < best[0]:
                best = cost, hits, z
    z = best[2]
    path = []
    for stream in streams[-PASSES:]:
        order = np.random.default_rng(stream).permutation(len(z))
        z, counts = polish(lib, x, y, order, z)
        path.append(int(counts[-1].max()))
    hits = int(np.count_nonzero((raw @ TABLE[z]).argmin(1) == y))
    assert best[1] <= hits == path[-1] and path == sorted(path)
    return {
        "seed": int(seed),
        "key": encode(z),
        "hits": hits,
        "loss": measure(x, y, NEGATIVE, z)[0],
        "initial_hits": initial[1],
        "initial_loss": initial[0],
        "initial_key": encode(initial[2]),
        "smooth_hits": best[1],
        "smooth_loss": best[0],
        "smooth_key": encode(best[2]),
        "polish_hits": path,
    }


def fit_layout(f, labels, seeds, *, norm=None, target=None, callback=None):
    """Refit a 54- or 57-column layout, returning one record per random seed.

    To match layouts, pass the *same* norm vector and reference_logits output
    for all of them. If omitted, each is calculated from f. The training loop
    never sees validation or test data. callback(record) is optional.
    """
    begun = perf_counter()
    raw, x, y = data(f, labels, norm)
    if len(y) < 6200 or len(y) > 50000:
        raise ValueError("Supply 6,200 to 50,000 fitting rows.")
    if target is None:
        target = reference_logits(raw, y, norm=norm)
    logits = np.ascontiguousarray(target, dtype=float)
    if logits.shape != (len(y), 10) or not np.isfinite(logits).all():
        raise ValueError("Target must contain ten finite logits per row.")
    coef, _, rank, _ = np.linalg.lstsq(x, logits, rcond=1e-10)
    residual = float(np.max(abs(x @ coef - logits)))
    if residual > 1e-7:
        raise ValueError(
            f"The common target is not in the feature span. Residual {residual:.3g}"
        )
    sched = schedule(target_metric(x, logits))
    lib = library()
    meta = {
        "setup_seconds": round(perf_counter() - begun, 3),
        "n": len(y),
        "d": x.shape[1],
        "teacher_hits": int(np.count_nonzero(logits.argmax(1) == y)),
        "rank": int(rank),
        "span_residual": residual,
        "starts": STARTS,
        "rounds": STEPS,
        "polish_passes": PASSES,
    }
    result = []
    for seed in seeds:
        t = perf_counter()
        fitted = solve(lib, raw, x, y, logits, sched, int(seed))
        record = {**fitted, **meta, "seconds": round(perf_counter() - t, 3)}
        if callback is not None:
            callback(record.copy())
        result.append(record)
    return result
