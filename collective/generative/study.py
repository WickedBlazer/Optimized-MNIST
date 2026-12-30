"""A development test of cross-frequency covariance from a handful of prototypes."""

import json
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import ndtr

from collective.data import mnist
from collective.deform import AMPLITUDES, warp
from collective.margins import RIVAL, TRUE, Decoder, Moments, ids, unit
from collective.strokes.normalization import keys, recolor
from golf.features import features

HERE = Path(__file__).resolve().parent
DRAWS = (1, 3, 10)
PILOT = 3877


def norm(x):
    return np.sqrt((x * x).sum((-1, -2), keepdims=True))


def noise_warp(x, rng, blur=4):
    """One zero-mean displacement per original. Both signs use it."""
    field = gaussian_filter(rng.standard_normal((2, *x.shape)), (0, 0, blur, blur))
    field -= field.mean(axis=(-1, -2), keepdims=True)
    return field / np.sqrt(
        np.mean((field * field).sum(0), axis=(-1, -2), keepdims=True)
    )


def match_pixels(x, field, endpoint):
    """Vary the displacement amplitude to match the paired image's L2 change."""
    target = norm(endpoint - x)
    row, r, c = np.indices(x.shape, dtype=float)

    def moved(t):
        return map_coordinates(x, (row, r + t * field[0], c + t * field[1]), order=1)

    lo = np.zeros_like(target)
    hi = np.full_like(target, 2.0)
    for _ in range(5):
        hi = np.where(norm(moved(hi) - x) < target, 2 * hi, hi)
    for _ in range(16):
        mid = (lo + hi) / 2
        small = norm(moved(mid) - x) < target
        lo, hi = np.where(small, mid, lo), np.where(small, hi, mid)
    z = moved((lo + hi) / 2)
    return z, float(np.max(np.abs(norm(z - x) / target - 1)))


def interventions(x, rng, blur=4):
    base = []
    random = []
    errors = []
    for kind, h in AMPLITUDES.items():
        field = noise_warp(x, rng, blur)
        for sign in (-1, 1):
            endpoint = warp(x, kind, sign * h)
            control, error = match_pixels(x, sign * field, endpoint)
            errors.append(error)
            for dst, z in [(base, endpoint), (random, control)]:
                dst.append(features(z, length=57))
    return np.stack(base), np.stack(random), max(errors)


def empirical(a):
    """a axes are class, observations, coordinates."""
    z = a.reshape(10, -1, a.shape[-1])
    m = z.mean(1)
    z = z - m[:, None]
    return Moments(m, z.transpose(0, 2, 1) @ z / z.shape[1])


def estimates(obs, base, control, idx, d):
    rows = unit(obs[:, :d])[idx]
    a, b = [
        unit(v[:, :, :d].reshape(-1, d)).reshape(4, 2, 10, 10, d)
        for v in (base, control)
    ]
    for k in DRAWS:
        yield f"{k}_original", empirical(rows[:, :k])
        yield f"{k}_real8", empirical(rows[:, : 8 * k])
        for name, e in [("geometry", a), ("random", b)]:
            endpoints = e[:, :, :, :k].transpose(2, 3, 0, 1, 4)
            half = (endpoints[:, :, :, 1] - endpoints[:, :, :, 0]) / 2
            yield f"{k}_{name}_within", empirical(np.stack([-half, half], axis=3))
            yield f"{k}_{name}_all", empirical(endpoints)


def wrong_digit(m):
    return Moments(m.mu, np.roll(m.cov, 1, axis=0))


def offdiag(stats):
    return stats.cov - stats.ablate("frequency").cov


def similarity(z, t):
    score = (
        np.sum(z * t) / (np.linalg.norm(z) * np.linalg.norm(t)) if np.any(z) else None
    )
    return {
        "cosine": float(score) if score is not None else None,
        "explained": float(1 - ((z - t) ** 2).sum() / (t * t).sum()),
    }


def top_choices(stats, book, key):
    """Score all one-character repairs using the exact incremental variance."""
    model = Decoder(stats, book)
    w = book[key]
    d = (w[:, RIVAL] - w[:, TRUE]).T
    change = model.u[None] - d.T[:, None]
    m = (model.m * d).sum(1)
    cd = np.einsum("ijk,ik->ij", model.c, d)
    v = (cd * d).sum(1)
    mean = m + change * model.m.T[:, None]
    var = (
        v
        + 2 * change * cd.T[:, None]
        + change**2 * model.c.diagonal(axis1=1, axis2=2).T[:, None]
    )
    loss = ndtr(-mean / np.sqrt(np.maximum(var, 1e-24))).sum(-1)
    return loss.argmin(1)


def evaluate(estimate, truth, cases):
    u, v = offdiag(estimate), offdiag(truth)
    row = {"offblock": similarity(u, v), "keys": {}}
    for name, key, book in cases:
        idx = ids(key)
        guess = top_choices(estimate, book, idx)
        w = book[idx]
        d = (w[:, RIVAL] - w[:, TRUE]).T
        p, t = [np.einsum("ij,ijk,ik->i", d, a[TRUE], d) for a in (u, v)]
        row["keys"][name] = {
            "hits": int((guess == idx).sum()),
            "gap_variance": similarity(p, t),
        }
    return row


def run(seeds, output, refits, extra=None):
    start = time.process_time()
    x, y = mnist(0, 40000)
    f = features(x, length=57)
    training = json.loads((HERE.parent / "refit" / "keys.json").read_text())
    report = {"seeds": list(seeds), "runs": {}}
    tasks = {}
    for d in (54, 57):
        z = unit(f[:, :d])
        reference = Moments.fit(z[:20000], y[:20000])
        heldout = Moments.fit(z[20000:], y[20000:])
        cases = keys(training, d)
        if not refits:
            cases = cases[:1]
        check = cases[0]
        idx = ids(check[1])
        np.testing.assert_array_equal(
            Decoder(reference, check[2]).singles(idx).argmin(1),
            top_choices(reference, check[2], idx),
        )
        tasks[d] = reference, heldout, cases
        report[str(d)] = {
            "full": evaluate(reference, heldout, cases),
            "block": evaluate(reference.ablate("frequency"), heldout, cases),
        }
        if refits:
            report[str(d)]["wrong_digit"] = evaluate(
                recolor(reference, wrong_digit(reference)), heldout, cases
            )
    for seed in seeds:
        rng = np.random.default_rng(seed)
        idx = np.array(
            [
                rng.choice(np.flatnonzero(y[:20000] == j), 80, replace=False)
                for j in range(10)
            ]
        )
        x0 = x[idx[:, :10].reshape(-1)].astype(float)
        base, control, err = interventions(x0, rng, blur=4 if extra is None else 0)
        row = {"max_relative_displacement_error": err}
        for d, (real, truth, cases) in tasks.items():
            variants = dict(estimates(f, base, control, idx, d))
            if extra is not None:
                variants = extra(variants, x0, d)
            elif refits:
                for k in DRAWS:
                    variants[f"{k}_wrong_digit"] = wrong_digit(
                        variants[f"{k}_geometry_within"]
                    )
            row[str(d)] = {
                name: evaluate(recolor(real, m), truth, cases)
                for name, m in variants.items()
            }
        report["runs"][str(seed)] = row
        output.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
        print(
            seed,
            round(time.process_time() - start, 1),
            "CPU seconds elapsed",
            flush=True,
        )


if __name__ == "__main__":
    run([PILOT], HERE / "pilot.json", False)
