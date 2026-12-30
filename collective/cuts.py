"""Predict and test changes to all possible two-donor frequency partitions."""

import numpy as np
from scipy.special import ndtr
from scipy.stats import spearmanr

from collective.contrasts import same_digit
from collective.margins import POWER, RIVAL, TRUE, ids, unit


def rank_approx(m, var):
    return ndtr(-m / np.sqrt(np.maximum(var, 1e-24)))


def cuts(k):
    return (np.arange(1, 2 ** (k - 1))[:, None] >> np.arange(k) & 1).astype(bool)


def margins(mom, w):
    """Return contributions to E[gap] and Cov(gap contributions), by ordered pair."""
    k = (len(w) + 5) // 6
    d = (w[:, RIVAL] - w[:, TRUE]).T
    group = np.arange(len(w)) // 6
    parts = d[:, None, :] * (np.arange(k)[None, :, None] == group)
    means = np.einsum("id,ijd->ij", mom.mu[TRUE], parts)
    cov = parts @ mom.cov[TRUE] @ parts.swapaxes(1, 2)
    return means, cov


def predict(mom, w):
    means, c = margins(mom, w)
    m = means.sum(1)
    var = c.sum((1, 2))
    independent = np.trace(c, axis1=1, axis2=2)
    p = rank_approx(m, var)
    q = rank_approx(m, independent)
    # Secant across the range from untouched to independent. Its use on
    # any intermediate cut is an approximation. Cut variance can leave this range.
    slope = 0.5 * m * var ** (-1.5) * np.exp(-0.5 * m * m / var) / np.sqrt(2 * np.pi)
    np.divide(
        q - p, independent - var, out=slope, where=np.abs(independent - var) > 1e-12
    )
    weight = -2 * np.einsum("i,ijk->jk", slope, c) / 10
    np.fill_diagonal(weight, 0)
    k = weight.shape[0]
    subsets = cuts(k)
    split = subsets[:, :, None] != subsets[:, None, :]
    crossed = np.einsum("cij,nij->nc", c, ~split)
    rank = rank_approx(m[None], crossed).sum(1) / 10
    graph = p.sum() / 10 + (weight * split).sum((1, 2)) / 2
    # Baselines know group count or sum group energies, but ignore covariance signs.
    within = np.diagonal(c, axis1=1, axis2=2)
    noise = rank_approx(m[None], var + 2 * (subsets @ within.T)).sum(1) / 10
    energy = subsets @ within.sum(0)
    # A partition is unordered. Define all naive baselines on the smaller side,
    # averaging them over both choices in a tie.
    flipped = rank_approx(m[None], var + 2 * (~subsets @ within.T)).sum(1) / 10
    size = subsets.sum(1)

    def small(a, b):
        return np.where(2 * size < k, a, np.where(2 * size == k, (a + b) / 2, b))

    return {
        "intact": float(p.sum() / 10),
        "independent": float(q.sum() / 10),
        "edges": weight.tolist(),
        "pair_means": means.tolist(),
        "pair_variance": var.tolist(),
        "pair_independent": independent.tolist(),
        "ranks": {
            "size": np.minimum(size, k - size).tolist(),
            "energy": small(energy, within.sum() - energy).tolist(),
            "noise": small(noise, flipped).tolist(),
            "graph": graph.tolist(),
            "normal": rank.tolist(),
        },
    }


def blocks(x, w):
    return np.stack([x[:, j : j + 6] @ w[j : j + 6] for j in range(0, len(w), 6)])


def score(s, y):
    actual = s[np.arange(len(y)), y]
    rank = np.count_nonzero(s < actual[:, None], axis=1)
    mean_rank = (rank / np.bincount(y)[y]).sum() / 10
    return np.array([mean_rank, np.mean(s.argmin(1) == y)])


def rearrange(x, y, rng):
    """Four matched surrogates with a common set of within-label donors."""
    pieces = {k: [] for k in ("coherent", "independent", "size", "direction")}
    first = same_digit(y, rng)
    for j in range(0, x.shape[1], 6):
        donor = first if j == 0 else same_digit(y, rng)
        a = x[:, j : j + 6]
        mag = np.linalg.norm(a, axis=1, keepdims=True)
        direct = a / np.maximum(mag, 1e-18)
        pieces["coherent"].append(a[first])
        pieces["independent"].append(a[donor])
        pieces["size"].append(mag[donor] * direct)
        pieces["direction"].append(mag * direct[donor])
    return {name: np.column_stack(parts) for name, parts in pieces.items()}


def measure_cuts(x, y, w, donor):
    """Swap complementary blocks both ways in each donor pair.

    Gray code enumerates the changes with one addition at a time. Both endpoints
    of a pair are scored. A cut and its complement give exactly the same average.
    """
    pieces = blocks(x, w)
    s = pieces.sum(0)
    delta = pieces[:, donor] - pieces
    masks = cuts(len(pieces))
    result = np.empty((len(masks), 2))
    prev = 0
    move = np.zeros_like(s)
    other = s[donor]
    for j in range(1, len(masks) + 1):
        index = j ^ (j >> 1)
        bit = (index ^ prev).bit_length() - 1
        if index & (1 << bit):
            move += delta[bit]
        else:
            move -= delta[bit]
        result[index - 1] = (score(s + move, y) + score(other - move, y)) / 2
        prev = index
    return result


def corr(a, b):
    return float(spearmanr(a, b).statistic) if np.ptp(a) > 0 and np.ptp(b) > 0 else None


def compare(pred, obs):
    size = np.array(pred["ranks"]["size"])
    summary = {}
    for name, rank in pred["ranks"].items():
        rank = np.asarray(rank)
        summary[name] = {
            "rank": corr(rank, obs[:, 0]),
            "error": corr(rank, -obs[:, 1]),
            "within_size": {
                str(i): corr(rank[size == i], obs[size == i, 0])
                for i in np.unique(size)
            },
        }
    return summary


def audit(f, y, code, pred, n=4, seed=97661):
    x = unit(f[:, : len(code)])
    w = POWER[ids(code)]
    rng = np.random.default_rng(seed)
    obs = np.stack([measure_cuts(x, y, w, same_digit(y, rng)) for _ in range(n)])
    summed = obs.mean(0)
    from collective.generative.donors import exact_ranks

    truth = exact_ranks(x, y, w)
    exact = {
        name: {
            "rank": corr(r, truth),
            "mae": float(np.mean(np.abs(truth - r)))
            if name not in {"size", "noise", "energy"}
            else None,
        }
        for name, r in pred["ranks"].items()
    }
    effects = []
    for _ in range(n):
        models = rearrange(x, y, rng)
        effects.append(
            {name: score(data @ w, y).tolist() for name, data in models.items()}
        )
    return {
        "n": len(y),
        "untouched": score(x @ w, y).tolist(),
        "recombine": effects,
        "all": summed.tolist(),
        "checks": compare(pred, summed),
        "exact_mean_rank": truth.tolist(),
        "exact_checks": exact,
        "replicate_rank_corr": [corr(pred["ranks"]["normal"], r[:, 0]) for r in obs],
    }
