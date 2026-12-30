"""Find the strongest three-example teaching sets for targets requiring three."""

from functools import cache
from itertools import combinations
from math import sqrt

import numpy as np

from collective.layout_fit.alphabet import ALL, power


def nearest_columns():
    """Order distances after removing the common offset, with exact integer arithmetic."""

    def distance(i, j):
        u = [power(i, k) - power(j, k) for k in range(10)]
        return 10 * sum(v * v for v in u) - sum(u) ** 2

    rank = sorted((distance(i, j), i, j) for i, j in combinations(ALL, 2))
    assert rank[0][0] < rank[1][0] and rank[0][1:] == (32, 96)
    return [
        {"letters": [a, b], "distance": sqrt(cost / 10) / 2**63}
        for cost, a, b in rank[:4]
    ]


def strongest_three(pred, obs, correct, margin, bits, target):
    """Maximize the smaller confidence among three correct winners.

    For each remaining hypothesis at least one selected image must exclude it.
    Branch on images refuting a rarely excluded candidate. After two selections,
    prune the possible last rows by intersecting masks. Check all surviving
    hypotheses before accepting any witness.
    """
    order = correct[np.argsort(-margin[correct], kind="stable")]
    freq = np.zeros(pred.shape[1], dtype=int)
    for ix in np.array_split(order, 200):
        freq += (pred[ix] != obs[ix, None]).sum(0)
    rare = [int(k) for k in np.argsort(freq, kind="stable") if k != target]

    @cache
    def failures(k):
        a = pred[order, k] != obs[order]
        return np.flatnonzero(a).tolist(), int.from_bytes(
            np.packbits(a, bitorder="little"), "little"
        )

    # Active bits exclude the target. Once a solution reaches maximum index
    # 'best', a strict improvement must use only indices below that bound.
    best = len(order)
    answer = []

    def search(active, prefix):
        nonlocal best, answer
        if not active:
            raise AssertionError(
                "Use only after checking that two rows cannot isolate the target."
            )
        first = next(k for k in rare if active & (1 << k))
        if len(prefix) < 2:
            for ix in failures(first)[0]:
                if ix >= best:
                    break
                search(active & bits[order[ix]], prefix + [ix])
            return
        possible = failures(first)[1] & ((1 << best) - 1)
        for k in rare[:96]:
            if possible.bit_count() < 8:
                break
            if active & (1 << k):
                possible &= failures(k)[1]
        while possible:
            ix = (possible & -possible).bit_length() - 1
            if not active & bits[order[ix]]:
                answer = prefix + [ix]
                best = max(answer)
                return
            possible &= possible - 1

    search(((1 << pred.shape[1]) - 1) ^ (1 << target), [])
    if not answer:
        raise ValueError("No isolating triple.")
    return order[answer].tolist()
