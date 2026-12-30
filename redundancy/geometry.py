"""Certify the intersection pattern of the printable score planes, using NumPy only."""

import json
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

from seed import CRANMER, PRINTABLE, SHORT, weights

HERE = Path(__file__).parent


def plane_incidence():
    """Enumerate projective lines mod 61, where every plane has 62 lines.

    After subtracting the last digit score, the columns are integral. Reduction
    cannot increase rank. Extra line coincidences modulo 61 would invalidate
    this certificate, even if there were no extra coincidences over the reals.
    """
    p = 61
    n = len(PRINTABLE)
    assert p**9 < 2**63
    w = weights(PRINTABLE).T % p
    # Reduce before subtracting to avoid overflow from signed power differences.
    v = (w[:, :-1] - w[:, -1:]) % p
    assert np.flatnonzero(~v.any(1)).tolist() == [ord("@") - 32]
    a, b, c = np.array(list(combinations(range(n), 3))).T
    u, v = v[a] - v[c], v[b] - v[c]
    inv = np.array([0] + [pow(k, -1, p) for k in range(1, p)])
    powers = p ** np.arange(9, dtype=np.int64)

    def pack(x):
        x = x % p
        first = x[np.arange(len(x)), (x != 0).argmax(1)]
        assert np.all(first != 0), "rank dropped in reduction"
        return ((x * inv[first, None]) % p) @ powers

    # Every nonzero vector of the plane is a multiple of u+t*v or of v.
    ids = np.empty((p + 1, len(a)), dtype=np.int64)
    for t in range(p):
        ids[t] = pack(u + t * v)
    ids[p] = pack(v)
    flat = ids.ravel()
    flat.sort()
    equal = np.flatnonzero(flat[1:] == flat[:-1])
    # For a line appearing m times, the indices of the m-1 adjacent matches
    # form a run. Count unordered intersecting plane pairs via these runs.
    lengths = np.diff(np.r_[0, np.flatnonzero(np.diff(equal) > 1) + 1, len(equal)]) + 1
    incidences = int((lengths * (lengths - 1) // 2).sum())
    forced = comb(n, 2) * comb(n - 2, 2)
    assert incidences == forced
    assert len(lengths) == comb(n, 2) and np.all(lengths == n - 2)
    return {
        "modulus": p,
        "triples": len(a),
        "shared_lines": len(lengths),
        "planes_per_shared_line": n - 2,
        "single_use_lines": int(ids.size - lengths.sum()),
        "pair_incidences": incidences,
    }


def counts(n):
    return {
        "alphabet": n,
        "fixed_pair_maps": n**2,
        "triple_maps": n**3 - n + 1,
        "planes": comb(n, 3),
        "two_letter_planes": comb(n - 1, 2),
        "minimum_dictionary": comb(n, 2) - n // 2,
    }


def report():
    results = {
        "certificate": plane_incidence(),
        "printable": counts(95),
        "without_quote_and_backslash": counts(93),
    }
    for label, key in [("Cranmer", CRANMER), ("Solstice", SHORT)]:
        groups = {}
        for j in range(9, 54, 6):
            triple = key[j : j + 3]
            groups[str(j + 1)] = {
                "key": triple.decode(),
                "rank": len(set(triple)) - 1,
                "needs_three_columns": len(set(triple)) == 3 and 64 not in triple,
            }
        results[label] = groups
    return results


if __name__ == "__main__":
    results = report()
    (HERE / "geometry.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results["certificate"], results["printable"])
