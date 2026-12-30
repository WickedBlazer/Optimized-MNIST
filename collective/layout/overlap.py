"""Exact overlap of attainable scores for the nineteen registered phase layouts.

Only the alphabet and angle settings enter. See OVERLAP.md for the rational
rotation argument, the matching vector constructions and domain assumptions.
"""

import json
from itertools import combinations, permutations, product
from pathlib import Path

from collective.layout.maps import LAYOUTS


def signed(x):
    return (x + 2**63) % 2**64 - 2**63


def alphabet(n):
    assert n in (93, 95)
    return [c for c in range(32, 127) if n == 95 or c not in (34, 92)]


def overlap(a, b, n):
    """Distinct common score maps for one non-DC odd triple."""
    step = abs(a.degrees - b.degrees) % 120
    if step not in (0, 60):
        return 1
    left = a.selection == "012"
    right = b.selection == "012"
    if left and right:
        return n**3 - n + 1 if step == 0 else 1 + 3 * n * (n - 1)
    if left or right:
        return n * n if step == 0 else 1 + 3 * (n - 1)
    if step != 0:
        raise ValueError("No sign pairs of two repeats were registered.")
    i, j = a.selection[:2]
    k, h = b.selection[:2]
    if (i, j) == (k, h):
        return n * n * (n + 1) // 2
    if (i, j) == (h, k):
        return n * n
    if i == k:
        return n * (n + 1) // 2
    return n


def shared_repeats(rep, i, j):
    """Check by reducing the axes to phase 0 and phase 1 coordinates."""
    count = 0
    for s, x in rep:
        triple = [0, 0, 0]
        triple[i], triple[j] = s, x
        count += int((triple[0] - triple[2], triple[1] - triple[2]) in rep)
    return count


def verify(n):
    codes = alphabet(n)
    A = {signed(x**12) - signed(x**11) for x in codes}
    assert len(A) == n
    assert all(signed(64**j) == 0 for j in range(11, 21))
    S = {a + b for a, b in product(A, repeat=2)}
    D = {a - b for a, b in product(A, repeat=2)}
    P = n * (n + 1) // 2
    assert len(S) == P and len(D) == n * (n - 1) + 1
    assert S & D == A
    assert S & {-q for q in S} == {0}
    assert len({2 * a - s for a, s in product(A, S)}) == n * P - n + 1
    F = {(a - c, b - c) for a, b, c in product(A, repeat=3)}
    R = set(product(S, A))
    assert len(F) == n**3 - n + 1 and len(R) == n * P
    sign_count = sum((-x, -y) in F for x, y in F)
    assert sign_count == 1 + 3 * n * (n - 1)
    positive = len(F & R)
    negative = sum((-x, -y) in F for x, y in R)
    assert positive == n * n and negative == 1 + 3 * (n - 1)
    repeats = {}
    for i, j in permutations(range(3), 2):
        value = shared_repeats(R, i, j)
        form = f"{i}{j}{i}"
        repeats[form] = value
    pairs = {}
    for a, b in combinations(LAYOUTS, 2):
        shared = overlap(a, b, n)
        delta = abs(a.degrees - b.degrees)
        if delta % 60:
            assert shared == 1
        elif a.selection == b.selection == "012":
            assert shared == sign_count
        elif "012" in (a.selection, b.selection):
            assert shared == (negative if delta == 60 else positive)
        else:
            order = list(map(int, a.selection[:2]))
            order.append(3 - sum(order))
            relabel = "".join(str(order.index(int(v))) for v in b.selection)
            assert shared == repeats[relabel]
        pairs[a.name + " " + b.name] = shared
    assert len(pairs) == 171
    return {
        "phases": len(F),
        "repeat": len(R),
        "shared_other_slots": n**27 * (n * P) * (n * P - n + 1),
        "sign_pair": sign_count,
        "sign_fraction_eight": (sign_count / len(F)) ** 8,
        "phase_repeat": positive,
        "phase_repeat_sign": negative,
        "repeat_against_010": repeats,
        "per_odd_block": pairs,
    }


if __name__ == "__main__":
    result = {str(n): verify(n) for n in [93, 95]}
    Path(__file__).with_name("overlap.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
