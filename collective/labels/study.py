"""Labels-only identification with two unknown code letters."""

import ctypes as ct
import json
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from collective.labels.certificate import certify
from collective.labels.triples import nearest_columns, strongest_three
from collective.latent.inverse.bar import CENTERS
from golf.features import features
from seed import CRANMER, PRINTABLE, SHORT, weights

HERE = Path(__file__).resolve().parent
N = 40000
W = weights(PRINTABLE).T.astype(float) / float(2**63)
NC = 95
NK = NC**2
KEYS = np.arange(NK, dtype=np.int32)


def pair_id(key, j):
    return NC * (key[j] - 32) + key[j + 1] - 32


def as_bytes(k):
    return bytes([int(k) // NC + 32, int(k) % NC + 32])


@lru_cache(maxsize=1)
def library():
    with TemporaryDirectory() as d:
        path = Path(d) / "pairs.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                str(HERE / "pairs.cpp"),
                "-o",
                str(path),
            ],
            check=True,
        )
        lib = ct.CDLL(str(path))
    real = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    digit = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    integer = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    lib.predictions.argtypes = [ct.c_int, real, real, real, digit]
    lib.partition_cost.argtypes = [ct.c_int, digit, ct.c_int, integer, integer]
    lib.predictions.restype = None
    lib.partition_cost.restype = None
    words = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
    lib.isolate.argtypes = [ct.c_int, words, integer, integer]
    lib.isolate.restype = ct.c_int
    return lib


def predict(f, key, j):
    w = weights(key).T.astype(float) / float(2**63)
    w[j : j + 2] = 0
    base = f @ w
    pair = np.ascontiguousarray(f[:, j : j + 2])
    pred = np.empty((len(f), NK), dtype=np.uint8)
    library().predictions(len(f), base, pair, np.ascontiguousarray(W), pred)
    return pred


def counts(pred, observed):
    return np.concatenate(
        [
            (a == b[:, None]).sum(1)
            for a, b in zip(
                np.array_split(pred, 40), np.array_split(observed, 40), strict=True
            )
        ]
    )


def adaptive(pred, answer):
    active = KEYS
    costs = np.empty(len(pred), dtype=np.int32)
    path = []
    while len(active) > 1:
        library().partition_cost(len(pred), pred, len(active), active, costs)
        row = int(costs.argmin())
        if costs[row] == len(active) ** 2:
            break
        label = int(answer(row))
        active = active[pred[row, active] == label]
        path.append((row, label, len(active)))
    return path


def packed(pred, obs):
    bits = []
    for ix in np.array_split(np.arange(len(pred)), 40):
        a = pred[ix] == obs[ix, None]
        bits.extend(
            int.from_bytes(r, "little")
            for r in np.packbits(a, axis=1, bitorder="little")
        )
    return bits


def margins(scores):
    best = np.partition(scores, 1, axis=1)[:, :2]
    return best[:, 1] - best[:, 0]


def teach(bits, margin, rows):
    """Target-aware greedy teaching set. On a tie prefer the larger original margin."""
    active = (1 << NK) - 1
    selected = []
    while active.bit_count() > 1:
        row = min(rows, key=lambda i: ((active & bits[i]).bit_count(), -margin[i], i))
        nxt = active & bits[row]
        if active == nxt:
            break
        selected.append(int(row))
        active = nxt
    return selected


def isolate(bits, margin, rows, target):
    """A two-row search with the target hypothesis removed from every set."""
    order = rows[np.argsort(-margin[rows], kind="stable")]
    sizes = np.array([bits[i].bit_count() for i in order], dtype=np.int32)
    valid = sizes <= NK + 1 - sizes.min()
    order = order[valid]
    sizes = sizes[valid]
    if not len(order):
        return []
    bit = 1 << int(target)
    width = 8 * ((NK + 63) // 64)
    buf = b"".join((bits[i] ^ bit).to_bytes(width, "little") for i in order)
    sets = np.frombuffer(buf, dtype="<u8").astype(np.uint64, copy=False)
    pair = np.empty(2, dtype=np.int32)
    if library().isolate(len(order), sets, sizes, pair):
        return order[pair].tolist()
    return []


def surviving(pred, obs, rows):
    hits = np.ones(NK, dtype=bool)
    for i in rows:
        hits &= pred[i] == obs[i]
    return KEYS[hits]


def random_queries(bits, rows, limits, draws=2000):
    rng = np.random.default_rng(759126)
    result = []
    budget = min(1024, len(rows))
    for _ in range(draws):
        order = rng.choice(rows, size=budget, replace=False)
        active = (1 << NK) - 1
        counts = {}
        first = budget + 1
        for i, r in enumerate(order, 1):
            active &= bits[r]
            if i in limits:
                counts[i] = active.bit_count()
            if active.bit_count() == 1:
                first = i
                break
        result.append([first] + [counts.get(v, 1) for v in limits])
    values = np.array(result)
    return {
        "draws": draws,
        "budget": budget,
        "complete": int(np.count_nonzero(values[:, 0] <= budget)),
        "queries_to_unique_q10_q50_q90": np.quantile(
            values[:, 0], [0.1, 0.5, 0.9]
        ).tolist(),
        "at_limits": {
            str(k): {
                "unique": int(np.count_nonzero(values[:, i + 1] == 1)),
                "median_survive": float(np.median(values[:, i + 1])),
            }
            for i, k in enumerate(limits)
        },
    }


def weakest(f, key, j, obs, rows, extra=False):
    """Largest attainable minimum winning margin with an unequal pair."""
    w = weights(key).T.astype(float) / float(2**63)
    w[j - 1 : j + 2] = 0
    rest = f[rows] @ w
    a, b = KEYS // NC, KEYS % NC
    terms = [
        x[j] * W[a] + x[j + 1] * W[b] + v for x, v in zip(f[rows], rest, strict=True)
    ]
    counts = 0
    union = np.zeros(NK, dtype=bool)
    best = (-np.inf, None, None)
    for c in PRINTABLE if extra else [key[j - 1]]:
        m = np.full(NK, np.inf)
        for V, r in zip(terms, rows, strict=True):
            trial = V + f[r, j - 1] * W[c - 32]
            y = int(obs[r])
            truth = trial[:, y].copy()
            trial[:, y] = np.inf
            m = np.minimum(m, trial.min(axis=1) - truth)
        ok = m > 0
        union |= ok
        counts += int(ok.sum())
        m[a == b] = -np.inf
        z = int(m.argmax())
        if m[z] > best[0]:
            best = (float(m[z]), int(c), z)
    return {
        "strings": counts,
        "pairs": int(union.sum()),
        "unequal_pairs": int((union & (a != b)).sum()),
        "best_unequal_triple": (bytes([best[1]]) + as_bytes(best[2])).decode("ascii"),
        "best_unequal_margin": best[0],
    }


def threshold(bits, order, allow):
    """Find the highest per-image margin compatible with eliminating all forbidden pairs."""
    active = (1 << NK) - 1
    for rank, i in enumerate(order):
        before = active
        active &= bits[i]
        if not active & ~allow:
            bad = before & ~allow
            k = (bad & -bad).bit_length() - 1
            return rank, k
    raise RuntimeError("The entire pool fails to identify the target")


def path(pred, obs, margin, labels, selected):
    found = KEYS
    steps = []
    for i in selected:
        found = found[pred[i, found] == obs[i]]
        steps.append(
            {
                "row": int(i),
                "observed": int(obs[i]),
                "digit": int(labels[i]),
                "margin": float(margin[i]),
                "survivors": len(found),
                "unequal": int(np.sum(found // 95 != found % 95)),
            }
        )
    return steps


def contrast(f, key, j, obs, margin, correct, bits, allow):
    order = correct[np.argsort(-margin[correct], kind="stable")]
    k, rival = threshold(bits, order, allow)
    bound = float(margin[order[k]])
    higher = correct[margin[correct] > bound]
    witness = key[:j] + as_bytes(rival) + key[j + 2 :]
    scores = f @ (weights(witness).T.astype(float) / float(2**63))
    other = scores.argmin(1)
    assert (other[higher] == obs[higher]).all() and other[order[k]] != obs[order[k]]
    assert np.max(margin[correct][other[correct] != obs[correct]]) == bound
    return {
        "threshold": bound,
        "critical_row": int(order[k]),
        "higher_correct": len(higher),
        "witness": as_bytes(rival).decode("ascii"),
        "min_witness_margin_higher": float(margins(scores[higher]).min()),
        "disagreements_all": int(np.sum(other != obs)),
    }


def bars(key, j):
    imgs = np.zeros((len(CENTERS), 28, 28), dtype=np.uint8)
    for a, (r, c) in zip(imgs, CENTERS, strict=True):
        a[r, c - 1 : c + 2] = [117, 213, 117]
    f = features(imgs, length=len(key))
    pred = predict(f, key, j)
    active = surviving(pred, pred[:, pair_id(key, j)], list(range(len(f))))
    return {
        "n": len(f),
        "pairs": len(active),
        "unequal": int((active // 95 != active % 95).sum()),
    }


def case(images, labels, f, key, j, pred=None):
    f = f[:, : len(key)]
    x = f / np.linalg.norm(f, axis=1)[:, None]
    if pred is None:
        pred = predict(x, key, j)
    target = pair_id(key, j)
    obs = pred[:, target]
    scores = x @ (weights(key).T.astype(float) / float(2**63))
    assert np.array_equal(obs, scores.argmin(1))
    margin = margins(scores)
    correct = np.flatnonzero(obs == labels)
    order = correct[np.argsort(margin[correct], kind="stable")]
    bits = packed(pred, obs)
    n = np.array([m.bit_count() for m in bits])
    pair = isolate(bits, margin, correct, target)
    pick = pair or teach(bits, margin, correct)
    bounds = {"unique": contrast(x, key, j, obs, margin, correct, bits, 1 << target)}
    if key[j] == key[j + 1]:
        same = sum(1 << (96 * k) for k in range(95))
        bounds["equal"] = contrast(x, key, j, obs, margin, correct, bits, same)
    best = teach(
        bits, margin, correct[margin[correct] >= bounds["unique"]["threshold"]]
    )
    triples = weakest(x, key, j, obs, pick, extra=True)
    policy = [i for i, _, _ in adaptive(pred, lambda r: obs[r])]
    results = {
        "key_size": len(key),
        "slot": j + 1,
        "target": as_bytes(target).decode("ascii"),
        "correct": len(correct),
        "min_single": int(n.min()),
        "min_correct": int(n[correct].min()),
        "has_two_correct": bool(pair),
        "thresholds": bounds,
        "free_previous": triples,
        "bars": bars(key, j),
    }
    experiments = [("short", pick), ("high", best), ("adaptive", policy)]
    alternatives = {"short": triples}
    if not pair and len(pick) == 3:
        chosen = strongest_three(pred, obs, correct, margin, bits, target)
        options = weakest(x, key, j, obs, chosen, extra=True)
        experiments.append(("three", chosen))
        results["three_free_previous"] = options
        alternatives["three"] = options
    for name, chosen in experiments:
        rows = path(pred, obs, margin, labels, chosen)
        assert rows[-1]["survivors"] == 1
        alt = None
        if name in alternatives and alternatives[name]["best_unequal_margin"] > 0:
            alt = alternatives[name]["best_unequal_triple"]
        sizes = certify(images, chosen, obs[chosen], key, j, alt)
        assert sizes == [r["survivors"] for r in rows]
        results[name] = rows
    for name, chosen in [("easy", order[-19:][::-1]), ("hard", order[:19])]:
        results[name] = path(pred, obs, margin, labels, chosen)
    q = order[len(order) // 4 :]
    choices = teach(bits, margin, q)
    survivors = surviving(pred, obs, choices)
    results["top_three_quartiles"] = {
        "n": len(q),
        "threshold": float(margin[q[0]]),
        "pairs": len(survivors),
        "unequal": int(np.sum(survivors // 95 != survivors % 95)),
    }
    limits = sorted({len(pick), len(policy), 19})
    results["random"] = random_queries(bits, np.arange(N), limits)
    results["random_correct"] = random_queries(bits, correct, limits)
    return results


def run():
    with np.load("data/mnist.npz", allow_pickle=False) as d:
        images = d["x_train"][:N]
        labels = d["y_train"][:N]
    f = features(images, length=57)
    results = {"n": N, "closest": nearest_columns()}
    for name, key, j in [
        ("Solstice", SHORT, 22),
        ("Cranmer", CRANMER, 22),
        ("Solstice_end", SHORT, 52),
    ]:
        results[name] = case(images, labels, f, key, j)
    return results


if __name__ == "__main__":
    (HERE / "labels.json").write_text(json.dumps(run(), indent=2) + "\n")
