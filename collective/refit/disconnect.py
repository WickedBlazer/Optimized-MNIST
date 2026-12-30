"""Locate which cross-frequency covariances help predict each omitted letter."""

import json
from pathlib import Path

import numpy as np

from collective.margins import POWER, Decoder, Moments, ids, unit
from collective.refit.train import OUTPUT, N
from golf.features import features
from seed import CRANMER, SHORT

REPORT = Path(__file__).with_name("disconnect.json")
SLOTS = 54
GROUPS = 9


def disconnect(moments, block):
    """Keep every within-side covariance and set just the cross-cut terms to zero."""
    if block < 0 or block >= GROUPS:
        raise ValueError("choose one of the nine six-slot groups")
    group = (np.arange(moments.mu.shape[1]) // 6) == block
    same_side = group[:, None] == group[None, :]
    return Moments(moments.mu, moments.cov * same_side)


def candidate_tables(moments, book, key):
    """First axes hold the hidden position and then each candidate letter.

    Contexts 0 and 1 are intact moments and nine (or ten) independent blocks.
    Remaining contexts break links for one block at a time.
    """
    contexts = [moments, moments.ablate("frequency")] + [
        disconnect(moments, j) for j in range(GROUPS)
    ]
    return np.stack([Decoder(m, book).singles(key)[:SLOTS] for m in contexts])


def count(tables, key, safe=False):
    scores = tables.copy()
    if safe:
        scores[:, :, [34 - 32, 92 - 32]] = np.inf
    assert np.isfinite(scores[0, np.arange(SLOTS), key[:SLOTS]]).all()
    wins = scores.argmin(axis=2) == key[None, :SLOTS]
    best = np.partition(scores, 1, axis=2)[:, :, :2]
    # Flag near ties rather than counting arbitrary argmin order as evidence.
    assert (best[:, :, 1] - best[:, :, 0] > 1e-12).all()
    matrix = wins[2:].reshape(GROUPS, GROUPS, 6).sum(2).T
    return {
        "positions": SLOTS,
        "intact": int(wins[0].sum()),
        "all_blocks_independent": int(wins[1].sum()),
        "own": int(np.trace(matrix)),
        "wrong_total": int(matrix.sum() - matrix.trace()),
        "wrong_average": float((matrix.sum() - matrix.trace()) / (GROUPS - 1)),
        "counts": matrix.tolist(),
    }


def assignment(matrix):
    """Enumerate all possible row-to-cut assignments to give a descriptive rank."""
    n = len(matrix)
    totals = np.zeros(1, dtype=np.int64)
    # Subset DP keeps only totals with the same set of used columns.
    current = {0: totals}
    for row in matrix:
        bags = {}
        for mask, prior in current.items():
            for j in range(n):
                if not mask & (1 << j):
                    bags.setdefault(mask | (1 << j), []).append(prior + row[j])
        current = {mask: np.concatenate(blocks) for mask, blocks in bags.items()}
    totals = current[(1 << n) - 1]
    actual = matrix.trace()
    return {
        "assignments": len(totals),
        "at_most_own": int((totals <= actual).sum()),
        "min": int(totals.min()),
        "max": int(totals.max()),
    }


def summarize(entries):
    matrix = np.sum([r["counts"] for r in entries], axis=0)
    own = int(np.trace(matrix))
    total_positions = len(entries) * SLOTS
    wrong = (matrix.sum() - own) / (GROUPS - 1)
    return {
        "positions": total_positions,
        "intact": sum(r["intact"] for r in entries),
        "all_blocks_independent": sum(r["all_blocks_independent"] for r in entries),
        "own": own,
        "wrong_average": float(wrong),
        "wrong_minus_own_pp": float(100 * (wrong - own) / total_positions),
        "positive_groups": int(
            (
                (matrix.sum(1) - matrix.diagonal()) / (GROUPS - 1) > matrix.diagonal()
            ).sum()
        ),
        "positive_keys": sum(r["own"] < r["wrong_average"] for r in entries),
        "counts": matrix.tolist(),
        "assignment": assignment(matrix),
    }


def run(f, y, training):
    assert len(f) == len(y) == N and f.shape[1] == 57
    moments = {d: Moments.fit(unit(f[:, :d]), y) for d in (54, 57)}
    contexts = [
        ("Cranmer", "published", CRANMER, POWER),
        ("Solstice", "published", SHORT, POWER),
    ]
    for trial in training["fits"]:
        name = trial["book"]
        contexts.append(
            (str(trial["seed"]), name, trial["key"], np.array(training["books"][name]))
        )
    entries = []
    for name, group, text, book in contexts:
        k = ids(text)
        tables = candidate_tables(moments[len(k)], book, k)
        entries.append(
            {
                "name": name,
                "group": group,
                "ascii95": count(tables, k),
                "literal93": count(tables, k, True),
            }
        )
    summary = {}
    for group in ["published", "powers", "shuffled"]:
        members = [r for r in entries if r["group"] == group]
        summary[group] = {
            key: summarize([r[key] for r in members])
            for key in ["ascii95", "literal93"]
        }
    return {"summary": summary, "entries": entries}


if __name__ == "__main__":
    dataset = json.loads(OUTPUT.read_text())
    assert len(dataset["fits"]) == len(dataset["books"]) * len(dataset["seeds"])
    with np.load("data/mnist.npz", allow_pickle=False) as d:
        report = run(features(d["x_train"][:N], length=57), d["y_train"][:N], dataset)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    for group, summary in report["summary"].items():
        print(group, {k: v for k, v in summary["ascii95"].items() if k != "counts"})
