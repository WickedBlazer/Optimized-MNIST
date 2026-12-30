"""Repeat the equal-budget comparison separately for every non-DC odd block."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from golf.features import features
from redundancy.search import HERE, contexts, error_tables, layouts, optimize
from seed import CRANMER, weights


def block(f, y, start, q=16):
    ctx = contexts(f, y, start)
    grid = error_tables(ctx, q)
    mask = range(start, start + 3)
    keep = weights(CRANMER).T / float(2**63)
    keep[mask, :] = 0
    base = f @ keep
    result = {}
    for name, layout in layouts():
        if name.startswith("two"):
            continue
        family = "shared" if name == "shared" else "repeat"
        floor = result.get(family, {}).get("correct", 0)
        if family == "repeat" and not floor and start == 21:
            # Wxx is exactly (W-x) on the first phase, since the triple sums to zero.
            floor = int(
                np.count_nonzero(
                    (f @ (weights(CRANMER).T / float(2**63))).argmin(1) == y
                )
            )
        trial = optimize(ctx, layout, grid, q, minimum=floor)
        if "correct" not in trial:
            continue
        hits = trial["correct"]
        if family not in result or hits > floor:
            result[family] = {"correct": hits, "winners": []}
        # Recover phase number and sign independently of the 2D data matrix.
        if name == "shared":
            slots = [1, 2, 3]
        else:
            slots = [
                (1 if int(x) > 0 else -1) * (abs(int(x)) - 51)
                for x in name.split("_")[1:]
            ]
            if len(slots) == 2:
                slots.append(slots[0] * (-1 if name.startswith("minus") else 1))
        values = np.stack(
            [f[:, start + abs(k) - 1] * np.sign(k) for k in slots], axis=1
        )
        for key in trial["keys"]:
            scores = base + values @ (weights(key.encode()).T / float(2**63))
            assert np.count_nonzero(scores.argmin(1) == y) == hits
        result[family]["winners"].append({"slots": slots, "keys": trial["keys"]})
    result["original"] = CRANMER[start : start + 3].decode()
    result["advantage"] = result["shared"]["correct"] - result["repeat"]["correct"]
    return result


def sweep(f, y):
    # Share the read-only training features and start the most costly group first.
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {
            j: pool.submit(block, f, y, j, q=64 if j == 21 else 16)
            for j in (21, 33, 9, 15, 27, 39, 45, 51)
        }
        return {str(j + 1): jobs[j].result() for j in sorted(jobs)}


if __name__ == "__main__":
    with np.load("data/mnist.npz") as data:
        results = sweep(features(data["x_train"], length=57), data["y_train"])
    (HERE / "sweep.json").write_text(json.dumps(results, indent=2) + "\n")
