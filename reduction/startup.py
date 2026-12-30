"""Measure building the classifiers from their packed files after imports."""

import json
from time import perf_counter

import numpy as np

from reduction import classifier


def measure(repeats=31):
    rng = np.random.default_rng(4101)
    times = {n: [] for n in (45, 42, 52, 105)}
    for n in times:
        classifier(n)
    for _ in range(repeats):
        for n in rng.permutation(list(times)):
            start = perf_counter()
            classifier(n)
            times[n].append((perf_counter() - start) * 1e3)
    return {
        "repeats": repeats,
        "median_ms": {k: float(np.median(v)) for k, v in times.items()},
        "trials_ms": times,
    }


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
