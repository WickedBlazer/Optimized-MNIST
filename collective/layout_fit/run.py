"""Run or resume the forecasted layout comparison from the repository root."""

import argparse
import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == "__main__":
    for var in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[var] = "1"

import numpy as np

from collective.layout.maps import LAYOUTS, SEEDS
from collective.layout_fit.train import (
    CODES,
    TABLE,
    fit_layout,
    library,
    reference_logits,
)
from golf.features import features

HERE = Path(__file__).resolve().parent
PREDICTIONS = HERE.parent / "layout" / "predictions.json"
OUTPUT = HERE / "fits.json"
N = 50000


def manifest(path):
    raw = path.read_bytes()
    forecast = json.loads(raw)
    if set(forecast["layouts"]) != {layout.name for layout in LAYOUTS} or forecast[
        "seeds"
    ] != list(SEEDS):
        raise ValueError("Forecast and fit plan disagree on layouts or seeds.")
    for layout in LAYOUTS:
        row = forecast["layouts"][layout.name]
        if (row["degrees"], row["selection"]) != (layout.degrees, layout.selection):
            raise ValueError(f"{layout.name} is inconsistent with forecast.")
    return {
        "prediction_sha256": hashlib.sha256(raw).hexdigest(),
        "train_range": [0, N],
        "seeds": list(SEEDS),
    }


def resume(path, header, f, y):
    if not path.exists():
        return {}
    saved = json.loads(path.read_text())
    if not all(saved[k] == v for k, v in header.items()):
        raise ValueError("The checkpoint used a different forecast, sample or seeds.")
    codes = {chr(i): j for j, i in enumerate(CODES)}
    by_name = {layout.name: layout for layout in LAYOUTS}
    records = {}
    for row in saved["fits"]:
        name, seed = row["layout"], row["seed"]
        if (
            (name, seed) in records
            or seed not in SEEDS
            or len(row["key"]) != f.shape[1]
        ):
            raise ValueError(f"Invalid saved fit for {name}, seed {seed}")
        z = [codes[v] for v in row["key"]]
        scores = by_name[name].change(f) @ TABLE[z]
        if np.count_nonzero(scores.argmin(1) == y) != row["hits"]:
            raise ValueError(f"Invalid hit count for {name}, seed {seed}")
        records[name, seed] = row
    return records


def train_grid(f, y, norm, target, header, path, workers):
    records = resume(path, header, f, y)
    order = [(layout.name, s) for layout in LAYOUTS for s in SEEDS]
    jobs = []
    for layout in LAYOUTS:
        todo = [s for s in SEEDS if (layout.name, s) not in records]
        for i in range(workers):
            if todo[i::workers]:
                jobs.append((layout, todo[i::workers]))
    if not jobs:
        print(f"All {len(order)} saved fits checked.", flush=True)
        return
    library()
    lock = threading.Lock()

    def run(job):
        layout, seeds = job

        def checkpoint(row):
            with lock:
                records[layout.name, row["seed"]] = dict(layout=layout.name, **row)
                saved = {**header, "fits": [records[k] for k in order if k in records]}
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(saved, indent=2) + "\n")
                temp.replace(path)
                print(
                    f"{len(records)}/{len(order)}",
                    layout.name,
                    row["seed"],
                    row["hits"],
                    row["seconds"],
                    flush=True,
                )

        fit_layout(
            layout.change(f), y, seeds, norm=norm, target=target, callback=checkpoint
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(run, jobs):
            pass
    if len(records) != len(order):
        raise RuntimeError("Missing fits.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1, choices=(1, 2))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    header = manifest(PREDICTIONS)
    print(header, flush=True)
    with np.load("data/mnist.npz", allow_pickle=False) as data:
        f = features(data["x_train"][:N], length=57)
        y = data["y_train"][:N]
    norm = np.linalg.norm(f, axis=1)
    target = reference_logits(f, y, norm=norm)
    print("Teacher hits", int(np.count_nonzero(target.argmax(1) == y)), flush=True)
    train_grid(f, y, norm, target, header, args.output, args.workers)


if __name__ == "__main__":
    main()
