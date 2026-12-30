"""Run the locked evaluations from the repository root."""

import json

from collective import data
from collective.strokes.study import HERE, run


def evaluate(name, offset, images, labels, writers=None):
    print("Evaluating", name, len(labels), flush=True)
    result = run(images, labels, split=name, offset=offset, writers=writers)
    path = HERE / f"{name}.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("Wrote", path, flush=True)


if __name__ == "__main__":
    evaluate("mnist", 50000, *data.mnist(50000, 60000))
    evaluate("qmnist", 10000, *data.extra())
