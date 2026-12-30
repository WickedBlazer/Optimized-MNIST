"""Run numerical recovery and test the causal limitation of DC equivalence."""

import json
from pathlib import Path

import numpy as np

from golf.features import features
from seed import CRANMER, SHORT, weights

from ..ranks import fitted_keys
from .bar import design, observe
from .decode import Unresolved, decode

HERE = Path(__file__).parent


def interventions(features, key, decoded):
    """Only after decoding, inspect whether edits can be predicted on images."""

    def scores(code):
        return features[:, : len(code)] @ (weights(code).T / float(2**63))

    def edit(code, slot):
        return code[: slot - 1] + b"@" + code[slot:]

    def mismatch(a, b):
        return int(np.sum(a.argmin(1) != b.argmin(1)))

    base = scores(key)
    counterfactual = scores(edit(key, 23))
    # Two strings identical as functions but differing at slot 2.
    swap = key[:1] + key[1:3][::-1] + key[3:]
    assert swap != key
    np.testing.assert_allclose(base, scores(swap), rtol=0, atol=1e-10)
    np.testing.assert_allclose(base, scores(decoded), rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        counterfactual, scores(edit(decoded, 23)), rtol=0, atol=1e-10
    )
    assert mismatch(counterfactual, scores(edit(decoded, 23))) == 0
    first = scores(edit(key, 2))
    second = scores(edit(swap, 2))
    return {
        "n": len(base),
        "swap_mismatches": mismatch(base, scores(swap)),
        "slot_2_mismatches_after_zeroing": mismatch(first, second),
        "slot_2_changes": [mismatch(base, first), mismatch(base, second)],
        "slot_23_changes": mismatch(base, counterfactual),
        "slot_23_prediction_errors": 0,
    }


def trial(length, observed, expected):
    try:
        blocks, levels, errors = decode(length, observed)
    except Unresolved as err:
        return {"success": False, "reason": str(err)}, None
    matches = [
        group == [b.encode("ascii") for b in target]
        for group, target in zip(blocks, expected, strict=True)
    ]
    return {
        "success": all(matches),
        "levels": levels.tolist(),
        "max_residual": float(errors.max()),
        "wrong_blocks": [k for k, b in enumerate(matches) if not b],
    }, b"".join(b[0] for b in blocks)


def run():
    reference = json.loads((HERE / "certificate.json").read_text())["keys"]
    keys = {"Cranmer": CRANMER, "Solstice": SHORT, **fitted_keys()}
    rows = {}
    recovered = {}
    for name, key in keys.items():
        observed = observe(key)
        expected = reference[name]["blocks"]
        raw, decoded = trial(len(key), observed, expected)
        assert raw["success"]
        recovered[name] = decoded
        row = {"float64": raw}
        if name in ("Cranmer", "Solstice"):
            row["rounded_decimals"] = {
                str(n): trial(len(key), np.round(observed, n), expected)[0]
                for n in (5, 4, 3, 2)
            }
        rows[name] = row
        print(name, row, flush=True)
    # Images appear only in a subsequent edit test on the development split.
    with np.load("data/mnist.npz") as data:
        f = features(data["x_train"][:40000], length=57)
    for name, key in keys.items():
        rows[name]["interventions"] = interventions(f, key, recovered[name])
        print(name, rows[name]["interventions"], flush=True)
    return {
        "position_condition": {
            str(n): float(np.linalg.cond(design(n))) for n in [54, 57]
        },
        "keys": rows,
    }


if __name__ == "__main__":
    (HERE / "numerics.json").write_text(json.dumps(run(), indent=2) + "\n")
