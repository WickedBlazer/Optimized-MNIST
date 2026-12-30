"""Independent accuracy checks by direct NumPy FFT for the locked training prefix."""

import json
from pathlib import Path

import numpy as np

from collective.refit.train import BOOK_SEED, CODES, OUTPUT, SEEDS, N

RECORD = Path(__file__).with_name("checks.json")


def reference_books():
    rows = []
    for symbol in range(32, 127):
        row = []
        for exponent in range(11, 21):
            unsigned = pow(symbol, exponent, 2**64)
            signed = unsigned - 2**64 if unsigned >= 2**63 else unsigned
            row.append(signed / 2**63)
        rows.append(row)
    powers = np.array(rows)
    shuffled = np.random.default_rng(BOOK_SEED).permuted(powers, axis=1)
    return {"powers": powers, "shuffled": shuffled}


def key_indices(key):
    symbols = np.array(list(key.encode("ascii")))
    assert len(symbols) == 54 and np.isin(symbols, CODES).all()
    return symbols - 32


def check_keys(obj, book):
    assert obj["train_range"] == [0, N] and obj["seeds"] == SEEDS
    assert obj["book_seed"] == BOOK_SEED
    assert set(obj["books"]) == set(book)
    for name, columns in book.items():
        np.testing.assert_array_equal(obj["books"][name], columns)
    fits = obj["fits"]
    actual = {(r["book"], r["seed"]) for r in fits}
    expected = {(name, seed) for name in book for seed in SEEDS}
    assert actual == expected and len(fits) == len(expected)
    assert len({r["key"] for r in fits}) == len(fits)
    for r in fits:
        key_indices(r["key"])
        key_indices(r["initial_key"])


def literal(images):
    d = np.gradient
    return np.stack([np.fft.irfftn(X * d(d(X))).T[:3, :3].ravel() for X in images])


def verify():
    obj = json.loads(OUTPUT.read_text())
    books = reference_books()
    check_keys(obj, books)
    with np.load("data/mnist.npz", allow_pickle=False) as d:
        features = literal(d["x_train"][:N])
        labels = d["y_train"][:N]
    result = {}
    for name, table in books.items():
        fits = [r for r in obj["fits"] if r["book"] == name]
        min_gap = np.inf
        answers = []
        characters = []
        for entry in fits:
            for stage in ("initial_", ""):
                index = key_indices(entry[stage + "key"])
                scores = features @ table[index]
                winners = scores.argmin(1)
                assert np.count_nonzero(winners == labels) == entry[stage + "hits"]
                top2 = np.partition(scores, 1, axis=1)[:, :2]
                min_gap = min(min_gap, float(np.diff(top2, axis=1).min()))
                if not stage:
                    answers.append(winners)
                    characters.append(index)
        assert min_gap > 1e-12
        i, j = np.triu_indices(len(fits), 1)
        keys = np.stack(characters)
        pred = np.stack(answers)
        common = (keys[i] == keys[j]).sum(1)
        agreement = (pred[i] == pred[j]).sum(1)
        result[name] = {
            "seeds": len(fits),
            "pairs": len(i),
            "train_n": N,
            "mean_initial_hits": float(np.mean([r["initial_hits"] for r in fits])),
            "mean_hits": float(np.mean([r["hits"] for r in fits])),
            "min_hits": min(r["hits"] for r in fits),
            "max_hits": max(r["hits"] for r in fits),
            "min_common": int(common.min()),
            "mean_common": float(common.mean()),
            "max_common": int(common.max()),
            "mean_agreement": float(agreement.mean() / N),
            "minimum_winning_gap_raw": min_gap,
        }
    return result


if __name__ == "__main__":
    details = verify()
    RECORD.write_text(json.dumps(details, indent=2) + "\n")
    print(details)
