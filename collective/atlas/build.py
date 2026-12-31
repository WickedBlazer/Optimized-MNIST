"""Build and verify the offline guide. Run python -m collective.atlas.build."""

import json
import subprocess
from pathlib import Path

import numpy as np

from collective.data import mnist
from golf.features import features
from seed import SHORT, weights
from seed import features as literal

HERE = Path(__file__).resolve().parent
W = weights(SHORT).T / float(2**63)
GROUP = slice(36, 39)


def population(x, y):
    """Count 3 to 7 switches after a shift with no crop or border effects."""
    inside = np.zeros((28, 28), dtype=bool)
    inside[2:26, 4:26] = True
    eligible = x[(y == 3) & ~x[:, ~inside].any(axis=1)]
    f = features(eligible)
    moved = features(np.roll(eligible, -2, axis=2))
    np.testing.assert_allclose(f[:, :18], moved[:, :18], atol=1e-12, rtol=0)
    start, end = f @ W, moved @ W
    diff = (moved[:, GROUP] - f[:, GROUP]) @ W[GROUP]
    correct = start.argmin(axis=1) == 3
    flips = correct & (end.argmin(axis=1) == 7)
    only = (start + diff).argmin(axis=1) == 7
    freeze = (end - diff).argmin(axis=1) == 3
    counts = {
        "eligible": len(f),
        "correct": int(correct.sum()),
        "flip": int(flips.sum()),
        "only": int((flips & only).sum()),
        "freeze": int((flips & freeze).sum()),
        "both": int((flips & only & freeze).sum()),
    }
    assert list(counts.values()) == [3325, 3134, 49, 36, 39, 31]
    return counts


def verify(engine, imgs):
    """Check browser maps, masks, class costs, removals and hybrids via NumPy."""
    # Stress-test the perimeter identity on images with ink one pixel from the edge.
    rng = np.random.default_rng(290)
    other = rng.integers(0, 256, (20, 26, 26))
    other = np.pad(other, ((0, 0), (1, 1), (1, 1)))
    script = (
        engine
        + "\nconst extra = "
        + json.dumps(other.reshape(len(other), -1).tolist())
        + """.map(im=>evaluate(im.map(v=>v/255)));
const all = examples.concat(extra);
const info = all.map(z=>[z.f,z.scores,z.parts.totals,
    slots.map(j=>digits.map(k=>z.scores[k]-W[j][k]*z.f[j]))]);
const mixed = [false,true].flatMap(g=>[false,true].map(r=>
    combine(examples[1],examples[3],g,r)));
const signals = probes.flatMap(grid=>grid.map(v=>Array.from(v)));
console.log(JSON.stringify([info,mixed,signals]));"""
    )
    info, mixed, signals = json.loads(
        subprocess.check_output(["node", "-"], text=True, input=script)
    )
    xx = np.concatenate([imgs, [np.roll(imgs[1], -j, axis=1) for j in [1, 2]], other])
    f = np.stack([literal(z / 255)[:54] for z in xx]) * 9072 / np.sqrt(3)
    scores = f @ W
    feat, score, parts, erase = map(np.array, zip(*info))
    g = f[:, GROUP] @ W[GROUP]
    # Directly recalculate the entire classifier with one @ in each position.
    edits = [
        weights(SHORT[:i] + b"@" + SHORT[i + 1 :]).T / float(2**63) for i in range(54)
    ]
    tests = {
        "features": (feat, f),
        "scores": (score, scores),
        "three masks": (parts.sum(axis=1), g[:, 3] - g[:, 7]),
        "edits": (erase, np.stack([f @ mat for mat in edits], axis=1)),
        "interventions": (
            np.array(mixed),
            np.stack([scores[r] - g[r] + g[t] for t in (1, 3) for r in (1, 3)]),
        ),
    }
    # Every pixel of all four response maps is an independent input to the FFT.
    strokes = []
    for dy, dx in [(0, 1), (1, 0), (1, -1), (1, 1)]:
        for y, x in np.ndindex(22, 22):
            stroke = np.zeros((28, 28))
            for step in (-1, 0, 1):
                stroke[3 + y + step * dy, 3 + x + step * dx] = 1
            strokes.append(literal(stroke)[:54])
    tests["isolated strokes"] = (
        np.array(signals),
        np.stack(strokes) * 9072 / np.sqrt(3),
    )
    for name, (actual, expected) in tests.items():
        err = abs(actual - expected).max()
        print(f"{name} max error {err:.3g}")
        np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)
    delta = (f[3] - f[1])[:, None] * W
    triples = delta.reshape(18, 3, 10).sum(axis=1)
    assert not ((scores[1] + delta).argmin(axis=1) == 7).any()
    np.testing.assert_array_equal(
        np.flatnonzero((scores[1] + triples).argmin(axis=1) == 7), [12]
    )
    np.testing.assert_array_equal(score[:4].argmin(axis=1), [7, 3, 3, 7])
    np.testing.assert_array_equal(np.argmin(mixed, axis=1), [3, 3, 7, 7])
    np.testing.assert_array_equal(erase[:2, 1].argmin(axis=1), [3, 3])
    np.testing.assert_allclose(parts[3] - parts[1], [10.641, 8.782, -1.786], atol=0.001)


def build():
    x, y = mnist()
    imgs = x[[16871, 5531]]
    assert y[[16871, 5531]].tolist() == [7, 3]
    counts = population(x, y)
    print(counts)
    engine = (
        f"const KEY={json.dumps(SHORT.decode())}, RAW="
        + json.dumps(imgs.reshape(2, -1).tolist(), separators=(",", ":"))
        + ";\n"
        + (HERE / "engine.js").read_text()
    )
    verify(engine, imgs)
    html = (HERE / "guide.template").read_text().replace("__ENGINE__", engine)
    html = html.replace("__UI__", (HERE / "ui.js").read_text())
    for name, value in counts.items():
        html = html.replace("__" + name.upper() + "__", f"{value:,}")
    (HERE / "guide.html").write_text(html)


if __name__ == "__main__":
    build()
