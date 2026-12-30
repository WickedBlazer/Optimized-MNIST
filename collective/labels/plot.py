"""Plot the target-aware three-label experiment from the literal digit inputs."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from seed import PRINTABLE, SHORT, features, weights

HERE = Path(__file__).resolve().parent
INK = "#142B40"
SOFT = "#496173"
TEAL = "#006C61"
ORANGE = "#A6431E"
PAPER = "#FAF9F4"
RULE = "#CAD5D8"


def draw():
    rows = json.loads((HERE / "labels.json").read_text())["Solstice"]["three"]
    with np.load("data/mnist.npz", allow_pickle=False) as data:
        images = data["x_train"][:40000][[r["row"] for r in rows]]
    known = weights(SHORT).astype(float) / float(2**63)
    known[:, 22:24] = 0
    book = weights(PRINTABLE).T.astype(float) / float(2**63)
    keep = np.ones((95, 95), dtype=bool)
    fig = plt.figure(figsize=(11, 7.3), facecolor=PAPER)

    def text(x, y, s, pt=14, c=INK, bold=False, center=False):
        fig.text(
            x,
            y,
            s,
            color=c,
            fontsize=pt,
            weight="bold" if bold else "normal",
            va="center",
            ha="center" if center else "left",
        )

    text(0.05, 0.946, "MNIST    /    SOLSTICE’S 147-BYTE CLASSIFIER", 12, TEAL, True)
    text(0.05, 0.866, "Three winners identify two missing letters", 25, INK, True)
    text(
        0.05,
        0.790,
        "Keep the other 52 letters fixed. Start with all 9,025 ordered pairs of printable characters.",
        14,
    )
    line = plt.Line2D(
        [0.05, 0.95], [0.745, 0.745], transform=fig.transFigure, lw=1, color=RULE
    )
    fig.add_artist(line)
    palette = LinearSegmentedColormap.from_list("digit", [PAPER, INK])
    for idx, (image, r) in enumerate(zip(images, rows, strict=True)):
        f = features(image)[: len(SHORT)]
        scores = known @ f + f[22] * book[:, None, :] + f[23] * book[None, :, :]
        keep &= scores.argmin(2) == r["observed"]
        assert keep.sum() == r["survivors"]
        left = 0.076 + idx * 0.310
        center = left + 0.113
        digit = fig.add_axes([left, 0.614, 0.075, 0.113])
        digit.imshow(image, cmap=palette, interpolation="nearest")
        digit.axis("off")
        text(left + 0.085, 0.688, f"Winner {r['observed']}", 15, INK, True)
        text(left + 0.085, 0.643, f"Row {r['row']:,}", 12, SOFT)
        ax = fig.add_axes([left, 0.246, 0.226, 0.226 * 11 / 7.3])
        ax.imshow(
            keep,
            origin="lower",
            extent=[31.5, 126.5, 31.5, 126.5],
            cmap=ListedColormap(["#E5ECEB", TEAL]),
            interpolation="nearest",
            vmin=0,
            vmax=1,
        )
        ax.scatter(
            102, 102, s=135, facecolors="none", edgecolors=ORANGE, linewidths=1.9
        )
        ax.scatter(102, 102, s=11, color=ORANGE)
        ticks = [32, 102, 126]
        names = ["32", "f", "126"]
        ax.set_xticks(ticks, names)
        ax.set_yticks(ticks, names)
        ax.tick_params(length=0, pad=5, labelsize=10, colors=SOFT)
        for side in ax.spines.values():
            side.set_color(RULE)
        if idx == 0:
            ax.set_ylabel("Slot 23", color=SOFT, fontsize=12)
        ax.set_xlabel("Slot 24", color=SOFT, fontsize=12, labelpad=1)
        label = (
            f"{int(keep.sum()):,} pairs remain"
            if keep.sum() != 1
            else "Only ff remains"
        )
        text(center, 0.133, label, 15, TEAL if idx < 2 else ORANGE, True, True)
    text(
        0.05,
        0.051,
        "Green cells match every answer so far. The ring marks ff, ASCII 102 in both slots.",
        13,
        SOFT,
    )
    fig.savefig(HERE / "winners.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw()
