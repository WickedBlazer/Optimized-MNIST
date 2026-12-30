"""Poster for the repeated-column alias, aligned with the proof."""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from model import shift

from .ranks import HERE
from .witness import AMPLITUDE, BOOK, N, load_image

INK = "#142B40"
SOFT = "#496173"
TEAL = "#006C61"
ORANGE = "#A6431E"
PAPER = "#FAF9F4"
RULE = "#CAD5D8"


def draw():
    raw, _ = load_image()
    report = json.loads((HERE / "collision.json").read_text())
    grid = {r["dx"]: r for r in report["numerical"]["shifts"] if r["dy"] == 0}
    fig = plt.figure(figsize=(10.3, 9.4), facecolor=PAPER)

    def text(x, y, s, pt=15, c=INK, bold=False, center=False):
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

    def line(y):
        fig.add_artist(
            plt.Line2D(
                [0.05, 0.95], [y, y], transform=fig.transFigure, lw=1, color=RULE
            )
        )

    text(0.05, 0.951, "MNIST    /    CRANMER’S 154-BYTE CLASSIFIER", 13, TEAL, True)
    text(0.05, 0.881, "What two ampersands can hide", 28, INK, True)
    text(0.05, 0.804, "Two continuous images round to the same handwritten zero.", 16)
    text(
        0.05,
        0.753,
        "All ten scores agree at center and on all eight one-pixel shifts.",
        16,
    )
    line(0.706)
    text(0.05, 0.56, "Rounded image", 14, SOFT, True)
    text(
        0.05,
        0.431,
        "Change in the score gap between 8 and 0 across the two images",
        14,
        SOFT,
        True,
    )
    for name, y, c in [
        ("& at position 19", 0.361, TEAL),
        ("& at position 37", 0.305, ORANGE),
        ("Net change", 0.236, INK),
        ("Winners", 0.150, INK),
    ]:
        text(0.05, y, name, 15, c, True)
    palette = LinearSegmentedColormap.from_list("digit", [PAPER, INK])
    t = 2 * np.pi / 54
    diff = int(BOOK[8, 18]) - int(BOOK[0, 18])
    gain = AMPLITUDE * diff / N / (2 * np.sqrt(3) * 255**2)
    line(0.271)
    line(0.197)
    for dx, x in enumerate([0.435, 0.634, 0.833]):
        text(x, 0.667, ["Center", "+1 pixel", "+2 pixels"][dx], 15, INK, True, True)
        ax = fig.add_axes([x - 0.09, 0.473, 0.18, 0.172])
        ax.imshow(
            shift(raw[None], 0, dx)[0],
            cmap=palette,
            vmin=0,
            vmax=255,
            interpolation="nearest",
        )
        ax.set_axis_off()
        a = -gain * np.sin(2 * t) * np.sin(t * dx) * 1e6
        b = gain * np.sin(t) * np.sin(2 * t * dx) * 1e6
        assert abs(a + b - 1e6 * np.diff(grid[dx]["8_minus_0"])[0]) < 1e-5
        for change, y, c in [(a, 0.361, TEAL), (b, 0.305, ORANGE), (a + b, 0.236, INK)]:
            label = "0" if abs(change) < 1e-10 else f"{change:+.3f}".replace("-", "−")
            text(x, y, label, 17, c, y == 0.236, True)
        text(
            x,
            0.15,
            " and ".join(map(str, grid[dx]["predictions"])),
            18,
            ORANGE if dx == 2 else INK,
            True,
            True,
        )
    text(
        0.05,
        0.079,
        "Gaps shown in millionths of a normalized score unit. The final view is a near tie.",
        12,
        SOFT,
    )
    text(
        0.05,
        0.039,
        "Constructed from training row 20840. The certificate uses real intensities before rounding.",
        11,
        SOFT,
    )
    fig.savefig(HERE / "ampersands.png", dpi=180)
    fig.savefig(HERE / "ampersands.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    draw()
