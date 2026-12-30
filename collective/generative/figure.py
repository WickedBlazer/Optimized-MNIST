"""Illustrate signed responses and their role in motion-based letter recovery."""

import json
from pathlib import Path
from statistics import mean

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter

from collective.generative.polarity import AXES, signs
from collective.generative.report import summary

HERE = Path(__file__).resolve().parent
INDEX = 8180
ROW = 14
COLS = [12, 15]
INK = "#172838"
SOFT = "#4F6275"
PAPER = "#F3F6F8"
RULE = "#D8E0E6"
RED = "#B4421E"
GREEN = "#007465"
PURPLE = "#5C42C6"


def measurements():
    with np.load("data/mnist.npz") as data:
        x = data["x_train"][INDEX].astype(float) / 255
        assert data["y_train"][INDEX] == 1
    signed = summary(json.loads((HERE / "alignment.json").read_text()))
    folded = summary(json.loads((HERE / "polarity.json").read_text()))
    hits = {name: mean(r["all"] for r in rows) for name, rows in folded.items()}
    best = max(hits, key=hits.get)
    counts = [mean(r["all"] for r in signed["3_signed"]), hits[best]]
    assert best == "3_fold_down_right"
    dy, dx = np.gradient(x)
    flip = signs(dy, dx, *AXES[best.removeprefix("3_fold_")])
    fields = [-dx, -dx * flip]
    # Covariance K of smooth mean-removed displacements on the marked pair.
    impulse = np.zeros((2, 28, 28))
    impulse[np.arange(2), ROW, COLS] = 1
    h = gaussian_filter(impulse - 1 / 784, (0, 4, 4)).reshape(2, -1)
    k = h @ h.T
    g = np.column_stack([dy[ROW, COLS], dx[ROW, COLS]])
    corr = []
    for normals in (g, g * flip[ROW, COLS, None]):
        cov = k * (normals @ normals.T)
        corr.append(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]))
    assert corr[0] < 0 and np.isclose(corr[0], -corr[1])
    return x, fields, corr, counts


def number(v):
    return f"{v:+.2f}".replace("-", "−")


def figure():
    x, fields, corr, counts = measurements()
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "font.size": 14,
            "pdf.fonttype": 42,
            "axes.unicode_minus": True,
        }
    )
    fig = plt.figure(figsize=(7.2, 11.2), facecolor="white")

    def text(a, b, line, size=14, color=INK, bold=False, ha="left", **opts):
        fig.text(
            a,
            b,
            line,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            ha=ha,
            va="center",
            **opts,
        )

    def rule(height):
        fig.add_artist(Line2D([0.048, 0.952], [height, height], lw=1.1, c=RULE))

    text(0.048, 0.96, "One stroke, opposite changes", 22.2, bold=True)
    text(
        0.05,
        0.906,
        "As the 1 slides right, A loses ink and B gains it. The test\nkeeps the size of each change but flips the sign at B.",
        13.35,
        SOFT,
        linespacing=1.35,
    )
    ink = LinearSegmentedColormap.from_list("ink", [PAPER, INK])
    palette = LinearSegmentedColormap.from_list(
        "change", [RED, "#F5AD89", PAPER, "#67BEB0", GREEN], N=257
    )
    xs = (0.19, 0.50, 0.81)
    headers = ("Handwritten 1", "Moves right", "Sign control")
    for j, field in enumerate([x, *fields]):
        text(xs[j], 0.848, headers[j], 13.4, INK, True, "center")
        ax = fig.add_axes([xs[j] - 0.139, 0.583, 0.278, 0.242])
        ax.imshow(
            field,
            interpolation="nearest",
            cmap=ink if j == 0 else palette,
            vmin=0 if j == 0 else -0.5,
            vmax=1 if j == 0 else 0.5,
        )
        ax.set(xlim=(4.5, 22.5), ylim=(26.5, 2.2))
        ax.set_axis_off()
        for i, (col, label) in enumerate(zip(COLS, ("A", "B"))):
            u = 1 if i else -1
            ax.plot([col + u * 0.67, col + u * 3.65], [ROW, ROW], lw=1.15, c=INK)
            ax.plot(
                col,
                ROW,
                marker="o",
                ms=8.6,
                markeredgewidth=2.6,
                mfc="none",
                mec="white",
            )
            ax.plot(
                col, ROW, marker="o", ms=8.6, markeredgewidth=1.3, mfc="none", mec=INK
            )
            ax.text(
                col + u * 4.65,
                ROW,
                label,
                ha="center",
                va="center",
                fontsize=13,
                color=INK,
                weight="bold",
            )
        if not j:
            ax.annotate(
                "",
                (22.3, 7.7),
                (16.5, 7.7),
                arrowprops={
                    "arrowstyle": "-|>",
                    "lw": 2.6,
                    "mutation_scale": 16,
                    "color": PURPLE,
                },
            )
    text(
        0.051,
        0.556,
        "Estimated ink change per pixel moved right  ·  Ink scale 0–1",
        12.4,
        SOFT,
    )
    for i, (col, label) in enumerate(zip(COLS, ("A   Left edge", "B   Right edge"))):
        ypos = 0.517 - i * 0.037
        text(0.051, ypos, label, 13.6, bold=True)
        for xp, field in zip(xs[1:], fields):
            v = field[ROW, col]
            text(xp, ypos, number(v), 15.5, RED if v < 0 else GREEN, True, "center")
    rule(0.452)
    text(0.049, 0.418, "When motion varies in direction", 17.2, bold=True)
    text(
        0.05,
        0.367,
        "Nearby pixels move together. As ink rises at A, it tends\nto fall at B. Flipping the sign at B reverses this link.",
        13.4,
        SOFT,
        linespacing=1.35,
    )

    def bar_chart(center, values, names, limit, ticks, labels, colors, values_fmt):
        a, b = 0.405, 0.942
        lo, hi = limit

        def scale(n):
            return a + (b - a) * (n - lo) / (hi - lo)

        for i, (v, label, color) in enumerate(zip(values, names, colors)):
            yy = center + 0.019 - i * 0.038
            text(0.05, yy, label, 13.1, bold=True)
            fig.add_artist(
                Line2D([a, b], [yy, yy], color=PAPER, lw=16.3, solid_capstyle="butt")
            )
            fig.add_artist(
                Line2D(
                    [scale(0), scale(v)],
                    [yy, yy],
                    color=color,
                    lw=16.3,
                    solid_capstyle="butt",
                )
            )
            text(
                (scale(0) + scale(v)) / 2,
                yy,
                values_fmt(v),
                13.2,
                "white",
                True,
                "center",
            )
        for t, label in zip(ticks, labels):
            x0 = scale(t)
            if t == 0 and lo < 0:
                fig.add_artist(
                    Line2D([x0, x0], [center - 0.03, center + 0.03], lw=1, c=SOFT)
                )
            text(x0, center - 0.045, label, 12.1, SOFT, ha="center")

    bar_chart(
        0.296,
        corr,
        ["Original signs", "Sign control"],
        (-1, 1),
        [-1, 0, 1],
        ["−1", "0", "+1"],
        [RED, GREEN],
        number,
    )
    text(0.05, 0.252, "Ink correlation", 12.0, SOFT)
    rule(0.228)
    text(0.05, 0.201, "Which signs help recover hidden letters?", 16.0, bold=True)
    text(
        0.05,
        0.159,
        "Whole-image correlations help guess one hidden letter\nat a time in 22 keys. Bars show mean hits out of 1,191.",
        13.0,
        SOFT,
        linespacing=1.3,
    )
    bar_chart(
        0.093,
        counts,
        ["Original signs", "Best sign control"],
        (0, 1191),
        [0, 600, 1191],
        ["0", "600", "1,191"],
        [PURPLE, SOFT],
        lambda v: f"{v:.1f}",
    )
    text(
        0.05,
        0.016,
        "MNIST row 8180   ·   3 images per digit   ·   8 development draws",
        11.1,
        SOFT,
    )
    return fig


if __name__ == "__main__":
    plot = figure()
    for ext in ("png", "pdf"):
        plot.savefig(HERE / f"signs.{ext}", dpi=220)
    plt.close(plot)
