"""Rebuild the share graphic and vector figure from data and measured results."""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D

from model import BETA, SINE, H, derivatives, moments, shift
from study import MOVES, OUT

NAVY = "#102539"
DARK = "#091827"
TEAL = "#007c70"
RED = "#c24117"
BLUE = "#54e5cc"
GOLD = "#ff9f68"
WHITE = "#f4f7fa"
GRAY = "#b8cada"


def report_figure(im, lab):
    y, x = derivatives(im)
    signed = -((y - x) ** 2) * H * SINE
    fig = plt.figure(figsize=(7.15, 2.56))
    cm = LinearSegmentedColormap.from_list("balance", [TEAL, "#f8f7f2", RED])
    for i, k in enumerate((3, 9)):
        ax = fig.add_axes([0.005 + i * 0.232, 0.24, 0.216, 0.60])
        ink = im[lab == k].mean(axis=0)
        avg = signed[lab == k].mean(axis=0)
        ax.imshow(avg, vmin=-0.17, vmax=0.17, cmap=cm, interpolation="nearest")
        ax.contour(ink, [0.28], colors=NAVY, linewidths=0.65)
        ax.contour(-SINE, [0], colors="#798793", linewidths=0.42, linestyles=":")
        ax.axis("off")
        ax.set_title(f"True {k}s", fontsize=10, color=NAVY, fontweight="bold", pad=7)
        ax.text(
            0.5,
            -0.13,
            "Mean $G$ = " + f"{avg.sum():+.2f}".replace("-", "−"),
            size=9,
            color=RED if k == 3 else TEAL,
            transform=ax.transAxes,
            ha="center",
        )
    cb = fig.add_axes([0.128, 0.066, 0.202, 0.039])
    cb.imshow(np.linspace(-1, 1, 100)[None, :], aspect="auto", cmap=cm)
    cb.axis("off")
    for x0, txt, clr in ((0.098, "−.17", TEAL), (0.361, "+.17", RED)):
        fig.text(x0, 0.086, txt, ha="center", va="center", size=8, color=clr)
    tab = np.loadtxt(OUT / "translations.csv", delimiter=",", skiprows=1)
    ax = fig.add_axes([0.553, 0.205, 0.433, 0.676])
    phi = np.linspace(-1.93, 1.93, 350)
    v = -(
        H
        * np.exp(
            2j * np.pi * (np.arange(28)[None, :] / 27 + np.arange(28)[:, None] / 14)
        )
        * (y - x) ** 2
    ).sum((1, 2))
    gap = v[lab == 3].mean() - v[lab == 9].mean()
    ax.plot(phi, (gap * np.exp(1j * phi)).imag, color=NAVY, lw=1.5, label="Forecast")
    ax.axhline(0, color="#7891a4", lw=0.7, ls=":")
    ax.scatter(
        tab[:, 2],
        tab[:, 6],
        s=14,
        edgecolor=NAVY,
        lw=0.65,
        color="white",
        label="Measured",
        zorder=3,
    )
    for dx, col, lab0, off in [
        (-4, RED, "Left", (-7, -23)),
        (4, TEAL, "Right", (-49, -3)),
    ]:
        (row,) = tab[(tab[:, 0] == 2) & (tab[:, 1] == dx)]
        ax.scatter(row[2], row[6], s=39, c=col, edgecolor="white", lw=0.7, zorder=4)
        ax.annotate(
            lab0,
            (row[2], row[6]),
            xytext=off,
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=col,
        )
    ax.set(
        xlim=(-1.97, 1.97),
        ylim=(-17, 18),
        xticks=[-1.8, -0.9, 0, 0.9, 1.8],
        yticks=[-15, -10, -5, 0, 5, 10, 15],
    )
    ax.set_title(
        "Mean signal on 3s minus 9s", size=10, weight="bold", color=NAVY, pad=5
    )
    ax.set_xlabel("Phase added by translation (radians)", size=8.7, labelpad=2)
    ax.tick_params(labelsize=8, width=0.6, length=2)
    ax.legend(frameon=False, loc="lower left", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#8d9ea8")
    fig.savefig("phase.pdf")
    fig.savefig("phase.png", dpi=220)
    plt.close(fig)


def edge_panel(ax, a):
    """Flat ink is pale. Light at each edge encodes local signed energy."""
    y, x = derivatives(a)
    h = -H * SINE
    mag = (y - x) ** 2
    pos, neg = np.array(to_rgb(GOLD)), np.array(to_rgb(BLUE))
    color = np.where(h[..., None] > 0, pos, neg)
    base = np.array(to_rgb("#132a40"))
    bg = base + (0.17 * abs(h))[..., None] * (color - base)
    base = bg + (0.67 * a)[..., None] * (np.array(to_rgb("#d0d8df")) - bg)
    effect = np.minimum(1, (abs(h) * mag / 0.62) ** 0.63)
    arr = base + effect[..., None] * (color * 1.13 - base)
    ax.imshow(arr.clip(0, 1), interpolation="nearest")
    ax.contour(
        h, levels=[0], linewidths=0.8, colors=WHITE, alpha=0.42, linestyles="dotted"
    )
    ax.axis("off")


def social(x):
    diag = json.loads((OUT / "diagnostics.json").read_text())
    aud = json.loads((OUT / "audit.json").read_text())
    left, right = [aud["shift"][str(dx)]["observed"]["value"] for _, dx in MOVES]
    n = aud["pair"]["n3"] + aud["pair"]["n9"]
    example = diag["illustration"]
    a = x[[example["index"]]] / 255.0
    original = moments(a)
    s = original["scores"][0]
    fig = plt.figure(figsize=(9, 11.25), facecolor=DARK)

    def text(u, v, label, fontsize=16, color=WHITE, weight="normal", align="left"):
        fig.text(
            u,
            v,
            label,
            fontsize=fontsize,
            color=color,
            weight=weight,
            ha=align,
            va="center",
        )

    def line(y):
        fig.add_artist(
            Line2D(
                [0.06, 0.94], [y, y], color="#365269", lw=0.9, transform=fig.transFigure
            )
        )

    text(0.06, 0.952, "MNIST    /    THE LAST TWO WEIGHT BYTES    v~", 13, BLUE, "bold")
    text(0.058, 0.896, "One 9, two directions", 34, WHITE, "bold")
    text(0.06, 0.838, "The model weighs diagonal edges by position.", 18)
    text(0.06, 0.800, "Orange energy minus teal estimates its signal T.", 18)
    text(0.263, 0.751, "■  Favors 9", 17, BLUE, "bold", "center")
    text(0.738, 0.751, "■  Favors 3", 17, GOLD, "bold", "center")
    for i, ((dy, dx), clr) in enumerate(zip(MOVES, (BLUE, GOLD))):
        u = 0.265 + 0.47 * i
        im = shift(a, dy, dx)
        ax = fig.add_axes([u - 0.198, 0.407, 0.396, 0.317])
        edge_panel(ax, im[0])
        text(
            u,
            0.378,
            ("4 left" if dx < 0 else "4 right") + "  ·  2 down",
            18,
            WHITE,
            "bold",
            "center",
        )
        info = example["changes"][i]
        pred = np.argmin(s + BETA * (info["measured"] - example["T"]))
        text(
            u,
            0.319,
            f"{info['predicted']:+.2f}".replace("-", "−"),
            18,
            GRAY,
            "normal",
            "center",
        )
        text(
            u,
            0.279,
            f"{info['measured']:+.2f}".replace("-", "−"),
            20,
            clr,
            "bold",
            "center",
        )
        text(u, 0.231, str(pred), 25, clr, "bold", "center")
    for v, label in ((0.319, "Forecast T"), (0.279, "Actual T"), (0.231, "Winner*")):
        text(0.5, v, label, 14, GRAY, "normal", "center")
    line(0.346)
    line(0.196)
    text(0.06, 0.166, "*Only T changes here. The bytes add 2.53 × T to the", 15)
    text(0.06, 0.134, "3-over-9 margin. This example was selected for a flip.", 15)
    text(
        0.06,
        0.086,
        f"3 vs 9    /    {n:,} images    /    AUC of T    {left:.3f} left    ·    {right:.3f} right",
        13.4,
        WHITE,
        "bold",
    )
    text(
        0.06,
        0.041,
        "M. Cranmer  ·  @SolsticeEm73365 variant  ·  MNIST train #195  ·  CC BY-SA 3.0",
        11,
        GRAY,
    )
    fig.savefig("two-moves.png", dpi=200, facecolor=DARK)
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    with np.load("data/mnist.npz") as data:
        x = data["x_train"]
        lab = data["y_train"][40000:]
    mask = np.isin(lab, (3, 9))
    report_figure(x[40000:][mask] / 255.0, lab[mask])
    social(x)


if __name__ == "__main__":
    main()
