"""Diagrams from the fixed stroke and intervention experiments."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from collective.data import mnist
from collective.latent.inverse.bar import CENTERS, observe
from collective.margins import POWER, ids
from golf.features import features
from seed import SHORT

HERE = Path(__file__).parent
INK = "#122E40"
MID = "#496271"
PALE = "#E5ECEE"
TEAL = "#007267"
WARM = "#B43D20"
GOLD = "#F8C253"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MID,
        "xtick.color": MID,
        "ytick.color": MID,
        "axes.edgecolor": PALE,
        "pdf.fonttype": 42,
    }
)


def export(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(
            HERE / f"{name}.{ext}", dpi=202, bbox_inches="tight", pad_inches=0.045
        )
    plt.close(fig)


def responses():
    g = observe(SHORT)
    fig = plt.figure(figsize=(10.8, 4.2))
    title = {"ha": "left", "va": "top", "fontsize": 15, "weight": "bold"}
    fig.text(0.02, 0.985, "One bar, 19 positions", **title)
    fig.text(0.40, 0.985, "Nine score gaps at each position", **title)
    fig.text(0.02, 0.876, "One image per position", fontsize=11.5, color=MID)
    fig.text(0.40, 0.876, "Digit score minus the score for 9", fontsize=11.5, color=MID)
    ax = fig.add_axes([0.018, 0.134, 0.274, 0.663])
    ax.set_xlim(0, 28)
    ax.set_ylim(28, 0)
    ax.set_aspect("equal")
    ax.set_facecolor(INK)
    for x in range(1, 28):
        ax.axhline(x, color="#2D4757", lw=0.47)
        ax.axvline(x, color="#2D4757", lw=0.47)
    for j, (y, x) in enumerate(CENTERS):
        if j != 1:
            ax.add_patch(Rectangle((x - 1, y), 3, 1, fc="#455F6E", ec="none", zorder=3))
            ax.add_patch(Rectangle((x, y), 1, 1, fc="#8DA0A9", ec="none", zorder=4))
        else:
            ax.add_patch(Rectangle((x - 1, y), 3, 1, fc=GOLD, ec="none", zorder=4))
            ax.add_patch(Rectangle((x, y), 1, 1, fc="#FFFBEB", ec="none", zorder=5))
            ax.add_patch(
                Rectangle(
                    (x - 1.45, y - 0.45),
                    3.9,
                    1.9,
                    fill=False,
                    ec=GOLD,
                    lw=1.6,
                    zorder=6,
                )
            )
    ax.set_xticks([])
    ax.set_yticks([])
    fig.text(0.02, 0.04, "Levels 117, 213, 117 on black", fontsize=11, color=INK)
    h = fig.add_axes([0.405, 0.134, 0.566, 0.663])
    limit = np.max(np.abs(g))
    colors = LinearSegmentedColormap.from_list("gap", [TEAL, "#FDFBF3", WARM])
    h.pcolormesh(
        g.T, edgecolors="white", linewidth=0.65, cmap=colors, vmin=-limit, vmax=limit
    )
    h.set_ylim(9, 0)
    h.set_xlim(0, 19)
    h.set_xticks(np.arange(0, 19, 2) + 0.5, labels=np.arange(1, 20, 2))
    h.set_yticks(np.arange(9) + 0.5, labels=np.arange(9))
    h.tick_params(length=0, pad=4, labelsize=10)
    h.add_patch(
        Rectangle(
            (1, 0), 1, 9, fill=False, ec="#d4930f", lw=2.3, zorder=4, clip_on=False
        )
    )
    for spine in h.spines.values():
        spine.set_visible(False)
    h.text(
        -0.04,
        0.5,
        "Digit",
        transform=h.transAxes,
        rotation=90,
        va="center",
        ha="right",
        color=MID,
    )
    fig.text(0.403, 0.014, "Lower favors the digit", color=TEAL, fontsize=11)
    fig.text(0.968, 0.014, "Higher favors 9", color=WARM, ha="right", fontsize=11)
    export(fig, "responses")


def twin():
    x, y = mnist(16871, 16872)
    assert y.item() == 7
    f = features(x)[0]
    fixed = SHORT
    twin = fixed[:1] + fixed[2:3] + fixed[1:2] + fixed[3:]
    keys = [fixed, twin, fixed[:1] + b"@" + fixed[2:], twin[:1] + b"@" + twin[2:]]
    scores = np.array([f @ POWER[ids(k)] for k in keys])
    np.testing.assert_allclose(scores[0], scores[1])
    assert scores.argmin(1).tolist() == [7, 7, 3, 7]
    fig = plt.figure(figsize=(10.8, 3.15))
    a = fig.add_axes([0, 0.135, 0.23, 0.77])
    cmap = LinearSegmentedColormap.from_list("ink", ["#F2F5F5", INK])
    a.imshow(x[0], cmap=cmap, vmin=0, vmax=255, interpolation="nearest")
    a.set_axis_off()
    fig.text(0.115, 0.045, "Training row 16871", ha="center", fontsize=10.5, color=MID)
    gap = scores[:, 3] - scores[:, 7]
    fig.text(0.268, 0.90, "First bytes", weight="bold", color=MID)
    fig.text(0.458, 0.90, "Advantage of 7 over 3", weight="bold", color=MID)
    fig.text(0.948, 0.90, "Winner", ha="center", weight="bold", color=MID)
    for j, (label, s) in enumerate(zip(["·u·", "··u", "·@·", "·@u"], gap)):
        y0 = [0.725, 0.553, 0.299, 0.127][j]
        fig.text(
            0.27,
            y0,
            label,
            fontsize=19,
            fontfamily="DejaVu Sans Mono",
            va="center",
            weight="bold",
        )
        color = TEAL if s > 0 else WARM
        origin = 0.635
        width = 0.14 * abs(s) / 32
        fig.add_artist(
            Rectangle(
                (origin if s > 0 else origin - width, y0 - 0.036),
                width,
                0.072,
                transform=fig.transFigure,
                fc=color,
            )
        )
        fig.text(
            origin + np.sign(s) * (width + 0.012),
            y0,
            f"{s:+.2f}".replace("-", "−"),
            fontsize=12,
            va="center",
            ha="left" if s > 0 else "right",
            color=color,
        )
        fig.text(
            0.948,
            y0,
            str(scores[j].argmin()),
            ha="center",
            va="center",
            weight="bold",
            color=color,
            fontsize=17,
        )
    fig.add_artist(plt.Line2D([0.263, 1], [0.43, 0.43], lw=1.3, color="#CAD5D9"))
    fig.add_artist(plt.Line2D([origin, origin], [0.05, 0.81], lw=0.7, color=MID))
    export(fig, "twins")


if __name__ == "__main__":
    responses()
    twin()
