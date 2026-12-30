"""Build the standalone explorer and print figures from literal FFT measurements."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from model import BETA, W
from pairs.handwriting import OUT, literal
from pairs.switch import TABLE, make_pair
from pairs.topology import family

INK = "#192843"
BG = "#fbf8ef"
RUST = "#bd4429"
COOL = "#006965"
MUTE = "#4d5b71"
GREY = LinearSegmentedColormap.from_list("ink", [BG, INK])
EDIT = LinearSegmentedColormap.from_list("signed", [RUST, "#eeeade", COOL])


def handwriting():
    with np.load(OUT / "radius.npz") as d:
        m = d["image"]
        u = np.zeros_like(m, float)
        u[(m > 0) & (m < 255)] = d["h"] / int(d["denominator"])
    return m, u


def record(m, u):
    f = np.stack([literal(z / 255) for z in (m - u, m, m + u)])
    return {
        "m": m.ravel().tolist(),
        "u": u.ravel().tolist(),
        "scores": (f @ W.T).tolist(),
        "T": ((f[:, 53] - f[:, 52]) / 2).tolist(),
    }


def html():
    x, source, delta, order, s = dial_data()
    data = {
        "dial": {
            "source": source.ravel().tolist(),
            "common": np.rint(x[0]).ravel().tolist(),
            "change": ((x[-1] - x[0]) * 1e7).ravel().tolist(),
            "winners": order.tolist(),
            "gaps": (s - s.min(axis=1, keepdims=True)).tolist(),
            "delta": delta.tolist(),
        },
        "real": record(*handwriting()),
        "examples": {},
        "beta": BETA.tolist(),
        "base": family(0).ravel().tolist(),
        "topscore": (W @ literal(family(0) / 255)).tolist(),
    }
    for key, levels in json.loads(TABLE.read_text()).items():
        a, b = make_pair(levels).astype(float)
        data["examples"][key] = record((a + b) / 2, (a - b) / 2)
    template = Path(__file__).with_name("exhibit.html").read_text()
    Path("explorer.html").write_text(
        template.replace("__MEASUREMENTS__", json.dumps(data, separators=(",", ":")))
    )


def draw(ax, x, edit=False, maximum=255):
    ax.imshow(
        x,
        cmap=EDIT if edit else GREY,
        interpolation="nearest",
        vmin=-maximum if edit else 0,
        vmax=maximum,
    )
    ax.axis("off")


def figure():
    m, u = handwriting()
    data = record(m, u)
    s = np.array(data["scores"])
    g = s[:, 9] - s[:, 3]
    fig = plt.figure(figsize=(7.15, 2.25))
    for i, (v, head) in enumerate([(m, "MNIST 5736"), (u, "Edit × 1,000")]):
        ax = fig.add_axes([0.013 + 0.226 * i, 0.20, 0.21, 0.67])
        draw(ax, v * 1000 if i else v, edit=i == 1)
        ax.set_title(head, color=INK, weight="bold", size=9)
    fig.text(0.118, 0.112, "Both round to this 3", size=8, ha="center", color=MUTE)
    fig.text(0.344, 0.112, "− orange   /   + teal", size=8, ha="center", color=MUTE)
    ax = fig.add_axes([0.556, 0.244, 0.414, 0.62])
    a = np.linspace(-1, 1, 300)
    gap = g[1] + a * (g[2] - g[0]) / 2 + a * a * ((g[2] + g[0]) / 2 - g[1])
    ax.plot(a * abs(u).max(), gap, color=INK, linewidth=1.8)
    ax.set_title("Score 9 minus score 3", color=INK, weight="bold", size=9)
    ax.axhline(0, ls=":", color=MUTE, lw=0.8)
    ax.scatter(
        [-abs(u).max(), 0, abs(u).max()],
        g,
        s=35,
        c=[RUST, INK, COOL],
        edgecolor="white",
        zorder=2,
    )
    ax.text(-0.24, 0.009, "9 wins", weight="bold", size=8, color=RUST)
    ax.text(0.21, 0.036, "3 wins", weight="bold", size=8, color=COOL, ha="center")
    ax.set(
        xlim=(-0.27, 0.27),
        ylim=(-0.005, 0.055),
        xticks=[-0.2366, 0, 0.2366],
        yticks=[0, 0.025, 0.05],
    )
    ax.set_xlabel("Signed amplitude in gray levels", size=8)
    ax.tick_params(labelsize=8, length=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9aa2ae")
    fig.savefig("pairs/chord.pdf")
    plt.close(fig)


def poster():
    m, u = handwriting()
    data = record(m, u)
    np.array(data["scores"])
    fig = plt.figure(figsize=(9, 11.25), facecolor=BG)

    def txt(x, y, t, size=15, c=INK, bold=False, center=False):
        fig.text(
            x,
            y,
            t,
            va="center",
            ha="center" if center else "left",
            color=c,
            fontsize=size,
            fontweight="bold" if bold else "normal",
        )

    def rule(y):
        fig.add_artist(
            Line2D(
                [0.055, 0.945], [y, y], lw=1, color="#b4b1a9", transform=fig.transFigure
            )
        )

    txt(0.055, 0.955, "MNIST     /     54 WEIGHT BYTES", 13, COOL, True)
    txt(0.052, 0.894, "What can a digit model see?", 29, INK, True)
    txt(0.055, 0.820, "01    A change smaller than a gray level", 19, RUST, True)
    txt(0.055, 0.774, "Both inputs round to the same 8-bit image.", 17)
    for k, (im, title) in enumerate(
        [(m - u, "Reads 9"), (u, "Edit × 1,000"), (m + u, "Reads 3")]
    ):
        x = 0.19 + 0.31 * k
        ax = fig.add_axes([x - 0.125, 0.54, 0.25, 0.2])
        draw(ax, im * 1000 if k == 1 else im, edit=k == 1)
        txt(x, 0.51, title, 17, [RUST, INK, COOL][k], True, True)
    txt(0.055, 0.455, "Only the last two feature values differ. Their weights", 15)
    txt(0.055, 0.423, "tip the decision in this deliberately selected example.", 15)
    rule(0.386)
    txt(0.055, 0.343, "02    A change the model misses entirely", 19, COOL, True)
    for k, nb in enumerate([0, 15, 255]):
        x = 0.19 + 0.31 * k
        ax = fig.add_axes([x - 0.1125, 0.129, 0.225, 0.18])
        draw(ax, family(nb))
        txt(x, 0.108, str(nb.bit_count() * 4) + " holes", 15, INK, True, True)
    txt(
        0.055,
        0.062,
        "All 54 features match exactly. All three patterns get label 9.",
        14,
        INK,
        True,
    )
    txt(
        0.055,
        0.024,
        "Cranmer / @SolsticeEm73365 variant    ·    Train #5736 and synthetic probes    ·    CC BY-SA 3.0",
        10,
        MUTE,
    )
    fig.savefig("pairs.png", dpi=200, facecolor=BG)
    plt.close(fig)


def dial_data():
    with np.load(OUT / "dial.npz") as z:
        x, source = z["images"], z["original"]
    f = np.array([literal(u) * 4 * np.sqrt(3) for u in x])
    s = f @ W.T
    order = s.argmin(axis=1)
    t = (f[:, 53] - f[:, 52]) / 2
    delta = t - t[0] - 0.1 * BETA[order[0]]
    return x, source, delta, order, s


def steps(ax, fontsize):
    _, _, delta, order, _ = dial_data()
    cuts = np.r_[-0.135, -0.05 * (BETA[order[1:]] + BETA[order[:-1]]), 0.135]
    for j, k in enumerate(order):
        color = COOL if j % 2 == 0 else RUST
        ax.hlines(j, -0.135, 0.135, color="#d7d7d1", lw=0.55)
        ax.hlines(j, cuts[j], cuts[j + 1], color=color, lw=fontsize * 0.58)
        ax.scatter(
            delta[j],
            j,
            s=(fontsize * 0.72) ** 2,
            color=INK,
            edgecolors=BG,
            lw=0.65,
            zorder=3,
        )
    ax.set_yticks(np.arange(10), labels=order, fontweight="bold")
    ax.set_xticks([-0.135, 0, 0.135], labels=["−0.135", "0", "+0.135"])
    ax.set_ylim(9.6, -0.6)
    ax.set_xlim(-0.138, 0.138)
    ax.tick_params(length=0, labelsize=fontsize, colors=INK, pad=4)
    ax.spines[:].set_visible(False)
    ax.set_facecolor("none")


def graphic():
    x, source, _, _, _ = dial_data()
    images = [
        (source, "MNIST 8709"),
        (np.rint(x[0]), "Fitted image"),
        ((x[-1] - x[0]) * 1e7, "Change × 10⁷"),
    ]
    fig = plt.figure(figsize=(7.1, 2.28))
    for j, (a, b) in enumerate(images):
        pos = 0.003 + 0.167 * j
        ax = fig.add_axes([pos, 0.32, 0.16, 0.50])
        draw(ax, a, j == 2)
        ax.set_title(b, size=8, color=INK, fontweight="bold")
    fig.text(
        0.249,
        0.207,
        "Same silhouette, fitted gray levels",
        size=8,
        ha="center",
        color=INK,
    )
    fig.text(
        0.249,
        0.126,
        "Orange removes ink, teal adds ink",
        size=8,
        ha="center",
        color=MUTE,
    )
    ax = fig.add_axes([0.571, 0.18, 0.377, 0.69])
    steps(ax, 7.2)
    ax.set_title("Winning class as T increases", size=9, color=INK, weight="bold")
    fig.text(
        0.76,
        0.014,
        "Change from the center value of T",
        size=8,
        ha="center",
        color=MUTE,
    )
    fig.savefig("pairs/dial.pdf")
    plt.close(fig)

    fig = plt.figure(figsize=(9, 11.25), facecolor=BG)

    def text(x, y, t, size=15, c=INK, bold=False, ha="left"):
        fig.text(
            x,
            y,
            t,
            size=size,
            va="center",
            ha=ha,
            color=c,
            fontweight="bold" if bold else "normal",
        )

    text(0.055, 0.953, "MNIST     /     INSIDE A 147-BYTE CLASSIFIER", 13, COOL, True)
    text(0.05, 0.89, "One shape, ten predictions", 32, INK, True)
    text(
        0.055,
        0.832,
        "We tuned the gray levels of a 3 to put ten classes near a tie.",
        15,
    )
    for j, (a, b) in enumerate(images):
        pos = 0.19 + 0.31 * j
        ax = fig.add_axes([pos - 0.114, 0.617, 0.228, 0.1824])
        draw(ax, a, j == 2)
        text(pos, 0.594, b, 15, INK, True, "center")
    text(0.055, 0.545, "Now vary one diagonal edge measurement, T.", 18, RUST, True)
    text(0.055, 0.504, "The first 52 features and the rounded image stay fixed.", 15)
    ax = fig.add_axes([0.112, 0.161, 0.795, 0.294])
    steps(ax, 14)
    text(
        0.055,
        0.101,
        "Bars show predicted winners. Dots show the ten FFT checks.",
        14,
        INK,
        True,
    )
    text(
        0.055,
        0.061,
        "T increases from left to right. All ten inputs round to an image classified as 8.",
        12,
        MUTE,
    )
    text(
        0.055,
        0.026,
        "Cranmer / @SolsticeEm73365 variant   ·   Synthetic inputs based on train #8709   ·   CC BY-SA 3.0",
        10,
        MUTE,
    )
    fig.savefig("ten.png", facecolor=BG, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    graphic()
    figure()
    poster()
    html()
