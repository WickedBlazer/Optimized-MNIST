"""Data graphics for the research note and the draft. No network or test data."""

import json
from itertools import product

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.spatial import ConvexHull

from redundancy.evidence import AXES
from redundancy.search import BOOK, HERE

INK = "#142B40"
SOFT = "#496173"
TEAL = "#006C61"
CORAL = "#AE3C15"
RULE = "#CAD5D8"
PAPER = "#FAF9F4"


def label(fig, x, y, s, size=16, color=INK, bold=False, **kw):
    fig.text(
        x,
        y,
        s,
        va="center",
        color=color,
        fontsize=size,
        weight="bold" if bold else "normal",
        **kw,
    )


def save(fig, name):
    fig.savefig(HERE / (name + ".png"), dpi=180)
    fig.savefig(HERE / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def digits():
    w = json.loads((HERE / "evidence.json").read_text())["witness"]
    with np.load("data/mnist.npz") as data:
        images = data["x_train"][w["train_indices"]]
    fig = plt.figure(figsize=(9.6, 8.85), facecolor=PAPER)

    def line(y):
        fig.add_artist(
            plt.Line2D(
                [0.053, 0.947], [y, y], lw=1, color=RULE, transform=fig.transFigure
            )
        )

    label(
        fig, 0.053, 0.94, "MNIST    /    CRANMER’S 154-BYTE CLASSIFIER", 13, TEAL, True
    )
    label(fig, 0.053, 0.859, "Which feature can we drop?", 31, INK, True)
    label(
        fig,
        0.053,
        0.772,
        r"The three numbers $a$, $b$, $c$ add to zero on every image.",
        17,
    )
    label(fig, 0.053, 0.716, "Keep two. Try all 9,025 pairs of printable weights.", 17)
    line(0.657)
    label(fig, 0.055, 0.604, "IMAGE", 12, SOFT, True)
    centers = [0.335, 0.57, 0.805]
    for cx, txt in zip(centers, ["Keep a, b", "Keep a, c", "Keep b, c"]):
        label(fig, cx, 0.604, txt, 16, SOFT, True, ha="center")
    cmap = LinearSegmentedColormap.from_list("ink", [PAPER, INK])
    for cy, image, counts in zip([0.49, 0.326], images, w["valid_pairs"]):
        ax = fig.add_axes([0.04, cy - 0.075, 0.139, 0.15])
        ax.imshow(image, cmap=cmap, vmin=0, vmax=255, interpolation="nearest")
        ax.set_axis_off()
        for cx, k in zip(centers, counts):
            fig.add_artist(
                plt.Rectangle(
                    (cx - 0.106, cy - 0.07),
                    0.212,
                    0.14,
                    color="#D4EDE5" if k else "#F5E6DC",
                    lw=0,
                    transform=fig.transFigure,
                )
            )
            label(fig, cx, cy, str(k), 32, TEAL if k else CORAL, True, ha="center")
    label(
        fig,
        0.053,
        0.194,
        "Each cell counts weight pairs that classify that image correctly.",
        14,
        SOFT,
    )
    line(0.148)
    label(
        fig,
        0.053,
        0.096,
        "No column works for both. The original ]Ho gets both.",
        16,
        INK,
        True,
    )
    label(
        fig,
        0.053,
        0.038,
        "Features 52–54 only. Other weights fixed. Selected MNIST training rows 8488 and 9346.",
        11,
        SOFT,
    )
    save(fig, "digits")


def ranges(poster=False):
    if poster:
        fig = plt.figure(figsize=(10.6, 10.55), facecolor=PAPER)
        label(
            fig,
            0.046,
            0.954,
            "MNIST    /    CRANMER’S 154-BYTE CLASSIFIER",
            14,
            TEAL,
            True,
        )
        label(fig, 0.046, 0.88, "Same three weights. Twice the range.", 26, INK, True)
        label(
            fig,
            0.046,
            0.812,
            "Every weight acts along one direction in the image signal.",
            17,
        )
        label(
            fig,
            0.046,
            0.768,
            "Which arrangement gives the most room in the weakest direction?",
            16,
        )
    else:
        fig = plt.figure(figsize=(10.6, 5.45), facecolor="white")
    # Convex hull of the coefficient vectors for one comparison (6 against 5).
    delta = BOOK[:, 5] - BOOK[:, 6]
    z = (delta - delta.min()) / (delta.max() - delta.min()) - 0.5
    sample = np.random.default_rng(71).choice(z, (3600, 3))
    corners = np.array(list(product([-0.5, 0.5], repeat=3)))
    for k, (axes, title, color) in enumerate(
        [
            (AXES, "Three distinct phases", TEAL),
            (AXES[[0, 1, 0]], "One phase repeated", CORAL),
        ]
    ):
        cx = 0.25 + 0.5 * k
        if poster:
            rays = fig.add_axes([cx - 0.12, 0.486, 0.24, 0.195])
            rays.set_aspect("equal")
            rays.add_patch(plt.Circle((0, 0), 1, fill=False, lw=1.35, color=RULE))
            for i, d in enumerate(axes):
                offset = np.array([0.0, 0.0])
                if k and i != 1:
                    offset[1] = 0.06 if i == 0 else -0.06
                rays.annotate(
                    "",
                    xy=d + offset,
                    xytext=offset,
                    arrowprops={
                        "arrowstyle": "-|>",
                        "lw": 2.3,
                        "color": color,
                        "mutation_scale": 14,
                        "shrinkA": 0,
                        "shrinkB": 0,
                    },
                )
            rays.plot(0, 0, "o", color=INK, ms=6)
            rays.set(xlim=(-1.26, 1.26), ylim=(-1.18, 1.18))
            rays.set_axis_off()
            ax = fig.add_axes([cx - 0.233, 0.153, 0.466, 0.322])
        else:
            ax = fig.add_axes([cx - 0.233, 0.169, 0.466, 0.677])
        ax.set_aspect("equal")
        hull = corners @ axes
        boundary = hull[ConvexHull(hull).vertices]
        ax.fill(*boundary.T, facecolor=color + "0a", edgecolor=color, linewidth=2)
        ax.scatter(
            *(sample @ axes).T, s=2.8, lw=0, color=color, alpha=0.39, rasterized=True
        )
        h = np.abs(axes[:, 1]).sum() / 2
        for sign in [-1, 1]:
            ax.plot(
                [-1.36, 1.36],
                [sign * h] * 2,
                color=color,
                alpha=0.8,
                lw=1,
                ls=(0, (3, 3)),
            )
        ax.annotate(
            "",
            xy=(0, h),
            xytext=(0, -h),
            arrowprops={
                "arrowstyle": "<->",
                "lw": 2.35,
                "color": INK,
                "mutation_scale": 15,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
        ax.set(xlim=(-1.43, 1.43), ylim=(-1, 1))
        ax.set_axis_off()
        if poster:
            title = "120° apart" if k == 0 else "One direction repeated"
        label(
            fig,
            cx,
            0.707 if poster else 0.917,
            title,
            19 if poster else 20,
            color,
            True,
            ha="center",
        )
        label(
            fig,
            cx,
            0.129 if poster else 0.10,
            ("Minimum width  " + (r"$\sqrt{3}$" if k == 0 else r"$\sqrt{3}/2$")),
            17,
            INK,
            True,
            ha="center",
        )
    if poster:
        label(
            fig,
            0.5,
            0.072,
            "Dots show the two coefficients of the 5 vs 6 score gap for 3,600 sampled strings.",
            13,
            SOFT,
            ha="center",
        )
        label(
            fig,
            0.5,
            0.038,
            "Outlines show the full convex hull. Both plots use the same normalized scale.",
            13,
            SOFT,
            ha="center",
        )
        save(fig, "directions")
    else:
        save(fig, "ranges")


if __name__ == "__main__":
    mpl.rcParams.update({"pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})
    digits()
    ranges()
    ranges(poster=True)
