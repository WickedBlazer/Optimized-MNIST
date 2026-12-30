"""Plot a development example, both signed maps and its intervention forecasts."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from collective.strokes.fields import Fourier
from collective.strokes.nines import CUT, enact, gap, location, predict_cut
from seed import SHORT

HERE = Path(__file__).resolve().parent
ROW = 3770
BLACK = "#172838"
MUTED = "#4F6275"
LIGHT = "#E7EDF1"
PAPER = "#F6F8FA"
GREEN = "#007465"
RED = "#B4421E"
BOX = "#5C42C6"


def figure():
    with np.load("data/mnist.npz") as data:
        x = data["x_train"][:8000].astype(float) / 255
        y = data["y_train"][:8000]
    model = Fourier.build(SHORT)
    assert location(x, y, model) == (743, CUT)
    x = x[ROW : ROW + 1]
    site, bonds = model.lattice.gap_maps(x[0], 9, 7)
    e, s, _, b, p = predict_cut(x, model)
    z, _, a = enact(e, model, s, b)
    charts = [
        ("Original image", s),
        ("Set T to zero", a["zero_T"]),
        ("Apply only the cut’s change in T", a["transplant_T"]),
        ("Apply every change except T", a["freeze_T"]),
        ("Predict the cut from stroke directions", s + p["transport"]),
        ("Measure the cut", a["cut"]),
    ]
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": BLACK,
            "font.size": 11,
            "pdf.fonttype": 42,
            "axes.unicode_minus": True,
        }
    )
    fig = plt.figure(figsize=(12.0, 8.0), facecolor="white", dpi=115)

    def label(x, y, txt, sz=11, c=BLACK, b=False, **kwargs):
        fig.text(
            x,
            y,
            txt,
            color=c,
            fontsize=sz,
            weight="bold" if b else "normal",
            va="center",
            **kwargs,
        )

    label(0.042, 0.945, "Two ways to turn a 9 into a 7", 25, b=True)
    label(
        0.043,
        0.895,
        "Erase the marked square or disable the final contrast T. Both flip this prediction, even though the cut makes T favor 9 more.",
        11.3,
        MUTED,
    )
    cmap = LinearSegmentedColormap.from_list(
        "gap", [RED, "#E48E69", PAPER, "#56B8AE", GREEN], N=257
    )
    ink = LinearSegmentedColormap.from_list("ink", [PAPER, BLACK])
    fields = [x[0], site, bonds, site + bonds, z[0]]
    captions = [
        "Original",
        "Ink intensity²",
        "Squared differences",
        "Combined map",
        "After erasing",
    ]
    for j, (field, title) in enumerate(zip(fields, captions)):
        left = 0.043 + 0.185 * j
        ax = fig.add_axes((left, 0.56, 0.167, 0.2505))
        is_ink = j in (0, 4)
        art = ax.imshow(
            field,
            cmap=ink if is_ink else cmap,
            interpolation="nearest",
            vmin=0 if is_ink else -2,
            vmax=1 if is_ink else 2,
        )
        if not is_ink:
            mappable = art
        ax.add_patch(
            Rectangle(
                (CUT[1] - 2.5, CUT[0] - 2.5), 5, 5, fill=False, edgecolor=BOX, lw=1.8
            )
        )
        ax.set_axis_off()
        label(left + 0.0835, 0.834, title, 11.6, BLACK, True, ha="center")
        txt = (
            "Winner   9"
            if j == 0
            else ("Winner   7" if j == 4 else f"Sum   {field.sum():+.2f}")
        )
        label(
            left + 0.0835,
            0.537,
            txt,
            11.4,
            BLACK if not is_ink else (GREEN if not j else RED),
            is_ink,
            ha="center",
        )
    cax = fig.add_axes((0.405, 0.475, 0.19, 0.012))
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal", ticks=[-2, 0, 2])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=9, colors=MUTED, pad=2)
    label(0.392, 0.482, "Favors 7", 10, RED, True, ha="right")
    label(0.608, 0.482, "Favors 9", 10, GREEN, True)
    fig.add_artist(Line2D([0.043, 0.95], [0.431, 0.431], lw=0.9, c=LIGHT))
    label(0.043, 0.395, "Advantage of 9 over 7", 15, b=True)
    label(0.95, 0.395, "Score for 7 minus score for 9", 10, MUTED, ha="right")
    ax = fig.add_axes((0.387, 0.089, 0.56, 0.275))
    ax.set(xlim=(-7.0, 10.5), ylim=(-0.58, 5.58))
    ax.axis("off")
    ax.axvline(0, color="#8798A6", lw=1)
    for i, (title, v) in enumerate(charts):
        pos = 5 - i
        bold = i >= 4
        value = gap(v)[0]
        color = GREEN if value > 0 else RED
        if i in (1, 4):
            ax.plot(
                [-17.75, 10.55], [pos + 0.5, pos + 0.5], lw=0.8, clip_on=False, c=LIGHT
            )
        ax.text(
            -17.75,
            pos,
            title,
            fontsize=11.2,
            color=BLACK,
            weight="bold" if bold else "normal",
            va="center",
        )
        ax.barh(
            pos,
            value,
            0.44,
            facecolor="white" if i == 4 else color,
            edgecolor=color,
            linewidth=1.4 if i == 4 else 0,
        )
        ax.text(
            value + np.sign(value) * 0.22,
            pos,
            f"{value:+.2f}".replace("-", "−"),
            color=color,
            fontsize=11.3,
            ha="left" if value > 0 else "right",
            va="center",
            weight="bold",
        )
    label(
        0.043,
        0.04,
        "Solstice  ·  MNIST training row 3770, selected for illustration  ·  Each squared difference is split between its endpoints.",
        9.8,
        MUTED,
    )
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"nine.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    figure()
