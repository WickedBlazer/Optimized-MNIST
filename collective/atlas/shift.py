"""Draw the moving ink and the fixed weights. Run python -m collective.atlas.shift."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from collective.atlas.poster import GRAY, INK, PAPER, RULE, SEVEN, THREE
from collective.data import mnist
from seed import SHORT, features, weights

WIDTH, HEIGHT = 1140, 898
SIDE = 392


def evidence():
    """Reconstruct the adjacent-pair term and check it against the FFT."""
    raw, label = mnist(5531, 5532)
    assert label[0] == 3 and not raw[:, :, :4].any()
    x = np.stack([raw[0], np.roll(raw[0], -2, axis=1)]) / 255
    assert not x[:, [0, 1, -2, -1]].any() and not x[:, :, [0, 1, -2, -1]].any()
    f = np.stack([features(z)[:54] for z in x]) * 9072 / np.sqrt(3)
    w = weights(SHORT).T / float(2**63)
    scores = f @ w
    np.testing.assert_array_equal(scores.argmin(axis=1), [3, 7])
    gap = scores[:, 3] - scores[:, 7]
    assert SHORT[36:39] == b"&zw"
    a, b, d = w[36:39, 3] - w[36:39, 7]
    c = np.cos(2 * np.pi * np.arange(28) / 27)
    # One weight per horizontal pair, centered between two adjacent pixels.
    mask = -2 * (a + b + d) * np.diff(c) / np.sqrt(3)
    pairs = x[:, :, :-1] * x[:, :, 1:]
    term = (pairs * mask).sum(axis=(1, 2))
    # In the three FFT coordinates the other two terms sum to zero.
    np.testing.assert_allclose(
        term, f[:, 36:39].sum(axis=1) * (a + b + d) / 3, rtol=0, atol=1e-12
    )
    return x, mask, term, gap


def overlay(image, mask):
    """Align each band with its pair midpoint. The unpaired half-pixels stay white."""
    # Render two subcolumns per pixel. Each pair covers two consecutive
    # subcolumns, one from either member of the pair.
    strength = np.pad(np.repeat(mask, 2), 1) / np.max(np.abs(mask))
    color = np.where(strength[:, None] > 0, to_rgb(SEVEN), to_rgb(THREE))
    field = 1 + 0.47 * np.abs(strength[:, None]) * (color - 1)
    alpha = np.repeat(image, 2, axis=1)[:, :, None]
    return field * (1 - alpha) + alpha * to_rgb(INK)


def draw():
    images, mask, term, gap = evidence()
    fig = Figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=72, facecolor=PAPER)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.axis("off")
    mid = WIDTH / 2

    def label(x, y, s, size, color=INK, bold=False, family="Sans"):
        ax.text(
            x,
            y,
            s,
            fontsize=size,
            color=color,
            fontweight="bold" if bold else "normal",
            ha="center",
            va="center",
            family="DejaVu " + family,
            parse_math=False,
        )

    def rule(y):
        ax.plot([39, WIDTH - 39], [y, y], color=RULE, lw=1.5)

    label(mid, 55, "How a 3 becomes a 7", 61, family="Serif")
    label(mid, 119, "The characters &zw set three patterns of weights. This one", 30)
    label(
        mid,
        160,
        "counts side-by-side pairs of ink pixels. Darker bands count more.",
        30,
    )
    rule(198)
    for i, cx in enumerate([243, WIDTH - 243]):
        label(cx, 237, ("Original", "Two pixels left")[i], 29, INK, True)
        left, top = cx - SIDE / 2, 272
        ax.imshow(
            overlay(images[i], mask),
            extent=(left, left + SIDE, top + SIDE, top),
            interpolation="nearest",
        )
        ax.add_patch(Rectangle((left, top), SIDE, SIDE, ec=RULE, lw=1.5, fc="none"))
        for side, text, color in [
            (-1, "Favors 7", "#004535"),
            (1, "Favors 3", "#7b240e"),
        ]:
            label(cx + side * SIDE / 4, top + 32, text, 23, color, True)
        for y, v in [(711, term[i]), (773, gap[i])]:
            label(
                cx,
                y,
                f"{v:+.2f}".replace("-", "−"),
                34,
                SEVEN if v > 0 else THREE,
                True,
            )
        label(cx, 832, ("Reads 3", "Reads 7")[i], 40, [THREE, SEVEN][i], True)
    label(mid, 408, "←", 83)
    label(mid, 480, "Ink moves.", 27, INK, True)
    label(mid, 519, "Bands stay.", 27, INK, True)
    label(mid, 711, f"This pattern adds {term[1] - term[0]:.2f}", 27)
    rule(741)
    label(mid, 773, "7’s lead over 3", 27)
    label(mid, 832, "Full model", 27, GRAY)
    label(
        mid,
        881,
        "Solstice   /   MNIST training row 5531, shifted   /   Y. LeCun, C. Cortes & C. J. C. Burges   /   CC BY-SA 3.0",
        17,
        GRAY,
    )
    return fig


def main():
    with mpl.rc_context({"pdf.fonttype": 42}):
        fig = draw()
        for suffix in ("png", "pdf"):
            meta = {"CreationDate": None} if suffix == "pdf" else {}
            fig.savefig(
                Path(__file__).with_suffix("." + suffix), dpi=144, metadata=meta
            )


if __name__ == "__main__":
    main()
