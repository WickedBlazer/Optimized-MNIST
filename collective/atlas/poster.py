"""Draw a matched pair for the weight atlas. Run python -m collective.atlas.poster."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle

from collective.data import mnist
from golf.features import features
from seed import SHORT, weights
from seed import features as literal

ROWS = [16871, 5531]
PAPER = "#fbf9f3"
INK = "#152d34"
GRAY = "#506265"
RULE = "#ccd2ca"
SEVEN = "#007565"
THREE = "#bc492e"
VIOLET = "#52388d"
W, H = 1360, 970


def evidence():
    """Check every displayed number against the original 10-way computation."""
    images, labels = mnist()
    x = images[ROWS]
    np.testing.assert_array_equal(labels[ROWS], [7, 3])
    assert not x[:, [0, -1], :].any() and not x[:, :, [0, -1]].any()
    dy, dx = np.gradient(x / 255, axis=(1, 2))

    # Trapezoidal summation by parts for the one-sided endpoints of np.gradient.
    # If D is the 1D derivative and Q = diag(q), QD + D.T Q = diag(-1,0,...,1).
    # The boundary term vanishes when the outermost pixels have zero intensity.
    q = np.ones(28)
    q[[0, -1]] = 0.5
    energy = np.outer(q, q) * (dx + dy) ** 2 / np.sqrt(3)
    f = features(x)
    ref = np.array([literal(z / 255)[:54] for z in x]) * 9072 / np.sqrt(3)
    np.testing.assert_allclose(ref, f, atol=1e-12, rtol=0)
    np.testing.assert_allclose(energy.sum(axis=(1, 2)), f[:, 1], atol=1e-12, rtol=0)
    assert SHORT[1] == ord("u")
    w = weights(SHORT).T / float(2**63)
    zero = weights(SHORT[:1] + b"@" + SHORT[2:]).T / float(2**63)
    assert not zero[1].any()
    on, off = f @ w, f @ zero
    np.testing.assert_array_equal(on.argmin(axis=1), labels[ROWS])
    np.testing.assert_array_equal(off.argmin(axis=1), [3, 3])
    start = off[:, 3] - off[:, 7]
    end = on[:, 3] - on[:, 7]
    np.testing.assert_allclose(end - start, f[:, 1] * (w[1, 3] - w[1, 7]))
    return x / 255, energy, f[:, 1], w[1], start, end


def poster():
    x, energy, m, w, start, end = evidence()
    fig = Figure(figsize=(W / 72, H / 72), facecolor=PAPER, dpi=72)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(H, 0))
    ax.axis("off")

    def label(x, y, text, size, c=INK, align="left", bold=False, face="Sans"):
        return ax.text(
            x,
            y,
            text,
            size=size,
            color=c,
            family="DejaVu " + face,
            weight="bold" if bold else "normal",
            va="center",
            ha=align,
            parse_math=False,
        )

    def rule(y, a=48, b=W - 48):
        ax.plot([a, b], [y, y], lw=1.25, color=RULE, zorder=0)

    def point(x, y, color, solid):
        ax.add_patch(Circle((x, y), 10, ec=color, fc=color if solid else PAPER, lw=4))

    def image(x, y, strength, color):
        side = 82
        bounds = (x - side, x + side, y + side, y - side)
        rgb = 1 + strength[..., None] * (np.array(to_rgb(color)) - 1)
        ax.imshow(rgb, extent=bounds, interpolation="nearest")
        ax.add_patch(
            Rectangle(
                (x - side, y - side), side * 2, side * 2, fc="none", ec=RULE, lw=1
            )
        )

    label(48, 42, "SOLSTICE   /   54 SLOTS   /   · = SPACE", 17, GRAY, bold=True)
    key = SHORT.decode().replace(" ", "·")
    # One fixed-width position per character so the highlight follows slot 2.
    for i, letter in enumerate(key):
        pos = 486 + 15.35 * i
        if i == 1:
            ax.add_patch(Rectangle((pos - 9, 26), 18, 31, color=INK))
        label(
            pos,
            41,
            letter,
            22,
            PAPER if i == 1 else GRAY,
            "center",
            i == 1,
            "Sans Mono",
        )
    rule(76)
    label(48, 132, "Why the letter ‘u’ favors 7 even on a 3", 55, face="Serif")
    label(
        48,
        196,
        "With a blank rim, slot 2 sums squared brightness changes along ↘. Darker spots add more.",
        25,
    )
    label(
        48,
        231,
        "The letter u sets how each unit of this total changes each digit’s cost. Lowest cost wins.",
        25,
    )
    ax.add_patch(Rectangle((48, 271), W - 96, 95, fc="#eeeee5", ec="none", zorder=0))
    label(69, 301, "FOR EACH UNIT", 18, VIOLET, bold=True)
    label(69, 334, "of edge strength", 23, VIOLET)
    for at, name, val, col in [
        (455, "Cost of 7", w[7], SEVEN),
        (782, "Cost of 3", w[3], THREE),
        (1125, "Lead for 7", w[3] - w[7], SEVEN),
    ]:
        label(at, 300, name, 21, col, "center")
        label(at, 337, f"{val:+.4f}".replace("-", "−"), 31, col, "center", True)
    label(948, 317, "→", 38, GRAY, "center")
    for loc, name in [(130, "Input"), (325, "Edge map"), (501, "Total")]:
        label(loc, 415, name, 22, GRAY, "center", True)
    point(646, 415, GRAY, False)
    label(669, 415, "Without u", 22)
    point(828, 415, GRAY, True)
    label(851, 415, "With u", 22)
    label(1080, 415, "3 leads", 22, THREE, "right", True)
    label(1120, 415, "7 leads", 22, SEVEN, bold=True)
    rule(449)

    def coordinate(gap):
        return 1100 + gap * 4.2

    ax.plot([1100] * 2, [397, 815], color="#8d9a95", ls=(0, (4, 4)), lw=1.5)
    label(1100, 641, " tie ", 19, GRAY, "center").set_bbox(
        {"fc": PAPER, "ec": "none", "pad": 3}
    )
    rule(642, 48, 572)
    for i, y in enumerate([545, 738]):
        image(130, y, x[i], INK)
        image(325, y, energy[i] / energy.max(), VIOLET)
        label(501, y - 17, f"{m[i]:.2f}", 32, VIOLET, "center", True)
        label(501, y + 23, f"× {w[3] - w[7]:.4f}", 23, SEVEN, "center", True)
        label(616, y, "→", 34, GRAY, "center")
        a, b = coordinate(start[i]), coordinate(end[i])
        finish = SEVEN if end[i] > 0 else THREE
        ax.annotate(
            "",
            (b - 17, y),
            (a + 10, y),
            arrowprops={
                "arrowstyle": "-|>",
                "color": INK,
                "lw": 4,
                "mutation_scale": 25,
            },
            zorder=1,
        )
        point(a, y, THREE, False)
        point(b, y, finish, True)
        label(
            (a + b) / 2,
            y - 40,
            f"u adds {end[i] - start[i]:.2f}",
            24,
            INK,
            "center",
            True,
        ).set_bbox({"fc": PAPER, "ec": "none", "pad": 2})
        for place, gap, color in [(a, start[i], THREE), (b, end[i], finish)]:
            label(
                place,
                y + 42,
                f"{gap:+.2f}".replace("-", "−"),
                28,
                color,
                "center",
                True,
            )
    rule(837)
    label(
        48,
        879,
        "The other 53 slots favor 3 both times. Only the first lead is small enough to overturn.",
        25,
        bold=True,
    )
    label(
        48,
        929,
        "MNIST training rows 16871 and 5531  ·  Y. LeCun, C. Cortes & C. J. C. Burges  ·  Adapted under CC BY-SA 3.0  ·  Values rounded separately",
        17,
        GRAY,
    )
    return fig


def main():
    with mpl.rc_context({"pdf.fonttype": 42}):
        fig = poster()
        for suffix in ("png", "pdf"):
            metadata = {"CreationDate": None} if suffix == "pdf" else {}
            fig.savefig(
                Path(__file__).with_suffix("." + suffix), dpi=144, metadata=metadata
            )


if __name__ == "__main__":
    main()
