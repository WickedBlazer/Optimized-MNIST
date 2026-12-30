"""Matched feature layouts and executable program renderings.

Every non-DC odd triple is changed, all other coordinates are identical.
A positive rotation mixes each phase with (next - previous) / sqrt(3).
"""

from dataclasses import dataclass
from itertools import permutations

import numpy as np

STARTS = tuple(range(9, 54, 6))


@dataclass(frozen=True)
class Layout:
    degrees: int
    selection: str = "012"

    @property
    def name(self):
        return f"r{self.degrees:03d}_{self.selection}"

    @property
    def matrix(self):
        angle = np.pi * self.degrees / 180
        I = np.eye(3)
        A = np.cos(angle) * I + np.sin(angle) / np.sqrt(3) * (
            np.roll(I, -1, axis=1) - np.roll(I, 1, axis=1)
        )
        return A[:, list(map(int, self.selection))]

    def change(self, f):
        g = f.copy()
        sl = g[..., :54].reshape(*g.shape[:-1], 9, 6)[..., 1:, 3:]
        sl[...] = sl @ self.matrix
        return g

    @property
    def width(self):
        return np.sqrt(3) * (1 if len(set(self.selection)) == 3 else 0.5)


# Seven rotated equilateral triples, and every ordered repeat of a retained
# phase at 0 and 30 degrees. Angles separated by 120 permute all three axes.
LAYOUTS = tuple(
    [Layout(d) for d in (0, 20, 30, 40, 60, 80, 100)]
    + [Layout(d, i + j + i) for d in (0, 30) for i, j in permutations("012", 2)]
)
SEEDS = tuple(range(10031, 10041))


def program(layout, key, common=False):
    """Concrete 57-character programs. Caller provides X and reads p.

    A common route for all layouts uses the same fixed-width three-digit selector
    and three-digit angle stored in a normal decimal string. The shorter rendering
    removes gratuitous steps whenever possible.
    """
    assert len(key) == 57 and all(32 <= ord(s) <= 126 and s not in '"\\' for s in key)
    rows = ["from numpy import*", "d=gradient"]
    fft = "fft.irfftn(X*d(d(X))).T[:,:3].flat[:57]"
    prefix = f'p=argmin([*b"{key}"]**c_[11:21]@'
    if not common and layout == Layout(0):
        return ("\n".join(rows + [prefix + fft + ")"])).encode()
    rows += ["f=" + fft, "t=f[:54].reshape(9,6)[1:,3:]"]
    select = ",".join(layout.selection)
    if common or layout.degrees:
        if common:
            rows.append(f'a=int("{layout.degrees:03d}")*pi/180')
        else:
            rows.append(f"a={layout.degrees}*pi/180")
        rotate = "cos(a)*t+sin(a)/sqrt(3)*(roll(t,-1,1)-roll(t,1,1))"
        if common or layout.selection != "012":
            rotate = f"({rotate})[:,[{select}]]"
        rows += ["t[:]=" + rotate]
    else:
        rows += [f"t[:]=t[:,[{select}]]"]
    rows += [prefix + "f)"]
    return "\n".join(rows).encode("ascii")
