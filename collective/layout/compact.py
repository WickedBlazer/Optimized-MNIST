"""Secondary executable renderers on the zero-sum feature plane.

The locked renderings are unchanged. These exploit exact phase identities to
bound syntax costs after search. Arithmetic order can change floating-point
near-ties. Python receives X as in the original contest program.
"""

import numpy as np

from collective.layout.maps import LAYOUTS, program
from seed import features, weights


def compact(layout, key):
    """Return Python source, with readout entries permuted along with phase axes."""
    assert len(key) == 57 and all(32 <= ord(c) < 127 and c not in '"\\' for c in key)
    if not layout.degrees and layout.selection == "012":
        return program(layout, key)
    lines = [
        "from numpy import*",
        "d=gradient",
        "f=fft.irfftn(X*d(d(X))).T[:,:3].flat[:57]",
    ]
    key = list(key)

    def relabel(order):
        for j in range(9, 54, 6):
            key[j : j + 3] = [key[j + i] for i in order]

    theta = layout.degrees
    if theta == 0:
        i, j, k = map(int, layout.selection)
        assert k == i and i != j
        m = 3 - i - j
        # Keep original phases i and j. Populate omitted phase m with phase i.
        order = [None] * 3
        order[i], order[j], order[m] = 0, 1, 2
        relabel(order)
        lines.append(f"f[{9 + m}::6]=f[{9 + i}::6]")
    elif theta == 60:
        assert layout.selection == "012"
        # The rotated triple is (-t2,-t0,-t1).
        relabel((1, 2, 0))
        lines.append("f[9:].reshape(8,6)[:,:3]*=-1")
    else:
        lines.append("t=f[9:].reshape(8,6)[:,:3]")
        if theta == 30:
            rhs = "(t-roll(t,1,1))/sqrt(3)"
        else:
            assert theta in (20, 40, 80, 100)
            num = theta // 20
            lines += [
                "a=" + ("" if num == 1 else str(num) + "*") + "pi/9",
                "d=sin(a)/sqrt(3)",
            ]
            rhs = "(cos(a)+d)*t+2*d*roll(t,-1,1)"
        if layout.selection != "012":
            rhs = f"({rhs})[:,[{','.join(layout.selection)}]]"
        lines += ["t[:]=" + rhs]
    lines += ['p=argmin([*b"' + "".join(key) + '"]**c_[11:21]@f)']
    return "\n".join(lines).encode("ascii")


def check():
    """Verify source costs, execution and all centered and uncentered scores."""
    rng = np.random.default_rng(19347)
    alphabet = [x for x in range(32, 127) if x not in (34, 92)]
    images = rng.integers(0, 256, size=(18, 28, 28), dtype=np.uint8)
    f = np.stack([features(x) for x in images])
    test_keys = []
    for i in range(4):
        k = rng.choice(alphabet, 57)
        k[[0, 1, 12, 32, 48, 55, 56]] = (
            [32, 39, 32, 39, 32, 39, 32] if i % 2 else [39, 32, 39, 32, 39, 32, 39]
        )
        test_keys.append(bytes(k.tolist()).decode("ascii"))
    assert all("'" in k and " " in k for k in test_keys)
    maximum = 0.0
    print("layout,common,direct,compact")
    for layout in LAYOUTS:
        lengths = set()
        for key in test_keys:
            wt = weights(key.encode()).T.astype(float) / float(2**63)
            expected = layout.change(f) @ wt
            forms = (
                program(layout, key, True),
                program(layout, key),
                compact(layout, key),
            )
            sizes = tuple(map(len, forms))
            assert sizes[0] == 276 and sizes[2] <= sizes[1]
            lengths.add(sizes)
            for source in forms:
                code = compile(source, "<generated>", "exec")
                adjusted = source.split(b'[*b"')[1][:57]
                wt2 = weights(adjusted).T.astype(float) / float(2**63)
                actual = []
                for i, x in enumerate(images):
                    v = {"X": x}
                    exec(code, v)  # noqa: S102 - fixed, locally rendered source only
                    assert int(v["p"]) == int(np.argmin(expected[i]))
                    actual.append(v.get("f", f[i]) @ wt2)
                np.testing.assert_allclose(actual, expected, atol=5e-10, rtol=0)
                maximum = max(maximum, float(np.max(np.abs(actual - expected))))
        assert len(lengths) == 1
        print(layout.name, *lengths.pop(), sep=",")
    return maximum


if __name__ == "__main__":
    import sys

    print("Max absolute score difference", check(), file=sys.stderr)
