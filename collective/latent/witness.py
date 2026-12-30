"""A certified score collision for Cranmer's repeated ampersand.

The image variable is real and in raw 0..255 intensity units. All proof
bounds use integers and rational arithmetic. Floating point is used to
locate the image and propose an inverse, then to replay the literal FFT.
"""

import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from pairs.exact import F_ERR, SCALE, N, cosine, interior, stencil
from seed import CRANMER, features, weights

from .model import COS, SIN, L, M, P, Q, coordinates, design, moments, pack

HERE = Path(__file__).parent
ROW = 20840
DEN = 10**12
INV_DEN = 10**15
AMPLITUDE = 40
BOOK = weights(CRANMER).astype(object)
assert CRANMER[18] == CRANMER[36] == ord("&")


def alias():
    """The one active direction missed by the full 3x3 grid, in packed coordinates."""
    h = np.zeros((1, 10, 4, 2))
    theta = 2 * np.pi / 54
    for k, coefficient in [(3, np.sin(2 * theta)), (6, -np.sin(theta))]:
        h[0, k, [L, P], SIN] = coefficient * np.array([1 / 6, 2 / 3])
    return pack(h)[0]


def load_image():
    with np.load("data/mnist.npz") as data:
        raw = data["x_train"][ROW].astype(np.int64)
        assert data["y_train"][ROW] == 0
    edge = np.ones_like(raw, dtype=bool)
    edge[4:-4, 4:-4] = False
    assert not raw[edge].any()
    return raw, (raw > 0) & (raw < 255)


def discover(raw, mask):
    """Locate one witness on the free grayscale pixels of a selected zero."""

    def value(x):
        return pack(moments(x[None] / 255))[0]

    def jacobian(x):
        # Exact polarization in the ideal real model.
        eye = np.zeros((mask.sum(), 28, 28))
        eye[:, mask] = np.eye(mask.sum())
        return (pack(moments(eye + x / 255)) - pack(moments(eye - x / 255))).T / 510

    o = design(CRANMER, [(0, 2)])
    gap = o[8] - o[0]
    d = np.zeros_like(raw)
    d[mask] = -np.sign(gap @ jacobian(raw))
    difference = AMPLITUDE * alias() / (2 * np.sqrt(3) * 255**2)
    t = brentq(lambda a: gap @ (value(raw + a * d) + difference / 2), 0, 0.1)
    minus = raw + t * d
    target = value(minus) + difference
    plus = minus.copy()
    for _ in range(4):
        plus[mask] += np.linalg.pinv(jacobian(plus)) @ (target - value(plus))
    return {
        name: np.rint(x[mask] * DEN).astype(np.int64).tolist()
        for name, x in (("minus", minus), ("plus", plus))
    }


def images(raw, mask, witness):
    data = []
    for name in ["minus", "plus"]:
        x = raw * DEN
        x[mask] = witness[name]
        data.append(x.astype(object))
    return data


def operators(x):
    """Four times the difference operators defining L,P,Q,M."""
    l, yy, yx, xx = [stencil(x, i) for i in range(4)]
    return l, yy + 2 * yx + xx, yy - xx, yy - 2 * yx + xx


def basis(index):
    y, x = np.indices((28, 28))
    k, _, r = index
    phase = 14 * (k // 3)[:, None, None] * x + 27 * (k % 3)[:, None, None] * y
    return cosine()[(phase - 189 * r[:, None, None]) % 756]


def moment_num(x, index):
    """Packed moments at scale H = 4*sum X(DX)*trig, times SCALE*DEN²."""
    _, d, _ = index
    return (basis(index) * x * np.stack(operators(x))[d]).sum(axis=(1, 2))


def jac_num(x, mask, index):
    """Jacobian of H times SCALE*DEN, on the fixed support."""
    _, d, _ = index
    wave = basis(index)
    grad = wave * np.stack(operators(x))[d]
    # Transpose of L is -L, the other interior stencils are symmetric.
    for field in [L, P, Q, M]:
        grad[d == field] += (-1 if field == L else 1) * operators(wave[d == field] * x)[
            field
        ]
    return grad[:, mask]


def norm(a):
    return max(abs(a).sum(axis=1))


def inverse_bound(x, mask, index):
    """Validate full row rank and an infinity-norm bound on a right inverse."""
    j = jac_num(x, mask, index)
    proposal = np.linalg.pinv(j.astype(float) / float(SCALE * DEN))
    # This proposal need not be accurate. The integer check below is decisive.
    r = np.array([round(a * INV_DEN) for a in proposal.flat], dtype=object).reshape(
        proposal.shape
    )
    rn = F(norm(r), INV_DEN)
    den = SCALE * DEN * INV_DEN
    error = F(norm(j @ r - den * np.eye(len(j), dtype=object)), den)
    # Every row and column of every 4D stencil has l1 norm at most 16.
    error += F(int(mask.sum()) * 32 * 255, SCALE) * rn
    assert error < 1
    return rn / (1 - error), error


def score_num(x):
    """All 57 raw features via independent cosine phases, 4*9072*FFT units."""
    interior(x)
    y, col = np.indices((28, 28))
    k, b, r = np.unravel_index(np.arange(57), (10, 2, 3))
    t = 14 * (k // 3)[:, None, None] * col + 27 * (k % 3)[:, None, None] * y
    c0, c1, c2 = [
        2 * cosine()[(t + j * 252 * r[:, None, None]) % 756] for j in range(3)
    ]
    sign = (-1) ** b[:, None, None]
    kernel = ((1 + sign) * c0, c1, sign * c1 + c2, c2 * sign)
    f = sum((c * x * stencil(x, i)).sum(axis=(1, 2)) for i, c in enumerate(kernel))
    return BOOK @ f


def lower_margin(s, winner, den):
    """Lower bound in 4*9072*FFT score units, signed weights divided by 2^63."""
    gap = min(s[k] - s[winner] for k in range(10) if k != winner)
    return F(gap, N * den) - F(2 * (57 * F_ERR + 480), SCALE)


def certify(raw, mask, witness):
    minus, plus = images(raw, mask, witness)
    for x in (minus, plus):
        assert 0 <= x.min() <= x.max() <= 255 * DEN
        assert int(max(abs(x - DEN * raw).flat)) * 3 < DEN
    idx, _ = coordinates()
    k, d, r = idx
    sine = lambda m: int(cosine()[(14 * m - 189) % 756])
    # The target is H(minus)+AMPLITUDE*h. Multiply by 6*SCALE*DEN².
    target = np.zeros(72, dtype=object)
    for kg, amp in [(3, sine(2)), (6, -sine(1))]:
        for dg, factor in [(L, 1), (P, 4)]:
            target[(k == kg) & (d == dg) & (r == SIN)] = (
                AMPLITUDE * DEN**2 * amp * factor
            )
    residual = max(abs(6 * (moment_num(plus, idx) - moment_num(minus, idx)) - target))
    B = 16 * int(mask.sum())
    b = F(residual, 6 * SCALE * DEN**2) + F(2 * B * 255**2 + AMPLITUDE, SCALE)
    inverse, error = inverse_bound(plus, mask, idx)
    radius = F(1, 10**7)
    assert inverse * (b + B * radius**2) < radius
    assert 2 * inverse * B * radius < 1
    assert F(1, 3) + radius < F(1, 2)
    # Also certify independent coordinates for the 3 permanently absent
    # quadratures, at the same proposed 202-dimensional grayscale support.
    full = np.column_stack([idx, np.array([(0, M, COS), (9, M, COS), (9, M, SIN)]).T])
    _, full_error = inverse_bound(plus, mask, full)

    # Translation by +2. Difference in 4*9072*FFT units has a factor of 2
    # because H uses 4*trig and each interior FFT endpoint factor is 2.
    shift = np.roll(minus, 2, axis=1)
    neg_scores = score_num(shift)
    delta = 2 * AMPLITUDE * (sine(1) * sine(4) - sine(2) ** 2)
    pos_scores = neg_scores * SCALE + delta * BOOK[:, 18] * DEN**2
    margins = [
        lower_margin(score_num(minus), 0, SCALE * DEN**2),
        lower_margin(neg_scores, 8, SCALE * DEN**2),
        lower_margin(pos_scores, 0, SCALE**2 * DEN**2),
    ]
    assert min(margins) > F(3, 100)
    return {
        "row": ROW,
        "free_pixels": int(mask.sum()),
        "radius_raw": float(radius),
        "residual_bound": float(b),
        "inverse_norm_bound": float(inverse),
        "inverse_defect_bound": float(error),
        "full_75_defect_bound": float(full_error),
        "contraction_bound": float(2 * inverse * B * radius),
        "margin_lower_bounds_raw": list(map(float, margins)),
    }


def literal(raw, mask, witness):
    """Floating-point replay on the saved approximations to the two images."""
    a, b = images(raw, mask, witness)
    xy = np.stack([a, b]).astype(float) / DEN
    original = np.stack([features(x) for x in xy]) * 9072 / (np.sqrt(3) * 255**2)
    rows = []
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            f = (
                np.stack([features(np.roll(x, (dy, dx), (0, 1))) for x in xy])
                * 9072
                / (np.sqrt(3) * 255**2)
            )
            y = f @ (weights(CRANMER).T / float(N))
            rows.append(
                {
                    "dy": dy,
                    "dx": dx,
                    "predictions": y.argmin(axis=1).tolist(),
                    "max_score_gap": float(np.max(abs(y[0] - y[1]))),
                    "8_minus_0": (y[:, 8] - y[:, 0]).tolist(),
                }
            )
    leak = max(v["max_score_gap"] for v in rows if abs(v["dx"]) <= 1)
    assert leak < 1e-10
    assert next(v for v in rows if v["dy"] == 0 and v["dx"] == 2)["predictions"] == [
        8,
        0,
    ]
    return {
        "feature_leak": float(np.max(abs(original[0] - original[1]))),
        "max_one_column_leak": leak,
        "max_raw_change": float(abs(xy - raw).max()),
        "shifts": rows,
    }


if __name__ == "__main__":
    raw, mask = load_image()
    path = HERE / "endpoints.json"
    candidate = discover(raw, mask)
    certify(raw, mask, candidate)
    if not path.exists():
        path.write_text(json.dumps(candidate, indent=2) + "\n")
    witness = json.loads(path.read_text())
    proof = certify(raw, mask, witness)
    replay = literal(raw, mask, witness)
    print(proof)
    print(replay["max_one_column_leak"], replay["max_raw_change"])
    (HERE / "collision.json").write_text(
        json.dumps({"proof": proof, "numerical": replay}, indent=2) + "\n"
    )
