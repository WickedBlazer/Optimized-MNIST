"""Post-audit checks. None of these tests entered the locked predictions."""

import json

import numpy as np

from model import BETA, PHASE, SINE, H, derivatives, moments, shift
from study import MOVES, OUT, auc, evaluate, rate, rel


def D0(a):
    """Skew centered difference with zeros outside the grid."""
    p = np.pad(a, ((0, 0), (1, 1), (1, 1)))
    return (p[:, 2:, 1:-1] - p[:, :-2, 1:-1] - p[:, 1:-1, 2:] + p[:, 1:-1, :-2]) / 2


def components(a):
    y, x = derivatives(a)
    h = H * SINE
    d = D0(a)
    t0 = (a * h * D0(d)).sum((1, 2))
    g0 = -(h * d * d).sum((1, 2))
    comm = D0(D0(h * a)) - 2 * D0(h * d) + h * D0(d)
    correction = (a * comm).sum((1, 2)) / 2
    np.testing.assert_allclose(t0 - g0, correction, atol=3e-14)
    phase = H * np.exp(1j * PHASE)
    return dict(
        **moments(a),
        c=correction,
        t0=t0,
        g0=g0,
        iso=-((x * x + y * y) * phase).sum((1, 2)),
        intensity=-(a * a * phase).sum((1, 2)),
    )


def phase_control(a, b, la, lb):
    # 360 angles, class 3 above class 9. Select only on development.
    phi = np.exp(1j * np.deg2rad(np.arange(360)))
    scores = [auc((a * f).imag, la)["value"] for f in phi]
    best = int(np.argmax(scores))
    return {
        "degrees": best,
        "development": scores[best],
        "audit": auc((b * phi[best]).imag, lb),
    }


def shifted_controls(im, lab, a):
    v, s = a["v"], a["scores"]
    out = {}
    for dy, dx in MOVES + [(2, 0)]:
        b = shift(im, dy, dx)
        m = evaluate(b)
        u = m["z"].imag
        phi = 2 * np.pi * (dy / 14 + dx / 27)
        p = m["scores"].argmin(1)

        def compare(q, u=u):
            return {
                "auc": auc(q, lab),
                "relative_rms": rel(q, u),
                "sign": rate((q > 0) == (u > 0)),
            }

        # Paired scalar intervention, leaving all residuals unchanged.
        t = a["z"].imag
        only = (s + (u - t)[:, None] * BETA).argmin(1)
        out[str(dx)] = {
            "projected": compare((v * np.exp(1j * phi)).imag),
            "sine_only": compare(v.imag * np.cos(phi)),
            "predictions_by_true_digit": {
                str(k): np.bincount(p[lab == k], minlength=10).tolist() for k in (3, 9)
            },
            "actual_opposite": rate(p == 12 - lab),
            "only_T_opposite": rate(only == 12 - lab),
        }
    return out


def lobe_sums(im, lab):
    y, x = derivatives(im)
    result = {}
    for k in (3, 9):
        energy = ((y[lab == k] - x[lab == k]) ** 2).mean(axis=0)
        result[str(k)] = np.bincount(
            np.floor(PHASE / np.pi).astype(int).ravel(),
            weights=(-energy * H * SINE).ravel(),
        ).tolist()
    return result


def example(im, lab, ids, data):
    """First development 3 or 9 with specified behavior, after seeing results."""
    s, t, v = data["scores"], data["z"].imag, data["v"]
    ok = s.argmin(1) == lab
    records = []
    for y, x in MOVES:
        b = shift(im, y, x)
        obs = evaluate(b)
        u = obs["z"].imag
        moved = s + (u - t)[:, None] * BETA
        wanted = lab if x < 0 else 12 - lab
        ok &= abs(b.sum((1, 2)) - im.sum((1, 2))) < 1e-9
        ok &= (obs["scores"].argmin(1) == wanted) & (moved.argmin(1) == wanted)
        q = (v * np.exp(2j * np.pi * (y / 14 + x / 27))).imag
        records.append(
            {
                "measured": u,
                "predicted": q,
                "margin": moved[:, 9] - moved[:, 3],
                "contribution": (BETA[9] - BETA[3]) * u,
            }
        )
    i = np.flatnonzero(ok)[0]
    return {
        "index": int(ids[i]),
        "eligible": int(ok.sum()),
        "n": len(ok),
        "T": t[i],
        "V": [v[i].real, v[i].imag],
        "margin": s[i, 9] - s[i, 3],
        "changes": [{k: f[i] for k, f in d.items()} for d in records],
    }


def main():
    with np.load("data/mnist.npz") as f:
        x, y = f["x_train"], f["y_train"]
    ids = np.flatnonzero(np.isin(y, (3, 9)))
    di, ai = ids[ids < 40000], ids[ids >= 40000]
    dev, im = x[di] / 255.0, x[ai] / 255.0
    d = evaluate(dev, components)
    a = evaluate(im, components)
    t, g = a["z"].imag, a["v"].imag
    boundary = (t - a["t0"]) - (g - a["g0"])
    np.testing.assert_allclose(t - g, a["c"] + boundary, atol=5e-14)

    def rms(v):
        return np.sqrt(np.mean(v * v))

    weights = np.arange(32, 127, dtype=np.int64) ** np.arange(11, 21)[:, None] / 2.0**63
    beta = weights[:, None, :] - weights[:, :, None]
    result = {
        "rms": {
            "T": rms(t),
            "error": rms(t - g),
            "commutator": rms(a["c"]),
            "boundary": rms(boundary),
        },
        "phase_search": {
            k: phase_control(d[k], a[k], y[di], y[ai])
            for k in ("v", "iso", "intensity")
        },
        "lobes": lobe_sums(im, y[ai]),
        "shifts": shifted_controls(im, y[ai], a),
        "illustration": example(dev, y[di], di, d),
        "codebook": {
            "beta": BETA.tolist(),
            "stronger_gap": int((beta[9] - beta[3] > BETA[9] - BETA[3]).sum()),
            "same_extremes": int(((beta.argmax(0) == 9) & (beta.argmin(0) == 3)).sum()),
        },
    }
    (OUT / "diagnostics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print("Post-audit controls", result["phase_search"], result["illustration"])


if __name__ == "__main__":
    main()
