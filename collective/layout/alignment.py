"""Post-fit permutation references for the geometry of realized logit errors.

No fitting or data loading. Inputs are positive-is-better logits.
"""

import ctypes
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from collective.uncertainty import interval


@lru_cache(maxsize=1)
def library():
    src = Path(__file__).with_suffix(".cpp")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "alignment.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                str(src),
                "-o",
                str(path),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(path))
    real = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    digit = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    integer = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    lib.alignment.argtypes = [ctypes.c_size_t, real, real, digit, integer]
    lib.alignment.restype = None
    return lib


def success_counts(teacher, residual, labels):
    """Counts on all 10! permutations and on 9! that leave the true slot fixed."""
    t = np.ascontiguousarray(teacher, dtype=float)
    d = np.ascontiguousarray(residual, dtype=float)
    y = np.asarray(labels)
    if t.ndim != 2 or t.shape[1] != 10 or d.shape != t.shape or y.shape != (len(t),):
        raise ValueError("Expected two N by 10 score matrices and N class labels.")
    if y.dtype.kind not in "iu" or np.any((y < 0) | (y >= 10)):
        raise ValueError("Labels must be integer digits.")
    if not np.isfinite(t).all() or not np.isfinite(d).all():
        raise ValueError("All logits must be finite.")
    out = np.empty((len(t), 2), dtype=np.int32)
    library().alignment(len(t), t, d, np.ascontiguousarray(y, dtype=np.uint8), out)
    return out


def unit(x):
    mag = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(mag == 0, 1.0, mag)


def scale_metrics(teacher, logits, labels, groups):
    s = len(logits)
    hits = (logits.argmax(2) == labels).astype(float)
    success = np.empty((*hits.shape, 2))
    for j in range(s):
        d = logits[j] - teacher
        success[j] = success_counts(teacher, d, labels) / [3628800, 362880]
    all_classes = success[:, :, 0]
    rivals = success[:, :, 1]

    def report(x):
        result = {"mean": float(x.mean()), "seeds": x.mean(1).tolist()}
        if s > 1:
            result["by_seed"] = interval(x.mean(1))
        if groups is None or len(np.unique(groups)) > 1:
            result["by_data"] = interval(x.mean(0), groups)
        return result

    return {
        "actual_error": float(1 - hits.mean()),
        "all_permuted_error": float(1 - all_classes.mean()),
        "rivals_permuted_error": float(1 - rivals.mean()),
        "actual_minus_all_accuracy": report(hits - all_classes),
        "actual_minus_rivals_accuracy": report(hits - rivals),
        "rivals_minus_all_accuracy": report(rivals - all_classes),
        "distortion": float(np.square(logits - teacher).sum(2).mean()),
    }


def diagnose(teacher, logits, labels, gain, groups=None, *, observed_gain=None):
    """Mean reference errors and paired accuracy advantages.

    teacher is N by 10. logits is S by N by 10 with S matched seeds and
    positive-is-better candidate scores in the unscaled decoder units.
    gain is the locked per-layout forecast multiplier. The optional
    observed_gain is the split's common least-squares multiplier.
    groups gives a writer per image or None to use row uncertainty.
    """
    t = np.asarray(teacher, dtype=float)
    z = np.asarray(logits, dtype=float)
    y = np.asarray(labels)
    if z.ndim != 3 or z.shape[1:] != t.shape or t.shape != (len(y), 10):
        raise ValueError("Expected N by 10 teacher and S by N by 10 candidate logits.")
    if gain <= 0 or (observed_gain is not None and observed_gain <= 0):
        raise ValueError("Logit multipliers must be positive.")
    t = t - t.mean(-1, keepdims=True)
    z = z - z.mean(-1, keepdims=True)
    out = {
        "forecast_gain": scale_metrics(t, gain * z, y, groups),
        "unit_norm": scale_metrics(unit(t), unit(z), y, groups),
    }
    if observed_gain is not None:
        out["least_squares"] = scale_metrics(t, observed_gain * z, y, groups)
    return out
