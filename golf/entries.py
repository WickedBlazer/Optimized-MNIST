"""Byte-exact baselines and edits. Nothing runs on import."""

from pathlib import Path

from seed import CRANMER, SHORT

ROOT = Path(__file__).parent
DIR = ROOT / "entries"
PREFIX = b'from numpy import*\nd=gradient\np=argmin([*b"'
MIDDLE = b'"]**c_[11:21]@fft.irfftn(X*d(d('
END = b"))).T[:3,:3].flat)"
AJAN = SHORT[:2] + b"@" + SHORT[3:]


def program(key, image=b"X", end=END):
    return PREFIX + key + MIDDLE + image + end


def sources():
    prior = (ROOT.parent / "reduction/entries/bytes146.py").read_bytes()
    pair = prior.replace(b"-ffS", b"-66S")
    assert pair != prior
    triple = bytearray(AJAN)
    triple[0] = 96
    triple[51] = 61
    return {
        "cranmer154": program(CRANMER, end=b"))).T[:,:3].flat[:57])"),
        "solstice147": program(SHORT),
        "ajanraj147": program(AJAN),
        "pair146": pair,
        "triple147": program(bytes(triple)),
        "control151": program(SHORT, b"X**.8"),
        "gamma151": program(AJAN, b"X**.8"),
    }


if __name__ == "__main__":
    for name, raw in sources().items():
        assert len(raw) == int(name[-3:])
        assert all(b == 10 or 32 <= b < 127 for b in raw) and not raw.endswith(b"\n")
        compile(raw, name, "exec")
        (DIR / (name + ".py")).write_bytes(raw)
        print(name, len(raw), raw)
