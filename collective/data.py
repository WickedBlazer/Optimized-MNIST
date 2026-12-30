"""Development inputs and the additional QMNIST 50K. No canonical test reads."""

import gzip
import hashlib
import struct
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from golf.features import features

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://raw.githubusercontent.com/facebookresearch/qmnist/master/"
FILES = {
    "qmnist-test-images-idx3-ubyte.gz": "43fc22bf7498b8fc98de98369d72f752d0deabc280a43a7bcc364ab19e57b375",
    "qmnist-test-labels-idx2-int.gz": "9fbcbe594c3766fdf4f0b15c5165dc0d1e57ac604e01422608bb72c906030d06",
}


def qfile(name):
    digest = FILES[name]
    path = ROOT / "data" / name
    raw = (
        path.read_bytes() if path.exists() else urlopen(BASE + name, timeout=120).read()
    )
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Unexpected SHA-256 for " + name)
    if not path.exists():
        path.write_bytes(raw)
    return raw


def extra():
    def tail(name, kind, typ, shape):
        with gzip.open(BytesIO(qfile(name)), "rb") as fp:
            header = struct.pack(">II" + "I" * len(shape), kind, 60000, *shape)
            if fp.read(len(header)) != header:
                raise ValueError("Unexpected QMNIST header")
            fp.seek(len(header) + 10000 * np.dtype(typ).itemsize * int(np.prod(shape)))
            return np.frombuffer(fp.read(), typ).reshape((50000, *shape))

    x = tail("qmnist-test-images-idx3-ubyte.gz", 0x803, np.uint8, (28, 28))
    z = tail("qmnist-test-labels-idx2-int.gz", 0xC02, ">i4", (8,))
    return x, z[:, 0].astype(int), z[:, 2].astype(int)


def mnist(start=0, stop=40000):
    with np.load(ROOT / "data/mnist.npz") as data:
        return data["x_train"][start:stop], data["y_train"][start:stop].astype(int)


def dev():
    x, y = mnist()
    return features(x, length=57), y
