"""Canonical MNIST IDX, via fgnt's GitHub mirror, checked before use."""

import gzip
import hashlib
import struct
from pathlib import Path
from urllib.request import urlopen

import numpy as np

HASHES = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}
URL = "https://raw.githubusercontent.com/fgnt/mnist/master/"


def prepare():
    root = Path("data")
    root.mkdir(exist_ok=True)
    arrays = {}
    for name, digest in HASHES.items():
        path = root / name
        raw = (
            path.read_bytes()
            if path.exists()
            else urlopen(URL + name, timeout=60).read()
        )
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Unexpected SHA-256 for " + name)
        if not path.exists():
            path.write_bytes(raw)
        block = gzip.decompress(raw)
        train, image = name.startswith("train"), "images" in name
        shape = (60000 if train else 10000,) + ((28, 28) if image else ())
        header = struct.pack(">II" + "I" * (len(shape) - 1), 2048 + len(shape), *shape)
        if not block.startswith(header):
            raise ValueError("Unexpected IDX header")
        key = ("x_" if image else "y_") + ("train" if train else "test")
        arrays[key] = np.frombuffer(block, np.uint8, offset=len(header)).reshape(shape)
    np.savez(root / "mnist.npz", **arrays)
    print("Verified all four MNIST files and created data/mnist.npz")


if __name__ == "__main__":
    prepare()
