"""Dataset loading, H_cal-only normalization and synthetic data. Owner: Nourhane (N1).

Raw images stay uint8 in a `RawData`; `to_dataset` turns a set of indices into
normalized float tensors. Normalization constants are computed once from H_cal
(`normalization_stats(raw.x_train[splits.h_cal])`), so deleting training data never
changes preprocessing.
"""

from __future__ import annotations

import gzip
import hashlib
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

MIRRORS = [
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
]
FILES = {  # name -> md5 of the published .gz file
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}
IDX_DTYPES = {0x08: np.uint8, 0x09: np.int8, 0x0B: ">i2", 0x0C: ">i4", 0x0D: ">f4", 0x0E: ">f8"}


@dataclass
class RawData:
    x_train: np.ndarray  # (60000, 28, 28) uint8: the official training set
    y_train: np.ndarray  # (60000,) int64
    x_test: np.ndarray  # (10000, 28, 28) uint8
    y_test: np.ndarray  # (10000,) int64


class ArrayDataset:
    """In-memory tensors: x is (N, 1, 28, 28) float32, y is (N,) int64."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor, ids: np.ndarray | None = None):
        if len(x) != len(y):
            raise ValueError("x and y differ in length")
        self.x, self.y = x, y
        self.ids = ids  # indices into the source array, kept for bookkeeping

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def parse_idx(blob: bytes) -> np.ndarray:
    """Parse a gzipped IDX file (the MNIST format) into an array."""
    raw = gzip.decompress(blob)
    zero, dtype_code, ndim = struct.unpack(">HBB", raw[:4])
    if zero != 0 or dtype_code not in IDX_DTYPES:
        raise ValueError("Not an IDX file")
    shape = struct.unpack(f">{'I' * ndim}", raw[4 : 4 + 4 * ndim])
    data = np.frombuffer(raw, dtype=IDX_DTYPES[dtype_code], offset=4 + 4 * ndim)
    return data.reshape(shape)


def _download(name: str, dest: Path) -> None:
    errors = []
    for mirror in MIRRORS:
        try:
            with urllib.request.urlopen(mirror + name, timeout=60) as r:
                blob = r.read()
        except OSError as e:
            errors.append(f"{mirror}: {e}")
            continue
        if hashlib.md5(blob).hexdigest() != FILES[name]:
            errors.append(f"{mirror}: checksum mismatch")
            continue
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(blob)
        tmp.replace(dest)
        return
    raise RuntimeError(f"Could not download {name}:\n" + "\n".join(errors))


def load_fashion_mnist(root: str | Path = "data") -> RawData:
    """Load Fashion-MNIST from `root/fashion_mnist/`, downloading it (about 30 MB) once."""
    folder = Path(root) / "fashion_mnist"
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name, md5 in FILES.items():
        path = folder / name
        if not path.exists():
            print(f"downloading {name}")
            _download(name, path)
        blob = path.read_bytes()
        if hashlib.md5(blob).hexdigest() != md5:
            raise ValueError(f"{path} is corrupt; delete it and rerun")
        arrays[name] = parse_idx(blob)
    return RawData(
        x_train=arrays["train-images-idx3-ubyte.gz"],
        y_train=arrays["train-labels-idx1-ubyte.gz"].astype(np.int64),
        x_test=arrays["t10k-images-idx3-ubyte.gz"],
        y_test=arrays["t10k-labels-idx1-ubyte.gz"].astype(np.int64),
    )


def make_synthetic(n_train: int = 3000, n_test: int = 600, seed: int = 7,
                   n_classes: int = 10, spread: float = 40.0, noise: float = 60.0) -> RawData:
    """Fashion-MNIST-shaped synthetic data for tests and the smoke run.

    Class prototypes are blocky 28x28 patterns that deviate from one shared base by
    `spread`; examples add pixel noise and a small random shift. Classes overlap, so a
    small CNN fits its training set (about 99%) better than held-out data (about 94%)
    and leaves a membership signal, as Fashion-MNIST does. Well-separated classes would
    not: forgetting could then not be measured, even in tests.
    """
    rng = np.random.default_rng(seed)
    base = rng.uniform(0, 255, size=(7, 7))
    coarse = np.clip(base + rng.normal(0, spread, size=(n_classes, 7, 7)), 0, 255)
    protos = np.kron(coarse, np.ones((4, 4)))  # (C, 28, 28) blocky prototypes

    def draw(n: int) -> tuple[np.ndarray, np.ndarray]:
        y = rng.integers(0, n_classes, size=n)
        x = protos[y] + rng.normal(0, noise, size=(n, 28, 28))
        shifts = rng.integers(-2, 3, size=(n, 2))
        for i, (dy, dx) in enumerate(shifts):
            x[i] = np.roll(x[i], (int(dy), int(dx)), axis=(0, 1))
        return np.clip(x, 0, 255).astype(np.uint8), y.astype(np.int64)

    x_train, y_train = draw(n_train)
    x_test, y_test = draw(n_test)
    return RawData(x_train, y_train, x_test, y_test)


def normalization_stats(x: np.ndarray) -> tuple[float, float]:
    """Scalar mean and std of uint8 images scaled to [0, 1]. Call on H_cal only."""
    v = np.asarray(x, dtype=np.float64) / 255.0
    return float(v.mean()), float(v.std())


def to_dataset(x: np.ndarray, y: np.ndarray, ids: np.ndarray, mean: float,
               std: float) -> ArrayDataset:
    ids = np.asarray(ids, dtype=np.int64)
    images = (np.asarray(x[ids], dtype=np.float32) / 255.0 - mean) / std
    xt = torch.from_numpy(images.astype(np.float32)).unsqueeze(1)
    yt = torch.from_numpy(np.asarray(y[ids], dtype=np.int64))
    return ArrayDataset(xt, yt, ids)
