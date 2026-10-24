import gzip
import struct

import numpy as np
import pytest

from forgetme.data.datasets import parse_idx
from forgetme.data.forget_sets import dev_forget, random_forget, whole_class_forget
from forgetme.data.splits import load_splits, make_splits, save_splits


def test_v1_split_sizes_and_disjointness():
    s = make_splits()
    assert (len(s.train), len(s.h_cal), len(s.h_eval), len(s.pool), len(s.test)) == (
        50_000, 5_000, 5_000, 20_000, 10_000)
    assert not set(s.train) & set(s.h_cal)
    assert not set(s.train) & set(s.h_eval)
    assert not set(s.h_cal) & set(s.h_eval)
    assert set(s.pool) <= set(s.train)


def test_splits_are_reproducible_and_hash_checked(tmp_path):
    a, b = make_splits(), make_splits()
    assert a.sha256() == b.sha256()
    path = tmp_path / "v1.json"
    save_splits(a, path)
    assert load_splits(path).sha256() == a.sha256()
    path.write_text(path.read_text().replace('"train":[', '"train":[0,', 1))
    with pytest.raises(ValueError):
        load_splits(path)


def test_frozen_v1_file_matches_generator():
    assert load_splits("splits/v1.json").sha256() == make_splits().sha256()


def test_forget_sets_exact_size_deterministic_and_disjoint_from_dev():
    train = make_splits().train
    dev = dev_forget(train)
    f1 = random_forget(train, 0.01, seed=0, exclude=dev)
    f2 = random_forget(train, 0.01, seed=0, exclude=dev)
    assert len(f1) == 500 and np.array_equal(f1, f2)
    assert not set(f1) & set(dev)
    assert set(f1) <= set(train)
    assert not np.array_equal(f1, random_forget(train, 0.01, seed=1, exclude=dev))


def test_whole_class_forget(tiny):
    raw, s = tiny["raw"], tiny["splits"]
    ids = whole_class_forget(s.train, raw.y_train, 3)
    assert len(ids) > 0 and (raw.y_train[ids] == 3).all()


def test_parse_idx_roundtrip():
    arr = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    raw = struct.pack(">HBB", 0, 0x08, 3) + struct.pack(">III", 2, 3, 4) + arr.tobytes()
    assert np.array_equal(parse_idx(gzip.compress(raw)), arr)
