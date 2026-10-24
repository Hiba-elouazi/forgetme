import numpy as np
import pytest
import torch

from forgetme.data.datasets import make_synthetic, normalization_stats, to_dataset
from forgetme.data.splits import proportional_splits

torch.set_num_threads(1)


@pytest.fixture(scope="session")
def tiny():
    """Small synthetic dataset with frozen-style splits, shared by tests."""
    raw = make_synthetic(n_train=600, n_test=200, seed=3)
    splits = proportional_splits(600, 200, seed=3)
    mean, std = normalization_stats(raw.x_train[splits.h_cal])
    train = to_dataset(raw.x_train, raw.y_train, splits.train, mean, std)
    return {"raw": raw, "splits": splits, "train": train, "mean": mean, "std": std}


@pytest.fixture
def rng():
    return np.random.default_rng(0)
