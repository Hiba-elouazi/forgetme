"""Forget-set samplers (proposal section 6.3). Owner: Nourhane (N2).

All samplers return sorted indices into the official training set, drawn from D_train
only. Sizes are fractions of D_train, so random 1% of 50,000 is exactly 500. The dev
set (random 1% under its own seed) is reserved for tuning, so evaluation forget sets
exclude it.
"""

from __future__ import annotations

import numpy as np

from forgetme.seeding import derive_seed


def _size(n_train: int, fraction: float) -> int:
    if not 0 < fraction < 1:
        raise ValueError("fraction must be in (0, 1)")
    return max(1, int(round(fraction * n_train)))


def random_forget(train: np.ndarray, fraction: float, seed: int,
                  exclude: np.ndarray | None = None) -> np.ndarray:
    """Uniform draw of `fraction * len(train)` examples, never from `exclude`."""
    candidates = np.setdiff1d(train, exclude) if exclude is not None else np.asarray(train)
    rng = np.random.default_rng(derive_seed("forget", "random", fraction, seed))
    return np.sort(rng.choice(candidates, _size(len(train), fraction), replace=False))


def dev_forget(train: np.ndarray, fraction: float = 0.01) -> np.ndarray:
    """The tuning condition: random 1% under a seed no evaluation condition uses."""
    rng = np.random.default_rng(derive_seed("forget", "dev"))
    return np.sort(rng.choice(train, _size(len(train), fraction), replace=False))


def whole_class_forget(train: np.ndarray, y: np.ndarray, cls: int) -> np.ndarray:
    """Every D_train example of one class: the pipeline sanity check."""
    train = np.asarray(train)
    return np.sort(train[np.asarray(y)[train] == cls])
