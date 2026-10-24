"""Seeding and determinism. Shared module.

Every training or unlearning run calls `seed_everything` first. Retrained models use
`derive_seed(seed, "retrain")`, a fresh seed, so each is an independent draw from
retraining rather than a replay of the original model's initialization.
"""

from __future__ import annotations

import hashlib
import random

import numpy as np
import torch


def seed_everything(seed: int, threads: int | None = None) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    if threads:
        torch.set_num_threads(threads)
    return torch.Generator().manual_seed(seed)


def derive_seed(*parts: object) -> int:
    """Deterministic 31-bit seed from any parts, e.g. derive_seed(0, "retrain")."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
