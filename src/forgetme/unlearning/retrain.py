"""Retraining from scratch: the exact-unlearning oracle. Owner: Hiba.

The retrained model uses a fresh seed, derive_seed(seed, "retrain"), so it is an
independent draw from A(D minus F), not a replay of the original's initialization.
Noise-floor retrains use derive_seed(seed, "retrain", "noise-floor").
"""

from __future__ import annotations

from forgetme.config import ModelConfig
from forgetme.models.train import init_and_train
from forgetme.seeding import derive_seed
from forgetme.unlearning.base import UnlearnRequest, UnlearnResult


class Retrain:
    name = "retrain"

    def __init__(self, model_cfg: ModelConfig, threads: int | None = None,
                 variant: str = "oracle"):
        self.model_cfg = model_cfg
        self.threads = threads
        self.variant = variant  # "oracle" or "noise-floor"

    def seed_for(self, seed: int) -> int:
        parts = (seed, "retrain") if self.variant == "oracle" else (seed, "retrain", self.variant)
        return derive_seed(*parts)

    def unlearn(self, req: UnlearnRequest, monitor=None) -> UnlearnResult:
        result = init_and_train(self.model_cfg.arch, req.retain, self.model_cfg,
                                self.seed_for(req.seed), self.threads)
        return UnlearnResult(model=result.model, cost=result.cost, stopped_by="closed_form")
