"""Deterministic SGD training loop. Owner: Hiba (H1).

Batches come from a seeded permutation per epoch (no DataLoader workers), so the same
seed gives bit-identical weights on the same machine and thread count.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from forgetme.config import ModelConfig
from forgetme.data.datasets import ArrayDataset
from forgetme.evaluation.cost import CostRecord, measure
from forgetme.seeding import seed_everything


@dataclass
class TrainResult:
    model: nn.Module
    cost: CostRecord
    seconds_per_epoch: list[float] = field(default_factory=list)
    final_train_loss: float = float("nan")


def init_and_train(arch: str, data: ArrayDataset, cfg: ModelConfig, seed: int,
                   threads: int | None = None) -> TrainResult:
    """Seed, THEN build the model (so initialization is seeded), then train it.

    Use this for originals and retrained models. `train_sgd` alone continues training
    an existing model, as fine-tuning will.
    """
    from forgetme.models import build_model

    seed_everything(seed, threads)
    if arch == "logreg":
        return train_logreg(data, cfg)
    return train_sgd(build_model(arch), data, cfg, seed, threads)


def train_logreg(data: ArrayDataset, cfg: ModelConfig, tol: float = 1e-8) -> TrainResult:
    """Fit to the unique optimum, so originals and retrains need no seed (convex track)."""
    from forgetme.models.logreg import LogReg, features, fit, hessian_flops

    model, cost = LogReg(), CostRecord()
    with measure(cost):
        z = features(data.x)
        gnorm = fit(model, z, data.y, cfg.l2, tol=tol)
    if gnorm >= tol:
        raise RuntimeError(f"logreg fit stopped at gradient norm {gnorm:.1e} >= {tol:g}")
    k, d = model.theta.shape
    cost.flops = hessian_flops(len(z), k, d)  # lower bound: one Newton polish step
    model.eval()
    with torch.no_grad():
        loss = float(F.cross_entropy(model(z), data.y))
    return TrainResult(model=model, cost=cost, final_train_loss=loss)


def train_sgd(model: nn.Module, data: ArrayDataset, cfg: ModelConfig, seed: int,
              threads: int | None = None) -> TrainResult:
    gen = seed_everything(seed, threads)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum,
                          weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    cost = CostRecord()
    result = TrainResult(model=model, cost=cost)
    model.train()
    with measure(cost):
        for _ in range(cfg.epochs):
            start = time.perf_counter()
            perm = torch.randperm(len(data), generator=gen)
            total, count = 0.0, 0
            for b in range(0, len(perm), cfg.batch_size):
                idx = perm[b : b + cfg.batch_size]
                loss = F.cross_entropy(model(data.x[idx]), data.y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(idx)
                count += len(idx)
            cost.add_train(len(data))
            sched.step()
            result.seconds_per_epoch.append(time.perf_counter() - start)
            result.final_train_loss = total / max(count, 1)
    model.eval()
    return result
