"""The shared loop behind every iterative unlearner. Owner: Hiba (H2).

A method supplies one optimizer step (`IterativeUnlearner.step`); the loop does the rest
of what unlearning/base.py requires: copy the input model, draw seeded batches, check
the monitor every `budget.check_every` steps, checkpoint at every check, obey
CONTINUE / STOP / REWIND, and count every pass.

Checkpoint i (0-based) holds the model after `(i + 1) * check_every` steps, plus the
passes spent so far, so every stopping arm of E5 can be replayed from one run and
charged only the compute up to its stop. A monitor that runs forward passes per check
declares them as `monitor.check_cost` (examples scored at the latest check, read after
each `update`); they are charged as 1/3.
"""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import torch
from torch import nn

from forgetme.calibrate.controller import Action, StopMonitor
from forgetme.data.datasets import ArrayDataset
from forgetme.evaluation.cost import CostRecord, measure
from forgetme.seeding import seed_everything
from forgetme.unlearning.base import UnlearnRequest, UnlearnResult


class BatchStream:
    """Endless seeded mini-batches: a fresh permutation every pass over the data.

    `next` drops a pass's last partial batch (every batch has the same size);
    `full_pass` visits every example exactly once, the last batch partial, like a
    DataLoader epoch, for methods defined by passes over a set (SCRUB's max-steps).
    """

    def __init__(self, data: ArrayDataset, batch_size: int, gen: torch.Generator):
        self.data, self.batch_size, self.gen = data, min(batch_size, len(data)), gen
        self._perm, self._pos = torch.randperm(len(data), generator=gen), 0

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._pos + self.batch_size > len(self._perm):
            self._perm, self._pos = torch.randperm(len(self.data), generator=self.gen), 0
        idx = self._perm[self._pos : self._pos + self.batch_size]
        self._pos += self.batch_size
        return self.data.x[idx], self.data.y[idx]

    def full_pass(self):
        """Batches covering every example once, in a fresh seeded order."""
        perm = torch.randperm(len(self.data), generator=self.gen)
        for i in range(0, len(perm), self.batch_size):
            idx = perm[i : i + self.batch_size]
            yield self.data.x[idx], self.data.y[idx]


def save_checkpoint(path: Path, model: nn.Module, step: int, passes: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"state_dict": model.state_dict(), "step": step, "passes": passes}, tmp)
    tmp.replace(path)
    return path


def load_checkpoint(path: Path, model: nn.Module) -> dict:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(blob["state_dict"])
    return blob


class IterativeUnlearner:
    name = "iterative"
    # Bumped when a fix changes what the method computes: cached models and trajectories
    # of that method only are recomputed (runner._spec), not every trained model.
    version = 1

    def __init__(self, lr: float = 0.01, momentum: float = 0.9, weight_decay: float = 5e-4,
                 batch_size: int = 128, forget_batch_size: int | None = None,
                 threads: int | None = None, checkpoint_dir: str | Path | None = None):
        self.lr, self.momentum, self.weight_decay = lr, momentum, weight_decay
        self.batch_size, self.threads = batch_size, threads
        self.forget_batch_size = forget_batch_size or batch_size
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None

    def begin(self, req: UnlearnRequest, model: nn.Module) -> None:
        """Called once before the first step, e.g. to freeze a teacher copy."""

    def step(self, model: nn.Module, opt: torch.optim.Optimizer, retain: BatchStream,
             forget: BatchStream, cost: CostRecord) -> None:
        raise NotImplementedError

    def make_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        return torch.optim.SGD(model.parameters(), lr=self.lr, momentum=self.momentum,
                               weight_decay=self.weight_decay)

    def unlearn(self, req: UnlearnRequest, monitor: StopMonitor | None = None) -> UnlearnResult:
        gen = seed_everything(req.seed, self.threads)
        model = copy.deepcopy(req.model)  # never modify the input model
        model.train()
        opt = self.make_optimizer(model)
        retain = BatchStream(req.retain, self.batch_size, gen)
        forget = BatchStream(req.forget, self.forget_batch_size, gen)
        folder = self.checkpoint_dir or Path(tempfile.mkdtemp(prefix=f"{self.name}-"))
        self.begin(req, model)
        cost, checkpoints, stopped_by = CostRecord(), [], "budget"
        k = max(1, req.budget.check_every)
        with measure(cost):
            for step in range(1, req.budget.max_steps + 1):
                self.step(model, opt, retain, forget, cost)
                if step % k and step != req.budget.max_steps:
                    continue
                checkpoints.append(save_checkpoint(folder / f"check_{len(checkpoints):04d}.pt",
                                                   model, step, cost.passes))
                if monitor is None:
                    continue
                model.eval()
                decision = monitor.update(model, step)
                model.train()
                check_cost = int(getattr(monitor, "check_cost", 0))  # read after update
                if check_cost:
                    cost.add_forward(check_cost, "monitor")
                if decision.action is Action.CONTINUE:
                    continue
                if decision.action is Action.REWIND:
                    if decision.rewind_to is None:
                        raise ValueError("REWIND needs rewind_to")
                    load_checkpoint(checkpoints[decision.rewind_to], model)
                stopped_by = "guard" if decision.reason.startswith("guard") else "monitor"
                break
        model.eval()
        return UnlearnResult(model=model, cost=cost, stopped_by=stopped_by,
                             checkpoints=checkpoints)
