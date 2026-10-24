"""The unlearning interface (proposal section 8.1). Owner: Hiba; changes need both.

Rules every Unlearner follows:
* never modify `req.model` in place: copy it first;
* iterative methods call `monitor.update(model, step)` every `budget.check_every`
  optimizer steps, save a checkpoint at each check, and obey the Decision;
* fill `cost` with every pass, including forward-only passes (see evaluation/cost.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from torch import nn

from forgetme.data.datasets import ArrayDataset
from forgetme.evaluation.cost import CostRecord

if TYPE_CHECKING:
    from forgetme.calibrate.controller import StopMonitor


@dataclass
class Budget:
    max_steps: int  # hard cap: twice the dev-tuned budget
    check_every: int = 50  # optimizer steps between monitor checks and checkpoints


@dataclass
class UnlearnRequest:
    model: nn.Module  # original model; never modified in place
    forget: ArrayDataset  # F
    retain: ArrayDataset  # D minus F
    budget: Budget
    seed: int


@dataclass
class UnlearnResult:
    model: nn.Module  # model at the chosen stopping point
    cost: CostRecord
    stopped_by: str  # "budget" | "monitor" | "guard" | "closed_form"
    checkpoints: list[Path] = field(default_factory=list)  # one per check


class Unlearner(Protocol):
    name: str

    def unlearn(self, req: UnlearnRequest,
                monitor: StopMonitor | None = None) -> UnlearnResult: ...
