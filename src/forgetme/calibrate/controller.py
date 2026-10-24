"""MRS controller interface. Owner: Hiba (H6, weeks 6-7).

The controller turns the indicator's gap into a decision, using the rules of proposal
section 7.3: equivalence band, two-check patience, rewind on overshoot to the
checkpoint with the smallest |g|, reference-drift guard, utility guard, hard cap.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from torch import nn


class Action(str, Enum):
    CONTINUE = "continue"
    STOP = "stop"
    REWIND = "rewind"


@dataclass
class Decision:
    action: Action
    rewind_to: int | None = None  # check index with the smallest |g| so far
    reason: str = ""


class StopMonitor(Protocol):
    def update(self, model: nn.Module, step: int) -> Decision: ...


class NeverStop:
    """Runs to the budget cap; used to record full trajectories for replaying arms."""

    def update(self, model: nn.Module, step: int) -> Decision:
        return Decision(Action.CONTINUE)
