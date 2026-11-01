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

from forgetme.evaluation.utility import accuracy


class Action(str, Enum):
    CONTINUE = "continue"
    STOP = "stop"
    REWIND = "rewind"


@dataclass
class Decision:
    action: Action
    rewind_to: int | None = None  # check index with the smallest |g| so far
    reason: str = ""


# Probe accuracies are multiples of 1 / n_probe, so a drop of exactly the limit (10 of
# 1,000 examples for 1 point) exceeds it in floats: 0.995 - 0.985 = 0.010000000000000009.
# The guard is "more than 1 point" (proposal 7.3, rule 6), so the comparison absorbs that
# rounding, far below one example (decision 0020).
ROUNDING = 1e-9


def drop_exceeds(original: float, current: float, max_drop: float) -> bool:
    """Whether accuracy fell from `original` to `current` by more than `max_drop`."""
    return original - current > max_drop + ROUNDING


class StopMonitor(Protocol):
    def update(self, model: nn.Module, step: int) -> Decision: ...


class NeverStop:
    """Runs to the budget cap; used to record full trajectories for replaying arms."""

    def update(self, model: nn.Module, step: int) -> Decision:
        return Decision(Action.CONTINUE)


@dataclass
class Rules:
    """The section 7.3 rules. epsilon and delta_m are fixed once on the dev condition."""

    epsilon: float  # equivalence band: max(tau, |g| of the dev retrained model)
    patience: int = 2  # consecutive in-band checks before stopping
    delta_m: float = float("inf")  # reference-drift guard on the mean loss of M
    max_utility_drop: float = 0.01  # retained-probe accuracy below the original's
    original_probe_acc: float | None = None
    guard_patience: int = 1  # consecutive checks above delta_m before the drift guard fires


@dataclass
class Check:
    """One check: the indicator's output plus the retained-probe accuracy."""

    step: int
    g: float
    tau: float = 0.0
    ref_drift: float = 0.0
    probe_acc: float | None = None


def decide(history: list[Check], rules: Rules) -> Decision:
    """The MRS decision after the latest check. Pure: the online controller and the
    offline replay of stopping arms both call it, so they cannot disagree."""
    cur = history[-1]
    best = min(range(len(history)), key=lambda i: abs(history[i].g))
    drifted = history[-rules.guard_patience:]
    if len(drifted) == rules.guard_patience and all(c.ref_drift > rules.delta_m
                                                    for c in drifted):
        return Decision(Action.REWIND, best, "guard: reference drift")
    if (rules.original_probe_acc is not None and cur.probe_acc is not None
            and drop_exceeds(rules.original_probe_acc, cur.probe_acc, rules.max_utility_drop)):
        return Decision(Action.REWIND, best, "guard: utility")
    if cur.g < -rules.epsilon:
        return Decision(Action.REWIND, best, "overshoot")
    recent = history[-rules.patience:]
    if len(recent) == rules.patience and all(abs(c.g) <= rules.epsilon for c in recent):
        return Decision(Action.STOP, None, "in band")
    return Decision(Action.CONTINUE)


def replay_detail(history: list[Check], rules: Rules) -> tuple[int, int, Decision]:
    """MRS on a recorded trajectory: (checkpoint it ends at, check it decided at, decision).

    The two indices differ after a rewind: the model ends at the rewind target, but the
    run was paid for up to the check that triggered the rewind, so E5 charges compute up
    to `decided_at`. Runs that never stop end and decide at the last check (the cap).
    """
    for i in range(len(history)):
        d = decide(history[: i + 1], rules)
        if d.action is Action.STOP:
            return i, i, d
        if d.action is Action.REWIND:
            return int(d.rewind_to), i, d  # type: ignore[arg-type]
    last = len(history) - 1
    return last, last, Decision(Action.STOP, None, "budget")


def replay(history: list[Check], rules: Rules) -> tuple[int, Decision]:
    """Where MRS would have stopped on a recorded trajectory: (checkpoint index, decision).

    The index is the checkpoint the model ends at (the rewind target, if any). Runs that
    never stop end at the last checkpoint, i.e. the hard cap.
    """
    end, _, decision = replay_detail(history, rules)
    return end, decision


class MRSController:
    """StopMonitor that asks an Indicator for g at every check and applies `decide`.

    `probe` is a fixed 1,000-example retained sample for the utility guard. The examples
    scored per check (forget + references + probe) are exposed as `check_cost`, so the
    unlearning loop charges them (decision record 0003).
    """

    def __init__(self, indicator, rules: Rules, probe=None):
        self.indicator, self.rules, self.probe = indicator, rules, probe
        self.history: list[Check] = []
        self.check_cost = 0

    def update(self, model: nn.Module, step: int) -> Decision:
        gap = self.indicator.gap(model)
        acc = accuracy(model, self.probe) if self.probe is not None else None
        self.history.append(Check(step, gap.g, gap.tau, gap.ref_drift, acc))
        n_probe = len(self.probe) if self.probe is not None else 0
        self.check_cost = gap.n_forget + gap.n_ref + n_probe
        return decide(self.history, self.rules)
