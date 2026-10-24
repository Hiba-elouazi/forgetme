"""MRS indicator interface. Owner: Nourhane (N8, weeks 6-7).

The indicator scores forget examples and stratified H_cal references with the current
model and returns the signed gap g = stratified AUC - 1/2, a permutation tolerance tau,
and the drift of the references' mean loss since the original model (section 7.3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from torch import nn


@dataclass
class GapResult:
    g: float  # > 0: forget set still looks like members; < 0: overshoot
    tau: float  # 95th percentile of |g| under within-stratum permutations
    ref_drift: float  # mean reference loss now minus under the original model
    n_forget: int
    n_ref: int


class Indicator(Protocol):
    def gap(self, model: nn.Module) -> GapResult: ...
