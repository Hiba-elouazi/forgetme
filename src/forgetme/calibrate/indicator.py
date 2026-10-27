"""MRS indicator. Owner: Nourhane (N8).

The indicator compares the forget set F with matched never-seen references M from
H_cal, both scored by the CURRENT model, and returns the signed gap g (section 7.3):
positive while forget examples still look like members, negative once they look worse
than never-seen data (overshoot), about 0 when they look like never-seen examples.

Matching: every example has a stratum (its class, or class x difficulty quintile). M is
every H_cal example in the strata F occupies, and each stratum counts as much as it
does in F (weights n_F,k / n_F), so the comparison is made within strata.

Per-example "badness" b = loss - offset. With offset 0 this is the plain loss; with the
example's cross-fitted difficulty loss as offset it is a difficulty-calibrated loss
(Watson et al., ICLR 2022), which asks whether the model fits an example better than a
model that never saw it.

Two statistics of b (decision 0005 asks for both to be compared on the dev condition):

* "auc"  g = stratified Mann-Whitney AUC(-b_F > -b_M) - 1/2   (the proposal's default)
* "tail" g = (1 - q) - stratified share of F above the q-quantile of M in its stratum

The tolerance tau is the 95th percentile of |g| over random relabellings of forget and
reference examples within strata (labels permuted, scores kept), so it costs no
forward pass. Ref drift is the mean reference LOSS now minus under the original model;
the controller's drift guard uses it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from torch import nn

from forgetme.data.datasets import ArrayDataset
from forgetme.evaluation.utility import per_example_loss

STATISTICS = ("auc", "tail")


@dataclass
class GapResult:
    g: float  # > 0: forget set still looks like members; < 0: overshoot
    tau: float  # 95th percentile of |g| under within-stratum permutations
    ref_drift: float  # mean reference loss now minus under the original model
    n_forget: int
    n_ref: int


class Indicator(Protocol):
    def gap(self, model: nn.Module) -> GapResult: ...


def make_strata(labels: np.ndarray, difficulty_bins: np.ndarray | None = None,
                n_bins: int = 5) -> np.ndarray:
    """Integer stratum per example: its class, or class x difficulty bin."""
    labels = np.asarray(labels, dtype=np.int64)
    if difficulty_bins is None:
        return labels
    return labels * n_bins + np.asarray(difficulty_bins, dtype=np.int64)


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks, ties sharing their mean rank."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    return ((ends - counts + 1 + ends) / 2.0)[inverse]


@dataclass
class _Stratum:
    weight: float  # n_F,k / n_F
    b: np.ndarray  # badness of the pooled examples: forget first, then references
    n_f: int


def _strata(b_f, b_m, s_f, s_m) -> list[_Stratum]:
    out = []
    n_f_total = len(b_f)
    for k in np.unique(s_f):
        fk, mk = b_f[s_f == k], b_m[s_m == k]
        if len(mk) == 0:
            raise ValueError(f"Stratum {k} has forget examples but no reference example")
        out.append(_Stratum(len(fk) / n_f_total, np.concatenate([fk, mk]), len(fk)))
    return out


def _auc_from_rank_sums(rank_sum_f, n_f: int, n_m: int):
    return (rank_sum_f - n_f * (n_f + 1) / 2.0) / (n_f * n_m)


def stratified_gap(b_f: np.ndarray, b_m: np.ndarray, s_f: np.ndarray, s_m: np.ndarray,
                   statistic: str = "auc", q: float = 0.9, n_perm: int = 1000,
                   seed: int = 0) -> tuple[float, float]:
    """(g, tau) for badness values of forget (b_f) and references (b_m) with strata s_f, s_m.

    Pure NumPy, so it can be applied offline to losses stored at every checkpoint.
    """
    if statistic not in STATISTICS:
        raise ValueError(f"statistic must be one of {STATISTICS}")
    b_f, b_m = np.asarray(b_f, np.float64), np.asarray(b_m, np.float64)
    strata = _strata(b_f, b_m, np.asarray(s_f), np.asarray(s_m))
    rng = np.random.default_rng(seed)
    g = 0.0
    g_perm = np.zeros(n_perm)
    for st in strata:
        n_f, n_m = st.n_f, len(st.b) - st.n_f
        # random relabelling: the first n_f positions of each permutation are "forget"
        perms = np.argsort(rng.random((n_perm, len(st.b))), axis=1)
        if statistic == "auc":
            ranks = _average_ranks(-st.b)  # higher rank = more member-like (lower badness)
            g += st.weight * _auc_from_rank_sums(ranks[:n_f].sum(), n_f, n_m)
            g_perm += st.weight * _auc_from_rank_sums(ranks[perms[:, :n_f]].sum(1), n_f, n_m)
        else:
            thr = np.quantile(st.b[n_f:], q)
            g += st.weight * float((st.b[:n_f] > thr).mean())
            thr_p = np.quantile(st.b[perms[:, n_f:]], q, axis=1)
            g_perm += st.weight * (st.b[perms[:, :n_f]] > thr_p[:, None]).mean(1)
    if statistic == "auc":
        g, g_perm = g - 0.5, g_perm - 0.5
    else:
        g, g_perm = (1.0 - q) - g, (1.0 - q) - g_perm
    return float(g), float(np.quantile(np.abs(g_perm), 0.95))


class MatchedReferenceIndicator:
    """Indicator over a fixed forget set and its matched H_cal references.

    `forget_strata` / `ref_strata` come from `make_strata`; `forget_offset` /
    `ref_offset` (optional) are per-example cross-fitted difficulty losses for the
    calibrated variant. Pass the original model to anchor the reference drift;
    otherwise the first model scored is the anchor.
    """

    def __init__(self, forget: ArrayDataset, reference: ArrayDataset,
                 forget_strata: np.ndarray, ref_strata: np.ndarray, statistic: str = "auc",
                 q: float = 0.9, forget_offset: np.ndarray | None = None,
                 ref_offset: np.ndarray | None = None, n_perm: int = 1000, seed: int = 0,
                 original: nn.Module | None = None):
        if statistic not in STATISTICS:
            raise ValueError(f"statistic must be one of {STATISTICS}")
        if len(forget_strata) != len(forget) or len(ref_strata) != len(reference):
            raise ValueError("One stratum per example is required")
        occupied = np.isin(ref_strata, np.unique(forget_strata))
        mask = torch.from_numpy(occupied)
        self.forget, self.forget_strata = forget, np.asarray(forget_strata)
        self.reference = ArrayDataset(reference.x[mask], reference.y[mask],
                                      None if reference.ids is None else reference.ids[occupied])
        self.ref_strata = np.asarray(ref_strata)[occupied]
        self.forget_offset = np.zeros(len(forget)) if forget_offset is None \
            else np.asarray(forget_offset, np.float64)
        self.ref_offset = np.zeros(int(occupied.sum())) if ref_offset is None \
            else np.asarray(ref_offset, np.float64)[occupied]
        self.statistic, self.q, self.n_perm, self.seed = statistic, q, n_perm, seed
        self._anchor: float | None = None
        if original is not None:
            self._anchor = float(per_example_loss(original, self.reference).mean())
        self.check_cost = len(self.forget) + len(self.reference)  # examples scored per check

    def losses(self, model: nn.Module) -> tuple[np.ndarray, np.ndarray]:
        """Per-example losses of the forget set and the references under `model`."""
        return (per_example_loss(model, self.forget).numpy(),
                per_example_loss(model, self.reference).numpy())

    def gap_from_losses(self, loss_f: np.ndarray, loss_m: np.ndarray) -> GapResult:
        g, tau = stratified_gap(loss_f - self.forget_offset, loss_m - self.ref_offset,
                                self.forget_strata, self.ref_strata, self.statistic, self.q,
                                self.n_perm, self.seed)
        mean_ref = float(np.mean(loss_m))
        if self._anchor is None:
            self._anchor = mean_ref
        return GapResult(g, tau, mean_ref - self._anchor, len(loss_f), len(loss_m))

    def gap(self, model: nn.Module) -> GapResult:
        return self.gap_from_losses(*self.losses(model))
