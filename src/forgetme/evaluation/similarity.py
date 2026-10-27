"""Similarity to retraining (proposal section 6.5, "C Similarity"). Owner: Nourhane (N4).

Every metric compares two models on the same examples. For each cell it is computed
twice: unlearned vs retrained, and a second retrain vs the retrained model (the noise
floor, section 6.6). A method is "as close as retraining" on a metric when it is no
worse than that noise floor; `paired_excess` gives the bootstrap interval of the
difference, so "no worse" is a statement with a resolution, not a point comparison.

* prediction agreement: share of examples where both models predict the same class;
* Jensen-Shannon divergence of the softmax outputs, averaged over examples (bits, in [0, 1]);
* W1 and KS distances between the two models' per-example loss distributions on F, and
  W1 of log(1 + loss). W1 replaced KS as the primary metric (decision 0006): on 500 forget
  examples KS could not tell the original from a second retrain. Decision 0010 (proposed)
  moves it to W1 of log(1 + loss), because 10 of 500 examples carry over half of raw W1;
* relative parameter distance ||theta_a - theta_b|| / ||theta_b||: a diagnostic only for
  the CNN (seed noise and permutation symmetry make it meaningless as evidence).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch import nn


def ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic: max |F_a(x) - F_b(x)| over all x."""
    a, b = np.sort(np.asarray(a, dtype=np.float64)), np.sort(np.asarray(b, dtype=np.float64))
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / len(a)
    cdf_b = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.abs(cdf_a - cdf_b).max())


def wasserstein1(a: np.ndarray, b: np.ndarray) -> float:
    """1-Wasserstein distance between two samples: the area between their CDFs."""
    a, b = np.sort(np.asarray(a, dtype=np.float64)), np.sort(np.asarray(b, dtype=np.float64))
    grid = np.sort(np.concatenate([a, b]))
    widths = np.diff(grid)
    cdf_a = np.searchsorted(a, grid[:-1], side="right") / len(a)
    cdf_b = np.searchsorted(b, grid[:-1], side="right") / len(b)
    return float((np.abs(cdf_a - cdf_b) * widths).sum())


def wasserstein1_log1p(a: np.ndarray, b: np.ndarray) -> float:
    """W1 between the distributions of log(1 + loss): a few exploding losses cannot dominate
    it (decision 0010 proposes it as the primary metric)."""
    return wasserstein1(np.log1p(np.asarray(a, np.float64)), np.log1p(np.asarray(b, np.float64)))


PRIMARY = {"w1": wasserstein1, "w1_log1p": wasserstein1_log1p, "ks": ks_distance}


def prediction_agreement(logits_a: torch.Tensor, logits_b: torch.Tensor) -> float:
    """Share of examples on which the two models predict the same class."""
    return float((logits_a.argmax(1) == logits_b.argmax(1)).double().mean())


def js_per_example(logits_a: torch.Tensor, logits_b: torch.Tensor) -> np.ndarray:
    """Jensen-Shannon divergence between the two softmax outputs, per example, in bits."""
    log_p = torch.log_softmax(logits_a.double(), dim=1)
    log_q = torch.log_softmax(logits_b.double(), dim=1)
    log_m = torch.logsumexp(torch.stack([log_p, log_q]), dim=0) - np.log(2.0)
    kl_pm = (log_p.exp() * (log_p - log_m)).sum(1)  # exp(log p) = 0 makes 0 log 0 vanish
    kl_qm = (log_q.exp() * (log_q - log_m)).sum(1)
    js = 0.5 * (kl_pm + kl_qm) / np.log(2.0)
    return js.clamp(min=0.0, max=1.0).numpy()


def js_divergence(logits_a: torch.Tensor, logits_b: torch.Tensor) -> float:
    """Mean Jensen-Shannon divergence of the outputs (bits): 0 identical, 1 disjoint."""
    return float(js_per_example(logits_a, logits_b).mean())


def parameter_distance(model_a: nn.Module, model_b: nn.Module) -> float:
    """||theta_a - theta_b|| / ||theta_b||, over all parameters (diagnostic only)."""
    diff = sum(float((pa.detach().double() - pb.detach().double()).pow(2).sum())
               for pa, pb in zip(model_a.parameters(), model_b.parameters(), strict=True))
    norm = sum(float(pb.detach().double().pow(2).sum()) for pb in model_b.parameters())
    return float(np.sqrt(diff / norm)) if norm > 0 else float(np.sqrt(diff))


def paired_excess(metric: Callable[..., float], method_side: np.ndarray,
                  floor_side: np.ndarray, reference: np.ndarray, n_boot: int = 1000,
                  seed: int = 0) -> tuple[float, float, float]:
    """metric(method, ref) - metric(floor, ref), with a paired 95% bootstrap interval.

    The three arrays are per-example values on the SAME examples (losses for W1/KS,
    predicted classes for agreement); each bootstrap resamples examples once and applies
    the resample to all three. An interval reaching 0 or below means the method is not
    measurably further from retraining than a second retrain is.
    """
    a, f, r = (np.asarray(v) for v in (method_side, floor_side, reference))
    if not len(a) == len(f) == len(r):
        raise ValueError("Paired arrays must have the same length")
    point = metric(a, r) - metric(f, r)
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(a), len(a))
        stats[i] = metric(a[idx], r[idx]) - metric(f[idx], r[idx])
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def agreement_of_labels(a: np.ndarray, b: np.ndarray) -> float:
    """Prediction agreement from predicted class arrays (for `paired_excess`)."""
    return float((np.asarray(a) == np.asarray(b)).mean())
