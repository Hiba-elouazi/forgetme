"""Evaluation entry points (proposal section 8.1). Owner: Nourhane.

Week 1: utility metrics and the loss-threshold membership AUC of forget vs H_eval.
Week 2-3: similarity to retraining with the noise floor (N4), more attacks (N5).
Week 5-6: ensemble tests for E4 (N7).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd
from torch import nn

from forgetme.data.datasets import ArrayDataset
from forgetme.evaluation import mia
from forgetme.evaluation.cost import CostRecord
from forgetme.evaluation.similarity import ks_distance, wasserstein1
from forgetme.evaluation.utility import accuracy, per_example_loss


@dataclass
class ReferenceModels:
    retrained: list[nn.Module] = field(default_factory=list)


def evaluate(model: nn.Module, data: Mapping[str, ArrayDataset],
             refs: ReferenceModels | None = None,
             cost: CostRecord | None = None) -> dict[str, float]:
    """Metrics for one model. `data` holds any of: retain, forget, h_eval, test."""
    out: dict[str, float] = {}
    losses = {}
    for name, ds in data.items():
        out[f"acc_{name}"] = accuracy(model, ds)
        losses[name] = per_example_loss(model, ds).numpy()
        out[f"loss_{name}"] = float(losses[name].mean())
    if "forget" in losses and "h_eval" in losses:
        a, lo, hi = mia.bootstrap_auc(-losses["forget"], -losses["h_eval"], n_boot=300)
        out.update(mia_auc_forget=a, mia_auc_forget_lo=lo, mia_auc_forget_hi=hi,
                   mia_tpr1_forget=mia.tpr_at_fpr(-losses["forget"], -losses["h_eval"]),
                   tail_forget=mia.tail_share(losses["forget"], losses["h_eval"]))
    if "forget" in losses and refs is not None and refs.retrained:
        ref_loss = per_example_loss(refs.retrained[0], data["forget"]).numpy()
        out["ks_forget_vs_retrain"] = ks_distance(losses["forget"], ref_loss)
        out["w1_forget_vs_retrain"] = wasserstein1(losses["forget"], ref_loss)
    if cost is not None:
        out.update(cost_passes=cost.passes, cost_flops=cost.flops, cost_seconds=cost.seconds,
                   cost_peak_rss_mb=cost.peak_rss_mb)
    return out


def evaluate_ensembles(unlearned: list[nn.Module], retrained: list[nn.Module],
                       points: Mapping[str, ArrayDataset]) -> pd.DataFrame:
    """Per-example KLoM-lite and likelihood-ratio accuracy for E4 (week 5-6, N7)."""
    raise NotImplementedError("Weeks 5-6 (N7)")
