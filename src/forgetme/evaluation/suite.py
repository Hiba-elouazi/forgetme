"""Evaluation entry points (proposal section 8.1). Owner: Nourhane.

`evaluate` returns one flat dict of metrics per model (one result row):

* B utility: accuracy and mean loss on every split given, per-class test accuracy;
* A2 population attacks (N5): loss, top-1 confidence and entropy thresholds, AUC with a
  bootstrap interval and TPR at 1% FPR, for F vs H_eval and for a fixed retained sample
  vs H_eval; plus the tail share of decision 0005;
* C similarity (N4): agreement and JS divergence on F and on the test set, W1 and KS of
  the forget-set losses and the relative parameter distance, each against the retrained
  model AND, when a noise-floor retrain is given, for that second retrain against the
  same retrained model (`*_noise_floor`). Paired bootstrap intervals of the excess over
  the noise floor (`*_excess_lo/hi`) say whether a method is measurably further from
  retraining than retraining itself.

`evaluate_ensembles` (E4, N7) delegates to evaluation/ensemble.py.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from forgetme.data.datasets import ArrayDataset
from forgetme.evaluation import mia
from forgetme.evaluation import similarity as sim
from forgetme.evaluation.cost import CostRecord
from forgetme.evaluation.utility import logits as model_logits
from forgetme.seeding import derive_seed

# Bump when the metrics in a result row change, so the runner recomputes rows (models are
# cached separately and are NOT retrained). 2: N4 similarity with noise floor, N5 attacks;
# 3: W1 of log(1 + loss) (decision 0010).
EVAL_VERSION = 3
RETAIN_SAMPLE = 5000  # retained examples attacked against H_eval (5,000 examples)
N_CLASSES = 10


@dataclass
class ReferenceModels:
    retrained: list[nn.Module] = field(default_factory=list)  # [0] is the oracle
    noise_floor: nn.Module | None = None  # a second retrain with a fresh seed (6.6)
    _logits: dict = field(default_factory=dict, repr=False, compare=False)

    def logits(self, which: str, split: str, data: ArrayDataset) -> torch.Tensor:
        """Outputs of the oracle or the noise floor, computed once per split and reused."""
        key = (which, split, len(data))
        if key not in self._logits:
            model = self.retrained[0] if which == "oracle" else self.noise_floor
            self._logits[key] = model_logits(model, data)
        return self._logits[key]


def retain_sample_index(n_retain: int, n: int = RETAIN_SAMPLE) -> np.ndarray:
    """A fixed retained subset: the same examples for every method of a seed (paired)."""
    if n_retain <= n:
        return np.arange(n_retain)
    rng = np.random.default_rng(derive_seed("evaluate", "retain-sample", n_retain))
    return np.sort(rng.choice(n_retain, n, replace=False))


def _similarity(out: dict, prefix_suffix: str, z_a: torch.Tensor, z_ref: torch.Tensor,
                split: str, labels: torch.Tensor) -> None:
    out[f"agree_{split}_{prefix_suffix}"] = sim.prediction_agreement(z_a, z_ref)
    out[f"js_{split}_{prefix_suffix}"] = sim.js_divergence(z_a, z_ref)
    if split == "forget":
        la = F.cross_entropy(z_a.double(), labels, reduction="none").numpy()
        lr = F.cross_entropy(z_ref.double(), labels, reduction="none").numpy()
        out[f"w1_forget_{prefix_suffix}"] = sim.wasserstein1(la, lr)
        out[f"w1log_forget_{prefix_suffix}"] = sim.wasserstein1_log1p(la, lr)
        out[f"ks_forget_{prefix_suffix}"] = sim.ks_distance(la, lr)


def evaluate(model: nn.Module, data: Mapping[str, ArrayDataset],
             refs: ReferenceModels | None = None,
             cost: CostRecord | None = None, n_boot: int = 300) -> dict[str, float]:
    """Metrics for one model. `data` holds any of: retain, forget, h_eval, test."""
    out: dict = {}
    z = {name: model_logits(model, ds) for name, ds in data.items()}
    losses = {}
    for name, ds in data.items():
        out[f"acc_{name}"] = float((z[name].argmax(1) == ds.y).double().mean())
        losses[name] = F.cross_entropy(z[name].double(), ds.y, reduction="none").numpy()
        out[f"loss_{name}"] = float(losses[name].mean())
    if "test" in data:
        pred, y = z["test"].argmax(1), data["test"].y
        out["acc_test_by_class"] = [float((pred[y == c] == c).double().mean())
                                    if (y == c).any() else float("nan")
                                    for c in range(N_CLASSES)]

    # A2: population membership attacks against never-seen H_eval (N5)
    if "h_eval" in data:
        non = mia.attack_scores(z["h_eval"], data["h_eval"].y)
        populations = {}
        if "forget" in data:
            populations["forget"] = (z["forget"], data["forget"].y)
        if "retain" in data:
            idx = torch.from_numpy(retain_sample_index(len(data["retain"])))
            populations["retain"] = (z["retain"][idx], data["retain"].y[idx])
        for pop, (zp, yp) in populations.items():
            mem = mia.attack_scores(zp, yp)
            for att in mia.ATTACKS:
                s = mia.attack_summary(mem[att], non[att], n_boot=n_boot,
                                       seed=derive_seed("mia", att, pop))
                for k, v in s.items():
                    out[f"mia_{att}_{k}_{pop}"] = v
        if "forget" in data:  # names used by gate G1 and the MVP report
            out.update(mia_auc_forget=out["mia_loss_auc_forget"],
                       mia_auc_forget_lo=out["mia_loss_auc_lo_forget"],
                       mia_auc_forget_hi=out["mia_loss_auc_hi_forget"],
                       mia_tpr1_forget=out["mia_loss_tpr1_forget"],
                       tail_forget=mia.tail_share(losses["forget"], losses["h_eval"]))

    # C: similarity to retraining, and the retrain-vs-retrain noise floor (N4)
    if refs is not None and refs.retrained:
        oracle = refs.retrained[0]
        z_or = {s: refs.logits("oracle", s, data[s]) for s in ("forget", "test") if s in data}
        z_nf = {s: refs.logits("noise_floor", s, data[s]) for s in z_or} \
            if refs.noise_floor is not None else {}
        for s in z_or:
            _similarity(out, "vs_retrain", z[s], z_or[s], s, data[s].y)
            if z_nf:
                _similarity(out, "noise_floor", z_nf[s], z_or[s], s, data[s].y)
        out["param_dist_vs_retrain"] = sim.parameter_distance(model, oracle)
        if refs.noise_floor is not None:
            out["param_dist_noise_floor"] = sim.parameter_distance(refs.noise_floor, oracle)
        if "forget" in z_or and z_nf:
            y = data["forget"].y
            loss_m = F.cross_entropy(z["forget"].double(), y, reduction="none").numpy()
            loss_n = F.cross_entropy(z_nf["forget"].double(), y, reduction="none").numpy()
            loss_r = F.cross_entropy(z_or["forget"].double(), y, reduction="none").numpy()
            for name, metric, a, f, r in (
                    ("w1_forget", sim.wasserstein1, loss_m, loss_n, loss_r),
                    ("w1log_forget", sim.wasserstein1_log1p, loss_m, loss_n, loss_r),
                    ("agree_forget", lambda u, v: -sim.agreement_of_labels(u, v),
                     z["forget"].argmax(1).numpy(), z_nf["forget"].argmax(1).numpy(),
                     z_or["forget"].argmax(1).numpy())):
                point, lo, hi = sim.paired_excess(metric, a, f, r, n_boot=1000,
                                                  seed=derive_seed("excess", name))
                # agreement: excess = disagreement beyond the floor (higher is worse)
                out[f"{name}_excess"], out[f"{name}_excess_lo"] = point, lo
                out[f"{name}_excess_hi"] = hi

    if cost is not None:
        out.update(cost_passes=cost.passes, cost_flops=cost.flops, cost_seconds=cost.seconds,
                   cost_peak_rss_mb=cost.peak_rss_mb, cost_rss_start_mb=cost.rss_start_mb)
    return out


def evaluate_ensembles(unlearned: list[nn.Module], retrained: list[nn.Module],
                       points: Mapping[str, ArrayDataset]) -> pd.DataFrame:
    """Per-example KLoM-lite and likelihood-ratio accuracy for E4 (N7, evaluation/ensemble.py)."""
    from forgetme.evaluation.ensemble import evaluate_ensembles as run_ensembles

    return run_ensembles(unlearned, retrained, points)
