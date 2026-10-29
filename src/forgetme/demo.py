"""Demo backend (proposal 12.1, milestone M5). Owner: both (first draft: Hiba).

The Streamlit page (`app/streamlit_app.py`) is a thin view over these functions, which are
tested on synthetic data. Everything comes from the model cache that the runner filled, so
the demo runs offline; the only computation is evaluation, plus an optional live
unlearning run.

* `load_case`: one deletion request (a config and a seed): the cached original, its
  retrained reference and every cached unlearned model, with the forget set, H_eval and
  the test set; models missing from the cache are listed, not fatal.
* `panel`: per model, forget and test accuracy, the loss-attack membership AUC (forget set
  vs H_eval), cost against retraining in passes, and seconds.
* `loss_histograms`: forget-set and never-seen (H_eval) losses, for step 4's histograms.
* `run_live`: one method at its transferred budget, timed, added to the case.

Proposal 12.1 step 3 runs SCRUB with MRS live; the live run here is the fixed budget for
now, and MRS (with the band and drift guard read from the E5 curves) is the next step.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from torch import nn

from forgetme.config import ExperimentConfig, load_config
from forgetme.data.datasets import ArrayDataset, normalization_stats, to_dataset
from forgetme.evaluation import mia
from forgetme.evaluation.cost import CostRecord
from forgetme.evaluation.utility import accuracy, per_example_loss
from forgetme.models import build_model
from forgetme.models.cache import ModelCache
from forgetme.reporting.mvp import LABEL
from forgetme.runner import (
    ITERATIVE,
    _spec,
    budget_for,
    load_data,
    make_forget_ids,
    unlearn,
    unlearn_spec,
)
from forgetme.unlearning.base import UnlearnRequest

REGENERATE = "python -m forgetme.reporting.build"  # step 6: one command, every figure


@dataclass
class Case:
    """One deletion request with its cached models."""

    cfg: ExperimentConfig
    seed: int
    forget_ids: np.ndarray
    data: dict[str, ArrayDataset]
    models: dict[str, nn.Module] = field(default_factory=dict)
    costs: dict[str, CostRecord] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)


def load_case(cfg: ExperimentConfig | str | Path, seed: int = 0) -> Case:
    """The cached models of one (config, seed); nothing is trained."""
    cfg = cfg if isinstance(cfg, ExperimentConfig) else load_config(cfg)
    raw, splits = load_data(cfg)
    mean, std = normalization_stats(raw.x_train[splits.h_cal])

    def ds(ids):
        return to_dataset(raw.x_train, raw.y_train, ids, mean, std)

    f_ids = make_forget_ids(cfg, raw, splits, seed)
    data = {"forget": ds(f_ids), "retain": ds(np.setdiff1d(splits.train, f_ids)),
            "h_eval": ds(splits.h_eval),
            "test": to_dataset(raw.x_test, raw.y_test, splits.test, mean, std)}
    case = Case(cfg, seed, f_ids, data)
    cache = ModelCache(Path(cfg.artifacts_dir) / "models")
    specs = {"original": _spec(cfg, splits, "original", seed),
             "retrain": _spec(cfg, splits, "retrain-oracle", seed, f_ids)}
    for m in cfg.methods:
        if m.name in ITERATIVE:
            specs[m.name] = unlearn_spec(cfg, splits, m.name, m.params, seed, f_ids)
    for name, spec in specs.items():
        key = cache.key(spec)
        if not cache.has(key):
            case.missing.append(name)
            continue
        model, meta = cache.load(key, build_model(cfg.model.arch))
        case.models[name] = model.eval()
        case.costs[name] = CostRecord(**meta["cost"])
    return case


def _label(name: str) -> str:
    base = name.removesuffix(" (live)")
    return LABEL.get(base, base) + (" (live)" if name.endswith(" (live)") else "")


def panel(case: Case) -> list[dict[str, Any]]:
    """Step 4: one row per model, the numbers shown side by side."""
    retrain_passes = case.costs["retrain"].passes if "retrain" in case.costs else None
    h_eval_loss = {n: per_example_loss(m, case.data["h_eval"]).numpy()
                   for n, m in case.models.items()}
    rows = []
    for name, model in case.models.items():
        forget_loss = per_example_loss(model, case.data["forget"]).numpy()
        cost = case.costs.get(name)
        rows.append({
            "model": _label(name),
            "forget_acc": accuracy(model, case.data["forget"]),
            "test_acc": accuracy(model, case.data["test"]),
            # loss attack: a lower loss looks more like a member (mia.attack_scores)
            "membership_auc": mia.auc(-forget_loss, -h_eval_loss[name]),
            "cost_vs_retrain": (cost.passes / retrain_passes
                                if cost and retrain_passes and name != "original" else None),
            "seconds": cost.seconds if cost else None})
    return rows


def loss_histograms(case: Case) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Step 4: (forget-set losses, never-seen H_eval losses) per model."""
    return {_label(n): (per_example_loss(m, case.data["forget"]).numpy(),
                        per_example_loss(m, case.data["h_eval"]).numpy())
            for n, m in case.models.items()}


def run_live(case: Case, method: str, checkpoint_dir: str | Path) -> tuple[nn.Module, float]:
    """Unlearn now with `method` at its transferred budget; returns the model and seconds."""
    if "original" not in case.models:
        raise ValueError("The original model is not cached: run the runner on this config")
    params = next(m.params for m in case.cfg.methods if m.name == method)
    req = UnlearnRequest(case.models["original"], case.data["forget"], case.data["retain"],
                         budget_for(case.cfg, params, len(case.data["retain"])), case.seed)
    start = time.perf_counter()
    res = unlearn(case.cfg, method, params, req, Path(checkpoint_dir))
    seconds = time.perf_counter() - start
    name = f"{method} (live)"
    case.models[name] = res.model.eval()
    case.costs[name] = res.cost
    return res.model, seconds


def history(cfg: ExperimentConfig) -> list[dict[str, Any]]:
    """Step 6: the experiment's recorded rows (method, seed, config hash, git commit)."""
    path = Path(cfg.results_dir) / f"{cfg.experiment}.jsonl"
    if not path.exists():
        return []
    keep = ("method", "seed", "config_hash", "git_commit", "code_version", "eval_version")
    return [{k: r.get(k) for k in keep}
            for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r]
