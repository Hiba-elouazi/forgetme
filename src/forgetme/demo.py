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
* `preflight` (`python -m forgetme.demo configs/e1_mvp.yaml,configs/e5_random.yaml ...`):
  checks offline that every model, curve and difficulty score the demo needs is cached,
  since 12.1 passes only if the demo runs twice without network or errors.
* `run_live_mrs`: step 3, a method stopped online by MRS (primary variant: class x
  difficulty strata, AUC; decision 0007) with the band epsilon and the drift guard delta_M
  that E5 used for the same condition, seed and method, read from E5's curves. Nothing is
  re-calibrated, so the live stop can be checked against E5's offline replay of the same
  rule (`LiveMRS.e5_stop`); they can differ by a check where the gap sits on the band's
  edge, since E5 scores losses from float64 logits.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from torch import nn

from forgetme.calibrate.controller import Action, Check, Decision, MRSController, Rules, decide
from forgetme.calibrate.indicator import MatchedReferenceIndicator
from forgetme.config import ExperimentConfig, load_config
from forgetme.data.datasets import ArrayDataset, normalization_stats, to_dataset
from forgetme.evaluation import mia
from forgetme.evaluation.cost import CostRecord
from forgetme.evaluation.utility import accuracy, per_example_loss
from forgetme.models import build_model
from forgetme.models.cache import ModelCache
from forgetme.reporting import store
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
from forgetme.stopping import VARIANTS, _probe, condition_strata, e5_methods
from forgetme.unlearning.base import UnlearnRequest

REGENERATE = "python -m forgetme.reporting.build"  # step 6: one command, every figure
PRIMARY_VARIANT = "mrs_classdiff_auc"  # decision 0007


@dataclass
class Case:
    """One deletion request with its cached models."""

    cfg: ExperimentConfig
    seed: int
    forget_ids: np.ndarray
    data: dict[str, ArrayDataset]
    raw: Any = None  # the dataset and its splits, for the live MRS run
    splits: Any = None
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
    case = Case(cfg, seed, f_ids, data, raw, splits)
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
    base, _, tag = name.partition(" (")
    return LABEL.get(base, base) + (f" ({tag}" if tag else "")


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


@dataclass
class LiveMRS:
    """What the live MRS run decided, next to what E5's replay of the same rule decided."""

    method: str
    variant: str
    stopped_at: int  # step of the model it ends at (the rewind target after a rewind)
    reason: str  # "in band", "overshoot", "guard: ...", or "budget" (the hard cap)
    e5_stop: int | None  # E5's offline replay on the same condition, seed and method
    epsilon: float
    delta_m: float
    checks: list[Check]
    seconds: float


def e5_curves(e5: ExperimentConfig) -> list[dict[str, Any]]:
    """E5's per-check curves: the local run's file if there is one, else the store."""
    path = Path(e5.results_dir) / f"{e5.experiment}_curves.jsonl"
    if path.exists():
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]
    return store.read(e5.results_dir, f"{e5.experiment}_curves")


def _difficulty_cached(cfg: ExperimentConfig, splits, seed: int) -> bool:
    """Whether runner.difficulty_scores would load rather than train (same path)."""
    if cfg.dataset != "fashion_mnist":
        return True  # synthetic data: class strata only
    cache = ModelCache(Path(cfg.artifacts_dir) / "models")
    key = cache.key(_spec(cfg, splits, "difficulty-scores", seed))
    return (Path(cfg.artifacts_dir) / "difficulty" / f"{key}.npz").exists()


def _curves_row(e5: ExperimentConfig, seed: int, method: str) -> dict[str, Any] | None:
    return next((r for r in e5_curves(e5) if r["seed"] == seed and r["method"] == method),
                None)


def mrs_problems(case: Case, e5: ExperimentConfig, method: str) -> list[str]:
    """Why `run_live_mrs` cannot run this case offline ([] if it can); trains nothing."""
    raw, splits, seed = case.raw, case.splits, case.seed
    if "original" not in case.models:
        return ["The original model is not cached: run the runner on this config"]
    if (_spec(e5, splits, "original", seed) != _spec(case.cfg, splits, "original", seed)
            or not np.array_equal(make_forget_ids(e5, raw, splits, seed), case.forget_ids)):
        return [f"{e5.experiment} is not this case's condition (model or forget set)"]
    out = []
    if _curves_row(e5, seed, method) is None:
        out.append(f"No E5 curves for {method}, seed {seed}: "
                   f"run python -m forgetme.stopping on the {e5.experiment} config")
    if not _difficulty_cached(e5, splits, seed):
        out.append(f"Difficulty scores are not cached for seed {seed}: run E5 first")
    return out


def run_live_mrs(case: Case, method: str, checkpoint_dir: str | Path,
                 e5: ExperimentConfig | str | Path,
                 variant: str = PRIMARY_VARIANT,
                 on_check: Callable[[Check, Decision], None] | None = None) -> LiveMRS:
    """Unlearn now with `method` up to E5's cap, stopped online by MRS (step 3).

    `e5` is the E5 config of the case's condition (e.g. configs/e5_random.yaml for E1):
    its cap, check interval and patience are used, and its curves give epsilon and
    delta_M. Nothing is trained or calibrated here. `on_check(check, decision)` is called
    after every check, while the run goes on, so the page can draw it as it happens.
    """
    e5 = e5 if isinstance(e5, ExperimentConfig) else load_config(e5)
    problems = mrs_problems(case, e5, method)
    if problems:
        raise ValueError(problems[0])
    raw, splits, seed = case.raw, case.splits, case.seed
    row = _curves_row(e5, seed, method)
    statistic, by_difficulty = next((s, d) for n, s, d in VARIANTS if n == variant)
    params = next(m.params for m, _ in e5_methods(e5) if m.name == method)
    s_f, s_m = condition_strata(e5, raw, splits, seed, case.forget_ids)[by_difficulty]

    mean, std = normalization_stats(raw.x_train[splits.h_cal])
    retain_ids = np.setdiff1d(splits.train, case.forget_ids)
    probe = _probe(lambda ids: to_dataset(raw.x_train, raw.y_train, ids, mean, std),
                   retain_ids, seed)
    original = case.models["original"]
    patience = e5.monitor.patience if e5.monitor else 2
    rules = Rules(epsilon=row[variant]["epsilon"], patience=patience,
                  delta_m=row[variant]["delta_m"], max_utility_drop=0.01,
                  original_probe_acc=accuracy(original, probe), guard_patience=patience)
    indicator = MatchedReferenceIndicator(
        case.data["forget"], to_dataset(raw.x_train, raw.y_train, splits.h_cal, mean, std),
        s_f, s_m, original=original, statistic=statistic)
    monitor = MRSController(indicator, rules, probe)
    if on_check is not None:  # report each check as it is taken; the decision is unchanged
        update = monitor.update

        def reporting_update(model: nn.Module, step: int) -> Decision:
            decision = update(model, step)
            on_check(monitor.history[-1], decision)
            return decision

        monitor.update = reporting_update
    req = UnlearnRequest(original, case.data["forget"], case.data["retain"],
                         budget_for(e5, params, len(case.data["retain"])), seed)
    start = time.perf_counter()
    res = unlearn(e5, method, params, req, Path(checkpoint_dir), monitor=monitor)
    seconds = time.perf_counter() - start

    checks = monitor.history
    last = decide(checks, rules) if checks else None
    if res.stopped_by == "budget" or last is None:
        stopped_at, reason = req.budget.max_steps, "budget"
    elif last.action is Action.REWIND:
        stopped_at, reason = checks[int(last.rewind_to)].step, last.reason
    else:
        stopped_at, reason = checks[-1].step, last.reason
    name = f"{method} (MRS live)"
    case.models[name] = res.model.eval()
    case.costs[name] = res.cost
    return LiveMRS(method, variant, stopped_at, reason, row["stops"].get(variant),
                   rules.epsilon, rules.delta_m, checks, seconds)


def history(cfg: ExperimentConfig) -> list[dict[str, Any]]:
    """Step 6: the experiment's recorded rows (method, seed, config hash, git commit)."""
    path = Path(cfg.results_dir) / f"{cfg.experiment}.jsonl"
    if not path.exists():
        return []
    keep = ("method", "seed", "config_hash", "git_commit", "code_version", "eval_version")
    return [{k: r.get(k) for k in keep}
            for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r]


def preflight(cases: list[tuple[ExperimentConfig | str, ExperimentConfig | str | None]],
              seeds: list[int], live: str = "scrub") -> list[str]:
    """Everything the demo needs, checked offline: one line per problem ([] = ready).

    `cases` are (runner config, E5 config of the same condition or None); for each seed,
    every model of the runner config must be cached, and with an E5 config, the `live`
    method's MRS run must be able to start (curves, difficulty scores, same condition).
    """
    problems = []
    for config, e5 in cases:
        e5 = e5 if e5 is None or isinstance(e5, ExperimentConfig) else load_config(e5)
        for seed in seeds:
            case = load_case(config, seed)
            where = f"{case.cfg.experiment} seed {seed}"
            problems += [f"{where}: {name} not in the model cache" for name in case.missing]
            if e5 is not None:
                problems += [f"{where}: {p}" for p in mrs_problems(case, e5, live)]
    return problems


def main(argv: list[str] | None = None) -> None:
    import argparse

    p = argparse.ArgumentParser(
        description="Check offline that the demo's cached models and E5 curves are in "
                    "place (proposal 12.1: it must run twice without network or errors).")
    p.add_argument("cases", nargs="+", metavar="CONFIG[,E5_CONFIG]",
                   help="a runner config, and the E5 config of the same condition")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--live", default="scrub", help="method run live with MRS (step 3)")
    args = p.parse_args(argv)
    cases = [(c.split(",", 1)[0], c.split(",", 1)[1] if "," in c else None)
             for c in args.cases]  # a comma, since Windows paths contain colons
    problems = preflight(cases, args.seeds, args.live)
    for line in problems:
        print(f"missing  {line}")
    if problems:
        raise SystemExit(f"{len(problems)} problem(s): the demo would not run offline")
    print("ready: every model, curve and difficulty score the demo needs is cached")


if __name__ == "__main__":
    main()
