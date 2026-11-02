"""Experiment runner. Owner: Nourhane (N3).

    python -m forgetme.runner configs/smoke.yaml

Expands the config over seeds and methods, reuses cached models, skips runs whose
result row already exists (so a killed run resumes), and appends one JSON row per run
to results/<experiment>.jsonl with the commit, config hash, seed and environment.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from forgetme.config import ExperimentConfig, ModelConfig, config_hash, load_config, stable_hash
from forgetme.data.datasets import (
    ArrayDataset,
    RawData,
    load_fashion_mnist,
    make_synthetic,
    normalization_stats,
    to_dataset,
)
from forgetme.data.difficulty import DifficultyScores, atypical_forget, cross_fit, half_split
from forgetme.data.forget_sets import dev_forget, random_forget, whole_class_forget
from forgetme.data.splits import Splits, load_splits, proportional_splits
from forgetme.evaluation.convex import convex_metrics
from forgetme.evaluation.cost import MEMORY_METHOD, CostRecord, environment
from forgetme.evaluation.suite import EVAL_VERSION, ReferenceModels, evaluate
from forgetme.evaluation.utility import per_example_loss
from forgetme.models import build_model
from forgetme.models.cache import ModelCache
from forgetme.models.train import init_and_train
from forgetme.seeding import derive_seed
from forgetme.unlearning.base import Budget, UnlearnRequest, UnlearnResult
from forgetme.unlearning.finetune import FineTune
from forgetme.unlearning.neggrad import NegGradPlus
from forgetme.unlearning.newton_lr import NewtonRemoval
from forgetme.unlearning.retrain import Retrain
from forgetme.unlearning.scrub import Scrub
from forgetme.unlearning.ssd import SSD

if TYPE_CHECKING:
    from forgetme.calibrate.controller import StopMonitor

CODE_VERSION = "0.2.0"  # bump when a change invalidates cached models (0.2.0: synthetic data, exact logreg)


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                               text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def load_data(cfg: ExperimentConfig) -> tuple[RawData, Splits]:
    if cfg.dataset == "synthetic":
        s = cfg.synthetic
        raw = make_synthetic(s.n_train, s.n_test, s.seed)
        return raw, proportional_splits(s.n_train, s.n_test, seed=s.seed)
    if cfg.dataset == "fashion_mnist":
        if not cfg.splits:
            raise ValueError("fashion_mnist needs a frozen splits file")
        return load_fashion_mnist(cfg.data_root), load_splits(cfg.splits)
    raise ValueError(f"Unknown dataset: {cfg.dataset}")


def make_forget_ids(cfg: ExperimentConfig, raw: RawData, splits: Splits, seed: int) -> np.ndarray:
    f = cfg.forget
    dev = dev_forget(splits.train)
    if f.type == "random":
        return random_forget(splits.train, f.fraction, seed, exclude=dev)
    if f.type == "dev":
        return dev
    if f.type == "whole_class":
        return whole_class_forget(splits.train, raw.y_train, int(f.cls or 0))
    if f.type == "atypical":  # each seed draws from its own difficulty scores (6.3)
        scores = difficulty_scores(cfg, raw, splits, seed)
        return atypical_forget(splits.train, raw.y_train, scores, f.fraction, seed, exclude=dev)
    raise NotImplementedError(f"Forget type {f.type!r} is not implemented yet")


def difficulty_scores(cfg: ExperimentConfig, raw: RawData, splits: Splits, seed: int,
                      cache: ModelCache | None = None) -> DifficultyScores:
    """Cross-fitted difficulty scores for one seed (N6), cached under artifacts/difficulty/.

    Trains (or loads) one model on each half of D_train with the experiment's model
    config, then scores every example of D_train, H_cal and H_eval with the model that
    did not see it (data/difficulty.py). Cost: two half-size trainings per seed.
    """
    cache = cache or ModelCache(Path(cfg.artifacts_dir) / "models")
    path = Path(cfg.artifacts_dir) / "difficulty" / (
        cache.key(_spec(cfg, splits, "difficulty-scores", seed)) + ".npz")
    if path.exists():
        return DifficultyScores.from_npz(path)
    mean, std = normalization_stats(raw.x_train[splits.h_cal])
    half_a, half_b = half_split(splits.train, seed)
    ids = np.union1d(np.union1d(splits.train, splits.h_cal), splits.h_eval)
    everything = to_dataset(raw.x_train, raw.y_train, ids, mean, std)
    losses = []
    for name, half in (("a", half_a), ("b", half_b)):
        data = to_dataset(raw.x_train, raw.y_train, half, mean, std)
        train_seed = derive_seed(seed, "difficulty", name)

        def train_half(data=data, train_seed=train_seed):
            r = init_and_train(cfg.model.arch, data, cfg.model, train_seed, cfg.threads)
            return r.model, r.cost

        model, _ = _train_or_load(cache, _spec(cfg, splits, f"difficulty-{name}", seed),
                                  cfg.model, train_half)
        losses.append(per_example_loss(model, everything).numpy())
    scores = cross_fit(ids, raw.y_train[ids], losses[0], losses[1], half_a, half_b)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    scores.to_npz(tmp)
    tmp.replace(path)  # atomic: a killed run never leaves a half-written file
    return scores


def _spec(cfg: ExperimentConfig, splits: Splits, role: str, seed: int,
          forget_ids: np.ndarray | None = None) -> dict[str, Any]:
    spec = {"role": role, "dataset": cfg.dataset, "synthetic": vars(cfg.synthetic),
            "model": vars(cfg.model), "seed": seed, "splits": splits.sha256(),
            "code": CODE_VERSION}
    if forget_ids is not None:
        spec["forget"] = stable_hash(forget_ids.tolist())
    if role.startswith("unlearn-"):  # issue #7: costs cached with the old memory reading
        spec["memory"] = MEMORY_METHOD  # are re-run, not reused (trained models stay cached)
    if role.startswith(("unlearn-", "trajectory-")):
        spec.update(method_version(role.split("-", 1)[1]))
    return spec


def unlearn_spec(cfg: ExperimentConfig, splits: Splits, name: str, params: dict[str, Any],
                 seed: int, forget_ids: np.ndarray) -> dict[str, Any]:
    """Cache spec of one unlearned model; shared with the demo, which loads these models."""
    return {**_spec(cfg, splits, f"unlearn-{name}", seed, forget_ids), "params": params,
            "timing_repeats": cfg.timing_repeats,
            "threads": cfg.threads}  # cached seconds are only valid at that count


def _train_or_load(cache: ModelCache, spec: dict[str, Any], model_cfg: ModelConfig,
                   train_fn) -> tuple[Any, CostRecord]:
    key = cache.key(spec)
    if cache.has(key):
        model, meta = cache.load(key, build_model(model_cfg.arch))
        cost = CostRecord(**{k: v for k, v in meta["cost"].items()})
        return model, cost
    model, cost = train_fn()
    cache.save(key, model, {"spec": spec, "cost": cost.to_dict()})
    return model, cost


ITERATIVE = {"finetune": FineTune, "neggrad_plus": NegGradPlus, "scrub": Scrub}


def method_version(name: str) -> dict[str, int]:
    """{"method_version": v} for a method fixed after its first results (SCRUB, 0013): its
    cached models, trajectories and result rows are recomputed. Version 1 is left out, so
    every other cache key and row id stays valid."""
    method = ITERATIVE.get(name)
    return {"method_version": method.version} if method and method.version > 1 else {}


def budget_for(cfg: ExperimentConfig, params: dict[str, Any], n_retain: int) -> Budget:
    """`steps`, or `epochs` over the retained set (one step = one retained batch)."""
    bs = int(params.get("batch_size", cfg.model.batch_size))
    if "steps" in params:
        steps = int(params["steps"])
    else:
        steps = max(1, round(float(params.get("epochs", 1)) * math.ceil(n_retain / bs)))
    check_every = cfg.monitor.check_every if cfg.monitor else int(params.get("check_every", 50))
    return Budget(max_steps=steps, check_every=check_every)


def unlearn(cfg: ExperimentConfig, name: str, params: dict[str, Any], req: UnlearnRequest,
            checkpoint_dir: Path, newton: NewtonRemoval | None = None,
            monitor: StopMonitor | None = None) -> UnlearnResult:
    if name in ITERATIVE:
        kwargs = {k: v for k, v in params.items()
                  if k not in ("epochs", "steps", "check_every", "seeds")}
        kwargs.setdefault("batch_size", cfg.model.batch_size)
        method = ITERATIVE[name](threads=cfg.threads, checkpoint_dir=checkpoint_dir, **kwargs)
        return method.unlearn(req, monitor)  # monitor: MRS live (demo), else None
    if name == "newton":
        if cfg.model.arch != "logreg" or newton is None:
            raise ValueError("newton needs model.arch: logreg")
        return newton.unlearn(req)
    if name == "ssd":  # one shot, no checkpoints (stretch, proposal 9.2)
        kwargs = {k: v for k, v in params.items() if k != "seeds"}
        kwargs.setdefault("batch_size", cfg.model.batch_size)
        return SSD(threads=cfg.threads, **kwargs).unlearn(req)
    raise NotImplementedError(f"Method {name!r} arrives in week 5 or later")


def log(message: str) -> None:
    """Timestamped progress line; with line-buffered stdout it reaches a nohup log at once."""
    print(f"{time.strftime('%H:%M:%S')}  {message}", flush=True)


def _done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["run_id"] for line in path.read_text(encoding="utf-8").splitlines() if line}


def run(cfg: ExperimentConfig) -> Path:
    raw, splits = load_data(cfg)
    mean, std = normalization_stats(raw.x_train[splits.h_cal])  # H_cal only
    results = Path(cfg.results_dir) / f"{cfg.experiment}.jsonl"
    results.parent.mkdir(parents=True, exist_ok=True)
    done = _done_ids(results)
    cache = ModelCache(Path(cfg.artifacts_dir) / "models")
    chash, commit, env = config_hash(cfg), git_commit(), environment()

    def ds(ids: np.ndarray) -> ArrayDataset:
        return to_dataset(raw.x_train, raw.y_train, ids, mean, std)

    for seed in cfg.seeds:
        forget_ids = make_forget_ids(cfg, raw, splits, seed)
        retain_ids = np.setdiff1d(splits.train, forget_ids)
        train_ds, retain_ds, forget_ds = ds(splits.train), ds(retain_ids), ds(forget_ids)
        eval_data = {"retain": retain_ds, "forget": forget_ds, "h_eval": ds(splits.h_eval),
                     "test": to_dataset(raw.x_test, raw.y_test, splits.test, mean, std)}

        def train_original(seed=seed, train_ds=train_ds):
            log(f"train original seed={seed} ({cfg.model.epochs} epochs)")
            r = init_and_train(cfg.model.arch, train_ds, cfg.model, seed, cfg.threads)
            return r.model, r.cost

        original, original_cost = _train_or_load(
            cache, _spec(cfg, splits, "original", seed), cfg.model, train_original)
        newton: NewtonRemoval | None = None

        def retrained(variant: str = "oracle", seed=seed, retain_ds=retain_ds,
                      forget_ids=forget_ids) -> tuple[Any, CostRecord]:
            oracle = Retrain(cfg.model, cfg.threads, variant)

            def train_retrain():
                log(f"train retrain-{variant} seed={seed} ({cfg.model.epochs} epochs)")
                r = init_and_train(cfg.model.arch, retain_ds, cfg.model,
                                   oracle.seed_for(seed), cfg.threads)
                return r.model, r.cost

            return _train_or_load(
                cache, _spec(cfg, splits, f"retrain-{variant}", seed, forget_ids),
                cfg.model, train_retrain)

        memo: dict[str, tuple[Any, CostRecord]] = {}

        def ref(variant: str = "oracle", memo=memo, retrained=retrained):
            if variant not in memo:
                memo[variant] = retrained(variant)
            return memo[variant][0]

        with_floor = any(m.name == "retrain_noise_floor" for m in cfg.methods)
        seed_refs: list[ReferenceModels] = []

        def refs(seed_refs=seed_refs, ref=ref, with_floor=with_floor) -> ReferenceModels:
            """One ReferenceModels per seed, so their outputs are computed only once."""
            if not seed_refs:
                seed_refs.append(ReferenceModels(
                    [ref()], noise_floor=ref("noise-floor") if with_floor else None))
            return seed_refs[0]

        for method in cfg.methods:
            if "seeds" in method.params and seed not in method.params["seeds"]:
                continue  # e.g. a noise-floor retrain on seed 0 only (6.6)
            # code and metric versions are part of the id: after a fix, rows are recomputed
            # instead of silently kept (models stay cached unless CODE_VERSION changes)
            run_id = stable_hash({"config": chash, "seed": seed, "method": method.name,
                                  "params": method.params, "code": CODE_VERSION,
                                  "eval": EVAL_VERSION, **method_version(method.name)})
            if run_id in done:
                log(f"skip  {method.name:<10} seed={seed} (already in {results})")
                continue
            extra: dict[str, Any] = {}
            if method.name == "original":
                model, cost = original, original_cost
            elif method.name in ("retrain", "retrain_noise_floor"):
                variant = "oracle" if method.name == "retrain" else "noise-floor"
                model, cost = retrained(variant)
            else:
                # unlearned models are cached like trained ones, so adding a metric later
                # re-evaluates them instead of re-running (and re-timing) the unlearning
                spec = unlearn_spec(cfg, splits, method.name, method.params, seed, forget_ids)
                key = cache.key(spec)
                if cache.has(key):
                    log(f"load  {method.name:<10} seed={seed} (cached unlearned model)")
                    model, meta = cache.load(key, build_model(cfg.model.arch))
                    cost, extra = CostRecord(**meta["cost"]), dict(meta["extra"])
                else:
                    log(f"start {method.name:<10} seed={seed} x{max(1, cfg.timing_repeats)}")
                    if method.name == "newton" and newton is None:
                        newton = NewtonRemoval(l2=cfg.model.l2)
                        newton.precompute(original, train_ds.x)  # once per original model
                    req = UnlearnRequest(original, forget_ds, retain_ds,
                                         budget_for(cfg, method.params, len(retain_ds)), seed)
                    seconds = []
                    for _ in range(max(1, cfg.timing_repeats)):  # deterministic: same model
                        res = unlearn(cfg, method.name, method.params, req,
                                      # named after the model's cache key, not the row's id:
                                      # a metric-version bump must not orphan checkpoints
                                      Path(cfg.artifacts_dir) / "checkpoints" / key, newton)
                        seconds.append(res.cost.seconds)
                    model, cost = res.model, res.cost
                    cost.seconds = float(np.median(seconds))
                    extra = {"stopped_by": res.stopped_by, "n_checkpoints": len(res.checkpoints),
                             "max_steps": req.budget.max_steps, "seconds_all": seconds,
                             "checkpoint_dir": str(Path(cfg.artifacts_dir) / "checkpoints" / key)}
                    if method.name == "newton":
                        extra["cost_precompute_flops"] = newton.precompute_cost.flops
                        extra["cost_precompute_seconds"] = newton.precompute_cost.seconds
                    cache.save(key, model, {"spec": spec, "cost": cost.to_dict(), "extra": extra})

            if cfg.model.arch == "logreg":
                extra.update(convex_metrics(model, ref(), original, retain_ds, cfg.model.l2))
            row = {"run_id": run_id, "code_version": CODE_VERSION, "eval_version": EVAL_VERSION,
                   "experiment": cfg.experiment, "method": method.name,
                   "params": method.params, "seed": seed, "config_hash": chash,
                   "git_commit": commit, "splits": splits.version, "n_forget": len(forget_ids),
                   "normalization": {"mean": mean, "std": std}, "env": env, **extra,
                   **evaluate(model, eval_data, cost=cost, refs=refs())}
            with results.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            log(f"done  {method.name:<10} seed={seed} acc_test={row['acc_test']:.3f} "
                  f"acc_forget={row['acc_forget']:.3f} "
                  f"mia_auc_forget={row['mia_auc_forget']:.3f}")
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)  # progress shows up in nohup logs
    print(f"results -> {run(load_config(args.config))}")


if __name__ == "__main__":
    main()
