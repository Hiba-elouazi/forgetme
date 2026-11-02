"""Dev-condition tuning (proposal section 6.4). Owner: Hiba (H2, H5).

    python -m forgetme.tune configs/dev.yaml

Each method entry may list values (`lr: [0.01, 0.03]`); every combination is one run
to the budget cap, checkpointed every `check_every` steps, and EVERY checkpoint is
scored, so the run also tunes the stopping budget; a one-shot method (SSD) gives one row
per setting, at step 0. Selection: the smallest primary
metric (`primary_metric`, W1 by default; decision 0006) between the forget-set losses
of the unlearned and the retrained dev model, subject to at most `max_retain_drop` (1 point) of accuracy lost on a
fixed retained probe. The retrained oracle is allowed here and only here; H_eval and the
test set are never read. A second retrain with a fresh seed gives the noise floor: the KS
distance between two retrained models, i.e. how close "as close as retraining" is. Learning rates are frozen afterwards; later arms vary only the
stopping point, with a hard cap of twice the selected budget.

Rows go to results/dev_tuning.jsonl (one per checkpoint, resumable) and keep the
per-example forget losses, so another metric can be applied later without rerunning: a
primary metric the rows do not store (w1_log1p, decision 0010) is computed from them at
selection time. The winners go to results/summary/dev_tuning.csv;
`python -m forgetme.evaluation.rescore_tuning` compares the winners under two metrics.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

from forgetme.calibrate.controller import drop_exceeds
from forgetme.config import ExperimentConfig, load_config, stable_hash
from forgetme.data.datasets import normalization_stats, to_dataset
from forgetme.evaluation.similarity import PRIMARY, ks_distance, wasserstein1
from forgetme.evaluation.utility import accuracy, per_example_loss
from forgetme.models import build_model
from forgetme.models.cache import ModelCache
from forgetme.models.train import init_and_train
from forgetme.runner import (
    ITERATIVE,
    _spec,
    _train_or_load,
    budget_for,
    load_data,
    make_forget_ids,
    unlearn,
)
from forgetme.seeding import derive_seed
from forgetme.unlearning.base import UnlearnRequest
from forgetme.unlearning.iterative import load_checkpoint
from forgetme.unlearning.retrain import Retrain

PROBE_SIZE = 5000
MAX_RETAIN_DROP = 0.01


def expand(params: dict[str, Any]) -> list[dict[str, Any]]:
    """{'lr': [1, 2], 'beta': 0.9} -> [{'lr': 1, 'beta': 0.9}, {'lr': 2, 'beta': 0.9}]."""
    keys = list(params)
    values = [v if isinstance(v, list) else [v] for v in params.values()]
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*values)]


def select(rows: list[dict[str, Any]], orig_probe_acc: float, metric: str = "w1",
           max_drop: float = MAX_RETAIN_DROP) -> dict[str, Any] | None:
    ok = [r for r in rows if not drop_exceeds(orig_probe_acc, r["probe_acc"], max_drop)]
    return min(ok, key=lambda r: (r[metric], r["step"])) if ok else None


def tuning_run_id(cfg: ExperimentConfig, method: str, params: dict[str, Any], seed: int,
                  forget_ids: np.ndarray) -> str:
    """Id of one tuning run (one setting, every checkpoint). A method's version is part of
    it from version 2 on (decision 0013), so rows of a fixed bug are never selected."""
    version = ITERATIVE[method].version if method in ITERATIVE else 1
    return stable_hash({"method": method, "params": params, "seed": seed,
                        "forget": stable_hash(forget_ids.tolist()), "model": vars(cfg.model),
                        # version 1 left out, so rows recorded before it stay valid
                        **({"version": version} if version > 1 else {})})


def run(cfg: ExperimentConfig) -> Path:
    if cfg.forget.type != "dev":
        raise ValueError("Tuning runs on the dev condition only (forget.type: dev)")
    if cfg.primary_metric not in PRIMARY:  # checked before hours of training, not after
        raise ValueError(f"primary_metric must be one of {sorted(PRIMARY)}")
    metric = PRIMARY[cfg.primary_metric]
    seed = cfg.seeds[0]
    raw, splits = load_data(cfg)
    mean, std = normalization_stats(raw.x_train[splits.h_cal])
    cache = ModelCache(Path(cfg.artifacts_dir) / "models")

    def ds(ids):
        return to_dataset(raw.x_train, raw.y_train, ids, mean, std)

    forget_ids = make_forget_ids(cfg, raw, splits, seed)
    retain_ids = np.setdiff1d(splits.train, forget_ids)
    forget, retain = ds(forget_ids), ds(retain_ids)
    rng = np.random.default_rng(derive_seed("tune", "probe"))
    probe = ds(np.sort(rng.choice(retain_ids, min(PROBE_SIZE, len(retain_ids)), replace=False)))

    def train(data, s):
        def fn():
            r = init_and_train(cfg.model.arch, data, cfg.model, s, cfg.threads)
            return r.model, r.cost
        return fn

    original, _ = _train_or_load(cache, _spec(cfg, splits, "original", seed), cfg.model,
                                 train(ds(splits.train), seed))
    oracle = Retrain(cfg.model, cfg.threads)
    retrained, _ = _train_or_load(cache, _spec(cfg, splits, "retrain-oracle", seed, forget_ids),
                                  cfg.model, train(retain, oracle.seed_for(seed)))
    noise = Retrain(cfg.model, cfg.threads, "noise-floor")
    second, _ = _train_or_load(cache, _spec(cfg, splits, "retrain-noise-floor", seed, forget_ids),
                               cfg.model, train(retain, noise.seed_for(seed)))
    ref_loss = per_example_loss(retrained, forget).numpy()
    orig_probe = accuracy(original, probe)
    orig_loss = per_example_loss(original, forget).numpy()
    second_loss = per_example_loss(second, forget).numpy()
    baseline = {"original_ks": ks_distance(orig_loss, ref_loss),
                "original_w1": wasserstein1(orig_loss, ref_loss),
                "noise_floor_ks": ks_distance(second_loss, ref_loss),
                "noise_floor_w1": wasserstein1(second_loss, ref_loss),
                "original_probe_acc": orig_probe,
                "retrained_probe_acc": accuracy(retrained, probe),
                "original_forget_acc": accuracy(original, forget),
                "retrained_forget_acc": accuracy(retrained, forget),
                "noise_floor_forget_acc": accuracy(second, forget)}
    extra = [] if cfg.primary_metric in ("w1", "ks") else [cfg.primary_metric]
    for m in extra:  # e.g. w1_log1p (decision 0010), next to its own scale
        baseline[f"original_{m}"] = metric(orig_loss, ref_loss)
        baseline[f"noise_floor_{m}"] = metric(second_loss, ref_loss)
    print("baseline " + json.dumps({k: round(v, 4) for k, v in baseline.items()}))

    out = Path(cfg.results_dir) / f"{cfg.experiment}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["run_id"] for line in out.read_text(encoding="utf-8").splitlines()} \
        if out.exists() else set()
    rows_by_method: dict[str, list[dict[str, Any]]] = {}
    for method in cfg.methods:
        ids = set()
        for params in expand(method.params):
            run_id = tuning_run_id(cfg, method.name, params, seed, forget_ids)
            ids.add(run_id)
            if run_id not in done:
                req = UnlearnRequest(original, forget, retain,
                                     budget_for(cfg, params, len(retain)), seed)
                folder = Path(cfg.artifacts_dir) / "tuning" / run_id
                res = unlearn(cfg, method.name, params, req, folder)
                model = build_model(cfg.model.arch)
                # a one-shot method (SSD) has no checkpoints: its result is one row, step 0
                scored = res.checkpoints or [None]
                with out.open("a", encoding="utf-8") as f:
                    for i, path in enumerate(scored):
                        if path is None:
                            model, blob = res.model, {"step": 0, "passes": res.cost.passes}
                        else:
                            blob = load_checkpoint(path, model)
                        model.eval()
                        loss = per_example_loss(model, forget).numpy()
                        row = {"run_id": run_id, "method": method.name, "params": params,
                               "check": i, "step": blob["step"], "passes": blob["passes"],
                               "ks": ks_distance(loss, ref_loss),
                               "w1": wasserstein1(loss, ref_loss),
                               "forget_acc": accuracy(model, forget),
                               "forget_loss": float(loss.mean()),
                               "probe_acc": accuracy(model, probe),
                               "forget_losses": [round(float(v), 6) for v in loss]}
                        f.write(json.dumps(row) + "\n")
                shutil.rmtree(folder, ignore_errors=True)  # metrics kept, weights not needed
                print(f"tuned {method.name:<13} {json.dumps(params)}")
        # only this grid at this method version: rows of a fixed bug never win the selection
        rows = [r for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())
                if r["run_id"] in ids]
        rows_by_method[method.name] = rows

    summary = Path(cfg.results_dir) / "summary" / f"{cfg.experiment}.csv"
    summary.parent.mkdir(parents=True, exist_ok=True)
    fields = ["method", "params", "step", "passes", "w1", "ks", *extra, "forget_acc",
              "probe_acc", *baseline]
    with summary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")  # LF, as git stores it
        writer.writeheader()
        for name, rows in rows_by_method.items():
            for r in rows:  # rows keep their losses: a metric adopted later is re-scored here
                r.setdefault(cfg.primary_metric, metric(np.asarray(r["forget_losses"]), ref_loss))
            best = select(rows, orig_probe, cfg.primary_metric)
            if best is None:
                print(f"best  {name:<13} none within {MAX_RETAIN_DROP:.0%} retain accuracy")
                continue
            best = {**best, **baseline}  # baseline as measured now (rows may predate it)
            writer.writerow({k: json.dumps(best[k]) if k == "params" else best[k]
                             for k in fields})
            print(f"best  {name:<13} {json.dumps(best['params'])} step={best['step']} "
                  f"w1={best['w1']:.4f} (original {baseline['original_w1']:.4f}, noise floor "
                  f"{baseline['noise_floor_w1']:.4f}) ks={best['ks']:.4f} "
                  f"forget_acc={best['forget_acc']:.3f} probe_acc={best['probe_acc']:.4f}")
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("config")
    args = p.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)  # progress shows up in nohup logs
    print(f"summary -> {run(load_config(args.config))}")


if __name__ == "__main__":
    main()
