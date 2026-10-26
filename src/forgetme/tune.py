"""Dev-condition tuning (proposal section 6.4). Owner: Hiba (H2, H5).

    python -m forgetme.tune configs/dev.yaml

Each method entry may list values (`lr: [0.01, 0.03]`); every combination is one run
to the budget cap, checkpointed every `check_every` steps, and EVERY checkpoint is
scored, so the run also tunes the stopping budget. Selection: the smallest
Kolmogorov-Smirnov distance between the forget-set losses of the unlearned and the
retrained dev model, subject to at most `max_retain_drop` (1 point) of accuracy lost on a
fixed retained probe. The retrained oracle is allowed here and only here; H_eval and the
test set are never read. Learning rates are frozen afterwards; later arms vary only the
stopping point, with a hard cap of twice the selected budget.

Rows go to results/dev_tuning.jsonl (one per checkpoint, resumable); the winners to
results/summary/dev_tuning.csv.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from forgetme.config import ExperimentConfig, load_config, stable_hash
from forgetme.data.datasets import normalization_stats, to_dataset
from forgetme.evaluation.similarity import ks_distance
from forgetme.evaluation.utility import accuracy, per_example_loss
from forgetme.models import build_model
from forgetme.models.cache import ModelCache
from forgetme.models.train import init_and_train
from forgetme.runner import _spec, _train_or_load, budget_for, load_data, make_forget_ids, unlearn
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


def select(rows: list[dict[str, Any]], orig_probe_acc: float,
           max_drop: float = MAX_RETAIN_DROP) -> dict[str, Any] | None:
    ok = [r for r in rows if r["probe_acc"] >= orig_probe_acc - max_drop]
    return min(ok, key=lambda r: (r["ks"], r["step"])) if ok else None


def run(cfg: ExperimentConfig) -> Path:
    if cfg.forget.type != "dev":
        raise ValueError("Tuning runs on the dev condition only (forget.type: dev)")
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
    ref_loss = per_example_loss(retrained, forget).numpy()
    orig_probe = accuracy(original, probe)
    baseline = {"original_ks": ks_distance(per_example_loss(original, forget).numpy(), ref_loss),
                "original_probe_acc": orig_probe,
                "retrained_probe_acc": accuracy(retrained, probe),
                "original_forget_acc": accuracy(original, forget),
                "retrained_forget_acc": accuracy(retrained, forget)}
    print("baseline " + json.dumps({k: round(v, 4) for k, v in baseline.items()}))

    out = Path(cfg.results_dir) / f"{cfg.experiment}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["run_id"] for line in out.read_text().splitlines()} \
        if out.exists() else set()
    rows_by_method: dict[str, list[dict[str, Any]]] = {}
    for method in cfg.methods:
        for params in expand(method.params):
            run_id = stable_hash({"method": method.name, "params": params, "seed": seed,
                                  "forget": stable_hash(forget_ids.tolist()),
                                  "model": vars(cfg.model)})
            if run_id not in done:
                req = UnlearnRequest(original, forget, retain,
                                     budget_for(cfg, params, len(retain)), seed)
                folder = Path(cfg.artifacts_dir) / "tuning" / run_id
                res = unlearn(cfg, method.name, params, req, folder)
                model = build_model(cfg.model.arch)
                with out.open("a", encoding="utf-8") as f:
                    for i, path in enumerate(res.checkpoints):
                        blob = load_checkpoint(path, model)
                        model.eval()
                        loss = per_example_loss(model, forget).numpy()
                        row = {"run_id": run_id, "method": method.name, "params": params,
                               "check": i, "step": blob["step"], "passes": blob["passes"],
                               "ks": ks_distance(loss, ref_loss),
                               "forget_acc": accuracy(model, forget),
                               "forget_loss": float(loss.mean()),
                               "probe_acc": accuracy(model, probe), **baseline}
                        f.write(json.dumps(row) + "\n")
                shutil.rmtree(folder, ignore_errors=True)  # metrics kept, weights not needed
                print(f"tuned {method.name:<13} {json.dumps(params)}")
        rows = [r for r in map(json.loads, out.read_text().splitlines())
                if r["method"] == method.name]
        rows_by_method[method.name] = rows

    summary = Path(cfg.results_dir) / "summary" / f"{cfg.experiment}.csv"
    summary.parent.mkdir(parents=True, exist_ok=True)
    fields = ["method", "params", "step", "passes", "ks", "forget_acc", "probe_acc",
              "original_ks", "original_probe_acc", "original_forget_acc",
              "retrained_forget_acc"]
    with summary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for name, rows in rows_by_method.items():
            best = select(rows, orig_probe)
            if best is None:
                print(f"best  {name:<13} none within {MAX_RETAIN_DROP:.0%} retain accuracy")
                continue
            writer.writerow({k: json.dumps(best[k]) if k == "params" else best[k]
                             for k in fields})
            print(f"best  {name:<13} {json.dumps(best['params'])} step={best['step']} "
                  f"ks={best['ks']:.4f} (original {best['original_ks']:.4f}) "
                  f"forget_acc={best['forget_acc']:.3f} probe_acc={best['probe_acc']:.4f}")
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("config")
    args = p.parse_args(argv)
    print(f"summary -> {run(load_config(args.config))}")


if __name__ == "__main__":
    main()
