"""E4: ensemble oracle tests on the reduced pool P (proposal 6.5 A3, 6.7). Owner: Nourhane (N7).

    python -m forgetme.e4 configs/e4_ensembles.yaml                    # full campaign
    python -m forgetme.e4 configs/e4_ensembles.yaml --n-models 6       # pilot

For each forget-set type (random 1% and atypical 1% of P; atypical from seed 0's
difficulty scores, never from the dev set):

* n originals trained on P, each from its own seed (shared by both forget sets), n even;
* n retrained models on P minus F, each from its own seed: the oracle ensemble;
* every method of the config applied to every original, with the dev-tuned settings and
  the budget transferred in epochs over the retained set (decision 0011).

Then, per example of F, of a retained sample of P and of a never-seen sample of H_eval:
KLoM-lite and the leave-one-out likelihood-ratio accuracy (evaluation/ensemble.py) of
each ensemble against the retrained one. Two references bracket the methods: the
originals (no unlearning, should be caught) and retrained models compared with retrained
models (chance level: the N7 acceptance check). Every comparison is n/2 vs n/2 models,
cross-fitted (`cross_halves`), because both statistics depend on ensemble size. Test accuracy is reported
next to every ensemble, since a broken model also fools a likelihood-ratio test.

Everything is cached (models under artifacts/models, checkpoints under
artifacts/checkpoints/e4 for the E5 arms), so a killed run resumes. Outputs:
results/e4_examples.jsonl (one row per example and comparison) and
results/summary/e4_summary.csv, e4.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from forgetme.config import ExperimentConfig, from_dict
from forgetme.data.datasets import ArrayDataset, normalization_stats, to_dataset
from forgetme.data.difficulty import atypical_forget
from forgetme.data.forget_sets import dev_forget, random_forget
from forgetme.evaluation.ensemble import evaluate_ensembles, summarize
from forgetme.evaluation.utility import accuracy
from forgetme.models import build_model
from forgetme.models.cache import ModelCache
from forgetme.models.train import init_and_train
from forgetme.runner import (
    _spec,
    _train_or_load,
    budget_for,
    difficulty_scores,
    load_data,
    log,
    method_version,
    unlearn,
)
from forgetme.seeding import derive_seed
from forgetme.unlearning.base import UnlearnRequest

DEFAULTS = {"n_models": 16, "forget_sets": ["random", "atypical"], "fraction": 0.01,
            "points": {"retain": 200, "h_eval": 200}, "test_points": 2000}


def load_e4(path: str | Path) -> tuple[ExperimentConfig, dict[str, Any]]:
    """The experiment config plus the `e4:` block, which the shared schema does not know."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    e4 = {**DEFAULTS, **(raw.pop("e4", None) or {})}
    return from_dict(raw), e4


def _sample(ids: np.ndarray, n: int, *parts: object) -> np.ndarray:
    rng = np.random.default_rng(derive_seed("e4", "points", *parts))
    return np.sort(rng.choice(ids, min(n, len(ids)), replace=False))


def _average(frames: list) -> Any:
    """Per-example mean of KLoM-lite and LRT accuracy over comparisons of equal size."""
    out = frames[0].copy()
    for col in ("klom", "lrt_acc"):
        out[col] = np.mean([f[col].to_numpy() for f in frames], axis=0)
    return out


def cross_halves(models: list, retrained: list, points) -> Any:
    """n/2 vs n/2 both ways: models[:h] vs retrained[h:], models[h:] vs retrained[:h].

    Every comparison in E4 uses the same ensemble sizes, so KLoM-lite and the LRT have
    the same null behaviour for every method and for the reference split (the E4 pilot
    showed both depend on ensemble size), and no trained or unlearned model is wasted.
    """
    h = len(retrained) // 2
    return _average([evaluate_ensembles(models[:h], retrained[h:2 * h], points),
                     evaluate_ensembles(models[h:2 * h], retrained[:h], points)])


def split_reference(retrained: list, points) -> Any:
    """The chance level: retrained vs retrained, n/2 vs n/2, averaged over two splits."""
    h = len(retrained) // 2
    return _average([evaluate_ensembles(retrained[:h], retrained[h:2 * h], points),
                     evaluate_ensembles(retrained[0::2][:h], retrained[1::2][:h], points)])


def forget_set(kind: str, cfg: ExperimentConfig, raw, splits, fraction: float) -> np.ndarray:
    pool = splits.pool
    dev = np.intersect1d(dev_forget(splits.train), pool)
    if kind == "random":
        return random_forget(pool, fraction, seed=0, exclude=dev)
    if kind == "atypical":  # E4 uses seed 0's difficulty scores (6.3)
        scores = difficulty_scores(cfg, raw, splits, 0)
        return atypical_forget(pool, raw.y_train, scores, fraction, seed=0, exclude=dev)
    raise ValueError(f"Unknown E4 forget-set type: {kind}")


def run(cfg: ExperimentConfig, e4: dict[str, Any]) -> Path:
    raw, splits = load_data(cfg)
    mean, std = normalization_stats(raw.x_train[splits.h_cal])  # H_cal only
    cache = ModelCache(Path(cfg.artifacts_dir) / "models")
    n = int(e4["n_models"])
    if n < 6 or n % 2:
        raise ValueError("E4 needs an even number of models per side, at least 6 (3 vs 3)")

    def ds(ids) -> ArrayDataset:
        return to_dataset(raw.x_train, raw.y_train, ids, mean, std)

    def trained(role: str, data: ArrayDataset, seed: int, forget_ids=None):
        spec = {**_spec(cfg, splits, role, seed, forget_ids), "train_set": "pool"}

        def fn():
            log(f"train {role} seed={seed} ({cfg.model.epochs} epochs, {len(data)} examples)")
            r = init_and_train(cfg.model.arch, data, cfg.model, seed, cfg.threads)
            return r.model, r.cost
        return _train_or_load(cache, spec, cfg.model, fn)[0]

    pool = ds(splits.pool)
    originals = [trained("e4-original", pool, derive_seed("e4", "original", i)) for i in range(n)]
    test_ids = _sample(splits.test, e4["test_points"], "test")
    test = to_dataset(raw.x_test, raw.y_test, test_ids, mean, std)
    examples = Path(cfg.results_dir) / f"{cfg.experiment}_examples.jsonl"
    examples.parent.mkdir(parents=True, exist_ok=True)
    examples.write_text("", encoding="utf-8")
    summary_rows = []

    for kind in e4["forget_sets"]:
        forget_ids = forget_set(kind, cfg, raw, splits, float(e4["fraction"]))
        retain_ids = np.setdiff1d(splits.pool, forget_ids)
        forget, retain = ds(forget_ids), ds(retain_ids)
        retrained = [trained(f"e4-retrain-{kind}", retain, derive_seed("e4", "retrain", kind, i),
                             forget_ids) for i in range(n)]
        points = {"forget": forget,
                  "retain": ds(_sample(retain_ids, e4["points"]["retain"], kind, "retain")),
                  "h_eval": ds(_sample(splits.h_eval, e4["points"]["h_eval"], kind, "h_eval"))}
        ensembles = {"original": originals, "retrain_split": retrained}
        for method in cfg.methods:
            models = []
            for i, original in enumerate(originals):
                seed = derive_seed("e4", "unlearn", kind, i)
                spec = {**_spec(cfg, splits, f"e4-unlearn-{method.name}", seed, forget_ids),
                        "params": method.params, "original": i, "train_set": "pool",
                        **method_version(method.name)}  # a fixed method is re-run (0013)
                key = cache.key(spec)
                if cache.has(key):
                    models.append(cache.load(key, build_model(cfg.model.arch))[0])
                    continue
                log(f"start {method.name:<12} {kind} original={i}")
                req = UnlearnRequest(original, forget, retain,
                                     budget_for(cfg, method.params, len(retain)), seed)
                folder = Path(cfg.artifacts_dir) / "checkpoints" / "e4" / kind / method.name / str(i)
                res = unlearn(cfg, method.name, method.params, req, folder)
                cache.save(key, res.model, {"spec": spec, "cost": res.cost.to_dict(),
                                            "extra": {"stopped_by": res.stopped_by,
                                                      "n_checkpoints": len(res.checkpoints)}})
                models.append(res.model)
            ensembles[method.name] = models

        for name, models in ensembles.items():
            df = (split_reference(retrained, points) if name == "retrain_split"
                  else cross_halves(models, retrained, points))
            df.insert(0, "forget_set", kind)
            df.insert(1, "ensemble", name)
            with examples.open("a", encoding="utf-8") as f:
                for rec in df.to_dict(orient="records"):
                    f.write(json.dumps(rec, default=float) + "\n")
            acc = [accuracy(m, test) for m in models]
            for pts, row in summarize(df).iterrows():
                summary_rows.append({"forget_set": kind, "ensemble": name, "points": pts,
                                     "n_per_side": n // 2,
                                     **{k: round(float(v), 4) for k, v in row.items()},
                                     "test_acc_mean": round(float(np.mean(acc)), 4)})
            log(f"done  {name:<12} {kind}: LRT acc on F "
                f"{df[df.points == 'forget'].lrt_acc.mean():.3f}")

    out = Path(cfg.results_dir) / "summary"
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{cfg.experiment}_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        w.writeheader()
        w.writerows(summary_rows)
    md = [f"# E4 ensemble tests ({n} models per side, pool P = {len(splits.pool)})", "",
          f"Every comparison is {n // 2} vs {n // 2} models, cross-fitted over the two halves "
          "of the retrained ensemble. LRT accuracy: 0.5 = the ensemble cannot be told apart "
          "from retraining (ideal). `retrain_split` compares retrained models with retrained "
          "models: the chance level and the KLoM-lite noise floor (N7 acceptance). "
          "`original` is no unlearning at all. KLoM is heavy-tailed, so its median is shown.",
          "", "| Forget set | Ensemble | Points | KLoM median | KLoM p90 | LRT acc "
          "| share LRT > 0.75 | Test acc |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    md += [f"| {r['forget_set']} | {r['ensemble']} | {r['points']} | {r['klom_median']:.3f} | "
           f"{r['klom_p90']:.3f} | {r['lrt_acc_mean']:.3f} | {r['share_lrt_above_0.75']:.3f} | "
           f"{r['test_acc_mean']:.3f} |" for r in summary_rows]
    (out / f"{cfg.experiment}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log(f"summary -> {out / (cfg.experiment + '.md')}")
    return out / f"{cfg.experiment}.md"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="E4 ensemble oracle tests")
    p.add_argument("config", nargs="?", default="configs/e4_ensembles.yaml")
    p.add_argument("--n-models", type=int, default=None, help="models per side (pilot)")
    p.add_argument("--forget-sets", nargs="+", default=None)
    args = p.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)
    cfg, e4 = load_e4(args.config)
    if args.n_models:
        e4["n_models"] = args.n_models
        cfg = replace(cfg, experiment=f"{cfg.experiment}_n{args.n_models}")
    if args.forget_sets:
        e4["forget_sets"] = args.forget_sets
    start = time.time()
    run(cfg, e4)
    log(f"E4 finished in {(time.time() - start) / 3600:.2f} h")



if __name__ == "__main__":
    main()
