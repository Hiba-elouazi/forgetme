"""E4: ensemble oracle tests on the reduced pool P (proposal 6.5 A3, 6.7). Owner: Nourhane (N7).

    python -m forgetme.e4 configs/e4_ensembles.yaml                    # full campaign
    python -m forgetme.e4 configs/e4_ensembles.yaml --n-models 6       # pilot
    python -m forgetme.e4 configs/e4_ensembles.yaml --population       # RQ4, same models
    python -m forgetme.e4 configs/e4_ensembles.yaml --h7b              # H7b, E4 half (0017)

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
import pandas as pd
import yaml

from forgetme.config import ExperimentConfig, from_dict
from forgetme.data.datasets import ArrayDataset, normalization_stats, to_dataset
from forgetme.data.difficulty import DifficultyScores, atypical_forget
from forgetme.data.forget_sets import dev_forget, random_forget
from forgetme.evaluation.ensemble import evaluate_ensembles, summarize
from forgetme.evaluation.mia import ATTACKS, attack_scores
from forgetme.evaluation.mia import auc as mia_auc
from forgetme.evaluation.utility import accuracy
from forgetme.evaluation.utility import logits as model_logits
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


def _trained_spec(cfg: ExperimentConfig, splits, role: str, seed: int,
                  forget_ids=None) -> dict[str, Any]:
    return {**_spec(cfg, splits, role, seed, forget_ids), "train_set": "pool"}


def _unlearned_spec(cfg: ExperimentConfig, splits, method, seed: int, forget_ids,
                    original: int) -> dict[str, Any]:
    return {**_spec(cfg, splits, f"e4-unlearn-{method.name}", seed, forget_ids),
            "params": method.params, "original": original, "train_set": "pool",
            **method_version(method.name)}  # a fixed method is re-run (0013)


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
        spec = _trained_spec(cfg, splits, role, seed, forget_ids)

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
                spec = _unlearned_spec(cfg, splits, method, seed, forget_ids, i)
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


def _cached_difficulty(cfg: ExperimentConfig, splits, cache: ModelCache, seed: int = 0):
    """Seed 0's cached difficulty scores (runner.difficulty_scores' path), or None."""
    path = Path(cfg.artifacts_dir) / "difficulty" / (
        cache.key(_spec(cfg, splits, "difficulty-scores", seed)) + ".npz")
    return DifficultyScores.from_npz(path) if path.exists() else None


class _Cached:
    """Loads E4's cached models, never trains, and lists everything that is missing.

    An atypical forget set is drawn only if seed 0's difficulty scores are cached:
    `forget_set` would otherwise train the two difficulty half-models.
    """

    def __init__(self, cfg: ExperimentConfig, e4: dict[str, Any]):
        self.cfg, self.e4 = cfg, e4
        self.raw, self.splits = load_data(cfg)
        self.mean, self.std = normalization_stats(self.raw.x_train[self.splits.h_cal])
        self.cache = ModelCache(Path(cfg.artifacts_dir) / "models")
        self.n = int(e4["n_models"])
        self.missing: list[str] = []

    def ds(self, ids) -> ArrayDataset:
        return to_dataset(self.raw.x_train, self.raw.y_train, ids, self.mean, self.std)

    def model(self, spec: dict[str, Any], label: str):
        key = self.cache.key(spec)
        if not self.cache.has(key):
            self.missing.append(label)
            return None
        return self.cache.load(key, build_model(self.cfg.model.arch))[0]

    def forget_ids(self, kind: str) -> np.ndarray | None:
        if kind == "atypical" and _cached_difficulty(self.cfg, self.splits, self.cache) is None:
            self.missing.append("seed 0's difficulty scores (atypical forget set)")
            return None
        return forget_set(kind, self.cfg, self.raw, self.splits, float(self.e4["fraction"]))

    def originals(self) -> list:
        return [self.model(_trained_spec(self.cfg, self.splits, "e4-original",
                                         derive_seed("e4", "original", i)), f"original {i}")
                for i in range(self.n)]

    def retrained(self, kind: str, forget_ids: np.ndarray) -> list:
        return [self.model(_trained_spec(self.cfg, self.splits, f"e4-retrain-{kind}",
                                         derive_seed("e4", "retrain", kind, i), forget_ids),
                           f"{kind} retrain {i}") for i in range(self.n)]

    def unlearned(self, kind: str, forget_ids: np.ndarray, method) -> list:
        return [self.model(_unlearned_spec(self.cfg, self.splits, method,
                                           derive_seed("e4", "unlearn", kind, i), forget_ids, i),
                           f"{kind} {method.name} {i}") for i in range(self.n)]

    def stop_if_missing(self, what: str) -> None:
        if self.missing:
            raise SystemExit(f"{len(self.missing)} E4 {what} are not cached (e.g. "
                             f"{self.missing[0]}): run `python -m forgetme.e4` on this config "
                             "first")


def population(cfg: ExperimentConfig, e4: dict[str, Any], n_boot: int = 2000) -> Path:
    """RQ4 on the SAME models: population membership attacks on every cached E4 model.

    For each model, the loss, confidence and entropy attacks score the forget set against
    the never-seen H_eval sample the per-example test uses (the same points). Per
    ensemble: the mean AUC over its models, and its difference from the retrained
    ensemble's, with a 95% bootstrap over models. Nothing is trained: a model missing
    from the cache stops the run with the list. Writes results/<experiment>_population.jsonl
    (one row per model) and results/summary/<experiment>_population.md.
    """
    c = _Cached(cfg, e4)
    splits, ds = c.splits, c.ds
    originals = c.originals()
    plan = {}
    for kind in e4["forget_sets"]:
        forget_ids = c.forget_ids(kind)
        if forget_ids is None:
            continue
        ens = {"original": originals, "retrained": c.retrained(kind, forget_ids)}
        for method in cfg.methods:
            ens[method.name] = c.unlearned(kind, forget_ids, method)
        plan[kind] = (forget_ids, ens)
    c.stop_if_missing("models")

    rows = []
    for kind, (forget_ids, ens) in plan.items():
        forget = ds(forget_ids)
        never = ds(_sample(splits.h_eval, e4["points"]["h_eval"], kind, "h_eval"))
        for name, models in ens.items():
            for i, model in enumerate(models):
                s_f = attack_scores(model_logits(model, forget), forget.y)
                s_n = attack_scores(model_logits(model, never), never.y)
                rows.append({"forget_set": kind, "ensemble": name, "model": i,
                             **{f"auc_{a}": mia_auc(s_f[a], s_n[a]) for a in ATTACKS}})
    out = Path(cfg.results_dir) / f"{cfg.experiment}_population.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    path = Path(cfg.results_dir) / "summary" / f"{cfg.experiment}_population.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(population_report(rows, n_boot), encoding="utf-8")
    log(f"population -> {path}")
    return path


def population_report(rows: list[dict], n_boot: int = 2000) -> str:
    """Markdown from the population rows: per ensemble, mean [min, max] loss-attack AUC and
    the difference from the retrained ensemble, with a 95% bootstrap over models."""
    t = pd.DataFrame(rows)
    rng = np.random.default_rng(derive_seed("e4", "population-bootstrap"))
    n = int(t.groupby(["forget_set", "ensemble"]).size().max())
    md = [f"# E4: population attacks on the same models ({n} per ensemble)", "",
          "RQ4 on the same models as the per-example test (`e4_intervals.md`): for every model, "
          "the loss-attack AUC of the forget set against the same never-seen H_eval sample. "
          "Mean [min, max] over the ensemble's models, and the difference from the retrained "
          "ensemble's mean with a 95% bootstrap over models (resampled independently: the "
          "ensembles are trained from different seeds). The retrained ensemble's AUC, not "
          "0.5, is the target. Confidence and entropy attacks are in the rows.", ""]
    for kind, tk in t.groupby("forget_set", sort=False):
        r_auc = tk[tk.ensemble == "retrained"].auc_loss.to_numpy()
        md += [f"## {kind} forget set", "",
               "| Ensemble | Loss-attack AUC, mean [min, max] | Mean minus retrained [95%] |",
               "| --- | --- | --- |"]
        for name, te in tk.groupby("ensemble", sort=False):
            a = te.auc_loss.to_numpy()
            boot = [rng.choice(a, len(a)).mean() - rng.choice(r_auc, len(r_auc)).mean()
                    for _ in range(n_boot)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            diff = (f"{a.mean() - r_auc.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
                    if name != "retrained" else "–")
            md.append(f"| {name} | {a.mean():.3f} [{a.min():.3f}, {a.max():.3f}] | {diff} |")
        md.append("")
    return "\n".join(md)


def _check_steps(budget) -> list[int]:
    """The steps at which the iterative loop checkpoints (unlearning/iterative.py)."""
    k = max(1, budget.check_every)
    return [t for t in range(1, budget.max_steps + 1) if t % k == 0 or t == budget.max_steps]


def _spearman(x, y) -> float:
    """Spearman's rank correlation (average ranks for ties); NaN if undefined."""
    rx = pd.Series(np.asarray(x, dtype=float)).rank().to_numpy()
    ry = pd.Series(np.asarray(y, dtype=float)).rank().to_numpy()
    if len(rx) < 3 or rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _rho(x, y) -> str:
    r = _spearman(x, y)
    return "–" if np.isnan(r) else f"{r:+.2f}"


def h7b(cfg: ExperimentConfig, e4: dict[str, Any]) -> Path:
    """H7b's E4 half, as decision 0017 specifies it: does |g| track KLoM-lite per check?

    For each forget set and method, at step 0 (the originals) and at every stored check of
    the n unlearned runs (artifacts/checkpoints/e4): G_t, the mean over the n models of
    |g_t| for the primary variant (class x difficulty, AUC; float64 losses on the forget
    set and H_cal, as E5), and KLoM_t, the median over the forget points of KLoM-lite
    between the n models at that check and the n retrained models, cross-fitted n/2 vs n/2
    as in E4. Spearman of G_t with KLoM_t per (forget set, method), the same for -step
    (the clock), and pooled over every point (step 0 once per forget set). Nothing is
    trained: a missing model, checkpoint or difficulty score stops the run before it
    writes. Writes results/<experiment>_h7b.jsonl and results/summary/<experiment>_h7b.md.
    """
    from forgetme.calibrate.indicator import make_strata, stratified_gap
    from forgetme.stopping import _scores as e5_scores
    from forgetme.unlearning.iterative import load_checkpoint

    c = _Cached(cfg, e4)
    raw, splits = c.raw, c.splits
    scores = _cached_difficulty(cfg, splits, c.cache) if cfg.dataset == "fashion_mnist" else None
    if cfg.dataset == "fashion_mnist" and scores is None:
        c.missing.append("seed 0's difficulty scores (strata of the indicator)")
    originals = c.originals()
    plan = {}
    for kind in e4["forget_sets"]:
        forget_ids = c.forget_ids(kind)
        if forget_ids is None:
            continue
        retain_n = len(np.setdiff1d(splits.pool, forget_ids))
        runs = {}
        for method in cfg.methods:
            steps = _check_steps(budget_for(cfg, method.params, retain_n))
            folders = [Path(cfg.artifacts_dir) / "checkpoints" / "e4" / kind / method.name / str(i)
                       for i in range(c.n)]
            paths = [[f / f"check_{j:04d}.pt" for j in range(len(steps))] for f in folders]
            for f, ps in zip(folders, paths, strict=True):
                if not all(p.exists() for p in ps):
                    c.missing.append(f"checkpoints of {f}")
            runs[method.name] = (steps, paths)
        plan[kind] = (forget_ids, c.retrained(kind, forget_ids), runs)
    c.stop_if_missing("models or checkpoints")

    reference = c.ds(splits.h_cal)  # the indicator's reference: H_cal only
    rows = []
    for kind, (forget_ids, retrained, runs) in plan.items():
        forget = c.ds(forget_ids)
        y_f, y_m = raw.y_train[forget_ids], raw.y_train[splits.h_cal]
        s_f, s_m = ((make_strata(y_f, scores.lookup(forget_ids)),
                     make_strata(y_m, scores.lookup(splits.h_cal))) if scores is not None
                    else (make_strata(y_f), make_strata(y_m)))  # synthetic: class only

        def point(models: list, method: str, step: int, kind=kind, forget=forget, s_f=s_f,
                  s_m=s_m, retrained=retrained) -> dict[str, Any]:
            gaps = [abs(stratified_gap(e5_scores(m, forget)[0], e5_scores(m, reference)[0],
                                       s_f, s_m, "auc", 0.9, 1, seed=0)[0]) for m in models]
            df = cross_halves(models, retrained, {"forget": forget})
            return {"forget_set": kind, "method": method, "step": step,
                    "G": float(np.mean(gaps)), "klom": float(np.median(df.klom)),
                    "n_models": len(models)}

        rows.append(point(originals, "original", 0))
        log(f"h7b   {kind}: step 0, G {rows[-1]['G']:.4f}, KLoM {rows[-1]['klom']:.3f}")
        for name, (steps, paths) in runs.items():
            for j, step in enumerate(steps):
                models = []
                for ps in paths:
                    m = build_model(cfg.model.arch)
                    blob = load_checkpoint(ps[j], m)
                    if int(blob["step"]) != step:
                        raise SystemExit(f"{ps[j]} holds step {blob['step']}, expected {step}: "
                                         "a stale checkpoint from another budget")
                    m.eval()
                    models.append(m)
                rows.append(point(models, name, step))
            log(f"h7b   {kind} {name}: {len(steps)} checks")
    out = Path(cfg.results_dir) / f"{cfg.experiment}_h7b.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    path = Path(cfg.results_dir) / "summary" / f"{cfg.experiment}_h7b.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(h7b_report(rows), encoding="utf-8")
    log(f"h7b -> {path}")
    return path


def h7b_report(rows: list[dict]) -> str:
    """Markdown: every (step, G, KLoM) point, and the Spearman coefficients (0017)."""
    t = pd.DataFrame(rows)
    md = ["# H7b, E4 half: does the indicator's |g| track KLoM-lite across checks?", "",
          "Decision 0017, specified before any E4 checkpoint was scored; descriptive, no "
          "threshold. G: mean |g| over the models at that check (primary variant, class x "
          "difficulty, AUC; float64 losses, H_cal reference, as E5). KLoM: median over the "
          "forget points of KLoM-lite against the retrained ensemble, cross-fitted half vs "
          "half as in E4. Step 0 is the originals, shared by every method. `clock` is the "
          "same coefficient for -step. A positive coefficient means that the farther the "
          "ensemble is from retraining, the larger |g|.", "",
          "| Forget set | Method | Step | G (mean abs g) | KLoM median |",
          "| --- | --- | --- | --- | --- |"]
    md += [f"| {r.forget_set} | {r.method} | {r.step} | {r.G:.4f} | {r.klom:.3f} |"
           for r in t.itertuples()]
    md += ["", "| Forget set | Method | Points | Spearman (G, KLoM) | clock (-step, KLoM) |",
           "| --- | --- | --- | --- | --- |"]
    for (kind, method), g in t[t.method != "original"].groupby(["forget_set", "method"],
                                                               sort=False):
        traj = pd.concat([t[(t.forget_set == kind) & (t.method == "original")], g])
        md.append(f"| {kind} | {method} | {len(traj)} | {_rho(traj.G, traj.klom)} | "
                  f"{_rho(-traj.step, traj.klom)} |")
    md += ["", f"Pooled over all {len(t)} points (step 0 once per forget set): Spearman "
           f"(G, KLoM) {_rho(t.G, t.klom)}; clock {_rho(-t.step, t.klom)}. Undefined (–) "
           "with fewer than 3 points or a constant series.", ""]
    return "\n".join(md)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="E4 ensemble oracle tests")
    p.add_argument("config", nargs="?", default="configs/e4_ensembles.yaml")
    p.add_argument("--n-models", type=int, default=None, help="models per side (pilot)")
    p.add_argument("--forget-sets", nargs="+", default=None)
    p.add_argument("--population", action="store_true",
                   help="RQ4 on the same models: population attacks on the cached models only")
    p.add_argument("--h7b", action="store_true",
                   help="H7b's E4 half (0017): |g| and KLoM-lite at every cached checkpoint")
    args = p.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)
    cfg, e4 = load_e4(args.config)
    if args.n_models:
        e4["n_models"] = args.n_models
        cfg = replace(cfg, experiment=f"{cfg.experiment}_n{args.n_models}")
    if args.forget_sets:
        e4["forget_sets"] = args.forget_sets
    if args.population:
        population(cfg, e4)
        return
    if args.h7b:
        h7b(cfg, e4)
        return
    start = time.time()
    run(cfg, e4)
    log(f"E4 finished in {(time.time() - start) / 3600:.2f} h")



if __name__ == "__main__":
    main()
