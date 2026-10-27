"""Indicator trajectories along unlearning runs: H7b and the dev calibration of MRS. Owner: Nourhane (N8).

    python -m forgetme.calibrate.trajectory configs/mrs_dev.yaml

Each method of the config runs to its cap (7.3 rule 7: twice the dev-tuned budget) with a
checkpoint every `check_every` steps and no monitor. At every checkpoint, from one forward
pass over F, the matched H_cal references and a fixed 1,000-example retained probe:

* the indicator variants of decision 0007 (signed gap g and permutation tau);
* the reference drift: mean reference loss now minus under the original model (rule 5);
* the probe accuracy (rule 6, utility guard);
* the oracle distance: W1 and KS between the forget-set losses and the retrained model's
  (the primary metric, decision 0006), and the forget accuracy.

Outputs results/<experiment>_trajectories.jsonl (one row per checkpoint) and
results/summary/<experiment>.md: per method and variant, the Spearman correlation of |g|
with W1 across checkpoints (H7b); the range of the reference drift (to set delta_M); and
where the section 7.3 rule stops (controller.replay) next to the oracle-chosen checkpoint
(smallest W1) and the transferred fixed budget (half the cap).

On the dev condition this is CALIBRATION: it fixes epsilon and delta_M and may use the
dev oracle. Run on E1/E2 conditions with the band frozen, the same numbers are the
validation of H7b and the E5 arms. Only H_cal, F and retained data are read here.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

from forgetme.calibrate.controller import Check, Rules, replay
from forgetme.calibrate.indicator import _average_ranks, make_strata, stratified_gap
from forgetme.config import ExperimentConfig, load_config
from forgetme.data.datasets import normalization_stats, to_dataset
from forgetme.evaluation.similarity import ks_distance, wasserstein1
from forgetme.evaluation.utility import accuracy, per_example_loss
from forgetme.models.cache import ModelCache
from forgetme.models.train import init_and_train
from forgetme.runner import (
    _spec,
    _train_or_load,
    budget_for,
    difficulty_scores,
    load_data,
    log,
    make_forget_ids,
    unlearn,
)
from forgetme.seeding import derive_seed
from forgetme.unlearning.base import UnlearnRequest
from forgetme.unlearning.iterative import load_checkpoint
from forgetme.unlearning.retrain import Retrain

PROBE_SIZE = 1000  # retained probe of the utility guard (7.3 rule 6)
VARIANTS = {  # name: (statistic, match on difficulty?)
    "auc_class_diff": ("auc", True),  # the indicator proposed in decision 0007
    "auc_class": ("auc", False),
    "tail_class": ("tail", False),  # the pre-declared secondary arm
}
PRIMARY_VARIANT = "auc_class_diff"


def spearman(a, b) -> float:
    a, b = _average_ranks(np.asarray(a, float)), _average_ranks(np.asarray(b, float))
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


class Scorer:
    """Scores a model on F, the matched H_cal references and the retained probe."""

    def __init__(self, cfg: ExperimentConfig, raw, splits, seed: int, forget_ids,
                 retain_ids, n_perm: int = 1000):
        mean, std = normalization_stats(raw.x_train[splits.h_cal])
        self.forget = to_dataset(raw.x_train, raw.y_train, forget_ids, mean, std)
        scores = difficulty_scores(cfg, raw, splits, seed)
        labels = raw.y_train
        ref_ids = splits.h_cal
        self.strata = {}
        for name, (_, by_diff) in VARIANTS.items():
            s_f = make_strata(labels[forget_ids], scores.lookup(forget_ids) if by_diff else None)
            s_m = make_strata(labels[ref_ids], scores.lookup(ref_ids) if by_diff else None)
            self.strata[name] = (s_f, s_m, np.isin(s_m, np.unique(s_f)))
        self.reference = to_dataset(raw.x_train, labels, ref_ids, mean, std)
        rng = np.random.default_rng(derive_seed("trajectory", "probe", seed))
        probe_ids = np.sort(rng.choice(retain_ids, min(PROBE_SIZE, len(retain_ids)),
                                       replace=False))
        self.probe = to_dataset(raw.x_train, labels, probe_ids, mean, std)
        self.n_perm, self.anchor = n_perm, None

    def losses(self, model):
        return (per_example_loss(model, self.forget).numpy(),
                per_example_loss(model, self.reference).numpy())

    def score(self, model, oracle_forget_loss: np.ndarray, oracle_acc: float = float("nan")) -> dict:
        lf, lm = self.losses(model)
        if self.anchor is None:
            raise RuntimeError("Call set_anchor(original) first")
        acc = accuracy(model, self.forget)
        out = {"ref_drift": float(lm.mean() - self.anchor),
               "probe_acc": accuracy(model, self.probe),
               "acc_forget": acc, "acc_gap": abs(acc - oracle_acc),
               "w1": wasserstein1(lf, oracle_forget_loss),
               # bounded variant: a few examples with exploding losses dominate raw W1
               "w1_log1p": wasserstein1(np.log1p(lf), np.log1p(oracle_forget_loss)),
               "ks": ks_distance(lf, oracle_forget_loss)}
        for name, (statistic, _) in VARIANTS.items():
            s_f, s_m, keep = self.strata[name]
            g, tau = stratified_gap(lf, lm[keep], s_f, s_m[keep], statistic, 0.9, self.n_perm)
            out[f"g_{name}"], out[f"tau_{name}"] = g, tau
        return out

    def set_anchor(self, original) -> None:
        self.anchor = float(self.losses(original)[1].mean())


def run(cfg: ExperimentConfig, reuse: bool = False) -> Path:
    seed = cfg.seeds[0]
    raw, splits = load_data(cfg)
    mean, std = normalization_stats(raw.x_train[splits.h_cal])
    cache = ModelCache(Path(cfg.artifacts_dir) / "models")
    forget_ids = make_forget_ids(cfg, raw, splits, seed)
    retain_ids = np.setdiff1d(splits.train, forget_ids)

    def ds(ids):
        return to_dataset(raw.x_train, raw.y_train, ids, mean, std)

    forget, retain = ds(forget_ids), ds(retain_ids)

    def train(data, s):
        def fn():
            log(f"train seed={s} ({len(data)} examples)")
            r = init_and_train(cfg.model.arch, data, cfg.model, s, cfg.threads)
            return r.model, r.cost
        return fn

    original = _train_or_load(cache, _spec(cfg, splits, "original", seed), cfg.model,
                              train(ds(splits.train), seed))[0]
    oracle_r = Retrain(cfg.model, cfg.threads)
    oracle = _train_or_load(cache, _spec(cfg, splits, "retrain-oracle", seed, forget_ids),
                            cfg.model, train(retain, oracle_r.seed_for(seed)))[0]
    scorer = Scorer(cfg, raw, splits, seed, forget_ids, retain_ids)
    scorer.set_anchor(original)
    oracle_loss = per_example_loss(oracle, forget).numpy()
    oracle_acc = accuracy(oracle, forget)

    # The band of 7.3 rule 2: max(tau, |g| of the retrained model), per variant.
    at_oracle = scorer.score(oracle, oracle_loss, oracle_acc)
    at_original = scorer.score(original, oracle_loss, oracle_acc)
    band = {v: max(at_oracle[f"tau_{v}"], abs(at_oracle[f"g_{v}"])) for v in VARIANTS}
    log("band " + json.dumps({k: round(v, 4) for k, v in band.items()}))

    out_rows = Path(cfg.results_dir) / f"{cfg.experiment}_trajectories.jsonl"
    out_rows.parent.mkdir(parents=True, exist_ok=True)
    out_rows.write_text("", encoding="utf-8")
    summary = []
    for method in cfg.methods:
        budget = budget_for(cfg, method.params, len(retain))
        folder = Path(cfg.artifacts_dir) / "checkpoints" / cfg.experiment / method.name
        expected = -(-budget.max_steps // budget.check_every)  # ceil: one per check
        paths = sorted(folder.glob("check_*.pt"))
        if reuse and len(paths) == expected:
            log(f"reuse {method.name}: {len(paths)} checkpoints in {folder}")
        else:
            req = UnlearnRequest(original, forget, retain, budget, seed)
            log(f"start {method.name} to the cap: {budget.max_steps} steps")
            paths = unlearn(cfg, method.name, method.params, req, folder).checkpoints
        model = copy.deepcopy(original)
        rows = []
        for i, path in enumerate(paths):
            blob = load_checkpoint(path, model)
            model.eval()
            row = {"method": method.name, "check": i, "step": blob["step"],
                   "passes": blob["passes"], **scorer.score(model, oracle_loss, oracle_acc)}
            rows.append(row)
        with out_rows.open("a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        for rules_name, kwargs in RULE_SETS.items():
            summary.append({**_summarize(method.name, rows, band, at_original, budget.max_steps,
                                         kwargs), "rules": rules_name})
        log(f"done  {method.name}: {len(rows)} checkpoints")

    md = _markdown(cfg, summary, band, at_original, at_oracle)
    out = Path(cfg.results_dir) / "summary" / f"{cfg.experiment}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(md)
    return out


ORACLE_METRICS = ("w1", "w1_log1p", "acc_gap")


def _summarize(name: str, rows: list[dict], band: dict, at_original: dict, cap: int,
               rules_kwargs: dict | None = None) -> dict:
    fixed_i = max(i for i, r in enumerate(rows) if r["step"] <= cap // 2)  # transferred budget
    s = {"method": name, "n_checks": len(rows), "step_fixed": rows[fixed_i]["step"],
         "drift_max": max(r["ref_drift"] for r in rows),
         "drift_max_by_budget": max(r["ref_drift"] for r in rows[: fixed_i + 1]),
         "probe_drop_max": at_original["probe_acc"] - min(r["probe_acc"] for r in rows)}
    for m in ORACLE_METRICS:
        vals = [r[m] for r in rows]
        s[f"{m}_fixed"] = vals[fixed_i]
        s[f"{m}_oracle_pick"], s[f"step_oracle_pick_{m}"] = min(vals), rows[int(np.argmin(vals))]["step"]
    for v in VARIANTS:
        s[f"rho_{v}"] = spearman([abs(r[f"g_{v}"]) for r in rows], [r["w1"] for r in rows])
        history = [Check(r["step"], r[f"g_{v}"], r[f"tau_{v}"], r["ref_drift"], r["probe_acc"])
                   for r in rows]
        rules = Rules(epsilon=band[v], original_probe_acc=at_original["probe_acc"],
                      **(rules_kwargs or {}))
        i, decision = replay(history, rules)
        s[f"stop_{v}"] = rows[i]["step"]
        s[f"why_{v}"] = decision.reason or decision.action.value
        for m in ORACLE_METRICS:
            s[f"{m}_{v}"] = rows[i][m]
    return s


RULE_SETS = {  # replay the section 7.3 rule as written, and with the band alone
    "as written": {},
    "band only": {"max_utility_drop": float("inf")},
}


def _markdown(cfg, summary, band, at_original, at_oracle) -> str:
    k = cfg.methods[0].params.get("check_every", 50)
    lines = [f"# MRS trajectories: {cfg.experiment}", "",
             f"Each method runs to its cap (twice the dev-tuned budget), checkpointing every {k} "
             "steps. Oracle metrics compare the forget set under the checkpoint with the retrained "
             "model: W1 of the losses (primary, decision 0006), W1 of log(1 + loss) (bounded: a "
             "few exploding losses cannot dominate it) and the absolute forget-accuracy gap. On "
             "the dev condition the fixed budget was tuned on these very runs, so it is close to "
             "the oracle pick by construction; the arms are compared for real on E1/E2.", "",
             "Band epsilon per variant (7.3 rule 2): "
             + ", ".join(f"{v} {b:.4f}" for v, b in band.items()) + ". Gap g of the original: "
             + ", ".join(f"{v} {at_original[f'g_{v}']:+.4f}" for v in VARIANTS)
             + "; of the retrained model: "
             + ", ".join(f"{v} {at_oracle[f'g_{v}']:+.4f}" for v in VARIANTS) + ".", "",
             "## H7b: does |g| track the distance to retraining (Spearman with W1)?", "",
             "| Method | Checks | " + " | ".join(VARIANTS) + " |",
             "| --- | --- |" + " --- |" * len(VARIANTS)]
    seen = set()
    for s in summary:
        if s["method"] in seen:
            continue
        seen.add(s["method"])
        lines.append(f"| {s['method']} | {s['n_checks']} | "
                     + " | ".join(f"{s[f'rho_{v}']:+.2f}" for v in VARIANTS) + " |")
    lines += ["", "## Where each arm stops (step: W1 / W1 log1p / accuracy gap)", "",
              "| Method | Rules | Fixed budget | Oracle pick by W1, by W1 log1p, by acc gap | "
              + " | ".join(f"MRS {v}" for v in VARIANTS) + " |",
              "| --- | --- | --- | --- |" + " --- |" * len(VARIANTS)]

    def cell(s, key_prefix, step):
        return (f"{step}: {s[f'w1_{key_prefix}']:.3f} / {s[f'w1_log1p_{key_prefix}']:.3f} / "
                f"{s[f'acc_gap_{key_prefix}']:.3f}")

    for s in summary:
        picks = ", ".join(str(s[f"step_oracle_pick_{m}"]) for m in ORACLE_METRICS)
        mrs = [cell(s, v, s[f"stop_{v}"]) + f" ({s[f'why_{v}']})" for v in VARIANTS]
        lines.append(f"| {s['method']} | {s['rules']} | {cell(s, 'fixed', s['step_fixed'])} | "
                     f"{picks} | " + " | ".join(mrs) + " |")
    lines += ["", "## Guards (to set delta_M and check the utility guard)", "",
              "| Method | Largest reference drift up to the fixed budget | ... up to the cap "
              "| Largest probe-accuracy drop |", "| --- | --- | --- | --- |"]
    seen = set()
    for s in summary:
        if s["method"] in seen:
            continue
        seen.add(s["method"])
        lines.append(f"| {s['method']} | {s['drift_max_by_budget']:+.4f} | {s['drift_max']:+.4f} "
                     f"| {s['probe_drop_max']:+.4f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Indicator trajectories (H7b, MRS calibration)")
    p.add_argument("config", nargs="?", default="configs/mrs_dev.yaml")
    p.add_argument("--reuse", action="store_true",
                   help="score existing checkpoints instead of re-running the unlearning")
    args = p.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)
    run(load_config(args.config), reuse=args.reuse)


if __name__ == "__main__":
    main()
