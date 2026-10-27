"""Which indicator statistic? The dev-condition study asked by decision 0005. Owner: Nourhane (N8).

    python -m forgetme.calibrate.indicator_study configs/dev.yaml

Dev condition only (random 1% under its own seed, seed-0 original), references from
H_cal only, so the choice it informs is legal under the protocol. Three models are
scored: the ORIGINAL (trained on the forget set: the indicator must reject it), the
retrained dev ORACLE and a second, independent retrain (NOISE FLOOR): both never saw
the forget set, so the indicator should accept them.

Variants (statistic x matching x calibration):
  auc / tail          stratified AUC gap, or tail gap at q = 0.9 (decision 0005)
  class / class+diff  strata = class, or class x cross-fitted difficulty quintile (H7d)
  raw / calibrated    loss, or loss minus the example's cross-fitted difficulty loss

Outputs in results/summary/:
  indicator_study.csv        g and tau per variant and model, on the full forget set
  indicator_power.csv        rejection rate vs forget-set size (H7a), random subsets
  indicator_by_quintile.csv  class-stratified AUC within each difficulty quintile
  indicator_study.md         the tables above, for the decision record
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from forgetme.calibrate.indicator import _average_ranks, make_strata, stratified_gap
from forgetme.config import load_config
from forgetme.data.datasets import normalization_stats, to_dataset
from forgetme.evaluation.utility import logits, per_example_loss
from forgetme.models.cache import ModelCache
from forgetme.models.train import init_and_train
from forgetme.runner import _spec, _train_or_load, difficulty_scores, load_data, make_forget_ids
from forgetme.seeding import derive_seed
from forgetme.unlearning.retrain import Retrain

VARIANTS = [  # (name, statistic, match difficulty?, calibrated?)
    ("auc / class / raw", "auc", False, False),
    ("auc / class+diff / raw", "auc", True, False),
    ("auc / class / calibrated", "auc", False, True),
    ("tail / class / raw", "tail", False, False),
    ("tail / class+diff / raw", "tail", True, False),
    ("tail / class / calibrated", "tail", False, True),
]
MODELS = ("original", "oracle", "noise_floor")
SIZES = (50, 100, 250, 500)
N_DRAWS = 40


def _gap(variant, loss, scores, labels, ids_f, ids_m, n_perm=1000, seed=0):
    _, statistic, by_difficulty, calibrated = variant
    lf, lm = loss
    bins_f = scores.lookup(ids_f) if by_difficulty else None
    bins_m = scores.lookup(ids_m) if by_difficulty else None
    s_f, s_m = make_strata(labels[ids_f], bins_f), make_strata(labels[ids_m], bins_m)
    keep = np.isin(s_m, np.unique(s_f))
    if calibrated:
        lf = lf - scores.lookup(ids_f, "loss")
        lm = lm - scores.lookup(ids_m, "loss")
    return stratified_gap(lf, lm[keep], s_f, s_m[keep], statistic, 0.9, n_perm, seed)


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Indicator study on the dev condition")
    p.add_argument("config", nargs="?", default="configs/dev.yaml")
    p.add_argument("--out", default="results/summary")
    p.add_argument("--draws", type=int, default=N_DRAWS, help="random subsets per size")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    if cfg.forget.type != "dev":
        raise ValueError("The indicator study runs on the dev condition only")
    seed = cfg.seeds[0]
    raw, splits = load_data(cfg)
    mean, std = normalization_stats(raw.x_train[splits.h_cal])
    cache = ModelCache(Path(cfg.artifacts_dir) / "models")
    labels = raw.y_train

    def ds(ids):
        return to_dataset(raw.x_train, labels, ids, mean, std)

    def train(data, s):
        def fn():
            r = init_and_train(cfg.model.arch, data, cfg.model, s, cfg.threads)
            return r.model, r.cost
        return fn

    ids_f = make_forget_ids(cfg, raw, splits, seed)
    ids_m = splits.h_cal
    retain = ds(np.setdiff1d(splits.train, ids_f))
    models = {"original": _train_or_load(cache, _spec(cfg, splits, "original", seed),
                                         cfg.model, train(ds(splits.train), seed))[0]}
    for name, variant in (("oracle", "oracle"), ("noise_floor", "noise-floor")):
        r = Retrain(cfg.model, cfg.threads, variant)
        models[name] = _train_or_load(
            cache, _spec(cfg, splits, f"retrain-{variant}", seed, ids_f), cfg.model,
            train(retain, r.seed_for(seed)))[0]
    forget_ds = ds(ids_f)
    losses = {m: (per_example_loss(models[m], forget_ds).numpy(),
                  per_example_loss(models[m], ds(ids_m)).numpy()) for m in MODELS}
    correct = {m: (logits(models[m], forget_ds).argmax(1) == forget_ds.y).numpy()
               for m in MODELS}
    scores = difficulty_scores(cfg, raw, splits, seed, cache)
    other = difficulty_scores(cfg, raw, splits, seed + 1, cache)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Full dev forget set: g and tau per variant and model.
    full = []
    for v in VARIANTS:
        row = {"variant": v[0]}
        for m in MODELS:
            g, tau = _gap(v, losses[m], scores, labels, ids_f, ids_m)
            row[f"g_{m}"], row[f"tau_{m}"] = round(g, 4), round(tau, 4)
        row["epsilon"] = round(max(row["tau_oracle"], abs(row["g_oracle"])), 4)
        row["original_over_epsilon"] = round(row["g_original"] / row["epsilon"], 2)
        row["noise_floor_in_band"] = abs(row["g_noise_floor"]) <= row["epsilon"]
        full.append(row)
    _write_csv(out / "indicator_study.csv", full)

    # 2. Power vs forget-set size (H7a): random subsets of the dev forget set.
    power = []
    rng = np.random.default_rng(derive_seed("indicator-study", "subsets"))
    sizes = [n for n in SIZES if n < len(ids_f)] + [len(ids_f)]
    draws = {n: [np.sort(rng.choice(len(ids_f), n, replace=False)) for _ in range(args.draws)]
             for n in sizes}
    for v in VARIANTS:
        for n in sizes:
            row = {"variant": v[0], "n_forget": n}
            for m in MODELS:
                hits = []
                for i, sub in enumerate(draws[n]):
                    lf, lm = losses[m]
                    g, tau = _gap(v, (lf[sub], lm), scores, labels, ids_f[sub], ids_m,
                                  n_perm=300, seed=i)
                    hits.append(abs(g) > tau)
                row[f"reject_{m}"] = round(float(np.mean(hits)), 3)
            power.append(row)
    _write_csv(out / "indicator_power.csv", power)

    # 3. Where the signal sits: class-stratified AUC gap within each difficulty quintile.
    by_q = []
    bins_f, bins_m = scores.lookup(ids_f), scores.lookup(ids_m)
    for q in range(5):
        sf, sm = bins_f == q, bins_m == q
        row = {"quintile": q, "n_forget": int(sf.sum()), "n_ref": int(sm.sum())}
        for m in MODELS:
            lf, lm = losses[m]
            strata_f, strata_m = make_strata(labels[ids_f[sf]]), make_strata(labels[ids_m[sm]])
            keep = np.isin(strata_m, np.unique(strata_f))
            g, tau = stratified_gap(lf[sf], lm[sm][keep], strata_f, strata_m[keep], "auc",
                                    n_perm=1000)
            row[f"g_{m}"], row[f"tau_{m}"] = round(g, 4), round(tau, 4)
            row[f"forget_acc_{m}"] = round(float(correct[m][sf].mean()), 3)
        by_q.append(row)
    _write_csv(out / "indicator_by_quintile.csv", by_q)

    # 4. Proxy stability across seeds (N6 acceptance): Spearman of the two seeds' scores.
    rho = float(np.corrcoef(_average_ranks(scores.loss), _average_ranks(other.loss))[0, 1])
    same_bin = float((scores.bin == other.bin).mean())
    top = scores.bin == 4
    top_agree = float((other.bin[top] == 4).mean())

    md = ["# Indicator study (dev condition, decision 0005)", "",
          f"Forget set: dev, {len(ids_f)} examples; references: H_cal, {len(ids_m)} examples; "
          f"seed-{seed} original, retrained dev oracle and a noise-floor retrain. "
          "epsilon = max(tau, |g| of the oracle), the band rule of section 7.3.", "",
          "## Full dev forget set", "",
          "| Variant | g original | tau | g oracle | g noise floor | epsilon | original / epsilon "
          "| noise floor in band |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    md += [f"| {r['variant']} | {r['g_original']:+.4f} | {r['tau_original']:.4f} | "
           f"{r['g_oracle']:+.4f} | {r['g_noise_floor']:+.4f} | {r['epsilon']:.4f} | "
           f"{r['original_over_epsilon']:.2f} | {'yes' if r['noise_floor_in_band'] else 'no'} |"
           for r in full]
    md += ["", f"## Rejection rate vs forget-set size ({args.draws} random subsets each)", "",
           "Wanted: high for the original, about 5% for the two retrains.", "",
           "| Variant | n | original | oracle | noise floor |", "| --- | --- | --- | --- | --- |"]
    md += [f"| {r['variant']} | {r['n_forget']} | {r['reject_original']:.2f} | "
           f"{r['reject_oracle']:.2f} | {r['reject_noise_floor']:.2f} |" for r in power]
    md += ["", "## Class-stratified AUC gap within each difficulty quintile", "",
           "| Quintile | n forget | g original | g oracle | g noise floor | forget acc original "
           "| forget acc oracle |", "| --- | --- | --- | --- | --- | --- | --- |"]
    md += [f"| {r['quintile']} | {r['n_forget']} | {r['g_original']:+.4f} | "
           f"{r['g_oracle']:+.4f} | {r['g_noise_floor']:+.4f} | {r['forget_acc_original']:.3f} "
           f"| {r['forget_acc_oracle']:.3f} |" for r in by_q]
    md += ["", "## Difficulty proxy stability (seed 0 vs seed 1 half models)", "",
           f"Spearman rank correlation of the out-of-sample losses: {rho:.3f}; same quintile: "
           f"{same_bin:.1%}; seed-0 hardest quintile also hardest under seed 1: {top_agree:.1%}.",
           ""]
    (out / "indicator_study.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
