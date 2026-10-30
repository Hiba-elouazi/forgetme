"""H7a, calibration of the MRS indicator on the E1/E2 conditions. Owner: Nourhane (N8).

    python -m forgetme.calibrate.h7a configs/e1_mvp.yaml configs/e2/random_05.yaml ...

Protocol section 7, H7a: "the indicator accepts the retrained model in at least 90% of
draws and rejects the original model; report rejection power as a function of forget-set
size." For every condition and seed this scores, with every MRS variant, the cached
original model and two independently retrained ones (the oracle and the noise-floor
retrain that the runner trains for every seed). A model is accepted when |g| <= epsilon,
the band of section 7.3 as E5 sets it: max(tau, |g of the retrained dev model|), with tau
from the permutation null of that model's own gap.

Evaluation only: nothing is trained. A model, a dev band or a set of difficulty scores
that is not in the cache is listed as missing, and the rows that need it are skipped.
Only the forget set and H_cal are read, as for every stopping decision.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from forgetme.calibrate.indicator import make_strata, stratified_gap
from forgetme.config import ExperimentConfig, load_config
from forgetme.data.datasets import normalization_stats, to_dataset
from forgetme.data.difficulty import DifficultyScores
from forgetme.evaluation.utility import per_example_loss
from forgetme.models import build_model
from forgetme.models.cache import ModelCache
from forgetme.reporting.mvp import keep_notes
from forgetme.runner import _spec, load_data, make_forget_ids
from forgetme.seeding import derive_seed
from forgetme.stopping import VARIANTS

ROLES = ("original", "retrain-oracle", "retrain-noise-floor")
Q = 0.9  # tail statistic's quantile, as in E5


def _scores(cfg: ExperimentConfig, splits, seed: int, cache: ModelCache):
    """Cached cross-fitted difficulty scores (runner.difficulty_scores' path), or None."""
    path = Path(cfg.artifacts_dir) / "difficulty" / (
        cache.key(_spec(cfg, splits, "difficulty-scores", seed)) + ".npz")
    return DifficultyScores.from_npz(path) if path.exists() else None


def _strata(cfg, raw, splits, seed, f_ids, cache) -> dict[bool, tuple] | None:
    y_f, y_m = raw.y_train[f_ids], raw.y_train[splits.h_cal]
    out = {False: (make_strata(y_f), make_strata(y_m))}
    if cfg.dataset != "fashion_mnist":  # synthetic: class only, as in forgetme.stopping
        out[True] = out[False]
        return out
    scores = _scores(cfg, splits, seed, cache)
    if scores is not None:
        out[True] = (make_strata(y_f, scores.lookup(f_ids)),
                     make_strata(y_m, scores.lookup(splits.h_cal)))
    return out


def _load(cache: ModelCache, cfg, spec) -> Any | None:
    key = cache.key(spec)
    return cache.load(key, build_model(cfg.model.arch))[0] if cache.has(key) else None


def measure(cfg: ExperimentConfig, n_perm: int = 1000) -> tuple[list[dict], list[str]]:
    """(one row per seed x model x variant, the missing cache entries)."""
    raw, splits = load_data(cfg)
    mean, std = normalization_stats(raw.x_train[splits.h_cal])  # H_cal only
    cache = ModelCache(Path(cfg.artifacts_dir) / "models")

    def ds(ids):
        return to_dataset(raw.x_train, raw.y_train, ids, mean, std)

    reference = ds(splits.h_cal)
    rows: list[dict] = []
    missing: list[str] = []
    # band offsets: the gap of the retrained dev model (rule 2); 0 off Fashion-MNIST, as E5
    g_dev = {name: 0.0 for name, _, _ in VARIANTS}
    if cfg.dataset == "fashion_mnist":
        dev = replace(cfg, forget=replace(cfg.forget, type="dev"))
        f_dev = make_forget_ids(dev, raw, splits, 0)
        oracle = _load(cache, cfg, _spec(dev, splits, "retrain-oracle", 0, f_dev))
        strata = _strata(dev, raw, splits, 0, f_dev, cache)
        if oracle is None or True not in strata:
            return [], ["dev calibration (retrained dev model or its difficulty scores)"]
        fl = per_example_loss(oracle, ds(f_dev)).numpy()
        rl = per_example_loss(oracle, reference).numpy()
        for name, statistic, by_difficulty in VARIANTS:
            s_f, s_m = strata[by_difficulty]
            g_dev[name] = stratified_gap(fl, rl, s_f, s_m, statistic, Q, n_perm, seed=0)[0]
    for seed in cfg.seeds:
        f_ids = make_forget_ids(cfg, raw, splits, seed)
        strata = _strata(cfg, raw, splits, seed, f_ids, cache)
        if True not in strata:
            missing.append(f"{cfg.experiment} seed {seed}: difficulty scores")
        forget = ds(f_ids)
        for role in ROLES:
            spec = (_spec(cfg, splits, role, seed) if role == "original"
                    else _spec(cfg, splits, role, seed, f_ids))
            model = _load(cache, cfg, spec)
            if model is None:
                missing.append(f"{cfg.experiment} seed {seed}: {role}")
                continue
            fl = per_example_loss(model, forget).numpy()
            rl = per_example_loss(model, reference).numpy()
            for name, statistic, by_difficulty in VARIANTS:
                if by_difficulty not in strata:
                    continue
                s_f, s_m = strata[by_difficulty]
                g, tau = stratified_gap(fl, rl, s_f, s_m, statistic, Q, n_perm,
                                        seed=derive_seed("h7a", cfg.experiment, seed, role))
                eps = max(tau, abs(g_dev[name]))
                rows.append({"experiment": cfg.experiment, "n_forget": len(f_ids),
                             "seed": seed, "role": role, "variant": name, "g": g,
                             "tau": tau, "epsilon": eps, "accepted": bool(abs(g) <= eps)})
    return rows, missing


def report(rows: list[dict]) -> str:
    """Markdown: acceptance of retrained models and rejection of the original, per variant."""
    t = pd.DataFrame(rows)
    md = ["# H7a: does the indicator accept retrained models and reject the original?", "",
          "Each condition's cached models, scored against H_cal with the condition's strata. "
          "Accepted: |g| <= epsilon = max(tau, |g of the retrained dev model|) (section 7.3). "
          "Retrained draws: the oracle and the noise-floor retrain of every seed, two "
          "independent retrains. H7a expects at least 90% of retrained draws accepted and "
          "the original rejected; power is the share of originals rejected.", ""]
    for variant in [v for v, _, _ in VARIANTS if v in set(t.variant)]:
        md += [f"## {variant}", "",
               "| Condition | Forget examples | Retrained accepted | Original rejected |",
               "| --- | --- | --- | --- |"]
        tv = t[t.variant == variant]
        for (exp, n), g in tv.groupby(["experiment", "n_forget"], sort=True):
            rt = g[g.role != "original"]
            og = g[g.role == "original"]
            a, r = int(rt.accepted.sum()), int((~og.accepted).sum())
            md.append(f"| {exp} | {n} | {a} of {len(rt)} ({a / len(rt):.0%}) | "
                      f"{r} of {len(og)} ({r / len(og):.0%}) |" if len(rt) and len(og) else
                      f"| {exp} | {n} | {a} of {len(rt)} | {r} of {len(og)} |")
        rt, og = tv[tv.role != "original"], tv[tv.role == "original"]
        md += ["", f"All conditions: retrained accepted {int(rt.accepted.sum())} of {len(rt)}, "
               f"original rejected {int((~og.accepted).sum())} of {len(og)}.", ""]
    return "\n".join(md)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("configs", nargs="+")
    p.add_argument("--n-perm", type=int, default=1000)
    args = p.parse_args(argv)
    rows, missing = [], []
    for path in args.configs:
        cfg = load_config(path)
        r, m = measure(cfg, args.n_perm)
        rows += r
        missing += m
        print(f"{cfg.experiment}: {len(r)} rows" + (f", missing: {m}" if m else ""), flush=True)
    if not rows:
        raise SystemExit("Nothing cached to score: run the configs first.")
    cfg = load_config(args.configs[0])
    out = Path(cfg.results_dir) / "h7a.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + "\n")
    summary = Path(cfg.results_dir) / "summary" / "h7a_calibration.md"
    summary.parent.mkdir(parents=True, exist_ok=True)
    md = report(rows) + ("\nMissing from the cache: " + "; ".join(missing) + "\n" if missing
                         else "")
    summary.write_text(keep_notes(summary, md), encoding="utf-8")  # Reading kept
    print(f"-> {out}\n-> {summary}")


if __name__ == "__main__":
    main()
