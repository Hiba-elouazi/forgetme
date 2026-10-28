"""How noisy is "as close as retraining"? The retrain-vs-retrain distribution. Owner: Nourhane (N4).

    python -m forgetme.evaluation.noise_floor configs/dev.yaml --extra 3

Section 6.6 judges a method "as close as retraining" against ONE second retrain per cell.
This module measures how much that single draw varies on the dev condition: it trains
`extra` more retrained models (fresh seeds), computes every pairwise distance between the
retrained models' forget-set losses, and compares it with the original model's distance
to each of them. A metric is useful only if the original sits clearly outside the
retrain-vs-retrain spread.

Distances: W1 on raw losses (the primary metric of decision 0006), W1 on log(1 + loss)
and on losses clipped at 5 (bounded variants, less dominated by a few examples with huge
losses), and KS. Output: results/summary/<experiment>_noise_floor.md and .csv.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np

from forgetme.config import load_config
from forgetme.data.datasets import normalization_stats, to_dataset
from forgetme.evaluation.similarity import ks_distance, wasserstein1
from forgetme.evaluation.utility import per_example_loss
from forgetme.models.cache import ModelCache
from forgetme.models.train import init_and_train
from forgetme.runner import _spec, _train_or_load, load_data, log, make_forget_ids
from forgetme.unlearning.retrain import Retrain

METRICS = {
    "w1_raw": lambda a, b: wasserstein1(a, b),
    "w1_log1p": lambda a, b: wasserstein1(np.log1p(a), np.log1p(b)),
    "w1_clip5": lambda a, b: wasserstein1(np.minimum(a, 5.0), np.minimum(b, 5.0)),
    "ks": lambda a, b: ks_distance(a, b),
}


def tail_dominance(a: np.ndarray, b: np.ndarray, k: int = 10) -> float:
    """Share of W1(a, b) carried by the k largest quantile gaps (1 = all of it)."""
    gaps = np.abs(np.sort(a) - np.sort(b))
    return float(np.sort(gaps)[::-1][:k].sum() / gaps.sum()) if gaps.sum() > 0 else 0.0


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Retrain-vs-retrain noise floor on the dev condition")
    p.add_argument("config", nargs="?", default="configs/dev.yaml")
    p.add_argument("--extra", type=int, default=3, help="retrains beyond oracle + noise floor")
    p.add_argument("--out", default="results/summary")
    args = p.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)
    cfg = load_config(args.config)
    seed = cfg.seeds[0]
    raw, splits = load_data(cfg)
    mean, std = normalization_stats(raw.x_train[splits.h_cal])
    cache = ModelCache(Path(cfg.artifacts_dir) / "models")
    forget_ids = make_forget_ids(cfg, raw, splits, seed)

    def ds(ids):
        return to_dataset(raw.x_train, raw.y_train, ids, mean, std)

    forget, retain = ds(forget_ids), ds(np.setdiff1d(splits.train, forget_ids))

    def train(data, s, what):
        def fn():
            log(f"train {what} seed={s}")
            r = init_and_train(cfg.model.arch, data, cfg.model, s, cfg.threads)
            return r.model, r.cost
        return fn

    original = _train_or_load(cache, _spec(cfg, splits, "original", seed), cfg.model,
                              train(ds(splits.train), seed, "original"))[0]
    variants = ["oracle", "noise-floor"] + [f"noise-floor-{k}" for k in range(2, args.extra + 2)]
    retrains = {}
    for v in variants:
        r = Retrain(cfg.model, cfg.threads, v)
        retrains[v] = _train_or_load(cache, _spec(cfg, splits, f"retrain-{v}", seed, forget_ids),
                                     cfg.model, train(retain, r.seed_for(seed), v))[0]
    loss = {v: per_example_loss(m, forget).numpy() for v, m in retrains.items()}
    loss_orig = per_example_loss(original, forget).numpy()

    rows = []
    for name, fn in METRICS.items():
        noise = [fn(loss[a], loss[b]) for a, b in itertools.combinations(variants, 2)]
        signal = [fn(loss_orig, loss[v]) for v in variants]
        rows.append({"metric": name, "n_retrains": len(variants), "n_pairs": len(noise),
                     "noise_min": min(noise), "noise_median": float(np.median(noise)),
                     "noise_max": max(noise), "original_min": min(signal),
                     "original_median": float(np.median(signal)),
                     "separation": min(signal) / max(noise),
                     "median_ratio": float(np.median(signal) / np.median(noise))})
    dom_noise = [tail_dominance(loss[a], loss[b]) for a, b in itertools.combinations(variants, 2)]
    dom_orig = [tail_dominance(loss_orig, loss[v]) for v in variants]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{cfg.experiment}_noise_floor.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = [f"# Retrain-vs-retrain noise floor ({cfg.experiment}, {len(forget_ids)} forget examples)",
          "", f"{len(variants)} retrained models with independent seeds give {rows[0]['n_pairs']} "
          "retrain-vs-retrain distances (noise); the original model is compared with each "
          "retrained model (signal). `separation` = smallest signal / largest noise: above 1, "
          "the original is outside the whole retrain-vs-retrain spread.", "",
          "| Metric | Noise min | Noise median | Noise max | Original min | Original median "
          "| Separation | Median ratio |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    md += [f"| {r['metric']} | {r['noise_min']:.4f} | {r['noise_median']:.4f} | "
           f"{r['noise_max']:.4f} | {r['original_min']:.4f} | {r['original_median']:.4f} | "
           f"{r['separation']:.2f} | {r['median_ratio']:.1f}x |" for r in rows]
    md += ["", f"Share of raw W1 carried by the 10 largest of {len(forget_ids)} quantile gaps: "
           f"{np.median(dom_noise):.0%} (median, retrain vs retrain), "
           f"{np.median(dom_orig):.0%} (median, original vs retrain).", ""]
    (out / f"{cfg.experiment}_noise_floor.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
