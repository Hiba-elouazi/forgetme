"""Gate G1 (memorization signal) from the cached E1 models. Owner: Hiba (H7).

    python -m forgetme.reporting.gate_g1 configs/e1_mvp.yaml

For each seed, compares the original and the retrained model on the random 1% forget
set against H_eval:

* G1 as written in the proposal: loss-threshold AUC of the original above the
  retrained model's, with non-overlapping example-bootstrap 95% intervals;
* the paired AUC difference (both models scored on the same resampled examples);
* the tail statistic: the share of forget examples whose loss exceeds the 90th
  percentile of H_eval losses (0.10 when forget and never-seen data look alike).

Writes one row per seed to results/summary/gate_g1.csv.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from forgetme.config import load_config
from forgetme.data.datasets import normalization_stats, to_dataset
from forgetme.evaluation import mia
from forgetme.evaluation.utility import accuracy, per_example_loss
from forgetme.models import build_model
from forgetme.models.cache import ModelCache
from forgetme.runner import _spec, load_data, make_forget_ids

TAIL_Q = 0.9


def tail_share(forget_loss: np.ndarray, ref_loss: np.ndarray, q: float = TAIL_Q) -> float:
    return float((forget_loss > np.quantile(ref_loss, q)).mean())


def bootstrap(stat, forget: list[np.ndarray], ref: list[np.ndarray], n_boot: int = 2000,
              seed: int = 0) -> tuple[float, float]:
    """95% interval; every array in `forget` (and in `ref`) is resampled with the same
    indices, so statistics comparing two models are paired."""
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        i = rng.integers(0, len(forget[0]), len(forget[0]))
        j = rng.integers(0, len(ref[0]), len(ref[0]))
        stats.append(stat([a[i] for a in forget], [b[j] for b in ref]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Gate G1 from cached E1 models")
    p.add_argument("config", nargs="?", default="configs/e1_mvp.yaml")
    p.add_argument("--n-boot", type=int, default=2000)
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    raw, splits = load_data(cfg)
    mean, std = normalization_stats(raw.x_train[splits.h_cal])
    cache = ModelCache(Path(cfg.artifacts_dir) / "models")

    def ds(ids):
        return to_dataset(raw.x_train, raw.y_train, ids, mean, std)

    def load(spec):
        key = cache.key(spec)
        if not cache.has(key):
            raise SystemExit(f"Missing cached model {spec['role']} seed {spec['seed']}: "
                             f"run `python -m forgetme.runner {args.config}` first")
        return cache.load(key, build_model(cfg.model.arch))[0]

    h_eval, train = ds(splits.h_eval), ds(splits.train)
    rows = []
    for seed in cfg.seeds:
        forget_ids = make_forget_ids(cfg, raw, splits, seed)
        forget = ds(forget_ids)
        orig = load(_spec(cfg, splits, "original", seed))
        retr = load(_spec(cfg, splits, "retrain-oracle", seed, forget_ids))
        of, oe = per_example_loss(orig, forget).numpy(), per_example_loss(orig, h_eval).numpy()
        rf, re_ = per_example_loss(retr, forget).numpy(), per_example_loss(retr, h_eval).numpy()

        def auc(f, r):
            return mia.auc(-f[0], -r[0])

        o_ci = bootstrap(auc, [of], [oe], args.n_boot)
        r_ci = bootstrap(auc, [rf], [re_], args.n_boot)
        d_ci = bootstrap(lambda f, r: mia.auc(-f[0], -r[0]) - mia.auc(-f[1], -r[1]),
                         [of, rf], [oe, re_], args.n_boot)
        t_ci = bootstrap(lambda f, r: tail_share(f[1], r[1]) - tail_share(f[0], r[0]),
                         [of, rf], [oe, re_], args.n_boot)
        row = {
            "seed": seed, "n_forget": len(forget_ids),
            "train_acc_original": accuracy(orig, train),
            "auc_original": mia.auc(-of, -oe), "auc_original_lo": o_ci[0],
            "auc_original_hi": o_ci[1],
            "auc_retrain": mia.auc(-rf, -re_), "auc_retrain_lo": r_ci[0],
            "auc_retrain_hi": r_ci[1],
            "g1_as_written": o_ci[0] > r_ci[1],
            "auc_diff_paired": mia.auc(-of, -oe) - mia.auc(-rf, -re_),
            "auc_diff_lo": d_ci[0], "auc_diff_hi": d_ci[1],
            "tail_original": tail_share(of, oe), "tail_retrain": tail_share(rf, re_),
            "tail_diff_lo": t_ci[0], "tail_diff_hi": t_ci[1],
        }
        rows.append(row)
        print(f"seed {seed}: AUC {row['auc_original']:.3f} [{o_ci[0]:.3f}, {o_ci[1]:.3f}] vs "
              f"retrain {row['auc_retrain']:.3f} [{r_ci[0]:.3f}, {r_ci[1]:.3f}] -> G1 as written "
              f"{'PASS' if row['g1_as_written'] else 'FAIL'}; paired diff "
              f"{row['auc_diff_paired']:+.3f} [{d_ci[0]:+.3f}, {d_ci[1]:+.3f}]; tail share "
              f"{row['tail_original']:.3f} vs {row['tail_retrain']:.3f} (null {1 - TAIL_Q:.2f}), "
              f"retrain minus original [{t_ci[0]:+.3f}, {t_ci[1]:+.3f}]; train acc "
              f"{row['train_acc_original']:.4f}")
    out = Path(cfg.results_dir) / "summary" / "gate_g1.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
