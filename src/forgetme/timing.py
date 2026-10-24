"""E0: measure seconds per epoch and apply the gate G0 resize rule. Owner: Hiba.

    python -m forgetme.timing --epochs 2 --threads 4            # on Fashion-MNIST
    python -m forgetme.timing --dataset synthetic --epochs 1    # quick check, no download
    python -m forgetme.timing --logreg --l2 1e-3                # convex track: fit + Hessian

Run it on BOTH laptops with the thread count you will use for experiments, then copy
the printed line into docs/decisions/0002-compute-budget.md.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from forgetme.config import ModelConfig
from forgetme.data.datasets import (
    load_fashion_mnist,
    make_synthetic,
    normalization_stats,
    to_dataset,
)
from forgetme.data.splits import load_splits, proportional_splits
from forgetme.evaluation.cost import environment
from forgetme.models.logreg import LogReg, features, fit, hessian
from forgetme.models.train import init_and_train

FULL_TRAINING_EQUIVALENTS = 100  # proposal section 6.7
FULL_TRAIN_SIZE = 50_000


def g0_decision(seconds_per_full_epoch: float) -> str:
    if seconds_per_full_epoch > 120:
        return "G0: >120 s/epoch -> D_train 30k, pool 12k, E4 at 8 models per side, drop atypical 10%"
    if seconds_per_full_epoch > 60:
        return "G0: >60 s/epoch -> cut D_train to 30k and the pool to 12k"
    return "G0: keep the planned sizes"


def logreg_check(data, l2: float, threads: int) -> dict:
    """Week-1 convex check: the fit must reach a gradient norm below 1e-8 on D_train."""
    torch.set_num_threads(threads)
    z, y = features(data.x), data.y
    model, start = LogReg(), time.perf_counter()
    gnorm = fit(model, z, y, l2=l2)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    hessian(model.theta.detach(), z, l2)
    with torch.no_grad():
        acc = float(((z @ model.theta.T).argmax(1) == y).double().mean())
    return {"l2": l2, "gradient_norm": gnorm, "passes_1e-8": gnorm < 1e-8,
            "train_accuracy": acc, "fit_seconds": fit_seconds,
            "hessian_seconds": time.perf_counter() - start}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="E0 timing for gate G0")
    p.add_argument("--dataset", default="fashion_mnist", choices=["fashion_mnist", "synthetic"])
    p.add_argument("--data-root", default="data")
    p.add_argument("--splits", default="splits/v1.json")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--planned-epochs", type=int, default=25)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--logreg", action="store_true", help="time the convex track instead")
    p.add_argument("--l2", type=float, default=1e-3)
    args = p.parse_args(argv)

    if args.dataset == "synthetic":
        raw, splits = make_synthetic(3000, 600), proportional_splits(3000, 600)
    else:
        raw, splits = load_fashion_mnist(args.data_root), load_splits(args.splits)
    mean, std = normalization_stats(raw.x_train[splits.h_cal])
    data = to_dataset(raw.x_train, raw.y_train, splits.train, mean, std)
    out = Path("results") / "e0_timing.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.logreg:
        record = {"track": "logreg", **logreg_check(data, args.l2, args.threads),
                  "examples": len(data), "env": environment()}
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(f"logreg l2={args.l2:g}: gradient norm {record['gradient_norm']:.1e} "
              f"({'PASS' if record['passes_1e-8'] else 'FAIL'} < 1e-8), train accuracy "
              f"{record['train_accuracy']:.4f}, fit {record['fit_seconds']:.0f} s, one "
              f"Hessian {record['hessian_seconds']:.1f} s")
        return

    cfg = ModelConfig(epochs=args.epochs, batch_size=args.batch_size)
    result = init_and_train("cnn_small", data, cfg, seed=0, threads=args.threads)
    steady = result.seconds_per_epoch[1:] or result.seconds_per_epoch  # skip warm-up epoch
    per_epoch = sum(steady) / len(steady)
    per_full_epoch = per_epoch * FULL_TRAIN_SIZE / len(data)
    hours = FULL_TRAINING_EQUIVALENTS * args.planned_epochs * per_full_epoch / 3600
    record = {"examples": len(data), "seconds_per_epoch": per_epoch,
              "seconds_per_full_epoch": per_full_epoch,
              "projected_cpu_hours_total": hours, "decision": g0_decision(per_full_epoch),
              "peak_rss_mb": result.cost.peak_rss_mb, "env": environment()}
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(f"{per_full_epoch:.1f} s per 50k-example epoch; about {hours:.1f} CPU-hours for the "
          f"whole plan at {args.planned_epochs} epochs; {record['decision']}")


if __name__ == "__main__":
    main()
