"""Picture of atypical forget examples for visual inspection (N6). Owner: Nourhane.

    python -m forgetme.data.inspect_atypical configs/e1_mvp.yaml --seed 0 --n 50

Draws the seed's atypical 1% forget set (hardest within-class difficulty quintile) and
saves `n` of them, with their label and out-of-sample loss, to
results/summary/atypical_seed<seed>.png. The proposal's risk table asks for 50 to be
inspected: if most look mislabelled, atypical deletion is a label-noise study rather
than a privacy one, and the report must say so.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from forgetme.config import load_config
from forgetme.runner import difficulty_scores, load_data, make_forget_ids
from forgetme.seeding import derive_seed

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt",
           "Sneaker", "Bag", "Ankle boot"]


def main(argv: list[str] | None = None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = argparse.ArgumentParser(description="Save a grid of atypical forget examples")
    p.add_argument("config", nargs="?", default="configs/e1_mvp.yaml")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--fraction", type=float, default=0.01)
    p.add_argument("--out", default="results/summary")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    cfg.forget = replace(cfg.forget, type="atypical", fraction=args.fraction)
    raw, splits = load_data(cfg)
    scores = difficulty_scores(cfg, raw, splits, args.seed)
    ids = make_forget_ids(cfg, raw, splits, args.seed)
    rng = np.random.default_rng(derive_seed("inspect-atypical", args.seed))
    shown = np.sort(rng.choice(ids, min(args.n, len(ids)), replace=False))
    shown = shown[np.argsort(raw.y_train[shown], kind="stable")]  # grouped by class

    cols = 10
    rows = int(np.ceil(len(shown) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.9))
    for ax in np.ravel(axes):
        ax.axis("off")
    loss = scores.lookup(shown, "loss")
    for k, (i, ax) in enumerate(zip(shown, np.ravel(axes), strict=False)):
        ax.imshow(raw.x_train[i], cmap="gray_r")
        ax.set_title(f"#{k + 1} {CLASSES[raw.y_train[i]]}\nloss {loss[k]:.1f}", fontsize=7)
    fig.suptitle(f"Atypical forget examples (seed {args.seed}, hardest within-class quintile, "
                 f"{len(shown)} of {len(ids)})", fontsize=10)
    fig.tight_layout()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"atypical_seed{args.seed}.png"
    fig.savefig(path, dpi=110)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
