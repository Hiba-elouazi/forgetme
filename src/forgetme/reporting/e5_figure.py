"""E5 figure: distance to the retrained model at every check, and where arms stop. Owner: Hiba (H7).

    python -m forgetme.reporting.e5_figure results/e5_random_curves.jsonl \\
        results/e5_atypical_curves.jsonl --out e5_curves

One row per condition, one column per method. Each grey line is one seed's curve of the
primary distance (the curves' `primary_metric`: W1 of log(1 + loss) under decision 0010,
raw W1 for curves recorded before it); the
dashed line is the transferred fixed budget; markers show where the oracle, MRS with class
x difficulty matching and MRS with class-only matching end (AUC statistic; class x
difficulty is the primary variant, 0007). Lower is closer to retraining. Each panel has its own y-scale; markers
of different arms are dodged by +-10 steps so arms stopping at the same check stay visible.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ORDER = ["finetune", "neggrad_plus", "scrub"]
LABEL = {"finetune": "Fine-tune", "neggrad_plus": "NegGrad+",
         "scrub": "SCRUB (max_epochs 1)"}  # no effective max-step: decision 0013, point 2
# Reference palette (dataviz skill), light mode: the first three categorical slots, which
# validate all-pairs for scatter; shapes as secondary encoding; grey for the seed curves.
STOPS = [("oracle", "Oracle (upper bound)", "#2a78d6", "o", -10),
         ("mrs_classdiff_auc", "MRS, class x difficulty", "#eb6834", "s", 0),
         ("mrs_class_auc", "MRS, class only", "#1baf7a", "^", 10)]
CURVE_GRAY, SURFACE, INK, INK_2, GRID = "#b4b2ab", "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def condition_label(experiment: str, n_forget: int, n_train: int = 50_000) -> str:
    """e5_random / e2_atypical_05 -> "random 1%" / "atypical 5%"."""
    kind = experiment.split("_")[1] if "_" in experiment else experiment
    return f"{kind} {round(100 * n_forget / n_train)}%"


def load(paths: list[Path]) -> list[dict]:
    return [json.loads(line) for p in paths
            for line in p.read_text(encoding="utf-8").splitlines() if line]


def figure(rows: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = {r.get("primary_metric", "w1") for r in rows}
    if len(metrics) > 1:
        raise ValueError(f"curves mix primary metrics {sorted(metrics)}: re-run their arms")
    metric = metrics.pop() if metrics else "w1"
    conditions = list(dict.fromkeys(r["experiment"] for r in rows))
    methods = [m for m in ORDER if any(r["method"] == m for r in rows)]
    fig, axes = plt.subplots(len(conditions), len(methods), squeeze=False,
                             figsize=(4.2 * len(methods), 3.3 * len(conditions)),
                             facecolor=SURFACE)
    for i, cond in enumerate(conditions):
        for j, method in enumerate(methods):
            ax = axes[i][j]
            ax.set_facecolor(SURFACE)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(GRID)
            ax.tick_params(colors=INK_2, labelsize=8)
            ax.grid(color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            runs = [r for r in rows if r["experiment"] == cond and r["method"] == method]
            for r in runs:
                ax.plot(r["steps"], r[metric], color=CURVE_GRAY, linewidth=1.2, zorder=2)
            if runs:
                ax.axvline(runs[0]["stops"]["fixed"], color=INK_2, linestyle="--",
                           linewidth=1, zorder=1)
                ax.annotate("fixed budget", (runs[0]["stops"]["fixed"], 1.0),
                            xycoords=("data", "axes fraction"), xytext=(4, -4),
                            textcoords="offset points", fontsize=7, color=INK_2, va="top")
            for arm, label, color, marker, dodge in STOPS:
                xs, ys = [], []
                for r in runs:
                    k = r["steps"].index(r["stops"][arm])
                    xs.append(r["steps"][k] + dodge)
                    ys.append(r[metric][k])
                ax.scatter(xs, ys, s=46, color=color, marker=marker, edgecolor=SURFACE,
                           linewidth=1.5, zorder=4, label=label if (i, j) == (0, 0) else None)
            n = runs[0]["n_forget"] if runs else 0
            ax.set_title(f"{LABEL[method]}, {condition_label(cond, n)} ({n} forget examples)",
                         fontsize=9, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel(f"{metric} to retrained (lower is better)", fontsize=8,
                              color=INK_2)
            if i == len(conditions) - 1:
                ax.set_xlabel("Unlearning step", fontsize=8, color=INK_2)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper center", ncol=3,
               frameon=False, fontsize=8, labelcolor=INK, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Each grey line is one seed; markers show where each arm stops",
                 fontsize=9, color=INK_2, x=0.01, y=0.955, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("curves", nargs="+")
    p.add_argument("--out", default="e5_curves")
    args = p.parse_args(argv)
    paths = [Path(c) for c in args.curves]
    out = paths[0].parent / "figures" / f"{args.out}.png"
    figure(load(paths), out)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
