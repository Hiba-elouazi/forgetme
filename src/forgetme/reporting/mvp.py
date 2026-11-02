"""The week-4 minimum viable result (proposal 10.1): one table, two figures. Owner: Hiba (H7).

    python -m forgetme.reporting.mvp

Reads results/e1_mvp.jsonl and results/e3_convex.jsonl and writes
results/summary/mvp.md (tracked) and results/figures/mvp_forgetting.png and
mvp_cost.png. Every seed is plotted; summaries are mean [min, max] over seeds.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ORDER = ["original", "retrain", "retrain_noise_floor", "finetune", "neggrad_plus", "scrub"]
LABEL = {"original": "Original", "retrain": "Retrain (oracle)",
         "retrain_noise_floor": "Second retrain (noise floor)", "finetune": "Fine-tune",
         "neggrad_plus": "NegGrad+",
         "scrub": "SCRUB (max_epochs 1)",  # no effective max-step: decision 0013, point 2
         "ssd": "SSD (stretch, 0018)"}
# Reference palette (dataviz skill), light mode: first three categorical slots, which
# validate all-pairs for scatter; grays for the two reference models; text tokens.
SERIES = {"finetune": "#2a78d6", "neggrad_plus": "#eb6834", "scrub": "#1baf7a"}
REFERENCE_GRAY, SURFACE = "#8a8984", "#fcfcfb"
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
TABLE_COLUMNS = [  # (row key, header, format)
    ("acc_forget", "Forget acc", "{:.3f}"), ("acc_test", "Test acc", "{:.3f}"),
    ("mia_auc_forget", "Loss AUC", "{:.3f}"), ("tail_forget", "Tail share", "{:.3f}"),
    ("w1_forget_vs_retrain", "W1 to retrain", "{:.3f}"),
    ("w1log_forget_vs_retrain", "W1 log1p", "{:.3f}"),  # proposed primary (decision 0010)
    ("agree_forget_vs_retrain", "Agreement on F", "{:.3f}"),  # proposal 10.1 (N4)
    ("ks_forget_vs_retrain", "KS to retrain", "{:.3f}"),
    ("cost_fraction", "Cost / retrain", "{:.1%}"), ("cost_seconds", "Seconds", "{:.0f}"),
]


NOTES = "\n## Reading"  # hand-written section at the end of a summary, kept on rebuild


def keep_notes(path: Path, md: str) -> str:
    """The generated summary, followed by the hand-written NOTES section the old file had.

    Readings of a result are written by people, under a `## Reading` heading at the end
    of its summary; rebuilding the numbers must not delete them.
    """
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    at = old.find(NOTES)
    return md if at < 0 else md.rstrip("\n") + "\n" + old[at:]


def load(path: Path) -> list[dict]:
    """Result rows, keeping only the LATEST row per (method, params, seed).

    The runner appends: when a code or metric version changes, a re-run adds a new row
    for the same run instead of replacing the old one, and counting both would double
    the seeds and mix stale metrics into the summary.
    """
    if not path.exists():
        return []
    return dedupe(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                  if line)


def dedupe(rows) -> list[dict]:
    """The latest row per (method, params, seed), in the order of the latest rows, from
    the latest version of the config only: when a config changes a method's parameters
    (SCRUB's budget, decision 0013), its old rows have other params and would otherwise
    be counted as extra seeds."""
    rows = list(rows)
    hashes = [r["config_hash"] for r in rows if "config_hash" in r]
    if hashes:
        rows = [r for r in rows if r.get("config_hash", hashes[-1]) == hashes[-1]]
    latest: dict[tuple, dict] = {}
    for row in rows:
        key = (row["method"], json.dumps(row.get("params", {}), sort_keys=True), row["seed"])
        latest.pop(key, None)  # re-insert so the order follows the latest rows
        latest[key] = row
    return list(latest.values())


def with_cost_fraction(rows: list[dict]) -> list[dict]:
    """Passes relative to retraining the same seed: hardware-independent cost."""
    retrain = {r["seed"]: r["cost_passes"] for r in rows if r["method"] == "retrain"}
    for r in rows:
        if r["seed"] in retrain and r["method"] != "original":
            r["cost_fraction"] = r["cost_passes"] / retrain[r["seed"]]
    return rows


# A run whose weights went to NaN (SCRUB at 5% and 10%, decision 0015) reports NaN losses
# and distances, but finite and misleading accuracies and attack scores: chance accuracy,
# and a loss-attack AUC of exactly 0.5 because every NaN loss ties. Any of these keys being
# non-finite marks the whole run (runner rows and E5 arm rows) as diverged.
DIVERGENCE_KEYS = ("loss_forget", "loss_test", "w1_forget_vs_retrain",
                   "w1log_forget_vs_retrain", "primary", "w1", "w1_log1p")


def diverged(row: dict) -> bool:
    """True if any loss or distance the run reports is not finite (decision 0015)."""
    return any(isinstance(row.get(k), (int, float)) and not math.isfinite(row[k])
               for k in DIVERGENCE_KEYS)


def value(row: dict, key: str) -> float | None:
    """row[key], or NaN for a diverged run, so that `summarize` leaves the run out of every
    column and counts it, rather than averaging its chance-level accuracy or AUC of 0.5."""
    v = row.get(key)
    return float("nan") if v is not None and diverged(row) else v


def summarize(values: list[float], fmt: str) -> str:
    """mean [min, max] of the finite values, with any non-finite (diverged) runs counted.

    A run whose weights went to NaN (SCRUB at 5% and 10%: issue #24, decision 0015) is
    reported as diverged, never averaged into the others or silently dropped.
    """
    if not values:
        return "–"
    v = np.asarray(values, dtype=float)
    ok = v[np.isfinite(v)]
    if len(ok) == 0:
        return f"diverged ({len(v)} of {len(v)})"
    out = (fmt.format(ok[0]) if len(ok) == 1 else
           f"{fmt.format(ok.mean())} [{fmt.format(ok.min())}, {fmt.format(ok.max())}]")
    return out + (f" ({len(v) - len(ok)} of {len(v)} diverged)" if len(ok) < len(v) else "")


def table(rows: list[dict]) -> str:
    methods = [m for m in ORDER if any(r["method"] == m for r in rows)]
    head = "| Method | Seeds | " + " | ".join(h for _, h, _ in TABLE_COLUMNS) + " |"
    lines = [head, "|" + " --- |" * (len(TABLE_COLUMNS) + 2)]
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        cells = [summarize([value(r, k) for r in rs if k in r], fmt)
                 for k, _, fmt in TABLE_COLUMNS]
        lines.append(f"| {LABEL[m]} | {len(rs)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def convex_table(rows: list[dict]) -> str:
    by = {(r["method"], r["seed"]): r for r in rows}
    lines = ["| Seed | Distance closed | Retained gradient drop | Newton request | Retrain |",
             "| --- | --- | --- | --- | --- |"]
    for seed in sorted({r["seed"] for r in rows}):
        n, o, rt = by.get(("newton", seed)), by.get(("original", seed)), by.get(("retrain", seed))
        if not (n and o and rt):
            continue
        drop = o["convex_retain_grad_norm"] / n["convex_retain_grad_norm"]
        lines.append(f"| {seed} | {1 - n['convex_dist_vs_original']:.1%} | {drop:.1f}x | "
                     f"{n['cost_seconds']:.2f} s | {rt['cost_seconds']:.1f} s |")
    return "\n".join(lines)


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def figure_forgetting(rows: list[dict], out: Path) -> None:
    import matplotlib.pyplot as plt

    panels = [("acc_forget", "Forget-set accuracy"),
              ("tail_forget", "Tail share (forget losses above\nH_eval's 90th percentile)"),
              ("w1_forget_vs_retrain", "W1 distance to the retrained\nmodel's forget losses")]
    methods = [m for m in ORDER if any(r["method"] == m for r in rows)]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), facecolor=SURFACE)
    for ax, (key, title) in zip(axes, panels, strict=True):
        _style(ax)
        for ref, style in (("retrain", "--"), ("retrain_noise_floor", ":")):
            target = [r[key] for r in rows if r["method"] == ref and key in r]
            if target and (ref == "retrain" or key.endswith("_vs_retrain")):
                ax.axhline(np.mean(target), color=REFERENCE_GRAY, linestyle=style, linewidth=1.2)
                ax.annotate("retrain" if ref == "retrain" else "noise floor",
                            (len(methods) - 0.5, np.mean(target)), color=INK_2, fontsize=8,
                            ha="right", va="bottom")
        for i, m in enumerate(methods):
            vals = [r[key] for r in rows if r["method"] == m and key in r]
            if not vals:
                continue
            jitter = np.linspace(-0.12, 0.12, len(vals)) if len(vals) > 1 else [0.0]
            color = SERIES.get(m, REFERENCE_GRAY)
            ax.scatter(i + np.asarray(jitter), vals, s=55, color=color, edgecolor=SURFACE,
                       linewidth=1.5, zorder=3)
            ax.hlines(np.mean(vals), i - 0.25, i + 0.25, color=INK, linewidth=2, zorder=4)
        ax.set_xticks(range(len(methods)), [LABEL[m] for m in methods], rotation=20,
                      ha="right", color=INK)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    fig.suptitle("Random 1% forget sets: each dot is one seed, the bar is the mean",
                 fontsize=10, color=INK_2, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def figure_cost(rows: list[dict], out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    def mean_w1(method: str) -> float | None:
        vals = [r["w1_forget_vs_retrain"] for r in rows
                if r["method"] == method and "w1_forget_vs_retrain" in r]
        return float(np.mean(vals)) if vals else None

    # references as labelled lines, so the crowded low-cost corner holds only the methods
    for m, style in (("original", "--"), ("retrain_noise_floor", ":")):
        level = mean_w1(m)
        if level is not None:
            ax.axhline(level, color=REFERENCE_GRAY, linestyle=style, linewidth=1.2, zorder=1)
            ax.annotate(f"{LABEL[m]}, mean", (1.0, level), xytext=(0, 4),
                        textcoords="offset points", color=INK_2, fontsize=8, ha="right",
                        va="bottom")
    if mean_w1("retrain") is not None:
        ax.scatter([1.0], [0.0], s=55, color=REFERENCE_GRAY, edgecolor=SURFACE,
                   linewidth=1.5, zorder=3)
        ax.annotate(LABEL["retrain"], (1.0, 0.0), xytext=(0, 8), textcoords="offset points",
                    color=INK_2, fontsize=8, ha="right", va="bottom")
    # identity: hue plus marker shape plus legend, never colour alone
    for (m, color), marker in zip(SERIES.items(), ("o", "s", "^"), strict=True):
        rs = [r for r in rows if r["method"] == m and "cost_fraction" in r]
        if not rs:
            continue
        ax.scatter([r["cost_fraction"] for r in rs], [r["w1_forget_vs_retrain"] for r in rs],
                   s=60, color=color, marker=marker, edgecolor=SURFACE, linewidth=1.5,
                   zorder=3, label=LABEL[m])
    ax.set_xlim(-0.03, 1.05)
    ax.set_ylim(bottom=-0.01)
    ax.set_xlabel("Compute, as a fraction of one retraining (example passes)", color=INK_2)
    ax.set_ylabel("W1 distance to retrained (lower is better)", color=INK_2)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="center right")
    ax.set_title("Closeness to retraining against cost, every seed", fontsize=10, color=INK,
                 loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", default="results")
    args = p.parse_args(argv)
    root = Path(args.results)
    e1, e3 = load(root / "e1_mvp.jsonl"), load(root / "e3_convex.jsonl")
    if not e1:
        raise SystemExit("No E1 rows: run `python -m forgetme.runner configs/e1_mvp.yaml`")
    print(write(root, e1, e3))


def write(root: Path, e1: list[dict], e3: list[dict]) -> str:
    """mvp.md and the two figures from deduplicated E1 and E3 rows; returns the table."""
    e1 = with_cost_fraction(e1)
    (root / "summary").mkdir(parents=True, exist_ok=True)
    (root / "figures").mkdir(parents=True, exist_ok=True)
    md = ["# MVP result (proposal 10.1)", "",
          "Fashion-MNIST, random 1% forget sets (500 examples), mean [min, max] over seeds.",
          "Tail share: forget losses above H_eval's 90th loss percentile (0.10 = looks "
          "never seen; decision 0005). W1 is the primary metric (decision 0006). Cost: "
          "example passes relative to retraining.", "",
          table(e1), ""]
    if e3:
        md += ["## Convex track: Newton removal vs the exact retrained optimum (l2 = 1)", "",
               convex_table(e3), ""]
    md += ["Figures: `results/figures/mvp_forgetting.png`, `results/figures/mvp_cost.png` "
           "(regenerate with `python -m forgetme.reporting.build`)."]
    out = root / "summary" / "mvp.md"
    out.write_text(keep_notes(out, "\n".join(md) + "\n"), encoding="utf-8")
    figure_forgetting(e1, root / "figures" / "mvp_forgetting.png")
    figure_cost(e1, root / "figures" / "mvp_cost.png")
    return "\n".join(md)


if __name__ == "__main__":
    main()
