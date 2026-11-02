"""E2 main grid: methods vs retraining by forget-set type and size. Owner: Hiba (H7).

Rebuilt by `python -m forgetme.reporting.build` from the runner sources of the grid:
`e1_mvp` (random 1%, the sixth cell) and `e2_<type>_<percent>` (configs/e2/). Writes
results/summary/e2_grid.md:

* the distance to retraining as a multiple of the cell's noise floor (W1 of log(1 +
  loss) on the forget set, the primary metric, decision 0010), per method and cell: the
  at-a-glance view for RQ2 (forget set) and RQ6 (random vs atypical);
* per cell, mean [min, max] over seeds: forget accuracy, test-accuracy gap to the
  retrained model (RQ3), loss-attack AUC next to the retrained model's and TPR at 1% FPR
  (RQ1), W1 and test agreement next to their noise floors (RQ2), and cost in passes
  relative to retraining (RQ5).

Every comparison is paired by seed within a cell (the same original, forget set and
retrained model). The runner trains a second retrain for every seed (`runner.refs()`,
issue #24), so each seed's distance is divided by its own noise floor, as the replication
tool does; a seed without one falls back to the cell's mean floor. A diverged run (NaN
losses: SCRUB at 5% and 10%, decision 0015) is counted by `summarize`, never dropped.

SSD, the stretch method (decision 0018), runs as its own sources `e2ssd_<type>_<percent>`
against the same cached originals and retrained models; only their `ssd` rows join the
cell, and its row appears only once one has run.
"""

from __future__ import annotations

import re

import numpy as np

from forgetme.reporting.mvp import LABEL, diverged, summarize

METHODS = ["original", "finetune", "neggrad_plus", "scrub", "ssd"]
CELL = re.compile(r"e2(ssd)?_(random|atypical)_(\d+)$")
TYPES = ["random", "atypical"]
PER_CELL = [  # (key, header, format)
    ("forget_acc", "Forget acc", "{:.3f}"), ("retrain_forget_acc", "Retrain's", "{:.3f}"),
    ("test_gap", "Test acc - retrain's", "{:+.3f}"),
    ("auc", "Loss AUC", "{:.3f}"), ("retrain_auc", "Retrain's", "{:.3f}"),
    ("tpr1", "TPR @ 1% FPR", "{:.3f}"),
    ("w1log", "W1 log1p to retrain", "{:.3f}"), ("x_floor", "x floor", "{:.1f}"),
    ("agree_test", "Test agreement", "{:.4f}"),
    ("cost", "Cost / retrain", "{:.1%}")]


def cell_of(source: str) -> tuple[str, int] | None:
    """(forget-set type, percent) of a grid source; None for other sources."""
    if source == "e1_mvp":
        return "random", 1
    m = CELL.match(source)
    return (m.group(2), int(m.group(3))) if m else None


def cells(sources: dict[str, list[dict]]) -> dict[tuple[str, int], list[dict]]:
    """Rows per cell, ordered by type then size: a core source's rows, plus the `ssd` rows
    of the cell's SSD source (its other rows repeat the core source's, decision 0018)."""
    cells: dict[tuple[str, int], list[dict]] = {}
    for source in sorted(sources, key=lambda s: "ssd" in s):  # core sources first
        cell = cell_of(source)
        if cell is not None:
            rows = sources[source]
            if source.startswith("e2ssd_"):
                rows = [r for r in rows if r["method"] == "ssd"]
            cells.setdefault(cell, []).extend(rows)
    return dict(sorted(cells.items(), key=lambda c: (TYPES.index(c[0][0]), c[0][1])))


def _floor(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def per_seed(rows: list[dict]) -> tuple[dict[str, list[dict]], dict[str, float | None]]:
    """({method: one record per seed}, the cell's noise floors), from deduplicated rows."""
    floors = {"w1log": _floor(rows, "w1log_forget_noise_floor"),
              "agree_test": _floor(rows, "agree_test_noise_floor")}
    retrain = {r["seed"]: r for r in rows if r["method"] == "retrain"}
    out: dict[str, list[dict]] = {}
    for r in rows:
        rt = retrain.get(r["seed"])
        if r["method"] not in METHODS or rt is None:
            continue
        w1log = r.get("w1log_forget_vs_retrain")
        floor = r.get("w1log_forget_noise_floor") or floors["w1log"]  # own seed's floor
        rec = {
            "seed": r["seed"],
            "forget_acc": r["acc_forget"], "retrain_forget_acc": rt["acc_forget"],
            "test_gap": r["acc_test"] - rt["acc_test"],
            "auc": r["mia_auc_forget"], "retrain_auc": rt["mia_auc_forget"],
            "tpr1": r.get("mia_tpr1_forget"),
            "w1log": w1log,
            "x_floor": w1log / floor if w1log is not None and floor else None,
            "agree_test": r.get("agree_test_vs_retrain"),
            "cost": (None if r["method"] == "original"
                     else r["cost_passes"] / rt["cost_passes"])}
        if diverged(r):  # decision 0015: out of every column, counted by `summarize`
            rec = {k: (v if k == "seed" else float("nan")) for k, v in rec.items()}
        out.setdefault(r["method"], []).append(rec)
    return out, floors


_cells = cells  # former private name, kept until #43's figures call `cells`


def _cell_name(cell: tuple[str, int]) -> str:
    return f"{cell[0]} {cell[1]}%"


def _fmt(records: list[dict], key: str, fmt: str) -> str:
    vals = [r[key] for r in records if r.get(key) is not None]
    return summarize(vals, fmt) if vals else "–"


def _n_seeds(recs: dict[str, list[dict]]) -> int:
    return len({r["seed"] for rs in recs.values() for r in rs})


def report(sources: dict[str, list[dict]]) -> str:
    """Markdown summary of the grid (sources: name -> deduplicated runner rows)."""
    data = {cell: per_seed(rows) for cell, rows in cells(sources).items()}
    shown = [m for m in METHODS if m != "ssd" or any(m in recs for recs, _ in data.values())]
    names = [_cell_name(c) for c in data]
    md = ["# E2: methods vs retraining across forget sets (RQ1-RQ3, RQ5, RQ6)", "",
          "Mean [min, max] over seeds, each method paired by seed with the retrained model "
          "of the same forget set. The noise floor is the distance between two retrained "
          "models of the same cell and seed; the cell's mean floor is shown. The "
          "retrained model's AUC, not 0.5, is the target for membership. Cells: "
          + ", ".join(f"{n} ({_n_seeds(data[c][0])} seeds)"
                      for n, c in zip(names, data, strict=True)) + ".", "",
          "## Distance to retraining, in noise floors (primary metric: W1 of log(1 + loss) "
          "on the forget set)", "",
          "| Method | " + " | ".join(names) + " |", "|" + " --- |" * (len(names) + 1)]
    md.append("| Noise floor (W1 log1p) | " + " | ".join(
        "–" if f["w1log"] is None else f"{f['w1log']:.3f}" for _, f in data.values()) + " |")
    for method in shown:
        md.append(f"| {LABEL[method]} | " + " | ".join(
            _fmt(recs.get(method, []), "x_floor", "{:.1f}") for recs, _ in data.values())
            + " |")
    for cell, (recs, floors) in data.items():
        agree = floors["agree_test"]
        md += ["", f"## {_cell_name(cell)}", "",
               "Noise floor: W1 log1p "
               + ("–" if floors["w1log"] is None else f"{floors['w1log']:.3f}")
               + ", test agreement " + ("–" if agree is None else f"{agree:.4f}") + ".", "",
               "| Method | " + " | ".join(h for _, h, _ in PER_CELL) + " |",
               "|" + " --- |" * (len(PER_CELL) + 1)]
        for method in METHODS:
            if method in recs:
                md.append(f"| {LABEL[method]} | " + " | ".join(
                    _fmt(recs[method], k, f) for k, _, f in PER_CELL) + " |")
    return "\n".join(md) + "\n"
