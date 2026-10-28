"""E5 summary and the pre-registered success criterion (proposal 7.5). Owner: Hiba (H7).

    python -m forgetme.reporting.e5 results/e5_random_arms.jsonl
    python -m forgetme.reporting.e5 results/e2_*_arms.jsonl --out e2_all   # all conditions

Per method and arm: W1 to the retrained model, forget accuracy, retained-probe accuracy,
compute relative to one retraining, the step the arm ends at, and the share of the
fixed-budget-to-oracle W1 gap it closes; mean [min, max] over seeds. Then the criterion:
for at least two of the three methods, MRS with difficulty matching closes at least half
of that gap, computed on the seed-averaged W1 (a ratio of means: per-seed ratios explode
when the fixed budget and the oracle nearly tie), without more compute than the fixed
budget. Decision 0007 has
not settled the statistic, so the criterion is evaluated for each MRS-with-difficulty
variant and labelled; nothing is chosen here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ["fixed", "oracle", "scrub_r", "mrs_class_auc", "mrs_classdiff_auc", "mrs_class_tail",
        "mrs_classdiff_tail"]
# Our tuned SCRUB takes no effective max-step (decision 0013, point 2): say so where it is read
HEADING = {"scrub": "scrub (max_epochs 1: no effective max-step, decision 0013)"}
COLUMNS = [("w1", "W1 to retrain", "{:.3f}"), ("forget_acc", "Forget acc", "{:.3f}"),
           ("probe_acc", "Retain probe", "{:.3f}"), ("cost_fraction", "Cost / retrain", "{:.1%}"),
           ("step", "Stop step", "{:.0f}"), ("gap_closed", "Gap closed", "{:.0%}")]


def _fmt(values: list[float], fmt: str) -> str:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return "–"
    if len(v) == 1:
        return fmt.format(v[0])
    return f"{fmt.format(v.mean())} [{fmt.format(v.min())}, {fmt.format(v.max())}]"


def criterion(rows: list[dict], arm: str) -> tuple[bool, list[str]]:
    """Section 7.5: >= 2 of 3 methods with mean gap closed >= 0.5 at no more compute."""
    lines, passed = [], 0
    for method in sorted({r["method"] for r in rows}):
        rs = {((r["experiment"], r["seed"]), r["arm"]): r for r in rows
              if r["method"] == method}  # a run = (condition, seed)
        seeds = sorted({s for s, a in rs if a == arm})
        if not seeds:
            lines.append(f"- {method}: {arm} not recorded")
            continue
        w1 = {a: float(np.mean([rs[(s, a)]["w1"] for s in seeds]))
              for a in ("fixed", "oracle", arm)}
        gap = w1["fixed"] - w1["oracle"]
        closed = (w1["fixed"] - w1[arm]) / gap if gap > 1e-12 else float("nan")
        cost_ok = all(rs[(s, arm)]["cost_fraction"] <= rs[(s, "fixed")]["cost_fraction"] + 1e-12
                      for s in seeds)
        ok = bool(np.isfinite(closed)) and closed >= 0.5 and cost_ok
        passed += ok
        lines.append(f"- {method}: W1 fixed {w1['fixed']:.3f}, oracle {w1['oracle']:.3f}, "
                     f"{arm} {w1[arm]:.3f} -> gap closed {closed:.0%} ({len(seeds)} runs), "
                     f"compute {'within' if cost_ok else 'ABOVE'} the fixed budget "
                     f"-> {'meets' if ok else 'does not meet'}")
    return passed >= 2, lines


def report(rows: list[dict]) -> str:
    methods = sorted({r["method"] for r in rows})
    conditions = sorted({(r["experiment"], r["n_forget"]) for r in rows})
    md = ["# E5: stopping arms (proposal 7.5)", "",
          "Conditions: " + ", ".join(f"{e} ({n} forget examples)" for e, n in conditions)
          + f"; seeds {sorted({r['seed'] for r in rows})}. Mean [min, max] over all runs "
          "(condition x seed). Gap closed: share of the fixed-budget-to-oracle W1 gap "
          "(decisions 0008, 0009). The oracle arm is an upper bound, unavailable in "
          "practice.", ""]
    for method in methods:
        md += [f"## {HEADING.get(method, method)}", "",
               "| Arm | " + " | ".join(h for _, h, _ in COLUMNS) + " |",
               "|" + " --- |" * (len(COLUMNS) + 1)]
        for arm in ARMS:
            rs = [r for r in rows if r["method"] == method and r["arm"] == arm]
            if rs:
                md.append(f"| {arm} | " + " | ".join(_fmt([r.get(k) for r in rs], f)
                                                      for k, _, f in COLUMNS) + " |")
        reasons = [r["reason"] for r in rows if r["method"] == method
                   and r["arm"].startswith("mrs")]
        md += ["", "MRS stop reasons: " + ", ".join(f"{k} x{reasons.count(k)}"
                                                    for k in sorted(set(reasons))), ""]
    md += ["## Pre-registered success criterion (7.5)", ""]
    for arm in ("mrs_classdiff_auc", "mrs_classdiff_tail"):
        ok, lines = criterion(rows, arm)
        md += [f"**{arm}: {'MET' if ok else 'NOT MET'}**", "", *lines, ""]
    return "\n".join(md) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("results", nargs="*", default=["results/e5_random_arms.jsonl"])
    p.add_argument("--out", default=None, help="summary name (default: the file's stem)")
    args = p.parse_args(argv)
    paths = [Path(r) for r in args.results]
    rows = [json.loads(line) for path in paths
            for line in path.read_text(encoding="utf-8").splitlines() if line]
    md = report(rows)
    out = paths[0].parent / "summary" / f"{args.out or paths[0].stem}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(md + f"-> {out}")


if __name__ == "__main__":
    main()
