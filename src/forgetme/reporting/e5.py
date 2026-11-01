"""E5 summary and the pre-registered success criterion (proposal 7.5). Owner: Hiba (H7).

    python -m forgetme.reporting.e5 results/e5_random_arms.jsonl
    python -m forgetme.reporting.e5 results/e2_*_arms.jsonl --out e2_all   # all conditions

Per method and arm: the primary distance to the retrained model (`primary_metric` of the
rows: W1 of log(1 + loss) under decision 0010, raw W1 for rows recorded before it), raw
W1, forget accuracy, retained-probe accuracy, compute relative to one retraining, the step
the arm ends at, and the share of the fixed-budget-to-oracle gap it closes; mean [min,
max] over runs.

The verdict (7.5): for at least two of the three methods, the primary MRS variant (class x
difficulty strata, AUC statistic: 0007) closes at least half of that gap, computed on the
run-averaged primary distance (a ratio of means: per-run ratios explode when the fixed
budget and the oracle nearly tie, 0009), without more compute than the fixed budget on
any run. Declared sensitivity analyses (0012) follow in their own section and never
change the verdict: the primary variant under raw W1, the other three variants, and every
variant with a 2-point utility guard.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from forgetme.reporting.mvp import summarize, value

VARIANTS = ["mrs_classdiff_auc", "mrs_classdiff_tail", "mrs_class_auc", "mrs_class_tail"]
PRIMARY_ARM = VARIANTS[0]  # 0007 final
ARMS = ["fixed", "oracle", "oracle_w1", "scrub_r", *VARIANTS,
        *(v + "_guard2" for v in VARIANTS)]
# Our tuned SCRUB's max pass is inert at 1% (0013, point 2) and diverges from 5% on (0015)
HEADING = {"scrub": "scrub (max_epochs 1: no effective max-step at 1%, decision 0013; "
                    "diverges at 5% and 10%, issue #24)"}
COLUMNS = [("primary", "{metric} to retrain", "{:.3f}"), ("w1", "Raw W1", "{:.3f}"),
           ("forget_acc", "Forget acc", "{:.3f}"),
           ("probe_acc", "Retain probe", "{:.3f}"), ("cost_fraction", "Cost / retrain", "{:.1%}"),
           ("step", "Stop step", "{:.0f}"), ("gap_closed", "Gap closed", "{:.0%}")]


def _fmt(values: list[float], fmt: str) -> str:
    return summarize([x for x in values if x is not None], fmt)  # counts diverged runs


def criterion(rows: list[dict], arm: str, key: str = "primary") -> tuple[bool, list[str]]:
    """Section 7.5: >= 2 of 3 methods with mean gap closed >= 0.5 at no more compute, on
    the distance `key` ("primary", or "w1" for the raw-W1 sensitivity analysis)."""
    lines, passed = [], 0
    label = _metric(rows) if key == "primary" else key
    for method in sorted({r["method"] for r in rows}):
        rs = {((r["experiment"], r["seed"]), r["arm"]): r for r in rows
              if r["method"] == method}  # a run = (condition, seed)
        seeds = sorted({s for s, a in rs if a == arm})
        if not seeds:
            lines.append(f"- {method}: {arm} not recorded")
            continue
        # raw W1 is compared with its own oracle when the primary metric picked another
        oracle = "oracle_w1" if key == "w1" and all((s, "oracle_w1") in rs for s in seeds) \
            else "oracle"
        # a run whose distances are not finite diverged (NaN weights: issue #24); it is
        # counted and fails the method (0015), never dropped from the average
        diverged = [s for s in seeds if not all(np.isfinite(_distance(rs[(s, src)], key))
                                                 for src in ("fixed", oracle, arm))]
        finite = [s for s in seeds if s not in diverged]
        d = {a: (float(np.mean([_distance(rs[(s, src)], key) for s in finite])) if finite
                 else float("nan"))
             for a, src in (("fixed", "fixed"), ("oracle", oracle), (arm, arm))}
        gap = d["fixed"] - d["oracle"]
        closed = (d["fixed"] - d[arm]) / gap if gap > 1e-12 else float("nan")
        cost_ok = all(rs[(s, arm)]["cost_fraction"] <= rs[(s, "fixed")]["cost_fraction"] + 1e-12
                      for s in seeds)
        ok = not diverged and bool(np.isfinite(closed)) and closed >= 0.5 and cost_ok
        passed += ok
        if not finite:  # nothing to average: say so instead of printing nan
            lines.append(f"- {method}: all {len(seeds)} runs diverged (decision 0015) "
                         "-> does not meet")
            continue
        runs = f"{len(seeds)} runs" + (f"; {len(diverged)} of {len(seeds)} runs diverged, "
                                       "means over the others" if diverged else "")
        lines.append(f"- {method}: {label} fixed {d['fixed']:.3f}, oracle {d['oracle']:.3f}, "
                     f"{arm} {d[arm]:.3f} -> gap closed {closed:.0%} ({runs}), "
                     f"compute {'within' if cost_ok else 'ABOVE'} the fixed budget "
                     f"-> {'meets' if ok else 'does not meet'}")
    return passed >= 2, lines


def _distance(row: dict, key: str) -> float:
    """The row's distance under `key`; rows from before 0010 have only raw W1."""
    return row.get(key, row["w1"])


def _metric(rows: list[dict]) -> str:
    names = {r.get("primary_metric", "w1") for r in rows}
    if len(names) > 1:
        raise ValueError(f"rows mix primary metrics {sorted(names)}: re-run their arms")
    return names.pop() if names else "w1"


def report(rows: list[dict]) -> str:
    metric = _metric(rows)
    rows = [{**r, "primary": _distance(r, "primary")} for r in rows]
    methods = sorted({r["method"] for r in rows})
    conditions = sorted({(r["experiment"], r["n_forget"]) for r in rows})
    md = ["# E5: stopping arms (proposal 7.5)", "",
          "Conditions: " + ", ".join(f"{e} ({n} forget examples)" for e, n in conditions)
          + f"; seeds {sorted({r['seed'] for r in rows})}. Primary distance: {metric} "
          "(decisions 0006, 0010). Mean [min, max] over all runs (condition x seed). Gap "
          "closed: share of the fixed-budget-to-oracle gap in the primary distance "
          "(decisions 0008, 0009). The oracle arm is an upper bound, unavailable in "
          "practice.", ""]
    for method in methods:
        md += [f"## {HEADING.get(method, method)}", "",
               "| Arm | " + " | ".join(h.format(metric=metric) for _, h, _ in COLUMNS) + " |",
               "|" + " --- |" * (len(COLUMNS) + 1)]
        for arm in ARMS:
            rs = [r for r in rows if r["method"] == method and r["arm"] == arm]
            if rs:
                md.append(f"| {arm} | " + " | ".join(_fmt([value(r, k) for r in rs], f)
                                                      for k, _, f in COLUMNS) + " |")
        reasons = [r["reason"] for r in rows if r["method"] == method
                   and r["arm"].startswith("mrs") and not r["arm"].endswith("_guard2")]
        md += ["", "MRS stop reasons: " + ", ".join(f"{k} x{reasons.count(k)}"
                                                    for k in sorted(set(reasons))), ""]
    ok, lines = criterion(rows, PRIMARY_ARM)
    md += ["## Pre-registered success criterion (7.5)", "",
           "Primary MRS variant (0007) under the primary distance (0010).", "",
           f"**{PRIMARY_ARM} ({metric}): {'MET' if ok else 'NOT MET'}**", "", *lines, "",
           "## Sensitivity (declared in 0012; never changes the verdict)", ""]
    checks = [(PRIMARY_ARM, "w1")] if metric != "w1" else []
    checks += [(arm, "primary") for arm in ARMS[4:] if arm != PRIMARY_ARM]
    for arm, key in checks:
        if not any(r["arm"] == arm for r in rows):
            continue
        ok, lines = criterion(rows, arm, key)
        name = metric if key == "primary" else key
        md += [f"**{arm} ({name}): {'MET' if ok else 'NOT MET'}**", "", *lines, ""]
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
