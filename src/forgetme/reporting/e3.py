"""E3 across forget-set sizes: Newton removal for logistic regression (RQ5, H3). Owner: Hiba (H7).

Rebuilt by `python -m forgetme.reporting.build` from the E3 sources of the store
(`e3_convex` at random 1%, `e3_random_05`, `e3_random_10`; decision 0014). Per forget-set
size, mean [min, max] over seeds:

* closeness to the exact retrained optimum: the share of the original-to-retrain parameter
  distance that one Newton step closes, and the drop of the retained-data gradient norm
  (H3's two quantities; H3's thresholds were set at 1% only, so larger sets are descriptive);
* cost in FLOPs, which are hardware-independent: one removal request, the full-data Hessian
  it relies on (precomputed once per original model), and one exact retrain; and the
  request's share of a retrain, alone and with the precompute (RQ5);
* seconds, from whichever machine produced the rows (wall-clock for the report comes from
  the timing laptop, decision 0002).
"""

from __future__ import annotations

import numpy as np

from forgetme.reporting.mvp import summarize

COLUMNS = [("closed", "Distance closed", "{:.1%}"), ("grad_drop", "Gradient drop", "{:.1f}x"),
           ("request_gflop", "Request GFLOP", "{:.1f}"),
           ("precompute_gflop", "Hessian GFLOP", "{:.0f}"),
           ("retrain_gflop", "Retrain GFLOP", "{:.0f}"),
           ("request_share", "Request / retrain", "{:.1%}"),
           ("with_precompute", "Request + Hessian / retrain", "{:.0%}"),
           ("request_s", "Request s", "{:.2f}"), ("retrain_s", "Retrain s", "{:.1f}")]


def per_seed(rows: list[dict]) -> list[dict]:
    """One record per seed with every column, from the original, retrain and newton rows."""
    by = {(r["method"], r["seed"]): r for r in rows}
    out = []
    for seed in sorted({r["seed"] for r in rows}):
        n, o, rt = by.get(("newton", seed)), by.get(("original", seed)), by.get(("retrain", seed))
        if not (n and o and rt):
            continue
        out.append({
            "n_forget": n["n_forget"],
            "closed": 1 - n["convex_dist_vs_original"],
            "grad_drop": o["convex_retain_grad_norm"] / n["convex_retain_grad_norm"],
            "request_gflop": n["cost_flops"] / 1e9,
            "precompute_gflop": n["cost_precompute_flops"] / 1e9,
            "retrain_gflop": rt["cost_flops"] / 1e9,
            "request_share": n["cost_flops"] / rt["cost_flops"],
            "with_precompute": (n["cost_flops"] + n["cost_precompute_flops"]) / rt["cost_flops"],
            "request_s": n["cost_seconds"], "retrain_s": rt["cost_seconds"]})
    return out


def report(sources: dict[str, list[dict]], n_train: int = 50_000) -> str:
    """Markdown table, one row per forget-set size (sources: name -> deduplicated rows)."""
    cells = sorted(((seeds[0]["n_forget"], seeds) for seeds in map(per_seed, sources.values())
                    if seeds), key=lambda c: c[0])
    md = ["# E3: Newton removal for logistic regression across forget-set sizes", "",
          "Random forget sets, L2 = 1.0, mean [min, max] over seeds (decision 0014). Distance "
          "closed: share of the original-to-retrain parameter distance closed by one Newton "
          "step; gradient drop: retained-data gradient norm, original over Newton. FLOPs are "
          "hardware-independent; seconds are from the machine that produced the rows.", "",
          "| Forget set | Seeds | " + " | ".join(h for _, h, _ in COLUMNS) + " |",
          "|" + " --- |" * (len(COLUMNS) + 2)]
    for n_forget, seeds in cells:
        md.append(f"| random {100 * n_forget / n_train:.0f}% ({n_forget}) | {len(seeds)} | "
                  + " | ".join(summarize([s[k] for s in seeds], f) for k, _, f in COLUMNS)
                  + " |")
    if len(cells) > 1:
        sizes = [c[0] for c in cells]
        gflop = [float(np.mean([s["request_gflop"] for s in c[1]])) for c in cells]
        md += ["", f"Request FLOPs from {sizes[0]} to {sizes[-1]} forget examples: "
               f"x{gflop[-1] / gflop[0]:.2f} for x{sizes[-1] / sizes[0]:.0f} examples."]
    return "\n".join(md) + "\n"
