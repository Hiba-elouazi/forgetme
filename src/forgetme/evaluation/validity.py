"""H7b, validity of the MRS indicator (protocol, section 7). Owner: Nourhane (N8).

H7b: across checkpoints, |g_t| rank-correlates with the oracle distance, i.e. the primary
loss-distribution distance to the retrained model (W1 of log(1 + loss), decision 0010).
Every E5 trajectory (E5 at 1%, and the E2 cells' arms) stores both series at every check
(`forgetme.stopping`, `<experiment>_curves.jsonl`), so H7b is computed from the results
store alone, with no model. One Spearman coefficient per trajectory and MRS variant; a
trajectory whose gap or distance is not finite (a diverged run, decision 0015) or constant
has no coefficient and is counted, not dropped. KLoM-lite in E4 is not per checkpoint, so
H7b's E4 half is not measured here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

VARIANTS = ["mrs_classdiff_auc", "mrs_classdiff_tail", "mrs_class_auc", "mrs_class_tail"]


def spearman(x, y) -> float:
    """Spearman's rank correlation (average ranks for ties); NaN if undefined."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        return float("nan")
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def h7b_table(curves: list[dict], metric: str = "w1_log1p") -> pd.DataFrame:
    """One row per (trajectory, variant): Spearman of |g_t| with the oracle distance."""
    rows = []
    for c in curves:
        dist = c.get(metric, c.get("w1"))  # curves recorded before 0010 hold raw W1 only
        if dist is None:
            continue
        for v in VARIANTS:
            if v in c:
                rows.append({"experiment": c["experiment"], "method": c["method"],
                             "seed": c["seed"], "variant": v, "n_checks": len(c["steps"]),
                             "rho": spearman(np.abs(np.asarray(c[v]["g"], dtype=float)),
                                             dist)})
    return pd.DataFrame(rows)


def _cell(rho: pd.Series) -> str:
    ok = rho.dropna()
    if ok.empty:
        return f"undefined ({len(rho)} of {len(rho)})"
    out = (f"{ok.median():+.2f} [{ok.min():+.2f}, {ok.max():+.2f}] "
           f"({int((ok > 0).sum())} of {len(ok)} > 0)")
    return out + (f"; {len(rho) - len(ok)} undefined" if len(ok) < len(rho) else "")


def report(curves: list[dict], metric: str = "w1_log1p") -> str:
    """Markdown: H7b per condition and method for every variant, then pooled."""
    t = h7b_table(curves, metric)
    variants = [v for v in VARIANTS if v in set(t.variant)]
    md = ["# H7b: does the indicator's |g| track the distance to retraining?", "",
          f"Spearman correlation, across the checks of one trajectory, between |g_t| and the "
          f"oracle distance ({metric} of forget-set losses to the retrained model, decision "
          "0010): median [min, max] over seeds, and how many are positive. H7b expects a "
          "positive correlation: the farther from retraining, the larger |g|. A diverged run "
          "(decision 0015) has no coefficient and is counted as undefined.", "",
          "| Condition | Method | " + " | ".join(variants) + " |",
          "|" + " --- |" * (len(variants) + 2)]
    for (exp, method), g in t.groupby(["experiment", "method"], sort=True):
        md.append(f"| {exp} | {method} | " + " | ".join(
            _cell(g[g.variant == v].rho) for v in variants) + " |")
    md += ["", "Pooled over every trajectory:", "",
           "| Variant | Spearman |", "| --- | --- |"]
    md += [f"| {v} | {_cell(t[t.variant == v].rho)} |" for v in variants]
    return "\n".join(md) + "\n"
