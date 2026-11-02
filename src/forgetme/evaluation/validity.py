"""H7b, validity of the MRS indicator (protocol, section 7). Owner: Nourhane (N8).

H7b: across checkpoints, |g_t| rank-correlates with the oracle distance, i.e. the primary
loss-distribution distance to the retrained model (W1 of log(1 + loss), decision 0010).
Every E5 trajectory (E5 at 1%, and the E2 cells' arms) stores both series at every check
(`forgetme.stopping`, `<experiment>_curves.jsonl`), so H7b is computed from the results
store alone, with no model. One Spearman coefficient per trajectory and MRS variant.

A coefficient is reported as descriptive (decision 0017): "positive" was fixed as the
reading after the curves were available. Next to it, the same coefficient for a plain step
counter (`clock`, -step: "later checkpoints are closer"), which any monotone trajectory
satisfies; |g| adds information only where it beats the clock. A trajectory without a
coefficient is counted with its reason, never dropped: `diverged` (non-finite distance,
decision 0015), `non-finite gap` (a finite distance but a non-finite |g|), `constant`, or
`no <metric>` (recorded before the metric existed; another metric is never substituted).
The E4 half of H7b (KLoM-lite per checkpoint) is specified in 0017 and measured by
`forgetme.e4 --h7b` on the cached E4 checkpoints.

Only the E5 and E2 trajectories enter (`curve_sources`): other curves, such as 0016's
exploratory 4x-cap runs, repeat checks already counted from E2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

VARIANTS = ["mrs_classdiff_auc", "mrs_classdiff_tail", "mrs_class_auc", "mrs_class_tail"]
PRIMARY_VARIANT = "mrs_classdiff_auc"  # decision 0007
CLOCK = "clock"  # baseline: -step
# not seen at the freeze (protocol): the confirmatory trajectories
UNSEEN = ("e2_random_05", "e2_random_10", "e2_atypical_05", "e2_atypical_10")
WEAK_CLOCK = 0.5  # descriptive cut, chosen after the curves were seen (Hiba, review of #30)
CURVE_PREFIXES = ("e5_", "e2_")  # the confirmatory and 1% trajectories; not 0016's (#42)


def curve_sources(names) -> list[str]:
    """The `*_curves` sources H7b reads: E5 at 1% and the E2 cells, nothing exploratory."""
    return sorted(n for n in names if n.startswith(CURVE_PREFIXES) and n.endswith("_curves"))


def spearman(x, y) -> float:
    """Spearman's rank correlation (average ranks for ties); NaN if undefined."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        return float("nan")
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _status(x: np.ndarray, dist: np.ndarray, rho: float) -> str:
    if not np.isfinite(dist).all():
        return "diverged"
    if not np.isfinite(x).all():
        return "non-finite gap"
    return "ok" if np.isfinite(rho) else "constant"


def h7b_table(curves: list[dict], metric: str = "w1_log1p") -> pd.DataFrame:
    """One row per (trajectory, variant or clock): Spearman with the oracle distance."""
    rows = []
    for c in curves:
        key = {"experiment": c["experiment"], "method": c["method"], "seed": c["seed"],
               "n_checks": len(c["steps"])}
        series = {v: np.abs(np.asarray(c[v]["g"], dtype=float)) for v in VARIANTS if v in c}
        series[CLOCK] = -np.asarray(c["steps"], dtype=float)
        if metric not in c:
            rows += [{**key, "variant": v, "rho": float("nan"), "status": f"no {metric}"}
                     for v in series]
            continue
        dist = np.asarray(c[metric], dtype=float)
        for v, x in series.items():
            rho = spearman(x, dist)
            rows.append({**key, "variant": v, "rho": rho, "status": _status(x, dist, rho)})
    return pd.DataFrame(rows, columns=["experiment", "method", "seed", "n_checks", "variant",
                                       "rho", "status"])


def _cell(g: pd.DataFrame) -> str:
    ok = g[g.status == "ok"].rho
    other = g[g.status != "ok"].status.value_counts()
    rest = "; ".join(f"{n} {s}" for s, n in other.items())
    if ok.empty:
        return f"none ({rest})" if rest else "none"
    out = (f"{ok.median():+.2f} [{ok.min():+.2f}, {ok.max():+.2f}] "
           f"({int((ok > 0).sum())} of {len(ok)} > 0)")
    return out + (f"; {rest}" if rest else "")


def _beats(t: pd.DataFrame, variant: str, only_weak: bool = False) -> str:
    """How often the variant's coefficient exceeds the clock's, on the same trajectories."""
    idx = ["experiment", "method", "seed"]
    ok = t[t.status == "ok"]
    m = ok[ok.variant == variant][idx + ["rho"]].merge(
        ok[ok.variant == CLOCK][idx + ["rho"]], on=idx, suffixes=("", "_clock"))
    if only_weak:
        m = m[m.rho_clock < WEAK_CLOCK]
    return f"{int((m.rho > m.rho_clock).sum())} of {len(m)}"


def _pooled(t: pd.DataFrame, columns: list[str]) -> list[str]:
    md = ["| Variant | Spearman, median [min, max] | beats the clock | beats the clock where "
          f"the clock is below {WEAK_CLOCK} |", "| --- | --- | --- | --- |"]
    for v in columns:
        beat = ("–", "–") if v == CLOCK else (_beats(t, v), _beats(t, v, only_weak=True))
        md.append(f"| {v} | {_cell(t[t.variant == v])} | {beat[0]} | {beat[1]} |")
    return md


def report(curves: list[dict], metric: str = "w1_log1p") -> str:
    """Markdown: H7b per condition and method for every variant and the clock, then pooled
    over every trajectory and over the unseen conditions."""
    t = h7b_table(curves, metric)
    variants = [v for v in VARIANTS if v in set(t.variant)] + [CLOCK]
    prim = t[t.variant == (PRIMARY_VARIANT if PRIMARY_VARIANT in variants else variants[0])]
    reasons = prim[prim.status != "ok"].status.value_counts()
    md = ["# H7b: does the indicator's |g| track the distance to retraining?", "",
          f"{len(prim)} trajectories: {int((prim.status == 'ok').sum())} with a coefficient"
          + "".join(f", {n} {s}" for s, n in reasons.items()) + ". Descriptive (decision "
          "0017): the reading \"positive\" was fixed after the curves were available.", "",
          f"Spearman correlation, across the checks of one trajectory, between |g_t| and the "
          f"oracle distance ({metric} of forget-set losses to the retrained model, decision "
          "0010): median [min, max] over seeds, and how many are positive. A positive "
          "correlation means the farther from retraining, the larger |g|. `clock` is the "
          "same coefficient for -step (\"later checkpoints are closer\"): |g| adds information "
          "only where it beats the clock, mostly where the distance overshoots. A trajectory "
          "without a coefficient is counted with its reason: `diverged` (decision 0015), "
          "`non-finite gap` (a finite distance but a non-finite |g|), "
          f"`constant`, or `no {metric}` (recorded before it existed; no other metric is "
          "substituted).", "",
          "| Condition | Method | " + " | ".join(variants) + " |",
          "|" + " --- |" * (len(variants) + 2)]
    for (exp, method), g in t.groupby(["experiment", "method"], sort=True):
        md.append(f"| {exp} | {method} | " + " | ".join(
            _cell(g[g.variant == v]) for v in variants) + " |")
    md += ["", "Pooled over every trajectory:", ""] + _pooled(t, variants)
    unseen = t[t.experiment.isin(UNSEEN)]
    if not unseen.empty:
        md += ["", "Unseen conditions only (E2 at 5% and 10%, not seen at the freeze):", ""]
        md += _pooled(unseen, variants)
    return "\n".join(md) + "\n"
