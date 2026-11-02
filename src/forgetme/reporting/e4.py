"""E4 summaries built from stored rows: population attacks and H7b's E4 half. Owner: Nourhane (N7).

Pure functions of the rows that `forgetme.e4 --population` and `--h7b` write, so
`forgetme.reporting.build` rebuilds both summaries from the results store without
importing the experiment module or loading a model.

* `population_report`: RQ4 on the same models as the per-example test. For each ensemble,
  the loss-attack AUC of the forget set against the same never-seen H_eval sample, and
  its difference from the retrained ensemble, with a 95% bootstrap over examples. The
  forget and H_eval points are resampled with the same draw for every model, as in
  `e4_intervals.md`. Next to it are the floor (two halves of the retrained ensemble) and
  the share of the original's gap that each method leaves.
* `h7b_report`: decision 0017's E4 half. G_t (mean |g|) against the KLoM-lite median at
  every check, with the retrained ensemble's own values as the floor, Spearman per
  trajectory, the clock (-step), and pooled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forgetme.seeding import derive_seed

RETRAINED = "retrained"
ORIGINAL = "original"


def _auc_matrix(member: np.ndarray, nonmember: np.ndarray) -> np.ndarray:
    """K[i, j] = 1 if member i scores above non-member j, 1/2 on ties (Mann-Whitney)."""
    m, n = member[:, None], nonmember[None, :]
    return (m > n).astype(np.float64) + 0.5 * (m == n)


def _counts(rng: np.random.Generator, n_boot: int, size: int) -> np.ndarray:
    """Bootstrap draws as counts per point, shape (n_boot, size); row 0 is the data."""
    idx = rng.integers(0, size, (n_boot, size))
    counts = np.zeros((n_boot + 1, size))
    counts[0] = 1.0
    np.add.at(counts[1:], (np.arange(n_boot)[:, None], idx), 1.0)
    return counts


def _boot_aucs(rows: list[dict], wf: np.ndarray, wn: np.ndarray) -> np.ndarray:
    """Mean AUC over the models of `rows` for every bootstrap draw (row 0: the data)."""
    out = np.zeros(len(wf))
    for r in rows:
        k = _auc_matrix(np.asarray(r["loss_forget"], float), np.asarray(r["loss_never"], float))
        out += np.einsum("bi,ij,bj->b", wf, k, wn) / (wf.shape[1] * wn.shape[1])
    return out / len(rows)


def _ci(x: np.ndarray, fmt: str = "{:+.3f}") -> str:
    lo, hi = np.percentile(x[1:], [2.5, 97.5])
    return f"{fmt.format(x[0])} [{fmt.format(lo)}, {fmt.format(hi)}]"


def population_report(rows: list[dict], n_boot: int = 2000) -> str:
    """Markdown from the population rows (one per model, with per-example loss scores)."""
    t = pd.DataFrame(rows)
    n = int(t.groupby(["forget_set", "ensemble"]).size().max())
    md = [f"# E4: population attacks on the same models ({n} per ensemble)", "",
          "RQ4 on the same models and points as the per-example test (`e4_intervals.md`): "
          "for every model, the loss-attack AUC of the forget set against the same never-seen "
          "H_eval sample. Per ensemble: the mean over its models [min, max], and the "
          "difference from the retrained ensemble with a 95% bootstrap over examples (forget "
          "and H_eval points resampled with the same draw for every model; the models are "
          "fixed, as in the per-example test). The floor compares two halves of the retrained "
          "ensemble. The retrained ensemble's AUC, not 0.5, is the target. \"Share of the "
          "original's gap left\" is (method minus retrained) / (original minus retrained), "
          "the same scale as the per-example test's. Confidence and entropy AUCs are in the "
          "rows.", ""]
    for kind, tk in t.groupby("forget_set", sort=False):
        by = {name: [r for r in rows if r["forget_set"] == kind and r["ensemble"] == name]
              for name in dict.fromkeys(tk.ensemble)}
        n_f, n_n = len(by[RETRAINED][0]["loss_forget"]), len(by[RETRAINED][0]["loss_never"])
        rng = np.random.default_rng(derive_seed("e4", "population-bootstrap", kind))
        wf, wn = _counts(rng, n_boot, n_f), _counts(rng, n_boot, n_n)
        boot = {name: _boot_aucs(rs, wf, wn) for name, rs in by.items()}
        retr = boot[RETRAINED]
        half_a, half_b = by[RETRAINED][0::2], by[RETRAINED][1::2]
        floor = _boot_aucs(half_a, wf, wn) - _boot_aucs(half_b, wf, wn)
        gap = boot[ORIGINAL] - retr if ORIGINAL in boot else None
        md += [f"## {kind} forget set", "",
               f"Floor (retrained half vs half, {len(half_a)} vs {len(half_b)}): "
               f"{_ci(floor)}.", "",
               "| Ensemble | Loss-attack AUC, mean [min, max] over models | Mean minus "
               "retrained [95%, examples] | Share of the original's gap left [95%] |",
               "| --- | --- | --- | --- |"]
        for name, b in boot.items():
            a = np.array([r["auc_loss"] for r in by[name]])
            diff = "–" if name == RETRAINED else _ci(b - retr)
            share = ("–" if name in (RETRAINED, ORIGINAL) or gap is None
                     else _ci((b - retr) / gap, "{:.0%}"))
            md.append(f"| {name} | {b[0]:.3f} [{a.min():.3f}, {a.max():.3f}] | {diff} | "
                      f"{share} |")
        md.append("")
    return "\n".join(md)


def spearman(x, y) -> float:
    """Spearman's rank correlation (average ranks for ties); NaN if undefined."""
    rx = pd.Series(np.asarray(x, dtype=float)).rank().to_numpy()
    ry = pd.Series(np.asarray(y, dtype=float)).rank().to_numpy()
    if len(rx) < 3 or rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def rho(x, y) -> str:
    """A coefficient for the table: `diverged` if a value is not finite (0017, point 1),
    `–` with fewer than 3 points or a constant series."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return "diverged"
    r = spearman(x, y)
    return "–" if np.isnan(r) else f"{r:+.2f}"


def h7b_report(rows: list[dict]) -> str:
    """Markdown: every (step, G, KLoM) point next to the floor, and the coefficients (0017)."""
    t = pd.DataFrame(rows)
    floor = t[t.method == RETRAINED]
    pts = t[t.method != RETRAINED]
    md = ["# H7b, E4 half: does the indicator's |g| track KLoM-lite across checks?", "",
          "Decision 0017 (point 3), specified before any E4 checkpoint was scored; "
          "descriptive, no threshold. G: mean |g| over the models at that check (primary "
          "variant, class x difficulty, AUC; float64 losses, H_cal reference, as E5). KLoM: "
          "median over the forget points of KLoM-lite against the retrained ensemble, "
          "cross-fitted half vs half as in E4. Step 0 is the originals, shared by every "
          "method. The floor row is the retrained ensemble itself: its models' mean |g|, and "
          "the KLoM median of one half against the other (`retrain_split`). `clock` is the "
          "same coefficient for -step. A positive coefficient means that the farther the "
          "ensemble is from retraining, the larger |g|.", "",
          "| Forget set | Method | Step | G (mean abs g) | KLoM median |",
          "| --- | --- | --- | --- | --- |"]
    for kind in dict.fromkeys(t.forget_set):
        md += [f"| {kind} | retrained (floor) | – | {r.G:.4f} | {r.klom:.3f} |"
               for r in floor[floor.forget_set == kind].itertuples()]
        md += [f"| {r.forget_set} | {r.method} | {int(r.step)} | {r.G:.4f} | {r.klom:.3f} |"
               for r in pts[pts.forget_set == kind].itertuples()]
    md += ["", "| Forget set | Method | Points | Spearman (G, KLoM) | clock (-step, KLoM) |",
           "| --- | --- | --- | --- | --- |"]
    for (kind, method), g in pts[pts.method != ORIGINAL].groupby(["forget_set", "method"],
                                                                 sort=False):
        traj = pd.concat([pts[(pts.forget_set == kind) & (pts.method == ORIGINAL)], g])
        md.append(f"| {kind} | {method} | {len(traj)} | {rho(traj.G, traj.klom)} | "
                  f"{rho(-traj.step, traj.klom)} |")
    md += ["", f"Pooled over all {len(pts)} points (step 0 once per forget set): Spearman "
           f"(G, KLoM) {rho(pts.G, pts.klom)}; clock {rho(-pts.step, pts.klom)}. A pooled "
           "coefficient also reflects the difference between the two forget sets. Undefined "
           "(–) with fewer than 3 points or a constant series; `diverged` if a value is not "
           "finite.", ""]
    return "\n".join(md)
