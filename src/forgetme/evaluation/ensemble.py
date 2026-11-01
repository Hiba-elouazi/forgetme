"""Per-example ensemble oracle tests for E4 (proposal 6.5, A3). Owner: Nourhane (N7).

Two ensembles are compared example by example: models unlearned from independently
trained originals, and models retrained without the forget set (each from its own seed).
For every example and every model the statistic is the logit MARGIN, z_y - max_{k != y} z_k,
which is what membership and unlearning audits score (Carlini et al. 2022; Georgiev et
al. 2024).

* KLoM-lite: fit a Gaussian to each ensemble's margins on the example and report
  KL(unlearned || retrained). 0 when the two ensembles agree; it grows when unlearning
  leaves the example's margin where the original put it, or pushes it past retraining.
  Georgiev et al. bin the margins; with 16 models per side a Gaussian fit is the
  "lite" version the proposal calls for.
* Fixed-forget-set likelihood-ratio test: hold out one model, fit Gaussians to the
  REMAINING models of each side, and guess "unlearned" when its margin is more likely
  under the unlearned fit. The fits are size-matched: when a model is held out from one
  side, one model is also left out of the other side's fit. Otherwise the held-out side's
  fit has one model fewer, is estimated more narrowly, and the test leans toward the
  other side. With 3 models per side the E4 pilot gave 0.42 instead of 0.5 for two halves
  of the SAME retrained ensemble. Per-example accuracy over all held-out models; 0.5 means the
  two ensembles cannot be told apart (ideal), 1.0 means every model is caught. It follows
  the spirit of U-LiRA (Hayes et al. 2024), not its exact protocol, and is fooled by a
  broken model alone, so it is always read next to utility.

Both are computed on any point set: the forget set (does unlearning remove the example's
influence?), and retained or never-seen points (did unlearning damage them?).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from torch import nn

from forgetme.data.datasets import ArrayDataset
from forgetme.evaluation.utility import logits as model_logits
from forgetme.seeding import derive_seed

VAR_FLOOR = 1e-3  # margins are O(1-10); a floor keeps fits with near-equal margins finite
LOG_2PI = float(np.log(2 * np.pi))


def margins(model: nn.Module, data: ArrayDataset) -> np.ndarray:
    """Per-example logit margin: true-class logit minus the largest other logit."""
    z = model_logits(model, data).double()
    true = z.gather(1, data.y.view(-1, 1)).squeeze(1)
    others = z.scatter(1, data.y.view(-1, 1), float("-inf"))
    return (true - others.max(1).values).numpy()


def _fit(m: np.ndarray, var_floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean and unbiased variance over models (axis 0), with a variance floor."""
    return m.mean(0), m.var(0, ddof=1) + var_floor


def gaussian_kl(mu_p, var_p, mu_q, var_q) -> np.ndarray:
    """KL(N(mu_p, var_p) || N(mu_q, var_q)), elementwise."""
    return 0.5 * (np.log(var_q / var_p) + (var_p + (mu_p - mu_q) ** 2) / var_q - 1.0)


def _log_normal(x, mu, var):
    return -0.5 * (LOG_2PI + np.log(var) + (x - mu) ** 2 / var)


def klom_lite(m_unlearned: np.ndarray, m_retrained: np.ndarray,
              var_floor: float = VAR_FLOOR) -> np.ndarray:
    """Per-example KL(unlearned || retrained) of Gaussian fits to margins.

    Inputs are (n_models, n_points) margin matrices for the same points.
    """
    m_u, m_r = np.asarray(m_unlearned, np.float64), np.asarray(m_retrained, np.float64)
    if m_u.shape[1] != m_r.shape[1] or min(len(m_u), len(m_r)) < 2:
        raise ValueError("Need >= 2 models per side, scored on the same points")
    return gaussian_kl(*_fit(m_u, var_floor), *_fit(m_r, var_floor))


def lrt_accuracy(m_unlearned: np.ndarray, m_retrained: np.ndarray,
                 var_floor: float = VAR_FLOOR) -> np.ndarray:
    """Per-example leave-one-model-out likelihood-ratio accuracy (0.5 is ideal).

    For each held-out model, Gaussians are fitted to the other models of its own side and
    to all but one model of the other side (size-matched, so the test is unbiased when
    the two sides come from the same distribution); the guess is the side with the higher
    likelihood, ties counting one half. Returns the mean over the n_u + n_r held-out models.
    """
    m_u, m_r = np.asarray(m_unlearned, np.float64), np.asarray(m_retrained, np.float64)
    if m_u.shape[1] != m_r.shape[1] or min(len(m_u), len(m_r)) < 3:
        raise ValueError("Need >= 3 models per side, scored on the same points")
    correct = np.zeros(m_u.shape[1])
    for m_own, m_other in ((m_u, m_r), (m_r, m_u)):
        for i in range(len(m_own)):
            fit_own = _fit(np.delete(m_own, i, axis=0), var_floor)
            fit_other = _fit(np.delete(m_other, i % len(m_other), axis=0), var_floor)
            x = m_own[i]
            llr = _log_normal(x, *fit_own) - _log_normal(x, *fit_other)
            correct += np.where(llr > 0, 1.0, np.where(llr == 0, 0.5, 0.0))
    return correct / (len(m_u) + len(m_r))


def margin_matrix(models: list[nn.Module], data: ArrayDataset) -> np.ndarray:
    """(n_models, n_points) margins."""
    return np.stack([margins(m, data) for m in models])


def evaluate_ensembles(unlearned: list[nn.Module], retrained: list[nn.Module],
                       points: Mapping[str, ArrayDataset]) -> pd.DataFrame:
    """One row per (point set, example): KLoM-lite, LRT accuracy and the margin fits."""
    frames = []
    for name, data in points.items():
        m_u, m_r = margin_matrix(unlearned, data), margin_matrix(retrained, data)
        ids = data.ids if data.ids is not None else np.arange(len(data))
        frames.append(pd.DataFrame({
            "points": name, "id": np.asarray(ids), "label": data.y.numpy(),
            "klom": klom_lite(m_u, m_r), "lrt_acc": lrt_accuracy(m_u, m_r),
            "margin_u_mean": m_u.mean(0), "margin_u_std": m_u.std(0, ddof=1),
            "margin_r_mean": m_r.mean(0), "margin_r_std": m_r.std(0, ddof=1)}))
    return pd.concat(frames, ignore_index=True)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per point set: mean and quantiles of KLoM-lite and LRT accuracy."""
    g = df.groupby("points", sort=False)
    return pd.DataFrame({
        "n": g.size(),
        "klom_mean": g["klom"].mean(), "klom_median": g["klom"].median(),
        "klom_p90": g["klom"].quantile(0.9),
        "lrt_acc_mean": g["lrt_acc"].mean(),
        "share_lrt_above_0.75": g["lrt_acc"].apply(lambda s: float((s > 0.75).mean())),
    })


REFERENCE = "retrain_split"  # retrained vs retrained: chance level and the KLoM noise floor


PAIRED_COLUMNS = ["forget_set", "ensemble", "reference", "points", "n", "lrt_acc", "lrt_ref",
                  "lrt_diff", "lrt_lo", "lrt_hi", "klom_median", "klom_ref", "klom_diff",
                  "klom_lo", "klom_hi", "klom_mdiff", "klom_mdiff_lo", "klom_mdiff_hi"]


def paired_vs_reference(df: pd.DataFrame, reference: str = REFERENCE, n_boot: int = 2000,
                        seed: int | None = None) -> pd.DataFrame:
    """Every ensemble minus the reference on the SAME examples, with a paired bootstrap.

    One row per (forget set, ensemble, point set): the mean LRT accuracy and the median
    KLoM-lite of the ensemble and of the reference, their difference, and a 95% interval
    from resampling examples (the same draw for both sides). For KLoM, both the difference
    of the two medians (`klom_diff`) and the median of the per-example differences
    (`klom_mdiff`) are given: KLoM is heavy-tailed and the two can disagree. An interval
    that contains 0 means the ensemble is not measurably farther from the reference. Any
    reference works: `retrain_split` (chance), `original`, or another method. Both sides
    must hold the same points; anything else raises.
    """
    seed = derive_seed("e4", "paired-bootstrap") if seed is None else seed
    out = []
    for (fs, pts), g in df.groupby(["forget_set", "points"], sort=False):
        ref = g[g.ensemble == reference].set_index("id")
        if ref.empty:
            continue
        for name, m in g[g.ensemble != reference].groupby("ensemble", sort=False):
            m = m.set_index("id")
            if set(m.index) != set(ref.index):
                raise ValueError(f"{name} and {reference} are not scored on the same points "
                                 f"({fs}, {pts}): {len(m)} against {len(ref)}")
            ids = np.sort(ref.index.to_numpy())
            lm, lr = m.loc[ids, "lrt_acc"].to_numpy(float), ref.loc[ids, "lrt_acc"].to_numpy(float)
            km, kr = m.loc[ids, "klom"].to_numpy(float), ref.loc[ids, "klom"].to_numpy(float)
            idx = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
            d_lrt = lm[idx].mean(1) - lr[idx].mean(1)
            d_klom = np.median(km[idx], 1) - np.median(kr[idx], 1)
            md_klom = np.median((km - kr)[idx], 1)
            out.append({"forget_set": fs, "ensemble": name, "reference": reference,
                        "points": pts, "n": len(ids),
                        "lrt_acc": lm.mean(), "lrt_ref": lr.mean(),
                        "lrt_diff": lm.mean() - lr.mean(),
                        "lrt_lo": np.percentile(d_lrt, 2.5), "lrt_hi": np.percentile(d_lrt, 97.5),
                        "klom_median": np.median(km), "klom_ref": np.median(kr),
                        "klom_diff": np.median(km) - np.median(kr),
                        "klom_lo": np.percentile(d_klom, 2.5),
                        "klom_hi": np.percentile(d_klom, 97.5),
                        "klom_mdiff": np.median(km - kr),
                        "klom_mdiff_lo": np.percentile(md_klom, 2.5),
                        "klom_mdiff_hi": np.percentile(md_klom, 97.5)})
    return pd.DataFrame(out, columns=PAIRED_COLUMNS)


ORIGINAL = "original"  # no unlearning: what a method has to move away from


_CI = {"lrt_diff": ("lrt_lo", "lrt_hi"), "klom_diff": ("klom_lo", "klom_hi"),
       "klom_mdiff": ("klom_mdiff_lo", "klom_mdiff_hi")}


def _ci(r, key: str) -> str:
    lo, hi = (getattr(r, k) for k in _CI[key])
    return f"{getattr(r, key):+.3f} [{lo:+.3f}, {hi:+.3f}]"


def _ci_in(table: pd.DataFrame, r, key: str) -> str:
    """The interval of (r.ensemble, r.points) in `table`, indexed by both; – if absent."""
    k = (r.ensemble, r.points)
    return "–" if k not in table.index else _ci(table.loc[[k]].iloc[0], key)


def intervals_report(df: pd.DataFrame, reference: str = REFERENCE) -> str:
    """Markdown: every ensemble against the reference, the original and each other (E4).

    Three paired comparisons on the same points, each with a 95% bootstrap over examples:
    ensemble minus `reference` (did it reach retraining?), method minus the original (did
    it remove anything measurable?), and method minus method on the forget set (which
    removes more?). The number of intervals is stated with the count expected to exclude
    0 by chance, since no correction for multiple comparisons is applied.
    """
    t = paired_vs_reference(df, reference)
    vs_orig = paired_vs_reference(df[df.ensemble != reference], ORIGINAL)
    methods = [e for e in dict.fromkeys(df.ensemble) if e not in (reference, ORIGINAL)]
    between = [paired_vs_reference(df[(df.ensemble.isin([a, b])) & (df.points == "forget")], b)
               for i, a in enumerate(methods) for b in methods[i + 1:]]
    n_int = 3 * len(t) + 2 * len(vs_orig) + 2 * sum(len(b) for b in between)
    md = ["# E4: every ensemble against the retrain-vs-retrain reference", "",
          f"Each ensemble is compared with `{reference}` (two halves of the retrained ensemble, "
          "i.e. chance level for the LRT and the noise floor for KLoM) on the same examples. "
          "Differences are paired: the same points on both sides, with a 95% bootstrap "
          "interval over examples. An interval containing 0 means no measurable difference. "
          "Each method is also compared with the original (did it remove anything "
          "measurable?), and the methods with each other on the forget set.", "",
          "KLoM is heavy-tailed. Its main column is the **difference of medians** (median "
          "over the ensemble's points minus the reference's); the median of the per-example "
          "differences is given next to it, and the two can disagree.", "",
          f"No correction for multiple comparisons: this summary holds {n_int} intervals "
          f"({3 * len(t)} against the reference, {2 * len(vs_orig)} against the original, "
          f"{2 * sum(len(b) for b in between)} between methods), so about {0.05 * n_int:.0f} "
          "would exclude 0 by chance with no real effect. Read the borderline ones with that "
          "in mind.", ""]
    for fs, g in t.groupby("forget_set", sort=False):
        o = vs_orig[vs_orig.forget_set == fs].set_index(["ensemble", "points"])
        md += [f"## {fs} forget set", "", "LRT accuracy (0.5 = cannot be told from retraining):",
               "", "| Ensemble | Points | n | LRT acc (reference) | minus reference | "
               "minus original |", "| --- | --- | --- | --- | --- | --- |"]
        md += [f"| {r.ensemble} | {r.points} | {r.n} | {r.lrt_acc:.3f} ({r.lrt_ref:.3f}) | "
               f"{_ci(r, 'lrt_diff')} | {_ci_in(o, r, 'lrt_diff')} |" for r in g.itertuples()]
        md += ["", "KLoM-lite (0 = same margins as retraining):", "",
               "| Ensemble | Points | KLoM median (reference) | minus reference, difference of "
               "medians | minus reference, median of differences | minus original, "
               "difference of medians |", "| --- | --- | --- | --- | --- | --- |"]
        md += [f"| {r.ensemble} | {r.points} | {r.klom_median:.3f} ({r.klom_ref:.3f}) | "
               f"{_ci(r, 'klom_diff')} | {_ci(r, 'klom_mdiff')} | {_ci_in(o, r, 'klom_diff')} |"
               for r in g.itertuples()]
        md.append("")
    if between:
        b = pd.concat(between)
        md += ["## Between methods, forget set", "",
               "Method minus method on the same forget points; negative LRT means the first "
               "removes more.", "",
               "| Forget set | Comparison | LRT acc | KLoM, difference of medians |",
               "| --- | --- | --- | --- |"]
        md += [f"| {r.forget_set} | {r.ensemble} minus {r.reference} | {_ci(r, 'lrt_diff')} | "
               f"{_ci(r, 'klom_diff')} |" for r in b.itertuples()]
        md.append("")
    return "\n".join(md)
