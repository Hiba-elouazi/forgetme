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

