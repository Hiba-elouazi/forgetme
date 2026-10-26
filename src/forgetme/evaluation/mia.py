"""Population membership attacks. Owner: Nourhane (N5, weeks 2-3).

Week 1 ships the loss-threshold attack, which gate G1 needs. Confidence and entropy
thresholds follow in week 2. Convention: higher score = more member-like, so the
score is the NEGATIVE loss, and AUC 0.5 means members and non-members look alike.
"""

from __future__ import annotations

import numpy as np


def auc(member_scores: np.ndarray, nonmember_scores: np.ndarray) -> float:
    """Mann-Whitney AUC = P(member score > non-member score), ties counted half."""
    m = np.asarray(member_scores, dtype=np.float64)
    n = np.asarray(nonmember_scores, dtype=np.float64)
    allv = np.concatenate([m, n])
    _, inverse, counts = np.unique(allv, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    average_rank = (ends - counts + 1 + ends) / 2.0  # tied values share their mean rank
    rank_sum = average_rank[inverse][: len(m)].sum()
    return float((rank_sum - len(m) * (len(m) + 1) / 2.0) / (len(m) * len(n)))


def tpr_at_fpr(member_scores: np.ndarray, nonmember_scores: np.ndarray,
               fpr: float = 0.01) -> float:
    """True-positive rate at the threshold that flags `fpr` of non-members."""
    threshold = np.quantile(np.asarray(nonmember_scores), 1.0 - fpr)
    return float((np.asarray(member_scores) > threshold).mean())


def bootstrap_auc(member_scores: np.ndarray, nonmember_scores: np.ndarray,
                  n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """AUC with a 95% interval from bootstrapping examples (within one run)."""
    rng = np.random.default_rng(seed)
    m, n = np.asarray(member_scores), np.asarray(nonmember_scores)
    stats = [auc(rng.choice(m, len(m)), rng.choice(n, len(n))) for _ in range(n_boot)]
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return auc(m, n), float(lo), float(hi)


def tail_share(forget_loss: np.ndarray, ref_loss: np.ndarray, q: float = 0.9) -> float:
    """Share of forget losses above the q-quantile of never-seen losses (decision 0005).

    Equals 1 - q when forget and never-seen examples look alike; memorized forget sets
    score well below it (E1: 0.012-0.016 against 0.10).
    """
    return float((np.asarray(forget_loss) > np.quantile(np.asarray(ref_loss), q)).mean())
