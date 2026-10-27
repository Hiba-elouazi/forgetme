"""Population membership attacks. Owner: Nourhane (N5, weeks 2-3).

Loss, top-1 confidence and entropy thresholds (`attack_scores`), each summarized by its
AUC with an example-bootstrap 95% interval and its TPR at 1% FPR (`attack_summary`), for
the forget set vs H_eval and for a retained sample vs H_eval (section 6.5, A2).
Convention: higher score = more member-like, so the loss score is the NEGATIVE loss,
and AUC 0.5 means members and non-members look alike. A population attack failing
proves little (weak attacks): the per-example ensemble tests of E4 are the strong check.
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


ATTACKS = ("loss", "conf", "entropy")


def attack_scores(logits, labels) -> dict[str, np.ndarray]:
    """Membership scores per attack (higher = more member-like), from one forward pass.

    * loss: the negative cross-entropy, log p(y | x) (Yeom et al. 2018);
    * conf: the top-1 softmax probability, label-free (Salem et al. 2019). The
      probability of the TRUE label is not a separate attack: it is exp(-loss), so it
      ranks examples exactly as the loss does and gives the same AUC and TPR;
    * entropy: the negative entropy of the softmax output, label-free (Salem et al. 2019).
    """
    import torch

    log_p = torch.log_softmax(logits.double(), dim=1)
    p = log_p.exp()
    labels = torch.as_tensor(labels)
    return {"loss": log_p.gather(1, labels.view(-1, 1)).squeeze(1).numpy(),
            "conf": p.max(1).values.numpy(),
            "entropy": (p * log_p).sum(1).numpy()}


def attack_summary(member_scores: np.ndarray, nonmember_scores: np.ndarray,
                   n_boot: int = 300, seed: int = 0) -> dict[str, float]:
    """AUC with its example-bootstrap 95% interval, and TPR at 1% FPR (section 6.5)."""
    a, lo, hi = bootstrap_auc(member_scores, nonmember_scores, n_boot=n_boot, seed=seed)
    return {"auc": a, "auc_lo": lo, "auc_hi": hi,
            "tpr1": tpr_at_fpr(member_scores, nonmember_scores, 0.01)}


def tail_share(forget_loss: np.ndarray, ref_loss: np.ndarray, q: float = 0.9) -> float:
    """Share of forget losses above the q-quantile of never-seen losses (decision 0005).

    Equals 1 - q when forget and never-seen examples look alike; memorized forget sets
    score well below it (E1: 0.012-0.016 against 0.10).
    """
    return float((np.asarray(forget_loss) > np.quantile(np.asarray(ref_loss), q)).mean())
