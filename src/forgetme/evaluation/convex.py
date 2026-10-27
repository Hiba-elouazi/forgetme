"""Convex-track metrics (proposal section 6.5, "Convex"). Owner: Hiba (H3).

For L2 logistic regression the retrained model is the unique optimum of the retained
objective, so closeness to it is meaningful in parameter space, unlike for the CNN.
"""

from __future__ import annotations

import torch

from forgetme.data.datasets import ArrayDataset
from forgetme.models.logreg import LogReg, features, gradient


@torch.no_grad()
def convex_metrics(model: LogReg, retrained: LogReg, original: LogReg, retain: ArrayDataset,
                   l2: float) -> dict[str, float]:
    theta, theta_r, theta_d = model.theta, retrained.theta, original.theta
    gap_original = float((theta_d - theta_r).norm())
    return {
        "convex_retain_grad_norm": float(gradient(theta, features(retain.x), retain.y, l2).norm()),
        "convex_dist_to_retrain": float((theta - theta_r).norm() / theta_r.norm()),
        # 0 = the retrained optimum, 1 = no closer than the original model
        "convex_dist_vs_original": float((theta - theta_r).norm()) / gap_original
        if gap_original > 0 else 0.0,
    }
