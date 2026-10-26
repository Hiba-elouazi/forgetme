"""Similarity to retraining (proposal section 6.5, "C Similarity"). Owner: Nourhane (N4).

Only the primary metric is here so far, written early (26 Oct) because dev tuning needs
it; N4 adds prediction agreement, Jensen-Shannon divergence and the retrain-vs-retrain
noise floor.
"""

from __future__ import annotations

import numpy as np


def ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic: max |F_a(x) - F_b(x)| over all x."""
    a, b = np.sort(np.asarray(a, dtype=np.float64)), np.sort(np.asarray(b, dtype=np.float64))
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / len(a)
    cdf_b = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.abs(cdf_a - cdf_b).max())
