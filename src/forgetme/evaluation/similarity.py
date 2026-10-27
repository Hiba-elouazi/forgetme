"""Similarity to retraining (proposal section 6.5, "C Similarity"). Owner: Nourhane (N4).

The two loss-distribution distances are here so far, written early because dev tuning
needs them; N4 adds prediction agreement, Jensen-Shannon divergence and the
retrain-vs-retrain noise floor for every cell. The primary metric is W1 (decision 0006):
on 500 forget examples KS could not tell the original from a second retrain.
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


def wasserstein1(a: np.ndarray, b: np.ndarray) -> float:
    """1-Wasserstein distance between two samples: the area between their CDFs."""
    a, b = np.sort(np.asarray(a, dtype=np.float64)), np.sort(np.asarray(b, dtype=np.float64))
    grid = np.sort(np.concatenate([a, b]))
    widths = np.diff(grid)
    cdf_a = np.searchsorted(a, grid[:-1], side="right") / len(a)
    cdf_b = np.searchsorted(b, grid[:-1], side="right") / len(b)
    return float((np.abs(cdf_a - cdf_b) * widths).sum())


PRIMARY = {"w1": wasserstein1, "ks": ks_distance}
