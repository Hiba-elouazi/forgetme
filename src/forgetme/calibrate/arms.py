"""Stopping arms of E5, all read off one checkpointed run per method. Owner: Hiba (H6).

Arms (proposal section 7.5): transferred fixed budget; oracle-chosen stopping point
(upper bound, unavailable in practice); SCRUB+R-style rewind with class matching; MRS
with class matching; MRS with class and difficulty matching (`controller.replay`).
Each returns a checkpoint index; the arm is charged the passes stored in that
checkpoint, plus monitor checks up to its decision.
"""

from __future__ import annotations

import numpy as np


def fixed_budget(steps: list[int], budget_steps: int) -> int:
    """Last checkpoint at or before the dev-tuned budget."""
    eligible = [i for i, s in enumerate(steps) if s <= budget_steps]
    if not eligible:
        raise ValueError("No checkpoint within the budget")
    return eligible[-1]


def oracle_select(primary_metric: list[float]) -> int:
    """Checkpoint with the smallest primary metric (KS distance to the retrained model)."""
    return int(np.argmin(primary_metric))


def class_matched_error(errors: np.ndarray, ref_labels: np.ndarray,
                        forget_labels: np.ndarray) -> float:
    """Error on the reference set, reweighted so each class counts as it does in F."""
    errors, ref_labels = np.asarray(errors, dtype=float), np.asarray(ref_labels)
    classes, counts = np.unique(forget_labels, return_counts=True)
    total = 0.0
    for c, n in zip(classes, counts, strict=True):
        mask = ref_labels == c
        if not mask.any():
            raise ValueError(f"No reference example of class {c}")
        total += n * errors[mask].mean()
    return total / counts.sum()


def scrub_r_select(forget_error: list[float], reference_error: float) -> int:
    """SCRUB+R: the checkpoint whose forget error is closest to the reference error.

    Kurmanji et al. take the reference as the error of the model at the END of SCRUB on
    a validation set of the forget set's distribution; here that set is H_cal,
    class-matched with `class_matched_error`.
    """
    return int(np.argmin(np.abs(np.asarray(forget_error) - reference_error)))
