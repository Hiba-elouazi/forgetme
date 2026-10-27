"""Cross-fitted difficulty proxy and atypical forget sets (proposal 6.3). Owner: Nourhane (N6).

Per seed, two models are trained on the two halves of D_train (`half_split`). Every
D_train example is scored by the model that did NOT see it; every other example (H_cal,
H_eval) by one of the two models, chosen by a fixed hash of its index (`scorer_of`). So
each example gets exactly one out-of-sample loss, which follows the held-out logic of
the C-score (Jiang et al. 2021) at the cost of two half-size trainings per seed.

Losses are binned into quintiles WITHIN each class (`class_quintiles`): bin 0 holds a
class's easiest fifth, bin 4 its hardest. Atypical forget sets are drawn from bin 4,
class by class in proportion to D_train's class frequencies (`atypical_forget`), so they
differ from random sets in difficulty, not in class balance.

This module is pure NumPy: the two half models are trained and cached by the runner
(`runner.difficulty_scores`), which passes their per-example losses to `cross_fit`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from forgetme.seeding import derive_seed

N_BINS = 5


def half_split(train: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Two disjoint, sorted halves of D_train under a seed of their own."""
    rng = np.random.default_rng(derive_seed("difficulty", "halves", seed))
    perm = rng.permutation(np.asarray(train))
    mid = len(perm) // 2
    return np.sort(perm[:mid]), np.sort(perm[mid:])


def scorer_of(ids: np.ndarray, half_a: np.ndarray, half_b: np.ndarray) -> np.ndarray:
    """0 if example i is scored by model A, 1 if by model B.

    A model never scores an example it was trained on: half-A examples go to model B
    and vice versa. Examples outside D_train go to the model picked by a fixed hash of
    their index, so the assignment is identical on every machine and for every seed.
    """
    ids = np.asarray(ids, dtype=np.int64)
    in_a, in_b = np.isin(ids, half_a), np.isin(ids, half_b)
    if (in_a & in_b).any():
        raise ValueError("The two halves overlap")
    by_hash = np.array([derive_seed("difficulty", "scorer", int(i)) % 2 for i in ids])
    return np.where(in_a, 1, np.where(in_b, 0, by_hash)).astype(np.int64)


@dataclass
class DifficultyScores:
    """One out-of-sample loss and one within-class quintile per example."""

    ids: np.ndarray  # sorted indices into the official training set
    loss: np.ndarray  # out-of-sample cross-entropy, float64
    bin: np.ndarray  # 0 (easiest fifth of its class) .. N_BINS - 1 (hardest)

    def lookup(self, ids: np.ndarray, field: str = "bin") -> np.ndarray:
        """Values of `field` ("bin" or "loss") for `ids`, in the order given."""
        ids = np.asarray(ids, dtype=np.int64)
        pos = np.searchsorted(self.ids, ids)
        if (pos >= len(self.ids)).any() or not np.array_equal(self.ids[pos], ids):
            raise KeyError("Some ids have no difficulty score")
        return getattr(self, field)[pos]

    def to_npz(self, path) -> None:
        np.savez_compressed(path, ids=self.ids, loss=self.loss, bin=self.bin)

    @classmethod
    def from_npz(cls, path) -> DifficultyScores:
        with np.load(path) as z:
            return cls(z["ids"], z["loss"], z["bin"])


def class_quintiles(loss: np.ndarray, labels: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """Bin each loss into within-class quantile bins (0 = easiest, n_bins - 1 = hardest).

    Ranks are used rather than loss thresholds, so ties and duplicated values still
    give bins of (almost) equal size: bin = floor(n_bins * rank / n_class).
    """
    loss, labels = np.asarray(loss, dtype=np.float64), np.asarray(labels)
    bins = np.empty(len(loss), dtype=np.int64)
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        order = idx[np.argsort(loss[idx], kind="stable")]
        bins[order] = (n_bins * np.arange(len(idx))) // len(idx)
    return bins


def cross_fit(ids: np.ndarray, labels: np.ndarray, loss_a: np.ndarray, loss_b: np.ndarray,
              half_a: np.ndarray, half_b: np.ndarray, n_bins: int = N_BINS) -> DifficultyScores:
    """Combine the two half models' losses into one out-of-sample score per example.

    `loss_a[i]` and `loss_b[i]` are the losses of example `ids[i]` under models A and B;
    `labels[i]` is its label. Returns scores sorted by id.
    """
    ids = np.asarray(ids, dtype=np.int64)
    order = np.argsort(ids)
    ids, labels = ids[order], np.asarray(labels)[order]
    loss_a, loss_b = np.asarray(loss_a, np.float64)[order], np.asarray(loss_b, np.float64)[order]
    who = scorer_of(ids, half_a, half_b)
    loss = np.where(who == 0, loss_a, loss_b)
    return DifficultyScores(ids, loss, class_quintiles(loss, labels, n_bins))


def atypical_forget(train: np.ndarray, labels: np.ndarray, scores: DifficultyScores,
                    fraction: float, seed: int, exclude: np.ndarray | None = None,
                    n_bins: int = N_BINS) -> np.ndarray:
    """`fraction * len(train)` examples from the hardest within-class bin.

    Each class contributes in proportion to its share of D_train (largest-remainder
    rounding, so the total is exact). `labels` is indexed by official training-set
    index, like `raw.y_train`. Examples in `exclude` (the dev set) are never drawn.
    """
    train = np.asarray(train, dtype=np.int64)
    if not 0 < fraction < 1:
        raise ValueError("fraction must be in (0, 1)")
    total = max(1, int(round(fraction * len(train))))
    candidates = np.setdiff1d(train, exclude) if exclude is not None else train
    hard = candidates[scores.lookup(candidates) == n_bins - 1]

    classes, counts = np.unique(np.asarray(labels)[train], return_counts=True)
    quota = total * counts / counts.sum()
    take = np.floor(quota).astype(int)
    for k in np.argsort(-(quota - take), kind="stable")[: total - take.sum()]:
        take[k] += 1

    rng = np.random.default_rng(derive_seed("forget", "atypical", fraction, seed))
    chosen = []
    for c, n in zip(classes, take, strict=True):
        pool = hard[np.asarray(labels)[hard] == c]
        if n > len(pool):
            raise ValueError(f"Class {c}: {n} atypical examples asked, {len(pool)} available")
        chosen.append(rng.choice(pool, n, replace=False))
    return np.sort(np.concatenate(chosen))
