"""Frozen data splits (proposal section 6.1). Owner: Nourhane (N1).

    python -m forgetme.data.splits            # check that splits/v1.json matches the generator
    python -m forgetme.data.splits --write    # only when creating a NEW version

v1: one permutation of the 60,000 official training images under seed 20261026 gives
D_train (first 50,000), H_cal (next 5,000) and H_eval (last 5,000); the same generator
then draws the 20,000-example pool P from D_train. The test set is the official one.
Every list is stored sorted. The sha256 covers the five lists, and loading refuses a
file whose content does not match it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

V1_SEED = 20261026
NAMES = ("train", "h_cal", "h_eval", "pool", "test")


@dataclass
class Splits:
    train: np.ndarray  # indices into the official training set
    h_cal: np.ndarray  # same; reference set for stopping and normalization
    h_eval: np.ndarray  # same; never used for tuning or stopping
    pool: np.ndarray  # subset of train, for the E4 ensembles
    test: np.ndarray  # indices into the official test set
    version: str = "v1"
    seed: int = V1_SEED

    def lists(self) -> dict[str, list[int]]:
        return {name: [int(i) for i in getattr(self, name)] for name in NAMES}

    def sha256(self) -> str:
        payload = json.dumps(self.lists(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _draw(n_full: int, n_test: int, sizes: tuple[int, int, int], n_pool: int, seed: int,
          version: str) -> Splits:
    n_train, n_cal, n_eval = sizes
    if n_train + n_cal + n_eval != n_full or n_pool > n_train:
        raise ValueError("Split sizes do not add up")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_full)
    train = np.sort(perm[:n_train])
    h_cal = np.sort(perm[n_train : n_train + n_cal])
    h_eval = np.sort(perm[n_train + n_cal :])
    pool = np.sort(rng.choice(train, n_pool, replace=False))
    return Splits(train, h_cal, h_eval, pool, np.arange(n_test), version=version, seed=seed)


def make_splits(version: str = "v1") -> Splits:
    """The generator behind each frozen version. Never change an existing version."""
    if version == "v1":
        return _draw(60_000, 10_000, (50_000, 5_000, 5_000), 20_000, V1_SEED, "v1")
    raise ValueError(f"Unknown splits version: {version}")


def proportional_splits(n_train: int, n_test: int, seed: int = 0) -> Splits:
    """v1's proportions (50:5:5, pool 40% of train) for synthetic data held in memory."""
    n_cal = n_eval = max(1, n_train // 12)
    n_tr = n_train - n_cal - n_eval
    return _draw(n_train, n_test, (n_tr, n_cal, n_eval), int(n_tr * 0.4), seed,
                 f"synthetic-{n_train}-{seed}")


def save_splits(splits: Splits, path: str | Path) -> None:
    record = {"version": splits.version, "seed": splits.seed, "sha256": splits.sha256(),
              **splits.lists()}
    Path(path).write_text(json.dumps(record, separators=(",", ":")), encoding="utf-8")


def load_splits(path: str | Path) -> Splits:
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    splits = Splits(*(np.asarray(record[name], dtype=np.int64) for name in NAMES),
                    version=record["version"], seed=record["seed"])
    if splits.sha256() != record["sha256"]:
        raise ValueError(f"{path}: content does not match its recorded sha256")
    return splits


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Check or write a frozen splits file")
    p.add_argument("--version", default="v1")
    p.add_argument("--path", default=None)
    p.add_argument("--write", action="store_true", help="write a NEW version's file")
    args = p.parse_args(argv)
    path = Path(args.path or f"splits/{args.version}.json")
    splits = make_splits(args.version)
    if args.write:
        if path.exists():
            raise SystemExit(f"{path} exists; frozen files are never overwritten")
        save_splits(splits, path)
        print(f"wrote {path} sha256={splits.sha256()}")
        return
    frozen = load_splits(path)
    status = "matches" if frozen.sha256() == splits.sha256() else "DOES NOT MATCH"
    print(f"{path} {status} the generator (sha256={frozen.sha256()})")


if __name__ == "__main__":
    main()
