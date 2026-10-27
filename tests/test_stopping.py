"""E5: stopping arms replayed from one recorded trajectory per run (H6)."""

import json

import pytest

from forgetme.config import from_dict
from forgetme.stopping import VARIANTS, gap_closed, run


def _cfg(tmp_path):
    return from_dict({
        "experiment": "e5_test", "dataset": "synthetic",
        "synthetic": {"n_train": 600, "n_test": 200, "seed": 3}, "splits": None,
        "model": {"epochs": 2, "batch_size": 64}, "forget": {"type": "random", "fraction": 0.05},
        "methods": [{"name": "neggrad_plus", "lr": 0.01, "beta": 0.8, "steps": 12,
                     "dev_budget": 6, "batch_size": 64}],
        "monitor": {"type": "mrs", "check_every": 2, "patience": 2},
        "seeds": [0], "threads": 1, "results_dir": str(tmp_path / "results"),
        "artifacts_dir": str(tmp_path / "artifacts")})


def test_arms_from_one_trajectory(tmp_path):
    path = run(_cfg(tmp_path))
    rows = {r["arm"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    assert set(rows) == {"fixed", "oracle", "scrub_r", *(v[0] for v in VARIANTS)}
    assert rows["fixed"]["step"] == 6  # the transferred dev budget
    assert all(rows["oracle"]["w1"] <= r["w1"] + 1e-12 for r in rows.values())
    assert rows["oracle"]["gap_closed"] in (None, 1.0) and rows["fixed"]["gap_closed"] in (None, 0.0)
    for r in rows.values():  # charged at least up to the checkpoint it ends at
        assert r["decided_at"] >= r["index"] and r["cost_fraction"] > 0
    traj = list((tmp_path / "artifacts" / "trajectories").glob("*.npz"))
    assert len(traj) == 1
    stamp = traj[0].stat().st_mtime_ns
    run(_cfg(tmp_path))  # the arms are replayed; the unlearning run is not repeated
    assert traj[0].stat().st_mtime_ns == stamp


def test_gap_closed():
    assert gap_closed(0.3, 0.2, 0.1) == pytest.approx(0.5)
    assert gap_closed(0.3, 0.3, 0.1) == 0.0 and gap_closed(0.1, 0.1, 0.1) is None
