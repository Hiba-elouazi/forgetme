import numpy as np
import pytest

from forgetme.config import from_dict
from forgetme.evaluation import rescore_tuning as rt
from forgetme.tune import run as tune_run

REF = np.full(10, 0.1)
A = REF.copy()
A[0] = 20.0  # one exploding loss: far under raw W1 (1.99), close under log1p W1 (0.295)
B = REF + 0.5  # every loss a little higher: close under raw W1 (0.5), far under log1p (0.375)


def _rows():
    return [
        {"method": "m", "params": {"lr": 1, "epochs": 2}, "step": 50, "probe_acc": 0.96,
         "forget_losses": A.tolist()},
        {"method": "m", "params": {"lr": 2, "epochs": 2}, "step": 50, "probe_acc": 0.96,
         "forget_losses": B.tolist()},
        {"method": "m", "params": {"lr": 3, "epochs": 2}, "step": 50, "probe_acc": 0.90,
         "forget_losses": REF.tolist()},  # identical to retraining, but breaks the utility rule
    ]


def test_winners_under_each_metric_and_the_gap_between_them():
    out = rt.compare(_rows(), REF, orig_probe_acc=0.96, n_boot=200)["m"]
    assert out["old_winner"]["params"]["lr"] == 2 and out["new_winner"]["params"]["lr"] == 1
    assert not out["same_setting"] and out["n_feasible_settings"] == 2
    assert out["old_setting_rank_under_new"] == 2
    pt, lo, hi = out["new_gap"]  # log1p W1: old winner minus new winner
    expected = (np.log(1.6) - np.log(1.1)) - (np.log(21) - np.log(1.1)) / 10
    assert abs(pt - expected) < 1e-9 and lo <= pt <= hi
    assert abs(out["old_gap"][0] - (1.99 - 0.5)) < 1e-9  # raw W1: new winner minus old winner


def test_frozen_points_are_scored_and_checked_against_the_utility_rule():
    frozen = {"m": ({"lr": 2}, 50)}
    out = rt.compare(_rows(), REF, 0.96, frozen=frozen, n_boot=50)["m"]
    assert out["frozen"]["params"]["lr"] == 2 and out["frozen_feasible"]
    assert out["frozen_new_gap"][0] == pytest.approx(out["new_gap"][0])
    out = rt.compare(_rows(), REF, 0.96, frozen={"m": ({"lr": 3}, 50)}, n_boot=50)["m"]
    assert out["frozen"]["params"]["lr"] == 3 and not out["frozen_feasible"]
    assert rt.compare(_rows(), REF, 0.96, frozen={"m": ({"lr": 9}, 50)})["m"]["frozen"] is None


def test_bootstrap_is_deterministic():
    a = rt.compare(_rows(), REF, 0.96, n_boot=100, seed=4)["m"]["new_gap"]
    assert a == rt.compare(_rows(), REF, 0.96, n_boot=100, seed=4)["m"]["new_gap"]


def test_frozen_points_from_an_experiment_config():
    cfg = from_dict({"experiment": "x", "dataset": "synthetic", "methods": [
        {"name": "original"},
        {"name": "finetune", "lr": 0.01, "steps": 450, "check_every": 50},
        {"name": "scrub", "lr": 0.02, "max_epochs": 1, "steps": 550, "check_every": 50}]})
    assert rt.frozen_points(cfg) == {"finetune": ({"lr": 0.01}, 450),
                                     "scrub": ({"lr": 0.02, "max_epochs": 1}, 550)}


def _tune_cfg(tmp_path, **extra):
    return from_dict({
        "experiment": "dev_test", "dataset": "synthetic",
        "synthetic": {"n_train": 600, "n_test": 200, "seed": 3}, "splits": None,
        "model": {"epochs": 2, "batch_size": 64}, "forget": {"type": "dev"},
        "methods": [{"name": "finetune", "lr": [0.01, 0.03], "steps": 6, "check_every": 3}],
        "seeds": [0], "threads": 1, "results_dir": str(tmp_path / "results"),
        "artifacts_dir": str(tmp_path / "artifacts"), **extra})


def test_tune_selects_by_a_metric_added_after_the_grid_ran(tmp_path):
    """Decision 0010: rows keep their losses, so a later primary metric needs no retraining."""
    tune_run(_tune_cfg(tmp_path))
    rows = tmp_path / "results" / "dev_test.jsonl"
    n = len(rows.read_text(encoding="utf-8").splitlines())
    summary = tune_run(_tune_cfg(tmp_path, primary_metric="w1_log1p"))
    assert len(rows.read_text(encoding="utf-8").splitlines()) == n  # re-scored, not re-run
    header = summary.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert {"w1_log1p", "original_w1_log1p", "noise_floor_w1_log1p"} <= set(header)


def test_rescore_end_to_end_on_a_synthetic_grid(tmp_path):
    cfg = _tune_cfg(tmp_path)
    tune_run(cfg)
    frozen = from_dict({"experiment": "y", "dataset": "synthetic", "methods": [
        {"name": "finetune", "lr": 0.01, "steps": 6, "check_every": 3}]})
    report = rt.run(cfg, frozen_cfg=frozen, n_boot=50)
    text = report.read_text(encoding="utf-8")
    assert report.name == "dev_test_rescore_w1_log1p.md"
    assert "finetune" in text and "noise floor" in text and "Frozen" in text


def test_rescore_ignores_rows_outside_the_current_grid(tmp_path):
    """Rows of a superseded method version or grid share the file (decision 0013)."""
    import json

    cfg = _tune_cfg(tmp_path)
    tune_run(cfg)
    rows_path = tmp_path / "results" / "dev_test.jsonl"
    first = json.loads(rows_path.read_text(encoding="utf-8").splitlines()[0])
    stale = {**first, "run_id": "stale", "params": {"lr": 0.777, "steps": 6, "check_every": 3}}
    with rows_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(stale) + "\n")
    text = rt.run(cfg, n_boot=20).read_text(encoding="utf-8")
    assert text.startswith("# Dev tuning re-scored") and "4 checkpoints" in text
    assert "0.777" not in text


def test_a_drop_of_exactly_one_point_is_feasible():
    """Pins "at most 1 point lost" (0020) on a 1,000-example probe grid, through the same
    `drop_exceeds` as `tune.select`. The old form here (`probe >= original - limit`) already
    kept exact 1-point drops; the float slip of 0020 was in the guard's form."""
    rows = [{**r, "probe_acc": 0.985} for r in _rows()[:2]]
    out = rt.compare(rows, REF, orig_probe_acc=0.995, frozen={"m": ({"lr": 2}, 50)},
                     n_boot=20)["m"]
    assert out["n_feasible_settings"] == 2 and out["frozen_feasible"]
