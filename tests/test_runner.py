import json

from forgetme.config import from_dict
from forgetme.runner import run


def _cfg(tmp_path):
    return from_dict({
        "experiment": "test_smoke", "dataset": "synthetic",
        "synthetic": {"n_train": 600, "n_test": 200, "seed": 3}, "splits": None,
        "model": {"epochs": 2, "batch_size": 64},
        "forget": {"type": "random", "fraction": 0.05},
        "methods": [{"name": "original"}, {"name": "retrain"}],
        "seeds": [0], "threads": 1,
        "results_dir": str(tmp_path / "results"), "artifacts_dir": str(tmp_path / "artifacts"),
    })


def test_runner_writes_rows_and_resumes(tmp_path):
    cfg = _cfg(tmp_path)
    path = run(cfg)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["method"] for r in rows] == ["original", "retrain"]
    for r in rows:
        assert {"run_id", "config_hash", "git_commit", "acc_test", "mia_auc_forget",
                "cost_passes"} <= set(r)
    # the original trained on F, the retrained model did not
    assert rows[0]["cost_passes"] > rows[1]["cost_passes"]
    run(cfg)  # second run: everything cached and already recorded
    assert len(path.read_text().splitlines()) == 2


def test_config_hash_is_stable(tmp_path):
    from forgetme.config import config_hash

    assert config_hash(_cfg(tmp_path)) == config_hash(_cfg(tmp_path))


def test_runner_unlearners_and_convex_track(tmp_path):
    base = {"dataset": "synthetic", "synthetic": {"n_train": 600, "n_test": 200, "seed": 3},
            "splits": None, "forget": {"type": "random", "fraction": 0.05}, "seeds": [0],
            "threads": 1, "results_dir": str(tmp_path / "results"),
            "artifacts_dir": str(tmp_path / "artifacts")}
    cnn = from_dict({**base, "experiment": "cnn", "model": {"epochs": 2, "batch_size": 64},
                     "methods": [{"name": "finetune", "steps": 6, "check_every": 3},
                                 {"name": "neggrad_plus", "epochs": 1, "beta": 0.8}],
                     "timing_repeats": 3})
    rows = [json.loads(line) for line in run(cnn).read_text().splitlines()]
    assert [r["method"] for r in rows] == ["finetune", "neggrad_plus"]
    assert rows[0]["max_steps"] == 6 and rows[0]["n_checkpoints"] == 2
    assert rows[1]["max_steps"] == 8  # ceil(n_retain / 64) for n_retain = 475
    assert all(r["stopped_by"] == "budget" and r["cost_passes"] > 0 for r in rows)
    assert all(len(r["seconds_all"]) == 3 for r in rows)
    assert rows[0]["cost_seconds"] == sorted(rows[0]["seconds_all"])[1]  # median of 3

    lr = from_dict({**base, "experiment": "convex", "model": {"arch": "logreg", "l2": 1.0},
                    "methods": [{"name": "original"}, {"name": "retrain"}, {"name": "newton"}]})
    rows = {r["method"]: r for r in map(json.loads, run(lr).read_text().splitlines())}
    assert rows["retrain"]["convex_dist_to_retrain"] == 0.0
    assert rows["original"]["convex_dist_vs_original"] == 1.0
    assert rows["newton"]["convex_dist_vs_original"] < 0.1
    assert rows["newton"]["cost_flops"] > 0 and rows["newton"]["cost_precompute_flops"] > 0


def test_a_fixed_method_gets_new_cache_keys_and_no_other_does(tmp_path):
    """Decision 0011: SCRUB v2 is recomputed; trained models and other methods stay cached."""
    from forgetme.data.splits import proportional_splits
    from forgetme.runner import _spec, method_version

    cfg, splits = _cfg(tmp_path), proportional_splits(600, 200, seed=3)
    assert method_version("scrub") == {"method_version": 2}
    assert method_version("finetune") == method_version("retrain") == {}
    assert _spec(cfg, splits, "unlearn-scrub", 0)["method_version"] == 2
    assert _spec(cfg, splits, "trajectory-scrub", 0)["method_version"] == 2
    for role in ("unlearn-finetune", "trajectory-neggrad_plus", "original", "retrain-oracle"):
        assert "method_version" not in _spec(cfg, splits, role, 0)
