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
