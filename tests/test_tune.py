import json

from forgetme.config import from_dict
from forgetme.tune import expand, run, select


def test_expand_grid():
    assert expand({"lr": [1, 2], "beta": 0.9}) == [{"lr": 1, "beta": 0.9},
                                                    {"lr": 2, "beta": 0.9}]
    assert len(expand({"a": [1, 2], "b": [3, 4, 5]})) == 6


def test_select_respects_retain_constraint():
    rows = [{"w1": 0.1, "ks": 0.3, "step": 5, "probe_acc": 0.95},
            {"w1": 0.05, "ks": 0.1, "step": 10, "probe_acc": 0.90},  # best, too much damage
            {"w1": 0.1, "ks": 0.2, "step": 2, "probe_acc": 0.955}]
    assert select(rows, orig_probe_acc=0.96)["step"] == 2  # ties go to the cheaper stop
    assert select(rows, orig_probe_acc=0.96, metric="ks")["step"] == 2
    assert select(rows, orig_probe_acc=0.99) is None


def test_tune_end_to_end_on_synthetic(tmp_path):
    cfg = from_dict({
        "experiment": "dev_test", "dataset": "synthetic",
        "synthetic": {"n_train": 600, "n_test": 200, "seed": 3}, "splits": None,
        "model": {"epochs": 2, "batch_size": 64}, "forget": {"type": "dev"},
        "methods": [{"name": "finetune", "lr": [0.01, 0.03], "steps": 6, "check_every": 3}],
        "seeds": [0], "threads": 1, "results_dir": str(tmp_path / "results"),
        "artifacts_dir": str(tmp_path / "artifacts")})
    summary = run(cfg)
    rows = [json.loads(line) for line in (tmp_path / "results" / "dev_test.jsonl").open()]
    assert len(rows) == 4 and {r["step"] for r in rows} == {3, 6}  # 2 settings x 2 checks
    assert all(len(r["forget_losses"]) == len(rows[0]["forget_losses"]) > 0 for r in rows)
    assert not (tmp_path / "artifacts" / "tuning").exists() or not any(
        (tmp_path / "artifacts" / "tuning").iterdir())
    assert summary.read_text().count("finetune") == 1
    run(cfg)  # resumes: nothing new
    assert len((tmp_path / "results" / "dev_test.jsonl").read_text().splitlines()) == 4
