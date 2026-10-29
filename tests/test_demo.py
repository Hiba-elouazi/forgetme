"""Demo backend (proposal 12.1): everything from the runner's cache, on synthetic data."""

import pytest

from forgetme.config import from_dict
from forgetme.demo import REGENERATE, history, load_case, loss_histograms, panel, run_live
from forgetme.runner import run


def _cfg(tmp_path, experiment="demo_test"):
    return from_dict({
        "experiment": experiment, "dataset": "synthetic",
        "synthetic": {"n_train": 600, "n_test": 200, "seed": 3}, "splits": None,
        "model": {"epochs": 2, "batch_size": 64}, "forget": {"type": "random", "fraction": 0.05},
        "methods": [{"name": "original"}, {"name": "retrain"},
                    {"name": "finetune", "lr": 0.01, "steps": 4, "batch_size": 64}],
        "seeds": [0], "threads": 1, "timing_repeats": 1,
        "results_dir": str(tmp_path / "results"), "artifacts_dir": str(tmp_path / "artifacts")})


def test_demo_reads_every_model_from_the_runner_cache(tmp_path):
    cfg = _cfg(tmp_path)
    run(cfg)
    case = load_case(cfg, seed=0)
    assert case.missing == [] and set(case.models) == {"original", "retrain", "finetune"}
    rows = {r["model"]: r for r in panel(case)}
    assert set(rows) == {"Original", "Retrain (oracle)", "Fine-tune"}
    assert rows["Retrain (oracle)"]["cost_vs_retrain"] == 1.0
    assert rows["Original"]["cost_vs_retrain"] is None
    n_retain = len(case.data["retain"])  # 4 steps of 64 vs 2 epochs over the retained set
    assert rows["Fine-tune"]["cost_vs_retrain"] == pytest.approx(4 * 64 / (2 * n_retain))
    for r in rows.values():
        assert 0.0 <= r["forget_acc"] <= 1.0 and 0.0 <= r["membership_auc"] <= 1.0
    forget, never_seen = loss_histograms(case)["Fine-tune"]
    assert len(forget) == len(case.data["forget"]) and len(never_seen) == len(case.data["h_eval"])

    model, seconds = run_live(case, "finetune", tmp_path / "live")
    assert seconds > 0 and "finetune (live)" in case.models
    assert {r["model"] for r in panel(case)} >= {"Fine-tune (live)"}

    assert [r["method"] for r in history(cfg)] == ["original", "retrain", "finetune"]
    assert REGENERATE.startswith("python -m forgetme.reporting.build")


def test_demo_lists_models_missing_from_the_cache(tmp_path):
    case = load_case(_cfg(tmp_path, "never_run"), seed=0)
    assert case.missing == ["original", "retrain", "finetune"] and case.models == {}
    assert panel(case) == [] and history(case.cfg) == []
