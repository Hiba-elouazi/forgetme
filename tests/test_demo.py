"""Demo backend (proposal 12.1): everything from the runner's cache, on synthetic data."""

import pytest

from forgetme.config import from_dict
from forgetme.demo import (
    PRIMARY_VARIANT,
    REGENERATE,
    history,
    load_case,
    loss_histograms,
    panel,
    preflight,
    run_live,
    run_live_mrs,
)
from forgetme.runner import run
from forgetme.stopping import run as run_e5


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


def test_live_mrs_stops_where_e5_replay_stopped(tmp_path):
    e5 = from_dict({
        "experiment": "e5_demo", "dataset": "synthetic",
        "synthetic": {"n_train": 600, "n_test": 200, "seed": 3}, "splits": None,
        "model": {"epochs": 2, "batch_size": 64}, "forget": {"type": "random", "fraction": 0.05},
        "methods": [{"name": "neggrad_plus", "lr": 0.01, "beta": 0.8, "steps": 12,
                     "dev_budget": 6, "batch_size": 64}],
        "monitor": {"type": "mrs", "check_every": 2, "patience": 2},
        "seeds": [0], "threads": 1, "results_dir": str(tmp_path / "results"),
        "artifacts_dir": str(tmp_path / "artifacts")})
    run(_cfg(tmp_path))  # the same original, but no E5 run yet
    with pytest.raises(ValueError, match="No E5 curves"):
        run_live_mrs(load_case(_cfg(tmp_path)), "neggrad_plus", tmp_path / "x", e5)
    assert any("No E5 curves" in p for p in preflight([(_cfg(tmp_path), e5)], [0], "neggrad_plus"))
    run_e5(e5)  # caches the original and records E5's curves
    assert preflight([(_cfg(tmp_path), e5)], [0], "neggrad_plus") == []  # ready
    case = load_case(e5, seed=0)
    seen = []  # the page draws each check as MRS takes it
    live = run_live_mrs(case, "neggrad_plus", tmp_path / "live", e5,
                        on_check=lambda check, decision: seen.append((check, decision.action)))
    assert [c for c, _ in seen] == live.checks
    assert seen[-1][1].name != "CONTINUE"  # the last check reported is the decision to stop
    assert live.variant == PRIMARY_VARIANT and live.e5_stop is not None
    assert live.stopped_at == live.e5_stop  # online controller == offline replay
    assert live.checks[-1].step < 12  # stopped online, before the cap
    assert [c.step for c in live.checks] == list(range(2, 2 * len(live.checks) + 1, 2))
    assert "NegGrad+ (MRS live)" in {r["model"] for r in panel(case)}
