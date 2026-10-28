"""N4 similarity with noise floor and N5 population attacks: the acceptance criteria."""

import json

import numpy as np
import pytest
import torch

from forgetme.config import ModelConfig, from_dict
from forgetme.data.datasets import to_dataset
from forgetme.evaluation import mia
from forgetme.evaluation import similarity as sim
from forgetme.evaluation.suite import ReferenceModels, evaluate
from forgetme.models.train import init_and_train
from forgetme.runner import run


def test_a_model_compared_with_itself_scores_perfectly(rng):
    z = torch.from_numpy(rng.normal(size=(300, 10)))
    losses = rng.exponential(size=300)
    assert sim.prediction_agreement(z, z) == 1.0
    assert sim.js_divergence(z, z) == pytest.approx(0.0, abs=1e-12)
    assert sim.wasserstein1(losses, losses) == 0.0 and sim.ks_distance(losses, losses) == 0.0
    assert sim.wasserstein1_log1p(losses, losses) == 0.0
    model = torch.nn.Linear(4, 3)
    assert sim.parameter_distance(model, model) == 0.0


def test_js_divergence_bounds_and_symmetry(rng):
    a = torch.full((5, 10), -50.0)
    b = a.clone()
    a[:, 0], b[:, 1] = 50.0, 50.0  # one-hot on different classes: disjoint outputs
    assert sim.js_divergence(a, b) == pytest.approx(1.0, abs=1e-9)
    x, y = (torch.from_numpy(rng.normal(size=(200, 10))) for _ in range(2))
    assert sim.js_divergence(x, y) == pytest.approx(sim.js_divergence(y, x), abs=1e-12)
    assert 0.0 < sim.js_divergence(x, y) < 1.0
    assert sim.prediction_agreement(a, b) == 0.0


def test_paired_excess_over_the_noise_floor(rng):
    ref = rng.exponential(size=500)
    floor = ref + rng.normal(0, 0.05, 500)  # a second retrain: close to the reference
    same = ref + rng.normal(0, 0.05, 500)   # a method exactly as close as retraining
    far = ref * 0.2                          # an original-like model: losses far lower
    point, lo, hi = sim.paired_excess(sim.wasserstein1, same, floor, ref, n_boot=300)
    assert lo <= 0.0 <= hi or abs(point) < 0.01
    point, lo, hi = sim.paired_excess(sim.wasserstein1, far, floor, ref, n_boot=300)
    assert lo > 0.0 and point > 0.3
    with pytest.raises(ValueError):
        sim.paired_excess(sim.wasserstein1, far[:10], floor, ref)


def test_attacks_separable_identical_and_redundant(rng):
    """AUC near 1 on separable scores, near 0.5 on identical ones (N5 acceptance)."""
    n = 2000
    z_non = torch.from_numpy(rng.normal(0, 1, (n, 10)))
    y = torch.from_numpy(rng.integers(0, 10, n))
    z_mem = z_non.clone()
    z_mem[torch.arange(n), y] += 12.0  # members: confident and correct
    mem, non = mia.attack_scores(z_mem, y), mia.attack_scores(z_non, y)
    for att in mia.ATTACKS:
        assert mia.attack_summary(mem[att], non[att], n_boot=50)["auc"] > 0.97
        same = mia.attack_summary(non[att], mia.attack_scores(z_non, y)[att], n_boot=50)
        assert same["auc"] == pytest.approx(0.5, abs=1e-12)
    # the loss score is log p(y|x), and the TRUE-label confidence ranks identically
    p_true = torch.softmax(z_mem.double(), 1)[torch.arange(n), y].numpy()
    assert np.allclose(np.exp(mem["loss"]), p_true)
    assert mia.auc(p_true, np.exp(non["loss"])) == pytest.approx(mia.auc(mem["loss"], non["loss"]))


def test_evaluate_reports_floor_and_retained_attacks(tiny):
    raw, s, mean, std = tiny["raw"], tiny["splits"], tiny["mean"], tiny["std"]

    def ds(ids, test=False):
        return to_dataset(raw.x_test if test else raw.x_train,
                          raw.y_test if test else raw.y_train, ids, mean, std)

    forget_ids, retain_ids = s.train[:40], s.train[40:]
    cfg = ModelConfig(epochs=3, batch_size=64)
    original = init_and_train("cnn_small", ds(s.train), cfg, seed=0, threads=1).model
    oracle = init_and_train("cnn_small", ds(retain_ids), cfg, seed=1, threads=1).model
    floor = init_and_train("cnn_small", ds(retain_ids), cfg, seed=2, threads=1).model
    data = {"retain": ds(retain_ids), "forget": ds(forget_ids), "h_eval": ds(s.h_eval),
            "test": ds(s.test, test=True)}
    refs = ReferenceModels([oracle], noise_floor=floor)
    at_oracle = evaluate(oracle, data, refs=refs, n_boot=50)
    assert at_oracle["agree_forget_vs_retrain"] == 1.0
    assert at_oracle["w1_forget_vs_retrain"] == 0.0 and at_oracle["param_dist_vs_retrain"] == 0
    out = evaluate(original, data, refs=refs, n_boot=50)
    for key in ("agree_forget_noise_floor", "w1log_forget_vs_retrain", "w1log_forget_excess_lo", "js_test_noise_floor", "w1_forget_noise_floor",
                "ks_forget_noise_floor", "param_dist_noise_floor", "w1_forget_excess_lo",
                "agree_forget_excess_hi", "mia_conf_auc_retain", "mia_entropy_tpr1_forget",
                "mia_loss_auc_lo_retain", "acc_test_by_class"):
        assert key in out, key
    assert out["mia_auc_forget"] == out["mia_loss_auc_forget"]  # names kept for G1 and MVP
    assert len(out["acc_test_by_class"]) == 10
    assert out["w1_forget_noise_floor"] == at_oracle["w1_forget_noise_floor"]  # per seed


def test_runner_recomputes_rows_after_a_metric_change_without_rerunning_unlearning(
        tmp_path, monkeypatch):
    import forgetme.runner as runner

    cfg = from_dict({
        "experiment": "versions", "dataset": "synthetic",
        "synthetic": {"n_train": 600, "n_test": 200, "seed": 3}, "splits": None,
        "model": {"epochs": 2, "batch_size": 64},
        "forget": {"type": "random", "fraction": 0.05},
        "methods": [{"name": "retrain"}, {"name": "retrain_noise_floor"},
                    {"name": "finetune", "steps": 4, "check_every": 2}],
        "seeds": [0], "threads": 1, "timing_repeats": 1,
        "results_dir": str(tmp_path / "results"), "artifacts_dir": str(tmp_path / "artifacts")})
    calls = []
    real = runner.unlearn
    monkeypatch.setattr(runner, "unlearn", lambda *a, **k: calls.append(1) or real(*a, **k))
    path = run(cfg)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 1 and len(rows) == 3
    assert all("w1_forget_noise_floor" in r for r in rows)
    floor_row = rows[1]
    assert floor_row["w1_forget_vs_retrain"] == floor_row["w1_forget_noise_floor"]

    run(cfg)  # same versions: nothing to do
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3 and len(calls) == 1
    monkeypatch.setattr(runner, "EVAL_VERSION", 999)  # a metric changed
    run(cfg)
    new = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()][3:]
    assert len(new) == 3 and len(calls) == 1  # rows recomputed, unlearning loaded from cache
    assert new[2]["cost_seconds"] == rows[2]["cost_seconds"]  # timing kept from the real run
    assert new[2]["acc_forget"] == rows[2]["acc_forget"]
    assert new[2]["eval_version"] == 999 and rows[2]["code_version"] == new[2]["code_version"]
    # checkpoints are named after the model's cache key, so a metric bump keeps them reachable
    from pathlib import Path

    assert new[2]["checkpoint_dir"] == rows[2]["checkpoint_dir"]
    assert len(list(Path(new[2]["checkpoint_dir"]).glob("check_*.pt"))) == 2


def test_noise_floor_distribution_end_to_end(tmp_path):
    import yaml

    from forgetme.evaluation import noise_floor

    raw = {"experiment": "nf", "dataset": "synthetic",
           "synthetic": {"n_train": 6000, "n_test": 200, "seed": 5}, "splits": None,
           "model": {"epochs": 2, "batch_size": 128}, "forget": {"type": "dev"},
           "seeds": [0], "threads": 1, "artifacts_dir": str(tmp_path / "artifacts")}
    path = tmp_path / "nf.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    noise_floor.main([str(path), "--extra", "1", "--out", str(tmp_path / "out")])
    text = (tmp_path / "out" / "nf_noise_floor.md").read_text(encoding="utf-8")
    assert "3 retrained models with independent seeds give 3" in text
    for metric in noise_floor.METRICS:
        assert f"| {metric} |" in text
    a = np.array([0.0, 0.0, 0.0, 10.0])
    assert noise_floor.tail_dominance(a, np.zeros(4), k=1) == 1.0


def test_log1p_w1_bounds_the_weight_of_exploding_losses(rng):
    base = rng.exponential(0.1, size=500)
    spiked = base.copy()
    spiked[:5] = 40.0  # five exploding losses
    shifted = base + 0.05  # every loss moves a little
    assert sim.wasserstein1(spiked, base) > sim.wasserstein1(shifted, base)  # raw: spikes win
    assert sim.wasserstein1_log1p(spiked, base) < 2 * sim.wasserstein1_log1p(shifted, base)
