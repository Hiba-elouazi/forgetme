"""MRS indicator (N8): calibration, sign convention, stratification, difficulty offsets."""

import numpy as np
import pytest

from forgetme.calibrate.indicator import MatchedReferenceIndicator, make_strata, stratified_gap
from forgetme.config import ModelConfig
from forgetme.data.datasets import to_dataset
from forgetme.models.train import init_and_train

STATS = ["auc", "tail"]


def _draw(rng, n_f=300, n_m=3000, n_strata=5, shift=0.0):
    s_f, s_m = rng.integers(0, n_strata, n_f), rng.integers(0, n_strata, n_m)
    b_f = rng.exponential(size=n_f) + s_f - shift  # shift > 0: forget looks like members
    b_m = rng.exponential(size=n_m) + s_m
    return b_f, b_m, s_f, s_m


@pytest.mark.parametrize("statistic", STATS)
def test_same_distribution_is_accepted_at_the_nominal_rate(statistic):
    """Forget and references from one distribution: |g| > tau in about 5% of draws."""
    rng = np.random.default_rng(0)
    rejections = 0
    for i in range(40):
        g, tau = stratified_gap(*_draw(rng), statistic=statistic, n_perm=300, seed=i)
        rejections += abs(g) > tau
    assert rejections <= 6  # 5% of 40 is 2; allow sampling noise


@pytest.mark.parametrize("statistic", STATS)
def test_sign_convention(statistic):
    rng = np.random.default_rng(1)
    g, tau = stratified_gap(*_draw(rng, shift=0.6), statistic=statistic, n_perm=300)
    assert g > tau  # forget losses lower than never-seen ones: still member-like
    g, tau = stratified_gap(*_draw(rng, shift=-0.6), statistic=statistic, n_perm=300)
    assert g < -tau  # overshoot: forget examples look worse than never-seen data


def test_stratification_removes_a_class_composition_artefact():
    """Forget set from the 'easy' strata only: pooled AUC sees a gap, stratified does not."""
    rng = np.random.default_rng(2)
    s_f = rng.integers(0, 2, 400)  # strata 0 and 1 only
    s_m = rng.integers(0, 5, 4000)
    b_f, b_m = rng.exponential(size=400) + s_f, rng.exponential(size=4000) + s_m
    pooled, tau_p = stratified_gap(b_f, b_m, np.zeros(400), np.zeros(4000), n_perm=300)
    strat, tau_s = stratified_gap(b_f, b_m, s_f, s_m, n_perm=300)
    assert pooled > tau_p and abs(strat) <= tau_s


def test_difficulty_offset_reveals_memorized_hard_examples():
    """Hard forget examples fitted as well as typical never-seen ones (decision 0005).

    Raw losses have the same marginal distribution, so the uncalibrated gap is ~0; once
    each loss is compared with its difficulty, the forget set is clearly member-like.
    """
    rng = np.random.default_rng(3)
    d_m = rng.uniform(0, 2, 4000)
    loss_m = d_m + rng.normal(0, 0.2, 4000)
    d_f = rng.uniform(1, 2, 400)  # atypical: hard examples
    loss_f = rng.uniform(0, 2, 400) + rng.normal(0, 0.2, 400)  # but fitted like typical ones
    zeros_f, zeros_m = np.zeros(400), np.zeros(4000)
    raw, tau_raw = stratified_gap(loss_f, loss_m, zeros_f, zeros_m, n_perm=300)
    cal, tau_cal = stratified_gap(loss_f - d_f, loss_m - d_m, zeros_f, zeros_m, n_perm=300)
    assert abs(raw) <= tau_raw and cal > tau_cal


def test_missing_reference_stratum_fails_loudly():
    with pytest.raises(ValueError):
        stratified_gap(np.ones(3), np.ones(3), np.array([0, 1, 2]), np.array([0, 1, 1]))


def test_make_strata():
    assert np.array_equal(make_strata([0, 2]), [0, 2])
    assert np.array_equal(make_strata([0, 2], [4, 1]), [4, 11])


def test_indicator_on_models_original_vs_retrained(tiny):
    """The model trained on F scores F as more member-like than a model that never saw F."""
    raw, s, mean, std = tiny["raw"], tiny["splits"], tiny["mean"], tiny["std"]
    forget_ids, retain_ids = s.train[:60], s.train[60:]

    def ds(ids):
        return to_dataset(raw.x_train, raw.y_train, ids, mean, std)

    cfg = ModelConfig(epochs=6, batch_size=64)
    original = init_and_train("cnn_small", ds(s.train), cfg, seed=0, threads=1).model
    retrained = init_and_train("cnn_small", ds(retain_ids), cfg, seed=1, threads=1).model
    forget, ref = ds(forget_ids), ds(s.h_cal)
    ind = MatchedReferenceIndicator(forget, ref, make_strata(raw.y_train[forget_ids]),
                                    make_strata(raw.y_train[s.h_cal]), n_perm=200,
                                    original=original)
    assert ind.check_cost == len(forget) + len(ind.reference)
    at_original, at_retrained = ind.gap(original), ind.gap(retrained)
    assert at_original.ref_drift == pytest.approx(0.0, abs=1e-9)
    assert at_original.g > at_retrained.g
    assert at_original.n_forget == 60 and at_original.tau > 0


def test_indicator_study_runs_end_to_end_on_synthetic_data(tmp_path):
    """The dev-condition study command produces its four outputs (smoke-sized)."""
    import yaml

    from forgetme.calibrate import indicator_study

    cfg = {"experiment": "study_smoke", "dataset": "synthetic",
           "synthetic": {"n_train": 6000, "n_test": 200, "seed": 5}, "splits": None,
           "model": {"epochs": 1, "batch_size": 128}, "forget": {"type": "dev"},
           "seeds": [0], "threads": 1, "results_dir": str(tmp_path / "results"),
           "artifacts_dir": str(tmp_path / "artifacts")}
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = tmp_path / "summary"
    indicator_study.main([str(path), "--out", str(out), "--draws", "3"])
    for name in ("indicator_study.csv", "indicator_power.csv", "indicator_by_quintile.csv",
                 "indicator_study.md"):
        assert (out / name).exists()
    assert "auc / class+diff / raw" in (out / "indicator_study.md").read_text(encoding="utf-8")


def test_trajectories_calibrate_mrs_end_to_end_on_synthetic_data(tmp_path):
    """Runs a method to its cap, scores every checkpoint, replays the 7.3 rule (H7b tooling)."""
    import json

    from forgetme.calibrate import trajectory
    from forgetme.config import from_dict

    cfg = from_dict({
        "experiment": "traj", "dataset": "synthetic",
        "synthetic": {"n_train": 6000, "n_test": 200, "seed": 5}, "splits": None,
        "model": {"epochs": 3, "batch_size": 128}, "forget": {"type": "dev"},
        "methods": [{"name": "neggrad_plus", "lr": 0.01, "beta": 0.9, "steps": 40,
                     "check_every": 10}],
        "seeds": [0], "threads": 1, "results_dir": str(tmp_path / "results"),
        "artifacts_dir": str(tmp_path / "artifacts")})
    md = trajectory.run(cfg).read_text(encoding="utf-8")
    rows = [json.loads(line) for line in
            (tmp_path / "results" / "traj_trajectories.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [10, 20, 30, 40]
    assert all({"g_auc_class_diff", "tau_tail_class", "w1", "ref_drift", "probe_acc"} <= set(r)
               for r in rows)
    assert "H7b" in md and "| neggrad_plus | 4 |" in md
    assert trajectory.spearman([1, 2, 3], [2, 4, 9]) == 1.0
