"""Cross-fitted difficulty proxy and atypical forget sets (N6)."""

import numpy as np
import pytest

from forgetme.config import from_dict
from forgetme.data.difficulty import (
    DifficultyScores,
    atypical_forget,
    class_quintiles,
    cross_fit,
    half_split,
    scorer_of,
)
from forgetme.data.forget_sets import random_forget
from forgetme.runner import difficulty_scores, load_data, make_forget_ids


def test_half_split_is_a_deterministic_partition():
    train = np.arange(0, 2000, 2)
    a, b = half_split(train, seed=0)
    assert len(a) == len(b) == 500
    assert not set(a) & set(b) and set(a) | set(b) == set(train)
    a2, _ = half_split(train, seed=0)
    assert np.array_equal(a, a2)
    assert not np.array_equal(a, half_split(train, seed=1)[0])


def test_no_model_scores_an_example_it_was_trained_on():
    train = np.arange(1000)
    a, b = half_split(train, seed=3)
    outside = np.arange(1000, 1400)
    who = scorer_of(np.concatenate([a, b, outside]), a, b)
    assert (who[: len(a)] == 1).all()  # half A is scored by model B
    assert (who[len(a): len(a) + len(b)] == 0).all()
    assert 0.35 < who[len(a) + len(b):].mean() < 0.65  # held-out: hash, about half each
    assert np.array_equal(who, scorer_of(np.concatenate([a, b, outside]), a, b))
    with pytest.raises(ValueError):
        scorer_of(train, a, np.concatenate([b, a[:1]]))


def test_class_quintiles_are_equal_sized_and_monotone(rng):
    labels = np.repeat(np.arange(3), 100)
    loss = rng.exponential(size=300)
    bins = class_quintiles(loss, labels)
    for c in range(3):
        idx = labels == c
        assert np.array_equal(np.bincount(bins[idx], minlength=5), [20] * 5)
        order = np.argsort(loss[idx])
        assert (np.diff(bins[idx][order]) >= 0).all()  # higher loss, never an easier bin


def test_cross_fit_takes_the_out_of_sample_loss():
    train, outside = np.arange(100), np.arange(100, 120)
    a, b = half_split(train, seed=0)
    ids = np.concatenate([outside, train])  # unsorted on purpose
    labels = ids % 2
    scores = cross_fit(ids, labels, np.full(len(ids), 1.0), np.full(len(ids), 2.0), a, b)
    assert np.array_equal(scores.ids, np.sort(ids))
    assert (scores.lookup(a, "loss") == 2.0).all()  # half A scored by model B
    assert (scores.lookup(b, "loss") == 1.0).all()
    with pytest.raises(KeyError):
        scores.lookup(np.array([999]))


def _scores_for(train, labels, rng):
    loss = rng.exponential(size=len(train))
    return DifficultyScores(np.asarray(train), loss, class_quintiles(loss, labels[train]))


def test_atypical_sets_are_hard_exact_and_class_balanced(rng):
    train = np.arange(5000)
    labels = rng.integers(0, 10, size=5000)
    scores = _scores_for(train, labels, rng)
    dev = random_forget(train, 0.01, seed=99)
    f = atypical_forget(train, labels, scores, 0.05, seed=0, exclude=dev)
    assert len(f) == 250 and len(set(f)) == 250
    assert (scores.lookup(f) == 4).all() and not set(f) & set(dev)
    expected = 250 * np.bincount(labels, minlength=10) / 5000
    assert np.abs(np.bincount(labels[f], minlength=10) - expected).max() < 1.0
    assert np.array_equal(f, atypical_forget(train, labels, scores, 0.05, 0, exclude=dev))
    assert not np.array_equal(f, atypical_forget(train, labels, scores, 0.05, 1, exclude=dev))


def test_atypical_fails_loudly_when_a_class_runs_out(rng):
    train = np.arange(100)
    labels = np.zeros(100, dtype=int)
    scores = _scores_for(train, labels, rng)
    with pytest.raises(ValueError):
        atypical_forget(train, labels, scores, 0.5, seed=0)  # 50 asked, 20 in the top bin


def _cfg(tmp_path, forget_type="atypical"):
    return from_dict({
        "experiment": "test_difficulty", "dataset": "synthetic",
        "synthetic": {"n_train": 600, "n_test": 200, "seed": 3}, "splits": None,
        "model": {"epochs": 2, "batch_size": 64},
        "forget": {"type": forget_type, "fraction": 0.05},
        "seeds": [0], "threads": 1,
        "results_dir": str(tmp_path / "results"), "artifacts_dir": str(tmp_path / "artifacts"),
    })


def test_runner_scores_every_example_once_and_caches(tmp_path):
    cfg = _cfg(tmp_path)
    raw, splits = load_data(cfg)
    scores = difficulty_scores(cfg, raw, splits, seed=0)
    expected = np.union1d(np.union1d(splits.train, splits.h_cal), splits.h_eval)
    assert np.array_equal(scores.ids, expected)
    assert np.isfinite(scores.loss).all() and set(np.unique(scores.bin)) == set(range(5))
    assert len(list((tmp_path / "artifacts" / "difficulty").glob("*.npz"))) == 1
    again = difficulty_scores(cfg, raw, splits, seed=0)  # cache hit: same numbers
    assert np.array_equal(again.loss, scores.loss)

    forget = make_forget_ids(cfg, raw, splits, seed=0)
    assert len(forget) == round(0.05 * len(splits.train))
    assert (scores.lookup(forget) == 4).all()


def test_inspect_atypical_writes_a_picture(tmp_path):
    import yaml

    from forgetme.data import inspect_atypical

    raw_cfg = {"experiment": "inspect", "dataset": "synthetic",
               "synthetic": {"n_train": 600, "n_test": 200, "seed": 3}, "splits": None,
               "model": {"epochs": 1, "batch_size": 64}, "seeds": [0], "threads": 1,
               "artifacts_dir": str(tmp_path / "artifacts")}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(raw_cfg), encoding="utf-8")
    inspect_atypical.main([str(path), "--n", "10", "--fraction", "0.05",
                           "--out", str(tmp_path / "out")])
    assert (tmp_path / "out" / "atypical_seed0.png").stat().st_size > 1000
