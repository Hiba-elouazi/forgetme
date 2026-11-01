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
    assert set(rows) == {"fixed", "oracle", "scrub_r", *(v[0] + g for v in VARIANTS
                                                         for g in ("", "_guard2"))}
    assert rows["fixed"]["step"] == 6  # the transferred dev budget
    assert all(rows["oracle"]["w1"] <= r["w1"] + 1e-12 for r in rows.values())
    assert rows["oracle"]["gap_closed"] in (None, 1.0) and rows["fixed"]["gap_closed"] in (None, 0.0)
    for r in rows.values():  # charged at least up to the checkpoint it ends at
        assert r["decided_at"] >= r["index"] and r["cost_fraction"] > 0
    [curve] = [json.loads(x) for x in (tmp_path / "results" / "e5_test_curves.jsonl")
               .read_text(encoding="utf-8").splitlines()]
    assert curve["steps"] == [2, 4, 6, 8, 10, 12] and len(curve["w1"]) == 6
    assert all(len(curve[v[0]]["g"]) == 6 for v in VARIANTS)
    assert curve["stops"]["fixed"] == 6
    traj = list((tmp_path / "artifacts" / "trajectories").glob("*.npz"))
    assert len(traj) == 1
    stamp = traj[0].stat().st_mtime_ns
    run(_cfg(tmp_path))  # the arms are replayed; the unlearning run is not repeated
    assert traj[0].stat().st_mtime_ns == stamp


def test_gap_closed():
    assert gap_closed(0.3, 0.2, 0.1) == pytest.approx(0.5)
    assert gap_closed(0.3, 0.3, 0.1) == 0.0 and gap_closed(0.1, 0.1, 0.1) is None


def test_runner_and_stopping_share_one_config(tmp_path):
    """E2 cells: one config drives the runner (fixed budget) and E5 (cap = 2 x steps)."""
    from forgetme.runner import run as run_rows
    from forgetme.stopping import e5_methods

    cfg = from_dict({
        "experiment": "e2_cell", "dataset": "synthetic",
        "synthetic": {"n_train": 600, "n_test": 200, "seed": 3}, "splits": None,
        "model": {"epochs": 2, "batch_size": 64}, "forget": {"type": "random", "fraction": 0.05},
        "methods": [{"name": "original"}, {"name": "retrain"},
                    {"name": "retrain_noise_floor", "seeds": [0]},
                    {"name": "neggrad_plus", "lr": 0.01, "beta": 0.8, "steps": 6,
                     "check_every": 2, "batch_size": 64}],
        "seeds": [0, 1], "threads": 1, "results_dir": str(tmp_path / "results"),
        "artifacts_dir": str(tmp_path / "artifacts")})
    [(method, budget)] = e5_methods(cfg)
    assert budget == 6 and method.params["steps"] == 12 and method.params["check_every"] == 2
    rows = [json.loads(line) for line in run_rows(cfg).read_text(encoding="utf-8").splitlines()]
    floors = [r["seed"] for r in rows if r["method"] == "retrain_noise_floor"]
    assert floors == [0] and len(rows) == 7  # 3 methods x 2 seeds + 1 noise floor
    arms_path = run(cfg)
    assert arms_path.name == "e2_cell_arms.jsonl"
    arms = [json.loads(line) for line in arms_path.read_text(encoding="utf-8").splitlines()]
    assert {a["method"] for a in arms} == {"neggrad_plus"}
    assert {a["step"] for a in arms if a["arm"] == "fixed"} == {6}
    runner_rows = (tmp_path / "results" / "e2_cell.jsonl").read_text(encoding="utf-8")
    assert len(runner_rows.splitlines()) == 7  # untouched by the E5 run


def test_arms_follow_the_primary_metric_and_declare_guard2(tmp_path):
    """0010: oracle and gap under the primary metric, raw W1 kept; 0012: a 2-point guard."""
    from dataclasses import replace

    cfg = replace(_cfg(tmp_path), primary_metric="w1_log1p")
    rows = {r["arm"]: r for r in map(json.loads, run(cfg).read_text(encoding="utf-8")
                                     .splitlines())}
    names = [v[0] for v in VARIANTS]
    assert set(rows) == {"fixed", "oracle", "oracle_w1", "scrub_r", *names,
                         *(n + "_guard2" for n in names)}
    assert all(rows["oracle_w1"]["w1"] <= r["w1"] + 1e-12 for r in rows.values())
    for r in rows.values():
        assert r["primary_metric"] == "w1_log1p" and r["primary"] == r["w1_log1p"]
        assert {"w1", "ks", "gap_closed_w1"} <= set(r)
    assert all(rows["oracle"]["w1_log1p"] <= r["w1_log1p"] + 1e-12 for r in rows.values())
    fixed, best = rows["fixed"]["w1_log1p"], rows["oracle"]["w1_log1p"]
    for r in rows.values():
        assert r["gap_closed"] == (None if fixed - best <= 1e-12 else
                                   pytest.approx((fixed - r["w1_log1p"]) / (fixed - best)))
    for n in names:  # a looser guard never decides earlier: histories agree until it binds
        assert rows[n + "_guard2"]["decided_at"] >= rows[n]["decided_at"]
    [curve] = [json.loads(x) for x in (tmp_path / "results" / "e5_test_curves.jsonl")
               .read_text(encoding="utf-8").splitlines()]
    assert curve["primary_metric"] == "w1_log1p" and len(curve["w1_log1p"]) == 6
    assert set(curve["stops"]) == set(rows)


def test_arms_on_a_diverged_trajectory_finish_and_stop_on_the_utility_guard():
    """SCRUB at 5%/10% gives NaN weights (issue #24): E5 must not crash overnight, and MRS
    must stop at the first check on the utility guard (decision 0015)."""
    import numpy as np

    from forgetme.calibrate.indicator import make_strata
    from forgetme.stopping import Band, Trajectory, arms

    rng = np.random.default_rng(0)
    checks, n_f, n_m = 6, 120, 300
    y_f, y_m = rng.integers(0, 10, n_f), rng.integers(0, 10, n_m)
    traj = Trajectory(steps=np.arange(1, checks + 1) * 50,
                      passes=np.arange(1, checks + 1) * 6400.0,
                      forget_loss=np.full((checks, n_f), np.nan),
                      forget_correct=np.zeros((checks, n_f), bool),
                      ref_loss=np.full((checks, n_m), np.nan),
                      ref_correct=np.zeros((checks, n_m), bool),
                      probe_acc=np.full(checks, 0.1), orig_ref_loss=rng.random(n_m),
                      orig_probe_acc=0.997)
    strata = {b: (make_strata(y_f), make_strata(y_m)) for b in (False, True)}
    bands = {name: Band(0.03, 0.0445) for name, _, _ in VARIANTS}
    chosen = arms(traj, rng.random(n_f), y_m, y_f, strata, bands, 150, 2, 1000, {}, "w1_log1p")
    assert chosen["fixed"]["step"] == 150 and np.isnan(chosen["fixed"]["primary"])
    for name, _, _ in VARIANTS:
        assert chosen[name]["reason"] == "guard: utility" and chosen[name]["step"] == 50
    json.dumps(chosen, default=float)  # rows are still written


def test_a_fixed_drift_guard_is_used_as_given_and_recorded(tmp_path):
    """Decision 0016: an exploratory run reuses E2's delta_M instead of recalibrating it
    from a different set of dev runs; every curves row records the value used."""
    cfg = _cfg(tmp_path)
    path = run(cfg, delta_m=0.05145)
    curves = path.with_name(f"{cfg.experiment}_curves.jsonl")
    rows = [json.loads(x) for x in curves.read_text(encoding="utf-8").splitlines() if x]
    assert rows and all(r[v[0]]["delta_m"] == 0.05145 for r in rows for v in VARIANTS)


def test_a_longer_cap_repeats_the_shorter_run_exactly_then_continues(tmp_path):
    """Decision 0016: no learning-rate schedule, so a run to 4x the budget passes through
    the same checkpoints as the confirmatory run to 2x (bit-identical) before going on."""
    import torch

    def cfg(cap):
        raw = {**_cfg(tmp_path).__dict__}
        return from_dict({
            "experiment": f"cap{cap}", "dataset": "synthetic",
            "synthetic": {"n_train": 600, "n_test": 200, "seed": 3}, "splits": None,
            "model": {"epochs": 2, "batch_size": 64},
            "forget": {"type": "random", "fraction": 0.05},
            "methods": [{"name": "neggrad_plus", "lr": 0.01, "beta": 0.8, "steps": cap,
                         "dev_budget": 6, "batch_size": 64}],
            "monitor": {"type": "mrs", "check_every": 2, "patience": 2},
            "seeds": [0], "threads": 1, "results_dir": raw["results_dir"],
            "artifacts_dir": raw["artifacts_dir"]})

    run(cfg(12))
    run(cfg(24))
    runs = sorted((sorted(d.glob("check_*.pt")) for d in
                   (tmp_path / "artifacts" / "checkpoints").glob("trajectory-*")), key=len)
    short, longer = runs
    assert (len(short), len(longer)) == (6, 12)
    for a, b in zip(short, longer[:len(short)], strict=True):
        sa, sb = (torch.load(p, weights_only=False)["state_dict"] for p in (a, b))
        assert all(torch.equal(sa[k], sb[k]) for k in sa)
