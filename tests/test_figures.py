"""Report figures: each is drawn from stored rows, and skipped when its sources are absent."""

import json

import pandas as pd

from forgetme.reporting import figures


def _cell(methods, floor=0.02, seeds=(0, 1)):
    """Runner rows of one E2 cell: retrain, original and `methods` as (name, W1 log1p)."""
    rows = []
    for seed in seeds:
        common = {"seed": seed, "params": {}, "mia_tpr1_forget": 0.01, "loss_forget": 0.1,
                  "w1log_forget_noise_floor": floor, "agree_test_noise_floor": 0.95}
        rows.append({**common, "method": "retrain", "acc_forget": 0.90, "acc_test": 0.92,
                     "mia_auc_forget": 0.50, "w1log_forget_vs_retrain": 0.0,
                     "agree_test_vs_retrain": 1.0, "cost_passes": 100.0})
        rows += [{**common, "method": m, "acc_forget": 0.95, "acc_test": 0.91,
                  "mia_auc_forget": 0.52, "w1log_forget_vs_retrain": w,
                  "agree_test_vs_retrain": 0.94, "cost_passes": 5.0}
                 for m, w in [("original", 0.2), *methods]]
    return rows


def test_e2_floors_uses_the_grids_rules_and_skips_without_a_grid(tmp_path):
    nan = float("nan")
    rows = _cell([("neggrad_plus", 0.05), ("scrub", 0.06)])
    rows[-1].update(loss_forget=nan, w1log_forget_vs_retrain=nan)  # seed 1's SCRUB diverged
    out = figures.e2_floors({"e2_random_05": rows}, tmp_path / "f.png")
    assert out is not None and out.stat().st_size > 0
    assert figures.e2_floors({"e1_mvp": rows}, tmp_path / "e1.png") is None  # E1 alone
    assert figures.e2_floors({}, tmp_path / "none.png") is None


def test_e4_intervals_draws_the_forget_points(tmp_path):
    t = pd.DataFrame([{"forget_set": "random", "ensemble": e, "points": "forget",
                       "lrt_diff": d, "lrt_lo": d - 0.02, "lrt_hi": d + 0.02}
                      for e, d in (("original", 0.07), ("neggrad_plus", 0.05))])
    assert figures.e4_intervals(t, tmp_path / "e4.png").exists()
    assert figures.e4_intervals(t.assign(points="retain"), tmp_path / "x.png") is None


def test_a_method_keeps_the_repo_colour():
    from forgetme.reporting.mvp import SERIES

    assert all(figures.COLORS[m] == c for m, c in SERIES.items())
    assert figures.COLORS["ssd"] not in SERIES.values()


def test_build_writes_only_the_settled_figures(tmp_path):
    """No H7a or 0016 sources in the store: `build` draws the E2 figure and nothing else."""
    from forgetme.reporting.build import build
    from forgetme.reporting.store import collect

    runs = [{**r, "run_id": str(i), "config_hash": "h", "experiment": "e2_random_05"}
            for i, r in enumerate(_cell([("finetune", 0.1)]))]
    (tmp_path / "e2_random_05.jsonl").write_text(
        "\n".join(json.dumps(r) for r in runs) + "\n", encoding="utf-8")
    collect(tmp_path)
    (tmp_path / "e2_random_05.jsonl").unlink()
    written = {p.name for p in build(tmp_path)}
    assert written == {"e2_grid.md", "fig_e2_floors.png"}


def test_h7a_power_draws_both_versions_and_skips_without_its_sources(tmp_path):
    """A random condition only: its SCRUB run diverged, so 0019's two versions differ."""
    from forgetme.stopping import VARIANTS

    v = "mrs_classdiff_auc"
    curves = [{"experiment": "e2_random_05", "seed": 0, "method": m, "w1_log1p": [0.1, w],
               **{name: {"epsilon": e, "g": [], "tau": [], "delta_m": 0.05}
                  for name, _, _ in VARIANTS}}
              for m, w, e in (("finetune", 0.1, 0.02), ("scrub", float("nan"), 0.01))]
    full = [{"experiment": "e2_random_05", "seed": 0, "role": role, "variant": v, "g": g}
            for role, g in (("original", 0.08), ("retrain-oracle", 0.015))]
    power = [{"experiment": "e2_random_05", "seed": 0, "role": role, "variant": v, "n": n,
              "subset": 0, "verdict": verdict}
             for n in (50, 100, 250)
             for role, verdict in (("original", "rejected"), ("retrain-oracle", "accepted"))]
    rows = {"h7a": full, "h7a_power": power, "e2_random_05_curves": curves}
    out = figures.h7a_power(rows, tmp_path / "h7a.png")
    assert out is not None and out.stat().st_size > 0
    assert figures.h7a_power({"h7a": full}, tmp_path / "none.png") is None


def test_only_a_nan_distance_counts_as_diverged():
    """`e2.per_seed` writes NaN for a diverged run and None for a seed with no floor."""
    runs = [{"x_floor": 2.0}, {"x_floor": float("nan")}, {"x_floor": None}]
    assert figures._n_diverged(runs) == 1


def _x0016(cell="random_05"):
    """One seed of a 0016 cell: the 4x run's curve and arms, and the E2 floor."""
    steps = [50 * (i + 1) for i in range(8)]
    curve = {"experiment": f"x0016_{cell}", "seed": 0, "method": "neggrad_plus", "steps": steps,
             "w1_log1p": [0.09, 0.08, 0.07, 0.06, 0.05, 0.045, 0.044, 0.043],
             "probe_acc": [0.99] * 8, "orig_probe_acc": 0.995, "ref_drift": [0.0] * 8,
             "mrs_classdiff_auc": {"g": [0.1, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03],
                                   "epsilon": 0.02, "tau": [0.02] * 8, "delta_m": 0.05},
             "mrs_classdiff_tail": {"g": [0.1] + [0.0] * 7, "epsilon": 0.02,
                                    "tau": [0.02] * 8, "delta_m": 0.05}}
    arm = {"experiment": f"x0016_{cell}", "seed": 0, "method": "neggrad_plus"}
    arms = [{**arm, "arm": "fixed", "step": 100, "w1_log1p": 0.08, "cost_fraction": 0.08},
            {**arm, "arm": "oracle", "step": 400, "w1_log1p": 0.043, "cost_fraction": 0.3},
            {**arm, "arm": "mrs_classdiff_auc", "step": 400, "decided_at": 7,
             "reason": "budget", "w1_log1p": 0.043, "cost_fraction": 0.31}]
    floor = {"experiment": f"e2_{cell}", "seed": 0, "method": "neggrad_plus",
             "w1log_forget_noise_floor": 0.005}
    return {f"x0016_{cell}_arms": arms, f"x0016_{cell}_curves": [curve], f"e2_{cell}": [floor]}


def test_x0016_draws_its_cells_and_skips_without_its_sources(tmp_path):
    rows = {**_x0016("random_05"), **_x0016("atypical_10")}
    out = figures.x0016_runs(rows, tmp_path / "x0016.png")
    assert out is not None and out.stat().st_size > 0
    assert figures.x0016_runs({}, tmp_path / "none.png") is None
