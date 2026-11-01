"""Report figures: each is drawn from stored rows, and skipped when its sources are absent."""

import numpy as np
import pandas as pd

from forgetme.reporting import figures


def test_e2_floors_counts_diverged_runs_and_skips_without_data(tmp_path):
    rows = [{"method": m, "seed": s, "w1log_forget_vs_retrain": v,
             "w1log_forget_noise_floor": 0.01}
            for s in (0, 1) for m, v in (("original", 0.1), ("neggrad_plus", 0.05),
                                         ("scrub", float("nan")))]
    out = figures.e2_floors({"random_05": rows}, tmp_path / "f.png")
    assert out is not None and out.stat().st_size > 0
    assert figures.e2_floors({}, tmp_path / "none.png") is None


def test_e4_intervals_draws_the_forget_points(tmp_path):
    t = pd.DataFrame([{"forget_set": "random", "ensemble": e, "points": "forget",
                       "lrt_diff": d, "lrt_lo": d - 0.02, "lrt_hi": d + 0.02}
                      for e, d in (("original", 0.07), ("neggrad_plus", 0.05))])
    assert figures.e4_intervals(t, tmp_path / "e4.png").exists()
    assert figures.e4_intervals(t.assign(points="retain"), tmp_path / "x.png") is None


def test_h7a_power_and_x0016(tmp_path):
    full = [{"experiment": e, "variant": "mrs_classdiff_auc", "role": role, "verdict": v}
            for e in ("e1_mvp", "e2_atypical_05")
            for role, v in (("original", "rejected"), ("retrain-oracle", "accepted"))]
    power = [{"experiment": e, "variant": "mrs_classdiff_auc", "role": role, "n": n,
              "verdict": v} for e, *_ in [("e1_mvp",), ("e2_atypical_05",)] for n in (50, 100)
             for role, v in (("original", "rejected"), ("retrain-oracle", "accepted"))]
    assert figures.h7a_power(full, power, tmp_path / "h7a.png").exists()
    steps = [50 * (i + 1) for i in range(24)]
    rows = {"x0016_random_05_curves": [{"seed": 0, "steps": steps,
                                        "w1_log1p": list(np.linspace(0.09, 0.05, 24))}],
            "x0016_random_05_arms": [{"seed": 0, "arm": "mrs_classdiff_auc", "step": 1200,
                                      "w1_log1p": 0.05}]}
    assert figures.x0016(rows, tmp_path / "x.png").exists()
    assert figures.x0016({}, tmp_path / "none.png") is None


def test_e1_counts_as_a_random_condition():
    assert figures._kind("e1_mvp") == "random"
    assert figures._kind("e2_random_05") == "random"
    assert figures._kind("e2_atypical_01") == "atypical"
