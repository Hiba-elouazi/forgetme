"""Decision 0016 (exploratory): the 4x-cap report, built from stored rows only."""

import json

import pandas as pd


def _rows(cell="random_05", same=True):
    steps4, steps2 = [50 * (i + 1) for i in range(8)], [50 * (i + 1) for i in range(4)]
    w4 = [0.09, 0.08, 0.07, 0.06, 0.05, 0.045, 0.044, 0.043]
    w2 = w4[:4] if same else [0.09, 0.08, 0.07, 0.061]
    curve = {"experiment": f"x0016_{cell}", "seed": 0, "method": "neggrad_plus",
             "steps": steps4, "w1_log1p": w4, "probe_acc": [0.99] * 8, "orig_probe_acc": 0.995,
             "mrs_classdiff_auc": {"g": [0.1, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03],
                                   "epsilon": 0.02, "tau": [0.02] * 8, "delta_m": 0.05}}
    arm = {"experiment": f"x0016_{cell}", "seed": 0, "method": "neggrad_plus"}
    x_arms = [{**arm, "arm": "fixed", "step": 100, "w1_log1p": 0.08, "cost_fraction": 0.08},
              {**arm, "arm": "oracle", "step": 400, "w1_log1p": 0.043, "cost_fraction": 0.3},
              {**arm, "arm": "mrs_classdiff_auc", "step": 400, "decided_at": 7,
               "reason": "budget", "w1_log1p": 0.043, "cost_fraction": 0.31}]
    e2 = {"experiment": f"e2_{cell}", "seed": 0, "method": "neggrad_plus"}
    return {f"x0016_{cell}_arms": x_arms, f"x0016_{cell}_curves": [curve],
            f"e2_{cell}_arms": [{**e2, "arm": "oracle", "step": 200, "w1_log1p": 0.06}],
            f"e2_{cell}_curves": [{**e2, "steps": steps2, "w1_log1p": w2}],
            f"e2_{cell}": [{**e2, "w1log_forget_noise_floor": 0.005}]}


def test_report_joins_the_4x_run_with_the_2x_run_and_its_floor():
    from forgetme.reporting.x0016 import report

    md = report(_rows())
    assert "bit for bit in 1 of 1 runs" in md
    assert "| random_05 | 0 | 400 | 400 | budget | 0.995, 0.990, 0.990 | 200 -> 400 | +1.5 |" in md
    assert "0.043 (8.6)" in md  # distance in noise floors
    assert "Oracle checkpoint past 600 steps in 0 of 1 runs" in md
    assert "at some check in 0 of 1 runs" in md


def test_a_run_that_does_not_reproduce_is_reported():
    from forgetme.reporting.x0016 import report

    assert "bit for bit in 0 of 1 runs" in report(_rows(same=False))


def test_build_writes_the_0016_summary(tmp_path, monkeypatch):
    from forgetme.reporting import build, e5, e5_figure, store

    monkeypatch.setattr(e5, "report", lambda rows: "")  # per-cell E5 tables tested elsewhere
    monkeypatch.setattr(e5_figure, "figure", lambda rows, out: None)

    results = tmp_path / "results"
    results.mkdir()
    frames = [pd.DataFrame({"source": s, "line": range(len(r)), "row": [json.dumps(x) for x in r]})
              for s, r in _rows().items()]
    pd.concat(frames).to_parquet(results / store.STORE, index=False)
    out = results / "summary" / "x0016_exploratory.md"
    assert out in build.build(results)
