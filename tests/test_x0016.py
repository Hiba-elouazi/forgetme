"""Decision 0016 (exploratory): the 4x-cap report, built from stored rows only."""

import json

import pandas as pd


def _rows(cell="random_05", same=True):
    steps4, steps2 = [50 * (i + 1) for i in range(8)], [50 * (i + 1) for i in range(4)]
    w4 = [0.09, 0.08, 0.07, 0.06, 0.05, 0.045, 0.044, 0.043]
    w2 = w4[:4] if same else [0.09, 0.08, 0.07, 0.061]
    curve = {"experiment": f"x0016_{cell}", "seed": 0, "method": "neggrad_plus",
             "steps": steps4, "w1_log1p": w4, "probe_acc": [0.99] * 8, "orig_probe_acc": 0.995,
             "ref_drift": [0.0] * 8,
             "mrs_classdiff_auc": {"g": [0.1, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03],
                                   "epsilon": 0.02, "tau": [0.02] * 8, "delta_m": 0.05},
             "mrs_classdiff_tail": {"g": [0.1, 0.05, 0.01, 0.01, 0.0, 0.0, 0.0, 0.0],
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
    assert "| random_05 | 0 | 400 | 400 | budget | – | – | 200 -> 400 | +1.5 |" in md
    assert "0.043 (8.6)" in md  # distance in noise floors
    assert "Oracle checkpoint past 600 steps in 0 of 1 runs: at the 4x cap in 1" in md
    assert "within the band at 0 of 8 checks, g > 0 throughout in 1 of 1 runs" in md
    assert "tail variant (class x difficulty, 0012) is within its band at 6 checks" in md
    assert "| random_05 | 0 | 0.995 | 0.990 | 0.990 | 0.990 | 0.990 |" in md  # probe by 100
    assert "Pre-registered" not in md  # exploratory: no verdict


def test_a_run_that_does_not_reproduce_is_reported():
    from forgetme.reporting.x0016 import report

    assert "bit for bit in 0 of 1 runs" in report(_rows(same=False))


def test_build_writes_the_0016_summary(tmp_path, monkeypatch):
    from forgetme.reporting import arms_replay, build, e5, e5_figure, store

    monkeypatch.setattr(e5, "report", lambda rows: "")  # per-cell E5 tables tested elsewhere
    monkeypatch.setattr(e5_figure, "figure", lambda rows, out: None)
    monkeypatch.setattr(arms_replay, "report", lambda rows: "")  # tested in its own file

    results = tmp_path / "results"
    results.mkdir()
    frames = [pd.DataFrame({"source": s, "line": range(len(r)), "row": [json.dumps(x) for x in r]})
              for s, r in _rows().items()]
    pd.concat(frames).to_parquet(results / store.STORE, index=False)
    out = results / "summary" / "x0016_exploratory.md"
    written = build.build(results)
    assert out in written
    assert results / "summary" / "e2_random_05.md" in written  # the E2 cell keeps its table
    assert results / "summary" / "x0016_random_05.md" not in written  # 0016: no 7.5 verdict
    assert results / "summary" / "fig_x0016.png" in written  # its figure, from the store


def test_guards_fire_on_more_than_one_point_and_on_two_checks_of_drift():
    from forgetme.reporting.x0016 import _first_drift, _first_utility

    c = _rows()["x0016_random_05_curves"][0]
    c = {**c, "probe_acc": [0.99, 0.985, 0.984, 0.99, 0.99, 0.99, 0.99, 0.99]}
    assert _first_utility(c) == 150  # 0.995 - 0.985 is exactly 1 point: not yet (0020)
    c["ref_drift"] = [0.0, 0.06, 0.0, 0.06, 0.07, 0.0, 0.0, 0.0]
    assert _first_drift(c) == 250  # two consecutive checks above delta_M 0.05
    assert _first_drift({**c, "ref_drift": [0.06] + [0.0] * 7}) is None
