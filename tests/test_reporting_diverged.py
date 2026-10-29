"""Diverged runs (issue #24, decision 0015): counted in every summary, never dropped."""

from forgetme.reporting.mvp import summarize, table


def test_diverged_runs_are_counted_never_dropped():
    """Issue #24 / decision 0015: a NaN run is reported as diverged, not averaged away."""
    nan = float("nan")
    assert summarize([0.1, 0.3], "{:.2f}") == "0.20 [0.10, 0.30]"
    assert summarize([0.1, nan, 0.3], "{:.2f}") == "0.20 [0.10, 0.30] (1 of 3 diverged)"
    assert summarize([nan, nan], "{:.2f}") == "diverged (2 of 2)"
    rows = [{"method": "scrub", "seed": s, "acc_forget": v} for s, v in enumerate([0.9, nan])]
    assert "(1 of 2 diverged)" in table(rows)


def test_e5_criterion_names_diverged_runs_and_fails_the_method():
    from forgetme.reporting.e5 import _fmt, criterion, report

    nan = float("nan")
    rows = []
    for seed, mrs in ((0, 0.15), (1, nan)):  # seed 1's run diverged (NaN losses)
        base = {"experiment": "e2_random_05", "n_forget": 2500, "seed": seed,
                "method": "scrub", "step": 50, "forget_acc": 0.1, "probe_acc": 0.1,
                "reason": "guard: utility", "primary_metric": "w1"}
        rows += [{**base, "arm": "fixed", "w1": 0.3 if seed == 0 else nan,
                  "cost_fraction": 0.1, "gap_closed": 0.0},
                 {**base, "arm": "oracle", "w1": 0.1 if seed == 0 else nan,
                  "cost_fraction": 0.1, "gap_closed": 1.0},
                 {**base, "arm": "mrs_classdiff_auc", "w1": mrs, "cost_fraction": 0.05,
                  "gap_closed": 0.75 if seed == 0 else nan}]
    ok, lines = criterion(rows, "mrs_classdiff_auc")
    assert ok is False
    assert "1 of 2 runs diverged" in lines[0] and "does not meet" in lines[0]
    assert _fmt([0.2, nan], "{:.1f}") == "0.2 (1 of 2 diverged)"
    assert "diverged" in report(rows)
