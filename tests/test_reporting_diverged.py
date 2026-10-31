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


def _diverged_and_finite_runner_rows():
    """Seed 2's SCRUB run diverged: NaN losses and distances, but finite and misleading
    accuracies and attack scores (chance accuracy, AUC exactly 0.5 from all-tied NaN losses)."""
    nan = float("nan")
    rows = []
    for seed in (0, 1, 2):
        bad = seed == 2
        rows.append({"method": "retrain", "seed": seed, "acc_forget": 0.93, "acc_test": 0.92,
                     "mia_auc_forget": 0.51, "mia_tpr1_forget": 0.01, "loss_forget": 0.2,
                     "w1log_forget_vs_retrain": 0.0, "w1log_forget_noise_floor": 0.02,
                     "cost_passes": 900000.0})
        rows.append({"method": "scrub", "seed": seed,
                     "acc_forget": 0.101 if bad else 0.97, "acc_test": 0.100 if bad else 0.91,
                     "mia_auc_forget": 0.5 if bad else 0.52,
                     "mia_tpr1_forget": 0.0 if bad else 0.01,
                     "loss_forget": nan if bad else 0.05,
                     "w1log_forget_vs_retrain": nan if bad else 0.06,
                     "w1log_forget_noise_floor": 0.02, "cost_passes": 130000.0})
    return rows


def test_a_diverged_run_is_left_out_of_every_column_not_only_the_distances():
    """Decision 0015: a diverged run's chance-level accuracy and AUC of 0.5 must not be
    averaged in (an AUC of 0.5 would read as better privacy than retraining)."""
    from forgetme.reporting.mvp import diverged

    rows = _diverged_and_finite_runner_rows()
    scrub = [r for r in rows if r["method"] == "scrub"]
    assert [diverged(r) for r in scrub] == [False, False, True]
    line = next(x for x in table(rows).splitlines() if x.startswith("| SCRUB"))
    assert "0.520 [0.520, 0.520] (1 of 3 diverged)" in line  # loss AUC: finite runs only
    assert "0.970 [0.970, 0.970] (1 of 3 diverged)" in line  # forget accuracy, likewise
    assert "0.500" not in line and "0.101" not in line


def test_e2_grid_leaves_a_diverged_run_out_of_every_column():
    from forgetme.reporting.e2 import per_seed

    recs, _ = per_seed(_diverged_and_finite_runner_rows())
    bad = next(r for r in recs["scrub"] if r["seed"] == 2)
    assert all(v != v for k, v in bad.items() if k != "seed")  # every value NaN
    ok = next(r for r in recs["scrub"] if r["seed"] == 0)
    assert ok["auc"] == 0.52 and abs(ok["x_floor"] - 3.0) < 1e-9


def test_e5_tables_leave_a_diverged_arm_out_of_every_column():
    from forgetme.reporting.e5 import report

    nan = float("nan")
    rows = [{"experiment": "e2_random_05", "n_forget": 2500, "seed": s, "method": "scrub",
             "arm": "fixed", "step": 750, "primary": nan if s else 0.06,
             "w1": nan if s else 0.15, "forget_acc": 0.1 if s else 0.97,
             "probe_acc": 0.1 if s else 0.98, "cost_fraction": 0.14, "gap_closed": None,
             "reason": "budget", "primary_metric": "w1_log1p"} for s in (0, 1)]
    fixed = next(x for x in report(rows).splitlines() if x.startswith("| fixed"))
    assert "0.970 (1 of 2 diverged)" in fixed and "0.100" not in fixed


def test_e5_criterion_says_so_when_every_run_diverged():
    """SCRUB at 5% and 10% diverged in 12 of 12 runs (#28): no 'nan' means in the verdict."""
    from forgetme.reporting.e5 import criterion

    nan = float("nan")
    rows = [{"experiment": "e2_random_05", "n_forget": 2500, "seed": seed, "method": "scrub",
             "step": 50, "forget_acc": 0.1, "probe_acc": 0.1, "reason": "guard: utility",
             "primary_metric": "w1", "arm": arm, "w1": nan, "cost_fraction": 0.05,
             "gap_closed": nan}
            for seed in (0, 1) for arm in ("fixed", "oracle", "mrs_classdiff_auc")]
    ok, lines = criterion(rows, "mrs_classdiff_auc")
    assert ok is False
    assert lines[0] == "- scrub: all 2 runs diverged (decision 0015) -> does not meet"
