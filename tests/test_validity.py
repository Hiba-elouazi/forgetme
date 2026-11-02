"""H7b (validity): |g_t| rank-correlates with the oracle distance across checkpoints."""

import math

import numpy as np

from forgetme.evaluation.validity import h7b_table, report, spearman


def _curve(exp, method, seed, g, dist, variant="mrs_classdiff_auc"):
    return {"experiment": exp, "method": method, "seed": seed,
            "steps": [50 * (i + 1) for i in range(len(g))],
            "w1_log1p": list(dist), variant: {"g": list(g), "tau": [0.01] * len(g),
                                              "epsilon": 0.02, "delta_m": 0.05}}


def test_spearman_handles_ties_and_degenerate_curves():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert abs(spearman([1, 1, 2, 3], [1, 2, 3, 4]) - 0.9486832980505138) < 1e-12
    assert math.isnan(spearman([1, 1, 1], [1, 2, 3]))  # constant |g|: undefined
    assert math.isnan(spearman([1, np.nan, 3], [1, 2, 3]))  # diverged run


def test_h7b_table_uses_absolute_gap_and_counts_undefined_curves():
    rows = [_curve("e2_random_05", "neggrad_plus", 0, [0.3, 0.2, 0.05, -0.1], [4, 3, 2, 1]),
            _curve("e2_random_05", "neggrad_plus", 1, [0.3, 0.2, 0.1, 0.0], [4, 3, 2, 1]),
            _curve("e2_random_05", "scrub", 0, [np.nan] * 4, [np.nan] * 4)]
    t = h7b_table(rows)
    ng = t[(t.method == "neggrad_plus") & (t.variant == "mrs_classdiff_auc")]
    assert sorted(ng.rho.round(3)) == [0.8, 1.0]  # |-0.1| ranks above 0.05, as it should
    sc = t[t.method == "scrub"]
    assert len(sc) == 2 and sc.rho.isna().all()  # the variant and the clock
    assert set(sc.status) == {"diverged"}


def test_report_summarizes_per_condition_and_variant():
    rows = [_curve("e2_atypical_05", "finetune", s, [0.3, 0.2, 0.1], [3, 2, 1]) for s in (0, 1)]
    rows += [_curve("e2_atypical_05", "finetune", s, [0.1, 0.2, 0.3], [3, 2, 1],
                    variant="mrs_class_auc") for s in (0, 1)]
    md = report(rows)
    assert "e2_atypical_05" in md and "finetune" in md
    assert "+1.00 [+1.00, +1.00] (2 of 2 > 0)" in md  # difficulty-matched: perfect agreement
    assert "-1.00 [-1.00, -1.00] (0 of 2 > 0)" in md  # class-only: reversed


def test_build_writes_h7b_from_the_stored_curves(tmp_path, monkeypatch):
    import json

    import pandas as pd

    from forgetme.reporting import build, e5_figure, store

    monkeypatch.setattr(e5_figure, "figure", lambda rows, out: None)  # figure tested elsewhere
    rows = [_curve("e2_random_05", "neggrad_plus", s, [0.3, 0.2, 0.1], [3, 2, 1]) for s in (0, 1)]
    for r in rows:
        r["mrs_class_auc"] = r["mrs_classdiff_auc"]  # the kind check looks for mrs_* keys
    results = tmp_path / "results"
    results.mkdir()
    pd.DataFrame({"source": "e2_random_05_curves", "line": [0, 1],
                  "row": [json.dumps(r) for r in rows]}).to_parquet(results / store.STORE,
                                                                     index=False)
    written = build.build(results)
    out = results / "summary" / "h7b_validity.md"
    assert out in written and "e2_random_05" in out.read_text(encoding="utf-8")


def test_a_curve_without_the_metric_is_counted_not_mixed_or_dropped():
    old = _curve("e5_random", "finetune", 0, [0.3, 0.2, 0.1], [3, 2, 1])
    del old["w1_log1p"]
    old["w1"] = [3, 2, 1]  # recorded before 0010: raw W1 only
    t = h7b_table([old])
    assert len(t) == 2 and t.rho.isna().all()  # the variant and the clock, both undefined
    assert set(t.status) == {"no w1_log1p"}
    assert "no w1_log1p" in report([old])


def test_the_clock_baseline_and_the_statuses():
    rows = [_curve("e2_random_05", "neggrad_plus", 0, [0.3, 0.2, 0.05, 0.1], [4, 3, 1, 2]),
            _curve("e2_random_05", "scrub", 0, [0.0] * 4, [np.nan] * 4)]
    t = h7b_table(rows)
    clock = t[(t.variant == "clock") & (t.method == "neggrad_plus")].iloc[0]
    assert abs(clock.rho - 0.8) < 1e-12  # -step against a distance that overshoots at the end
    assert t[t.method == "neggrad_plus"].status.eq("ok").all()
    assert set(t[t.method == "scrub"].status) == {"diverged"}


def test_report_separates_unseen_conditions_and_compares_with_the_clock():
    rows = [_curve(e, "finetune", s, [0.3, 0.2, 0.1, 0.15], [4, 3, 1, 2])
            for e in ("e5_random", "e2_random_05") for s in (0, 1)]
    md = report(rows)
    assert "clock" in md and "beats the clock" in md
    assert "Unseen conditions" in md
    assert "4 trajectories: 4 with a coefficient" in md


def test_a_finite_distance_with_a_non_finite_gap_is_counted_as_such():
    curve = _curve("e2_random_05", "finetune", 0, [0.3, np.nan, 0.1], [3, 2, 1])
    t = h7b_table([curve])
    row = t[t.variant == "mrs_classdiff_auc"].iloc[0]
    assert math.isnan(row.rho) and row.status == "non-finite gap"
    assert t[t.variant == "clock"].iloc[0].status == "ok"


def test_h7b_reads_only_the_e5_and_e2_trajectories():
    """0016's 4x-cap curves repeat checks already counted from E2 (#42): they stay out."""
    from forgetme.evaluation.validity import curve_sources

    names = ["e5_random_curves", "e2_atypical_10_curves", "x0016_atypical_10_curves",
             "e2_atypical_10_arms", "e2_random_05"]
    assert curve_sources(names) == ["e2_atypical_10_curves", "e5_random_curves"]
