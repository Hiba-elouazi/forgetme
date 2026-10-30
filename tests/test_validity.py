"""H7b (validity): |g_t| rank-correlates with the oracle distance across checkpoints."""

import math

import numpy as np

from forgetme.evaluation.validity import h7b_table, report, spearman


def _curve(exp, method, seed, g, dist, variant="mrs_classdiff_auc"):
    return {"experiment": exp, "method": method, "seed": seed, "steps": list(range(len(g))),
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
    assert len(sc) == 1 and sc.rho.isna().all()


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
