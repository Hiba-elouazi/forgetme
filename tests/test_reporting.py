import json

from forgetme.reporting.mvp import load, main, summarize, table, with_cost_fraction


def _rows():
    rows = []
    for seed in (0, 1):
        rows += [
            {"method": "original", "seed": seed, "acc_forget": 1.0, "cost_passes": 100.0},
            {"method": "retrain", "seed": seed, "acc_forget": 0.9, "cost_passes": 100.0,
             "ks_forget_vs_retrain": 0.0, "w1_forget_vs_retrain": 0.0},
            {"method": "finetune", "seed": seed, "acc_forget": 0.95 + seed / 100,
             "cost_passes": 10.0, "ks_forget_vs_retrain": 0.2, "w1_forget_vs_retrain": 0.1,
             "tail_forget": 0.05},
        ]
    return with_cost_fraction(rows)


def test_summary_and_cost_fraction():
    rows = _rows()
    assert [r.get("cost_fraction") for r in rows if r["method"] == "finetune"] == [0.1, 0.1]
    assert "cost_fraction" not in rows[0]  # the original has no unlearning cost
    assert summarize([0.95, 0.96], "{:.2f}") == "0.95 [0.95, 0.96]"
    assert summarize([], "{:.2f}") == "–"
    md = table(rows)
    assert md.splitlines()[2].startswith("| Original | 2 |")
    assert "| Fine-tune | 2 | 0.955 [0.950, 0.960] |" in md


def test_main_writes_table_and_figures(tmp_path):
    (tmp_path / "e1_mvp.jsonl").write_text("\n".join(json.dumps(r) for r in _rows()))
    main(["--results", str(tmp_path)])
    assert (tmp_path / "summary" / "mvp.md").read_text().count("Fine-tune") == 1
    assert (tmp_path / "figures" / "mvp_forgetting.png").stat().st_size > 10_000
    assert (tmp_path / "figures" / "mvp_cost.png").stat().st_size > 10_000


def test_load_keeps_only_the_latest_row_per_run(tmp_path):
    """After a metric-version bump the runner appends a second row for the same run."""
    old = {"method": "finetune", "params": {"lr": 0.01}, "seed": 0, "acc_forget": 0.5}
    new = {**old, "acc_forget": 0.9}
    other = {**old, "seed": 1}
    path = tmp_path / "e1_mvp.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in (old, other, new)), encoding="utf-8")
    rows = load(path)
    assert len(rows) == 2 and [r["acc_forget"] for r in rows if r["seed"] == 0] == [0.9]
    assert load(tmp_path / "missing.jsonl") == []


def test_e5_criterion_counts_methods_and_compute():
    from forgetme.reporting.e5 import criterion, report

    def rows(method, closed, mrs_cost):
        out = []
        for seed in (0, 1):
            base = {"experiment": "e5", "n_forget": 500, "seed": seed, "method": method,
                    "step": 100, "forget_acc": 0.9, "probe_acc": 0.99,
                    "reason": "in band"}
            out += [{**base, "arm": "fixed", "w1": 0.3, "cost_fraction": 0.1, "gap_closed": 0.0},
                    {**base, "arm": "oracle", "w1": 0.1, "cost_fraction": 0.1, "gap_closed": 1.0},
                    {**base, "arm": "mrs_classdiff_auc", "w1": 0.3 - 0.2 * closed,
                     "cost_fraction": mrs_cost, "gap_closed": closed}]
        return out

    good, short, costly = rows("a", 0.6, 0.08), rows("b", 0.4, 0.05), rows("c", 0.9, 0.2)
    assert criterion(good + short + costly, "mrs_classdiff_auc")[0] is False  # only "a"
    assert criterion(good + rows("d", 0.5, 0.1), "mrs_classdiff_auc")[0] is True
    assert "NOT MET" in report(good + short + costly)


def test_e5_figure_renders_from_curves(tmp_path):
    from forgetme.reporting.e5_figure import condition_label, figure

    assert condition_label("e5_random", 500) == "random 1%"
    assert condition_label("e2_atypical_05", 2500) == "atypical 5%"
    curve = {"experiment": "e5_random", "method": "neggrad_plus", "n_forget": 500,
             "steps": [50, 100, 150, 200], "w1": [0.3, 0.2, 0.1, 0.4],
             "stops": {"fixed": 100, "oracle": 150, "mrs_classdiff_auc": 150,
                       "mrs_class_auc": 50}}
    out = tmp_path / "e5.png"
    figure([curve, {**curve, "w1": [0.25, 0.15, 0.12, 0.3]}], out)
    assert out.stat().st_size > 10_000
