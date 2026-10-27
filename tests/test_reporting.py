import json

from forgetme.reporting.mvp import main, summarize, table, with_cost_fraction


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
