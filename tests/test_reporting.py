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


def test_load_keeps_only_the_latest_config():
    """Decision 0013 changed SCRUB's steps in the E1 config: old rows are not extra seeds."""
    from forgetme.reporting.mvp import dedupe

    old = {"method": "scrub", "params": {"steps": 550}, "seed": 0, "config_hash": "a"}
    rows = dedupe([old, {**old, "seed": 1}, {**old, "params": {"steps": 774}, "config_hash": "b"}])
    assert [(r["params"]["steps"], r["seed"]) for r in rows] == [(774, 0)]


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


def test_e5_verdict_uses_the_primary_variant_and_metric_only():
    """0007 final: the criterion is mrs_classdiff_auc under the primary metric (0010);
    the other variants, the 2-point guard and raw W1 are declared sensitivity (0012)."""
    from forgetme.reporting.e5 import report

    rows = []
    for method in ("a", "b"):
        for seed in (0, 1):
            base = {"experiment": "e5", "n_forget": 500, "seed": seed, "method": method,
                    "step": 100, "forget_acc": 0.9, "probe_acc": 0.99, "reason": "in band",
                    "cost_fraction": 0.1, "primary_metric": "w1_log1p"}
            for arm, log1p, raw in (("fixed", 0.3, 0.3), ("oracle", 0.1, 0.1),
                                    ("mrs_classdiff_auc", 0.15, 0.29),  # closes 75% / 5%
                                    ("mrs_class_tail", 0.3, 0.3),
                                    ("mrs_classdiff_auc_guard2", 0.3, 0.3)):
                rows.append({**base, "arm": arm, "primary": log1p, "w1_log1p": log1p,
                             "w1": raw})
    md = report(rows)
    verdict, sensitivity = md.split("## Sensitivity")
    assert "**mrs_classdiff_auc (w1_log1p): MET**" in verdict
    assert "mrs_class_tail" not in verdict.split("## Pre-registered")[1]
    assert "**mrs_classdiff_auc (w1): NOT MET**" in sensitivity
    assert "mrs_class_tail (w1_log1p): NOT MET" in sensitivity
    assert "mrs_classdiff_auc_guard2 (w1_log1p): NOT MET" in sensitivity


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


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_store_is_lossless_and_keeps_sources_this_machine_lacks(tmp_path):
    import pytest

    from forgetme.reporting.store import collect, read, sources

    a, b = [{"x": 1, "nested": {"y": [1.5, 2]}}, {"x": 2}], [{"z": "é"}]
    _write_jsonl(tmp_path / "a.jsonl", a)
    _write_jsonl(tmp_path / "b.jsonl", b)
    collect(tmp_path)
    assert sources(tmp_path) == ["a", "b"] and read(tmp_path, "a") == a
    # another machine: has a newer "a" and a new "c", but not "b"
    (tmp_path / "b.jsonl").unlink()
    _write_jsonl(tmp_path / "a.jsonl", a[:1])
    _write_jsonl(tmp_path / "c.jsonl", [{"w": 0}])
    collect(tmp_path)
    assert sources(tmp_path) == ["a", "b", "c"]
    assert read(tmp_path, "a") == a[:1] and read(tmp_path, "b") == b
    assert read(tmp_path, "missing") == []
    (tmp_path / "c.jsonl").write_text('{"w": 0}\n{"w": ', encoding="utf-8")  # killed mid-write
    with pytest.raises(ValueError, match="c.jsonl, line 2"):
        collect(tmp_path)


def test_build_rebuilds_every_output_from_the_store_alone(tmp_path):
    """A fresh clone has the store but no JSONL: summaries and figures come back."""
    from forgetme.reporting.build import build
    from forgetme.reporting.store import collect

    arm = {"experiment": "e5_random", "n_forget": 500, "method": "scrub", "step": 100,
           "forget_acc": 0.9, "probe_acc": 0.99, "reason": "in band", "cost_fraction": 0.1}
    arms = [{**arm, "seed": s, "arm": a, "w1": w, "gap_closed": g}
            for s in (0, 1) for a, w, g in (("fixed", 0.3, 0.0), ("oracle", 0.1, 1.0),
                                             ("mrs_classdiff_auc", 0.2, 0.5))]
    curve = {"experiment": "e5_random", "method": "scrub", "n_forget": 500, "seed": 0,
             "steps": [50, 100], "w1": [0.3, 0.2], "mrs_class_auc": {"g": [0.1, 0.0]},
             "stops": {"fixed": 100, "oracle": 100, "mrs_classdiff_auc": 50,
                       "mrs_class_auc": 50}}
    runs = [{**r, "run_id": str(i), "config_hash": "h", "params": {}}
            for i, r in enumerate(_rows())]
    _write_jsonl(tmp_path / "e1_mvp.jsonl", runs)
    _write_jsonl(tmp_path / "e5_random_arms.jsonl", arms)
    _write_jsonl(tmp_path / "e5_random_curves.jsonl", [curve])
    _write_jsonl(tmp_path / "e5_random_v1.jsonl", arms)  # historical: not rebuilt
    collect(tmp_path)
    for p in tmp_path.glob("*.jsonl"):
        p.unlink()
    summary = tmp_path / "summary"
    summary.mkdir()
    (summary / "e5_random.md").write_text("old numbers\n\n## Reading (28 Oct)\n\n- kept\n",
                                          encoding="utf-8")
    written = {p.name for p in build(tmp_path)}
    assert written == {"mvp.md", "mvp_forgetting.png", "mvp_cost.png", "e5_random.md",
                       "e5_curves_1pct.png", "arms_replay.md", "h7b_validity.md"}  # 0020
    e5_md = (summary / "e5_random.md").read_text(encoding="utf-8")
    assert "old numbers" not in e5_md and "gap closed 50.0%" in e5_md
    assert e5_md.endswith("\n## Reading (28 Oct)\n\n- kept\n")
    assert build(tmp_path) and (summary / "e5_random.md").read_text(encoding="utf-8") == e5_md


def test_e3_summary_across_forget_set_sizes():
    """Decision 0014: Newton removal's closeness and cost per forget-set size (RQ5, H3)."""
    from forgetme.reporting.e3 import report

    def cell(n_forget, request_flops):
        rows = []
        for seed in (0, 1):
            rows += [
                {"method": "original", "seed": seed, "n_forget": n_forget,
                 "convex_retain_grad_norm": 100.0, "convex_dist_vs_original": 1.0},
                {"method": "retrain", "seed": seed, "n_forget": n_forget,
                 "cost_flops": 2e11, "cost_seconds": 100.0},
                {"method": "newton", "seed": seed, "n_forget": n_forget,
                 "convex_retain_grad_norm": 4.0, "convex_dist_vs_original": 0.05,
                 "cost_flops": request_flops, "cost_precompute_flops": 2e11,
                 "cost_seconds": 0.1}]
        return rows

    md = report({"e3_random_10": cell(5000, 2e10), "e3_convex": cell(500, 5e9)})
    lines = [line for line in md.splitlines() if line.startswith("| random")]
    assert [line.split(" |")[0] for line in lines] == ["| random 1% (500)", "| random 10% (5000)"]
    assert "| 95.0% [95.0%, 95.0%] | 25.0x [25.0x, 25.0x] | 5.0 [5.0, 5.0] |" in lines[0]
    assert "| 2.5% [2.5%, 2.5%] | 102% [102%, 102%] |" in lines[0]
    assert "x4.00 for x10 examples" in md


def _e1_machine(w1, scrub_steps=774, floor=0.05):
    rows = []
    for seed in (0, 1, 2):
        base = {"seed": seed, "experiment": "e1_mvp", "config_hash": "h",
                "env": {"processor": "x86_64", "threads": "4"}}
        rows += [{**base, "method": "retrain", "params": {}, "cost_passes": 100.0,
                  "w1_forget_vs_retrain": 0.0},
                 {**base, "method": "retrain_noise_floor", "params": {}, "cost_passes": 100.0,
                  "w1_forget_vs_retrain": floor}]
        for method, value in w1.items():
            params = {"steps": scrub_steps} if method == "scrub" else {}
            rows.append({**base, "method": method, "params": params, "cost_passes": 10.0,
                         "w1_forget_vs_retrain": value, "acc_forget": 0.98,
                         "acc_test": 0.92, "cost_seconds": 10.0})
    return rows


def test_replication_compares_machines_against_their_own_noise_floor(tmp_path):
    from forgetme.reporting.replication import load, main, report

    cloud = {"finetune": 0.20, "neggrad_plus": 0.09, "scrub": 0.17}
    md = report({"cloud": _e1_machine(cloud), "laptop": _e1_machine(cloud, floor=0.10)})
    assert "**the same** on every machine (NegGrad+ < SCRUB (max_epochs 1) < Fine-tune)" in md
    assert "- Fine-tune: x noise floor cloud 4.0, laptop 2.0 (largest gap 2.0)" in md
    assert "different parameters" not in md

    swapped = {**cloud, "neggrad_plus": 0.30}
    md = report({"cloud": _e1_machine(cloud), "old": _e1_machine(swapped, scrub_steps=550)})
    assert "**differs** between machines" in md
    assert "SCRUB (max_epochs 1) ran with different parameters**" in md

    path = tmp_path / "e1.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in _e1_machine(cloud)), encoding="utf-8")
    assert len(load(str(path))) == 15
    main([f"a={path}", f"b={path}", "--results", str(tmp_path)])
    assert "**the same**" in (tmp_path / "summary" / "replication_e1_mvp.md").read_text(
        encoding="utf-8")


def test_mvp_rebuild_keeps_the_hand_written_reading(tmp_path):
    """The timing laptop's reading of E1 sits at the end of mvp.md; a rebuild keeps it."""
    (tmp_path / "e1_mvp.jsonl").write_text("\n".join(json.dumps(r) for r in _rows()),
                                           encoding="utf-8")
    (tmp_path / "summary").mkdir()
    (tmp_path / "summary" / "mvp.md").write_text(
        "stale table\n\n## Reading (29 Oct)\n\n- NegGrad+ within the noise floor.\n",
        encoding="utf-8")
    main(["--results", str(tmp_path)])
    md = (tmp_path / "summary" / "mvp.md").read_text(encoding="utf-8")
    assert "stale table" not in md and "| Fine-tune |" in md
    assert md.endswith("\n## Reading (29 Oct)\n\n- NegGrad+ within the noise floor.\n")


def _grid_cell(w1log_finetune, floor_seeds=(0,)):
    """One grid cell: noise floor reported on `floor_seeds` only (E2: seed 0, 6.6)."""
    rows = []
    for seed in (0, 1):
        floor = {"w1log_forget_noise_floor": 0.02, "agree_test_noise_floor": 0.95} \
            if seed in floor_seeds else {}
        common = {"seed": seed, "params": {}, "mia_tpr1_forget": 0.01, **floor}
        rows += [
            {**common, "method": "retrain", "acc_forget": 0.90, "acc_test": 0.92,
             "mia_auc_forget": 0.50, "w1log_forget_vs_retrain": 0.0,
             "agree_test_vs_retrain": 1.0, "cost_passes": 100.0},
            {**common, "method": "original", "acc_forget": 1.0, "acc_test": 0.92,
             "mia_auc_forget": 0.53, "w1log_forget_vs_retrain": 0.10,
             "agree_test_vs_retrain": 0.95, "cost_passes": 100.0},
            {**common, "method": "finetune", "acc_forget": 0.98, "acc_test": 0.91,
             "mia_auc_forget": 0.52, "w1log_forget_vs_retrain": w1log_finetune,
             "agree_test_vs_retrain": 0.94, "cost_passes": 5.0}]
    return rows


def test_e2_grid_cells_ordered_with_each_cells_noise_floor():
    """RQ1-RQ3, RQ6: cells by type then size; multiples use the cell's own floor."""
    from forgetme.reporting.e2 import cell_of, report

    assert cell_of("e1_mvp") == ("random", 1) and cell_of("e2_atypical_05") == ("atypical", 5)
    assert cell_of("e2_atypical_05_arms") is None and cell_of("e3_convex") is None
    md = report({"e2_atypical_05": _grid_cell(0.08), "e2_random_10": _grid_cell(0.04),
                 "e1_mvp": _grid_cell(0.06, floor_seeds=(0, 1))})
    header = next(line for line in md.splitlines() if line.startswith("| Method | random"))
    assert header == "| Method | random 1% | random 10% | atypical 5% |"
    fine = next(line for line in md.splitlines() if line.startswith("| Fine-tune | 3.0"))
    assert fine == "| Fine-tune | 3.0 [3.0, 3.0] | 2.0 [2.0, 2.0] | 4.0 [4.0, 4.0] |"
    assert "## atypical 5%" in md and "Noise floor: W1 log1p 0.020, test agreement 0.9500" in md
    # paired by seed: test gap -0.01, cost 5% of the retrain, the original costs nothing
    assert "| -0.010 [-0.010, -0.010] |" in md and "| 5.0% [5.0%, 5.0%] |" in md
    assert "| Original | 1.000 [1.000, 1.000] |" in md and md.count("| – |") >= 3


def test_build_writes_the_e2_grid_only_once_e2_has_run(tmp_path):
    from forgetme.reporting import build, store

    results = tmp_path / "results"
    results.mkdir()

    def add(source):
        rows = [{**r, "run_id": f"{source}-{i}", "config_hash": "h", "experiment": source}
                for i, r in enumerate(_grid_cell(0.06))]
        (results / f"{source}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        store.collect(results)
        return build.build(results)

    assert results / "summary" / "e2_grid.md" not in add("smoke")  # not a grid source
    assert results / "summary" / "e2_grid.md" in add("e2_random_05")
    md = (results / "summary" / "e2_grid.md").read_text(encoding="utf-8")
    assert "| Method | random 5% |" in md and "smoke" not in md


def test_e2_grid_divides_each_seed_by_its_own_noise_floor():
    """runner.refs() trains a noise floor per seed (issue #24): seed-specific multiples."""
    from forgetme.reporting.e2 import per_seed

    rows = _grid_cell(0.06, floor_seeds=(0, 1))
    for r in rows:
        if r["seed"] == 1:
            r["w1log_forget_noise_floor"] = 0.03
    recs, floors = per_seed(rows)
    by_seed = {r["seed"]: r["x_floor"] for r in recs["finetune"]}
    assert by_seed == {0: 0.06 / 0.02, 1: 0.06 / 0.03}
    assert abs(floors["w1log"] - 0.025) < 1e-12  # the cell's mean floor, shown in the table


def test_e2_cells_is_public():
    """`figures.py` (#43) reads the grid's cells through the public function (#56); the
    private alias is gone once its last caller moved."""
    from forgetme.reporting import e2

    sources = {"e2_random_05": _grid_cell(0.06), "e2ssd_random_05": _grid_cell(0.07)}
    assert not hasattr(e2, "_cells")
    assert list(e2.cells(sources)) == [("random", 5)]
