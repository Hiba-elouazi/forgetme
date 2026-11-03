"""One command rebuilds every summary and figure from the results store. Owner: Hiba (H7).

    python -m forgetme.reporting.build              # from results/results.parquet (tracked)
    python -m forgetme.reporting.build --collect    # first fold local results/*.jsonl in

Proposal 8.4 rule 6 and 12.2: a fresh clone reproduces all figures from cached results
with one command. Rebuilt from the store, with no model and no training:

* MVP (10.1): results/summary/mvp.md and results/figures/mvp_{forgetting,cost}.png;
* E2 main grid (RQ1-RQ3, RQ5, RQ6), once E2 has run: results/summary/e2_grid.md, with
  E1 as the random 1% cell;
* E3 across forget-set sizes (RQ5, H3; decision 0014): results/summary/e3_sizes.md;
* where every row with an environment record ran (12.2, N8): results/summary/environments.md;
* E4 (N7), once its per-example rows are in the store: results/summary/e4_intervals.md,
  every ensemble minus the retrain-vs-retrain reference with paired intervals;
* E5 per condition: results/summary/<source without _arms>.md;
* E5 pooled: e5_both_1pct.md (random and atypical 1%); once E2 has run, e2_arms.md (the
  five E2 cells), e5_all_conditions.md (the pre-registered verdict over all six
  conditions: random 1% from E1 plus the five E2 cells) and e5_unseen_conditions.md (the
  four conditions not seen at the freeze), as the protocol reports both;
* E5 arms re-decided from their stored curves (decision 0020): arms_replay.md, empty once
  the stored arms match the current controller;
* E5 curves: e5_curves_1pct.png, and e2_curves.png once E2 has run;
* H7b (N8) from the E5 and E2 curves only: results/summary/h7b_validity.md;
* H7a (N8), once its rows are collected: results/summary/h7a_calibration.md;
* Decision 0016 (exploratory): x0016_exploratory.md only, with no per-cell 7.5 verdict.
* E4 on the cached models (#35): e4_ensembles_population.md (RQ4, same models) and
  e4_ensembles_h7b.md (H7b's E4 half, decision 0017);
* Report figures (`reporting/figures.py`, `build_all`): fig_e2_floors.png and
  fig_e4_intervals.png, each once its sources are stored.

A summary's hand-written `## Reading` section is kept across rebuilds. Kept as written
(HISTORICAL): summaries that record a run under the rules of its time.
Not rebuilt from the store (NEEDS_MODELS): tables computed from cached models, which the
second command, re-running the configs, rebuilds from scratch.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from forgetme.reporting import arms_replay, e3, e5, e5_figure, environments, figures, mvp, store
from forgetme.reporting import e2 as e2_grid

HISTORICAL = {
    "e5_random_v1": "first E5 run under the pre-registered drift guard; its summary keeps "
                    "the rules of that run (decision 0009)",
    "e1_mvp_week1": "week-1 rows before the noise floor and attacks (results/summary/week1.md)",
    "dev_tuning_ks_run": "dev tuning under KS, before decision 0006",
}
NEEDS_MODELS = {
    "gate_g1.csv": "python -m forgetme.reporting.gate_g1 configs/e1_mvp.yaml",
    "dev_tuning.csv": "python -m forgetme.tune configs/dev.yaml",
    "indicator_*.csv/md": "python -m forgetme.calibrate.indicator_study configs/dev.yaml",
}
UNSEEN_EXCLUDED = "e2_atypical_01_arms"  # atypical 1% was seen before the freeze (protocol)


def kind(row: dict) -> str:
    """runs (runner rows), arms and curves (forgetme.stopping), or other."""
    if "arm" in row:
        return "arms"
    if "steps" in row and any(k.startswith("mrs_") for k in row):
        return "curves"
    if "run_id" in row and "config_hash" in row:
        return "runs"
    return "other"


def build(results: str | Path) -> list[Path]:
    """Every output the store can rebuild; returns the files written."""
    results = Path(results)
    summary = results / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    rows = {s: store.read(results, s) for s in store.sources(results)
            if s not in HISTORICAL}
    kinds = {s: kind(r[0]) for s, r in rows.items() if r}
    written: list[Path] = []

    if rows.get("e1_mvp"):
        mvp.write(results, mvp.dedupe(rows["e1_mvp"]), mvp.dedupe(rows.get("e3_convex", [])))
        written += [summary / "mvp.md", results / "figures" / "mvp_forgetting.png",
                    results / "figures" / "mvp_cost.png"]

    grid = {s: mvp.dedupe(r) for s, r in rows.items()
            if e2_grid.cell_of(s) and kinds.get(s) == "runs"}
    if any(s != "e1_mvp" for s in grid):  # E2 has run: the grid with E1 as its sixth cell
        out = summary / "e2_grid.md"
        out.write_text(mvp.keep_notes(out, e2_grid.report(grid)), encoding="utf-8")
        written.append(out)

    if rows.get("e4_ensembles_examples"):  # E4 per-example rows (#25): paired intervals
        from forgetme.evaluation.ensemble import intervals_report

        out = summary / "e4_intervals.md"
        out.write_text(mvp.keep_notes(out, intervals_report(
            pd.DataFrame(rows["e4_ensembles_examples"]))), encoding="utf-8")
        written.append(out)

    e3_sources = {s: mvp.dedupe(r) for s, r in rows.items()
                  if s.startswith("e3_") and kinds.get(s) == "runs"}
    if e3_sources:  # 1% (e3_convex) and the 5% / 10% cells of decision 0014
        out = summary / "e3_sizes.md"
        out.write_text(mvp.keep_notes(out, e3.report(e3_sources)), encoding="utf-8")
        written.append(out)

    if any("env" in r for source_rows in rows.values() for r in source_rows):  # 12.2 (N8)
        out = summary / "environments.md"
        out.write_text(environments.report(rows), encoding="utf-8")
        written.append(out)

    def summarize(name: str, names: list[str]) -> None:
        out = summary / f"{name}.md"
        out.write_text(mvp.keep_notes(out, e5.report([r for s in names for r in rows[s]])),
                       encoding="utf-8")
        written.append(out)

    arms = sorted(s for s, k in kinds.items() if k == "arms")
    for s in arms:
        if not s.startswith("x0016_"):  # 0016 is exploratory: no 7.5 verdict per cell
            summarize(s.removesuffix("_arms"), [s])
    one_pct = ["e5_random_arms", "e5_atypical_arms"]
    if all(s in arms for s in one_pct):
        summarize("e5_both_1pct", one_pct)
    e2 = [s for s in arms if s.startswith("e2_")]
    if e2:
        summarize("e2_arms", e2)
        if "e5_random_arms" in arms:
            summarize("e5_all_conditions", ["e5_random_arms", *e2])
        if [s for s in e2 if s != UNSEEN_EXCLUDED]:
            summarize("e5_unseen_conditions", [s for s in e2 if s != UNSEEN_EXCLUDED])

    if arms:  # every MRS arm re-decided from its curves; lists none once in step (0020)
        out = summary / "arms_replay.md"
        out.write_text(arms_replay.report(rows), encoding="utf-8")
        written.append(out)

    curves = sorted(s for s, k in kinds.items() if k == "curves")
    for name, names in (("e5_curves_1pct", [s for s in curves if s.startswith("e5_")]),
                        ("e2_curves", [s for s in curves if s.startswith("e2_")])):
        if names:
            out = summary / f"{name}.png"
            e5_figure.figure([r for s in names for r in rows[s]], out)
            written.append(out)
    from forgetme.evaluation.validity import curve_sources
    from forgetme.evaluation.validity import report as h7b_report

    h7b = curve_sources(curves)
    if h7b:  # H7b (N8): does |g| track the distance to retraining, check by check?
        out = summary / "h7b_validity.md"
        out.write_text(mvp.keep_notes(out, h7b_report([r for s in h7b for r in rows[s]])),
                       encoding="utf-8")
        written.append(out)
    if rows.get("h7a"):  # H7a (N8): rows written by `python -m forgetme.calibrate.h7a`
        from forgetme.calibrate.h7a import report as h7a_report

        out = summary / "h7a_calibration.md"
        bands_from = [r for s in curves for r in rows[s]]  # the E5 bands (0008)
        out.write_text(mvp.keep_notes(out, h7a_report(rows["h7a"], rows.get("h7a_power", []),
                                                      bands_from or None)), encoding="utf-8")
        written.append(out)
    if any(s.startswith("x0016_") and s.endswith("_arms") for s in rows):  # 0016, exploratory
        from forgetme.reporting import x0016

        out = summary / "x0016_exploratory.md"
        out.write_text(mvp.keep_notes(out, x0016.report(rows)), encoding="utf-8")
        written.append(out)
    for source in sorted(rows):  # E4 on the cached models (#35): population attacks, H7b
        if source.startswith("e4_") and source.endswith(("_population", "_h7b")):
            from forgetme.reporting.e4 import h7b_report as e4_h7b_report
            from forgetme.reporting.e4 import population_report

            out = summary / f"{source}.md"
            text = (population_report(rows[source]) if source.endswith("_population")
                    else e4_h7b_report(rows[source]))
            out.write_text(mvp.keep_notes(out, text), encoding="utf-8")
            written.append(out)
    written += figures.build_all(rows, grid, summary)  # N8, reporting/figures.py
    return written


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", default="results")
    p.add_argument("--collect", action="store_true",
                   help="first fold local results/*.jsonl into the store")
    args = p.parse_args(argv)
    if args.collect:
        print(f"-> {store.collect(args.results)}")
    if not store.sources(args.results):
        raise SystemExit(f"No {store.STORE} in {args.results}: run with --collect after a run")
    for path in build(args.results):
        print(f"-> {path}")
    for source, why in HISTORICAL.items():
        print(f"kept  {source}: {why}")
    for out, command in NEEDS_MODELS.items():
        print(f"needs models  {out}: {command}")


if __name__ == "__main__":
    main()
