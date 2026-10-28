"""E1 on several machines, side by side. Owner: Hiba (H7).

    python -m forgetme.reporting.replication \\
        cloud=results/replications/cloud/e1_mvp.jsonl laptop=results/e1_mvp.jsonl

Each argument is `label=path` to a runner JSONL file, or `label=path/results.parquet:source`
for a source of a results store. Rows are deduplicated as in the MVP summary (latest config,
latest row per method, params and seed). Machines differ in floating-point details, so the
same seed does not give the same model across machines: runs are compared as
distributions, each against its own machine's noise floor, never paired by seed.

Writes results/summary/replication_<experiment>.md:

* per machine and method: W1 to the retrained model, the same as a multiple of that
  machine's retrain-vs-retrain W1 (the noise floor), forget and test accuracy, cost relative
  to retraining and seconds; mean [min, max] over seeds;
* whether the methods rank in the same order by mean W1 on every machine (the MVP's
  qualitative result), and the largest gap between machines in each method's floor multiple;
* any method whose parameters differ between machines (e.g. SCRUB at 550 steps before
  decision 0013 and 774 after), flagged rather than compared silently;
* each machine's environment (CPU, system, PyTorch, threads), from the rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from forgetme.reporting.mvp import LABEL, ORDER, dedupe, summarize, with_cost_fraction

METHODS = [m for m in ORDER if m not in ("original", "retrain", "retrain_noise_floor")]
COLUMNS = [("w1_forget_vs_retrain", "W1 to retrain", "{:.3f}"),
           ("floor_multiple", "x noise floor", "{:.1f}"), ("acc_forget", "Forget acc", "{:.3f}"),
           ("acc_test", "Test acc", "{:.3f}"), ("cost_fraction", "Cost / retrain", "{:.1%}"),
           ("cost_seconds", "Seconds", "{:.0f}")]


def load(spec: str) -> list[dict]:
    """Rows from `path.jsonl` or `path/results.parquet:source`, deduplicated."""
    if ".parquet:" in spec:
        import pandas as pd

        path, source = spec.rsplit(":", 1)
        df = pd.read_parquet(path, filters=[("source", "==", source)])
        rows = [json.loads(r) for r in df.sort_values("line")["row"]]
    else:
        rows = [json.loads(line) for line in Path(spec).read_text(encoding="utf-8").splitlines()
                if line.strip()]
    return with_cost_fraction(dedupe(rows))


def _floor_multiples(rows: list[dict]) -> list[dict]:
    """Each method row's W1 to retrain over its seed's noise floor (the second retrain's W1)."""
    floor = {r["seed"]: r["w1_forget_vs_retrain"] for r in rows
             if r["method"] == "retrain_noise_floor"}
    for r in rows:
        if r["seed"] in floor and floor[r["seed"]] > 0 and "w1_forget_vs_retrain" in r:
            r["floor_multiple"] = r["w1_forget_vs_retrain"] / floor[r["seed"]]
    return rows


def _mean(rows: list[dict], method: str, key: str) -> float:
    v = [r[key] for r in rows if r["method"] == method and r.get(key) is not None]
    return float(np.mean(v)) if v else float("nan")


def _params(rows: list[dict], method: str) -> str:
    return json.dumps(next((r.get("params", {}) for r in rows if r["method"] == method), {}),
                      sort_keys=True)


def report(machines: dict[str, list[dict]]) -> str:
    machines = {k: _floor_multiples(v) for k, v in machines.items()}
    experiment = next((r.get("experiment", "e1") for v in machines.values() for r in v), "e1")
    present = [m for m in METHODS if all(any(r["method"] == m for r in v)
                                         for v in machines.values())]
    md = [f"# Replication of {experiment} across machines", "",
          "Runs are compared as distributions, each against its own machine's noise floor "
          "(retrain-vs-retrain W1 on the same seed); the same seed does not give the same "
          "model on two machines. Mean [min, max] over seeds.", ""]
    for label, rows in machines.items():
        envs = {json.dumps(r["env"], sort_keys=True) for r in rows if "env" in r}
        env = json.loads(envs.pop()) if len(envs) == 1 else None
        md += [f"## {label}", "", f"{len({r['seed'] for r in rows})} seeds; environment: "
               + (", ".join(f"{k} {v}" for k, v in env.items()) if env else
                  "mixed or not recorded") + ".", "",
               "| Method | " + " | ".join(h for _, h, _ in COLUMNS) + " |",
               "|" + " --- |" * (len(COLUMNS) + 1)]
        floor = [r["w1_forget_vs_retrain"] for r in rows if r["method"] == "retrain_noise_floor"]
        md.append("| Noise floor (second retrain) | " + summarize(floor, "{:.3f}")
                  + " | 1.0 |" + " – |" * (len(COLUMNS) - 2))
        for m in present:
            rs = [r for r in rows if r["method"] == m]
            md.append(f"| {LABEL[m]} | " + " | ".join(summarize([r.get(k) for r in rs
                                                                  if r.get(k) is not None], f)
                                                        for k, _, f in COLUMNS) + " |")
        md.append("")
    labels = list(machines)
    orders = {k: sorted(present, key=lambda m: _mean(machines[k], m, "w1_forget_vs_retrain"))
              for k in labels}
    def order(k: str) -> str:
        return " < ".join(LABEL[m] for m in orders[k])

    md += ["## Agreement", ""]
    if len({tuple(o) for o in orders.values()}) == 1:
        md.append("- Order by mean W1 to retrain (closest first): **the same** on every "
                  f"machine ({order(labels[0])}).")
    else:
        md += ["- Order by mean W1 to retrain (closest first) **differs** between machines:",
               *(f"  - {k}: {order(k)}" for k in labels)]
    for m in present:
        mult = {k: _mean(machines[k], m, "floor_multiple") for k in labels}
        md.append(f"- {LABEL[m]}: x noise floor " + ", ".join(f"{k} {v:.1f}"
                                                              for k, v in mult.items())
                  + f" (largest gap {max(mult.values()) - min(mult.values()):.1f})")
    differing = [m for m in present if len({_params(machines[k], m) for k in labels}) > 1]
    for m in differing:
        md.append(f"- **{LABEL[m]} ran with different parameters**: "
                  + "; ".join(f"{k} {_params(machines[k], m)}" for k in labels)
                  + ". Compare it with care.")
    return "\n".join(md) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("machines", nargs="+", help="label=path.jsonl or label=results.parquet:source")
    p.add_argument("--results", default="results")
    args = p.parse_args(argv)
    machines = {}
    for spec in args.machines:
        label, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"expected label=path, got {spec!r}")
        machines[label] = load(path)
    md = report(machines)
    experiment = next((r.get("experiment", "e1") for v in machines.values() for r in v), "e1")
    out = Path(args.results) / "summary" / f"replication_{experiment}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(md + f"-> {out}")


if __name__ == "__main__":
    main()
