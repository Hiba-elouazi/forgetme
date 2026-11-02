"""Every MRS arm re-decided from its stored curves with the current controller. Owner: Hiba (H7).

    python -m forgetme.reporting.arms_replay            # from results/results.parquet

A stopping decision is a pure function of the per-check series a `*_curves` row stores
(g, tau and epsilon per variant, reference drift, probe accuracy; `controller.decide`),
so the arms can be re-decided without the trajectories, which stay on the machine that
recorded them. The distances at a new stop come from the same rows. Passes are charged
as in `stopping.arms`: the run's cumulative passes at the deciding check (linear in steps,
a + b * step, with the intercept for SCRUB's first max pass) plus the monitor's passes per
check. a, b and the per-check passes are fitted from the run's own stored arm rows, which
pins them exactly (the fit is checked). KS and forget accuracy at a new stop are not in
the curves; the `stopping` re-run on the machine with the trajectories fills them.

Writes results/summary/arms_replay.md: every arm whose replayed decision differs from the
stored one, with both distances and costs, and criterion 7.5 on the stored and on the
replayed rows. Written for decision 0020 (utility guard, "more than 1 point"); once the
arms are re-run under it, the list is empty.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from forgetme.calibrate.controller import Check, Rules, replay_detail
from forgetme.reporting import store
from forgetme.reporting.e5 import PRIMARY_ARM, criterion
from forgetme.stopping import GUARDS, VARIANTS, gap_closed

PATIENCE = 2  # every E2/E5 config (monitor.patience), also the drift guard's (0009)
NO_MONITOR = ("fixed", "oracle", "oracle_w1")  # charged the run's passes only
UNSEEN = ["e2_random_05", "e2_random_10", "e2_atypical_05", "e2_atypical_10"]


def _passes_model(curve: dict, rows: list[dict]) -> tuple[float, float, float]:
    """(a, b, per_check) with passes = a + b * step [+ (decided + 1) * per_check]."""
    steps = curve["steps"]
    design, target = [], []
    for r in rows:
        if r["arm"] in NO_MONITOR or r["arm"].startswith("mrs"):
            monitor = 0.0 if r["arm"] in NO_MONITOR else r["decided_at"] + 1.0
            design.append([1.0, float(steps[r["decided_at"]]), monitor])
            target.append(float(r["passes"]))
    x, y = np.asarray(design), np.asarray(target)
    if np.linalg.matrix_rank(x) < 3:  # too few distinct points: no intercept (FT, NG+)
        coef = np.linalg.lstsq(x[:, 1:], y, rcond=None)[0]
        coef = np.concatenate([[0.0], coef])
    else:
        coef = np.linalg.lstsq(x, y, rcond=None)[0]
    if not np.allclose(x @ coef, y, rtol=1e-9, atol=1e-6):
        raise ValueError(f"passes are not a + b * step for {curve['experiment']} "
                         f"seed {curve['seed']} {curve['method']}")
    return float(coef[0]), float(coef[1]), float(coef[2])


def replay_trajectory(curve: dict, rows: list[dict]) -> dict[str, dict]:
    """The MRS arms of one trajectory, re-decided from its curves: {arm: row}."""
    by_arm = {r["arm"]: r for r in rows}
    steps, n = curve["steps"], len(curve["steps"])
    a, b, per_check = _passes_model(curve, rows)
    retrain = by_arm["fixed"]["passes"] / by_arm["fixed"]["cost_fraction"]
    metric = curve.get("primary_metric", "w1")
    primary = curve[metric] if metric in curve else curve["w1"]
    fixed, oracle = by_arm["fixed"], by_arm["oracle"]
    oracle_w1 = by_arm.get("oracle_w1", oracle)
    out = {}
    for name, _, _ in VARIANTS:
        v = curve[name]
        history = [Check(int(steps[i]), v["g"][i], v["tau"][i], curve["ref_drift"][i],
                         curve["probe_acc"][i]) for i in range(n)]
        for suffix, max_drop in GUARDS:
            rules = Rules(epsilon=v["epsilon"], patience=PATIENCE, delta_m=v["delta_m"],
                          max_utility_drop=max_drop, original_probe_acc=curve["orig_probe_acc"],
                          guard_patience=PATIENCE)
            end, decided, decision = replay_detail(history, rules)
            passes = a + b * steps[decided] + (decided + 1) * per_check
            out[name + suffix] = {
                "arm": name + suffix, "index": end, "decided_at": decided,
                "reason": decision.reason, "step": int(steps[end]),
                "decided_step": int(steps[decided]), "passes": passes,
                "cost_fraction": passes / retrain, "primary": primary[end],
                "w1": curve["w1"][end], "w1_log1p": curve["w1_log1p"][end],
                "gap_closed": gap_closed(fixed["primary"], primary[end], oracle["primary"]),
                "gap_closed_w1": gap_closed(fixed["w1"], curve["w1"][end], oracle_w1["w1"])}
    return out


def _replayable(curve: dict | None, rows: list[dict]) -> bool:
    """A trajectory with its curves and the arm fields a decision is read from."""
    arms = {r["arm"] for r in rows}
    return (curve is not None and all(name in curve for name, _, _ in VARIANTS)
            and {"fixed", "oracle"} <= arms
            and all(k in r for r in rows for k in ("decided_at", "passes", "cost_fraction")))


def replay(rows: dict[str, list[dict]]) -> list[tuple[dict, dict]]:
    """(stored arm row, replayed row) for every MRS arm in the `*_arms` sources."""
    pairs = []
    for source in sorted(s for s in rows if s.endswith("_arms")):
        curves = {(c["experiment"], c["seed"], c["method"]): c
                  for c in rows.get(source[: -len("_arms")] + "_curves", [])}
        runs: dict[tuple, list[dict]] = {}
        for r in rows[source]:
            runs.setdefault((r["experiment"], r["seed"], r["method"]), []).append(r)
        for key, arm_rows in runs.items():
            if not _replayable(curves.get(key), arm_rows):
                continue
            new = replay_trajectory(curves[key], arm_rows)
            steps = curves[key]["steps"]
            pairs += [({**r, "decided_step": int(steps[r["decided_at"]])}, {**r, **new[r["arm"]]})
                      for r in arm_rows if r["arm"] in new]
    return pairs


def _changed(old: dict, new: dict) -> bool:
    return (old["decided_at"], old["index"], old["reason"]) != \
        (new["decided_at"], new["index"], new["reason"])


def report(rows: dict[str, list[dict]]) -> str:
    pairs = replay(rows)
    changed = [(o, n) for o, n in pairs if _changed(o, n)]
    md = ["# MRS arms re-decided from their stored curves (decision 0020)", "",
          f"{len(pairs)} MRS arms in the store; {len(changed)} decide differently under "
          "the current controller. Distance: the run's primary metric to the retrained "
          "model; cost: passes over the same seed's retrain.", ""]
    if changed:
        md += ["Steps read \"decided at / model from\": after a guard or an overshoot the "
               "model is rewound to the smallest-|g| check, and compute is charged up to the "
               "decision.", "",
               "| Source | Method | Seed | Arm | Stored | Replayed | "
               "Distance stored -> replayed | Cost stored -> replayed |",
               "|" + " --- |" * 8]

        def where(r: dict) -> str:
            return f"{r['decided_step']} / {r['step']} ({r['reason']})"

        for o, n in changed:
            md.append(
                f"| {o['experiment']} | {o['method']} | {o['seed']} | {o['arm']} | "
                f"{where(o)} | {where(n)} | {o['primary']:.4f} -> {n['primary']:.4f} | "
                f"{o['cost_fraction']:.1%} -> {n['cost_fraction']:.1%} |")
    stored = {s: r for s, r in rows.items() if s.endswith("_arms")}
    swap = {(n["experiment"], n["seed"], n["method"], n["arm"]): n for _, n in pairs}
    new_rows = {s: [swap.get((r["experiment"], r["seed"], r["method"], r["arm"]), r)
                    for r in rs] for s, rs in stored.items()}
    for label, sources in (
            ("Unseen conditions (the verdict)", [s + "_arms" for s in UNSEEN]),
            ("All six conditions (e5_random and the E2 cells)",
             ["e5_random_arms", "e2_atypical_01_arms"] + [s + "_arms" for s in UNSEEN]),
            ("1% (e5_random, e5_atypical)", ["e5_random_arms", "e5_atypical_arms"])):
        if not all(s in stored for s in sources):
            continue
        md += ["", f"## Criterion 7.5, {PRIMARY_ARM}: {label}", ""]
        for name, rs in (("Stored", stored), ("Replayed", new_rows)):
            met, lines = criterion([r for s in sources for r in rs[s]], PRIMARY_ARM)
            md += [f"{name}: {'MET' if met else 'NOT MET'}", "", *lines, ""]
    return "\n".join(md).rstrip() + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", default="results")
    args = p.parse_args(argv)
    results = Path(args.results)
    rows = {s: store.read(results, s) for s in store.sources(results)}
    out = results / "summary" / "arms_replay.md"
    out.write_text(report(rows), encoding="utf-8")
    print(f"arms replay -> {out}")


if __name__ == "__main__":
    main()
