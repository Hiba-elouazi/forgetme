"""Decision 0016, exploratory: NegGrad+ at 5% and 10% with a 4x cap. Owner: Nourhane (N8).

Built from the stored rows only, by `forgetme.reporting.build`: the `x0016_<cell>_arms`
and `_curves` sources of the 4x-cap runs, next to the same cells' E2 runs of #28
(`e2_<cell>_arms`, `_curves` and the runner rows for the noise floor). It reports what
0016 lists, "and nothing else": where MRS stops and why, with the step at which the
utility guard fires and the retained-probe accuracy; where the oracle checkpoint lies under
the 4x cap and how many moved past 600 steps; the primary distance of MRS's model next to
the fixed budget, #28's 2x-cap oracle and the 4x-cap oracle, each against the seed's noise
floor; and compute relative to a retrain. It also checks that the first 600 steps
reproduce #28's runs. No threshold, no verdict: exploratory and post hoc.
"""

from __future__ import annotations

import numpy as np

from forgetme.calibrate.controller import drop_exceeds

ARM = "mrs_classdiff_auc"  # the primary variant (0007), 1-point utility guard
TAIL = "mrs_classdiff_tail"  # a declared sensitivity variant (0012)
VARIANTS = ("mrs_class_auc", "mrs_class_tail", "mrs_classdiff_auc", "mrs_classdiff_tail")
SERIES = ("w1", "w1_log1p", "ref_drift", "probe_acc")  # per check, compared with #28's run
METHOD = "neggrad_plus"
PATIENCE = 2  # the drift guard fires after two consecutive checks above delta_M (0009)


def _same_start(c: dict, old: dict | None) -> tuple[bool, int]:
    """Whether the 4x run's first checks equal #28's run bit for bit, on every per-check
    series and on g, tau and epsilon of all four variants; and how many checks that is."""
    if not old:
        return False, 0
    n = len(old["steps"])
    same = c["steps"][:n] == old["steps"]
    for k in SERIES:
        if k in old:
            same &= bool(np.array_equal(np.asarray(c[k][:n], dtype=float),
                                        np.asarray(old[k], dtype=float), equal_nan=True))
    for v in VARIANTS:
        if v in old:
            for k in ("g", "tau"):
                same &= bool(np.array_equal(np.asarray(c[v][k][:n], dtype=float),
                                            np.asarray(old[v][k], dtype=float)))
            same &= c[v]["epsilon"] == old[v]["epsilon"]
    return bool(same), n


def _first_utility(c: dict, max_drop: float = 0.01) -> int | None:
    """First step at which the utility guard would fire (more than 1 point, 0020)."""
    return next((st for st, p in zip(c["steps"], c["probe_acc"], strict=True)
                 if drop_exceeds(c["orig_probe_acc"], p, max_drop)), None)


def _first_drift(c: dict) -> int | None:
    """First step at which the drift guard would fire: PATIENCE checks above delta_M."""
    dm, run = c[ARM]["delta_m"], 0
    for st, d in zip(c["steps"], c["ref_drift"], strict=True):
        run = run + 1 if d > dm else 0
        if run >= PATIENCE:
            return st
    return None


def _cell_rows(rows: dict[str, list[dict]], cell: str) -> list[dict]:
    """One record per seed of a cell, joining the 4x run with #28's run of the same seed."""
    arms = {(r["seed"], r["arm"]): r for r in rows[f"x0016_{cell}_arms"]}
    curves = {c["seed"]: c for c in rows[f"x0016_{cell}_curves"]}
    e2_arms = {(r["seed"], r["arm"]): r for r in rows.get(f"e2_{cell}_arms", [])
               if r["method"] == METHOD}
    e2_curves = {c["seed"]: c for c in rows.get(f"e2_{cell}_curves", [])
                 if c["method"] == METHOD}
    floors = {r["seed"]: r.get("w1log_forget_noise_floor")
              for r in rows.get(f"e2_{cell}", []) if r.get("method") == METHOD}
    out = []
    for seed, c in sorted(curves.items()):
        mrs, oracle, fixed = arms[(seed, ARM)], arms[(seed, "oracle")], arms[(seed, "fixed")]
        same, n = _same_start(c, e2_curves.get(seed))
        variant, tail = c[ARM], c[TAIL]
        g = np.asarray(variant["g"], dtype=float)
        g_tail = np.asarray(tail["g"], dtype=float)
        k = c["steps"].index(oracle["step"])
        t_arm = arms.get((seed, TAIL), {})
        out.append({
            "cell": cell, "seed": seed, "reproduces": same, "n_checked": n,
            "mrs_step": mrs["step"], "decided": c["steps"][mrs["decided_at"]],
            "reason": mrs["reason"], "probe_orig": c["orig_probe_acc"],
            "probe_min": float(min(c["probe_acc"])), "probe_end": c["probe_acc"][-1],
            "oracle_step": oracle["step"], "oracle2_step": e2_arms.get((seed, "oracle"), {}).get("step"),
            "fixed": fixed["w1_log1p"], "oracle": oracle["w1_log1p"], "mrs": mrs["w1_log1p"],
            "oracle2": e2_arms.get((seed, "oracle"), {}).get("w1_log1p"),
            "floor": floors.get(seed),
            "cost_fixed": fixed["cost_fraction"], "cost_oracle": oracle["cost_fraction"],
            "cost_mrs": mrs["cost_fraction"],
            "g_eps_oracle": float(g[k] / variant["epsilon"]),
            "g_eps_min": float(np.min(g) / variant["epsilon"]),
            "in_band": bool(np.any(np.abs(g) <= variant["epsilon"])),
            "n_in_band": int(np.sum(np.abs(g) <= variant["epsilon"])),
            "g_positive": bool(np.all(g > 0)),
            "tail_in_band": int(np.sum(np.abs(g_tail) <= tail["epsilon"])),
            "tail_reason": t_arm.get("reason"), "tail_step": t_arm.get("step"),
            "tail_mrs": t_arm.get("w1_log1p"),
            "utility_at": _first_utility(c), "drift_at": _first_drift(c),
            "probe": dict(zip(c["steps"], c["probe_acc"], strict=True)),
            "n_checks": len(c["steps"]),
            "cap": c["steps"][-1],
        })
    return out


def _f(x, fmt: str) -> str:
    return "–" if x is None else fmt.format(x)


def report(rows: dict[str, list[dict]]) -> str:
    cells = sorted({s.removeprefix("x0016_").removesuffix("_arms")
                    for s in rows if s.startswith("x0016_") and s.endswith("_arms")})
    t = [r for cell in cells for r in _cell_rows(rows, cell)]
    md = ["# 0016 (exploratory, post hoc): NegGrad+ at 5% and 10% with a 4x cap", "",
          "Decision 0016, timing laptop. The same originals, retrained models, forget sets, "
          "settings, band and drift guard (delta_M 0.05145) as the E2 runs of #28; the cap is "
          "1,200 steps instead of 600. MRS is the primary variant (class x difficulty, AUC) "
          "with the 1-point utility guard, which fires on a drop of *more than* 1 point "
          "(0020). **Exploratory and outside the pre-registered verdict:** criterion 7.5 on "
          "the unseen conditions stays NOT MET, and nothing here enters it, H7a-H7d or any "
          "confirmatory table. No threshold and no verdict. Distances are point values: these "
          "runs store no per-example losses, so no example-bootstrap interval is possible "
          "from the store.", "",
          f"**Reproduction check.** The first checks reproduce #28's runs bit for bit in "
          f"{sum(r['reproduces'] for r in t)} of {len(t)} runs: at each of the first "
          f"{max(r['n_checked'] for r in t)} checks, W1, W1 of log(1 + loss), reference drift "
          "and probe accuracy, and g, tau and epsilon of all four indicator variants.", "",
          "## Where MRS stops, and why", "",
          "| Cell | Seed | MRS model (step) | Decided at | Why | Utility guard first fires | "
          "Drift guard first fires | Oracle step, 2x -> 4x cap | g / epsilon at the 4x oracle |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    md += [f"| {r['cell']} | {r['seed']} | {r['mrs_step']} | {r['decided']} | {r['reason']} | "
           f"{_f(r['utility_at'], '{}')} | {_f(r['drift_at'], '{}')} | "
           f"{_f(r['oracle2_step'], '{}')} -> {r['oracle_step']} | {r['g_eps_oracle']:+.1f} |"
           for r in t]
    shown = [st for st in range(100, max(r["cap"] for r in t) + 1, 100)]
    md += ["", "## Retained-probe accuracy along the run", "",
           "Accuracy on the fixed 1,000-example retained probe; the utility guard fires below "
           "the original's minus 0.010.", "",
           "| Cell | Seed | Original | " + " | ".join(str(st) for st in shown) + " |",
           "|" + " --- |" * (3 + len(shown))]
    md += [f"| {r['cell']} | {r['seed']} | {r['probe_orig']:.3f} | "
           + " | ".join(_f(r["probe"].get(st), "{:.3f}") for st in shown) + " |" for r in t]
    md += ["", "## Distance to retraining and compute", "",
           "W1 of log(1 + loss) on the forget set to the retrained model (decision 0010), and "
           "in units of the seed's noise floor (one retrain pair per seed, so the multiples "
           "are noisy); compute in passes as a share of a retrain.", "",
           "| Cell | Seed | Floor | Fixed (300) | Oracle, 2x cap | Oracle, 4x cap | MRS | Cost: "
           "fixed / 4x oracle / MRS |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in t:
        fl = r["floor"]

        def d(x, fl=fl):
            return "–" if x is None else (f"{x:.3f} ({x / fl:.1f})" if fl else f"{x:.3f}")

        md.append(f"| {r['cell']} | {r['seed']} | {_f(fl, '{:.4f}')} | {d(r['fixed'])} | "
                  f"{d(r['oracle2'])} | {d(r['oracle'])} | {d(r['mrs'])} | "
                  f"{r['cost_fixed']:.1%} / {r['cost_oracle']:.1%} / {r['cost_mrs']:.1%} |")
    reasons: dict[str, int] = {}
    for r in t:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    moved = sum(r["oracle_step"] > 600 for r in t)
    at_cap = sum(r["oracle_step"] == r["cap"] for r in t)
    before = sum(r["oracle_step"] == r["cap"] - 50 for r in t)
    tail_band = [r for r in t if r["tail_reason"] == "in band"]
    md += ["", "## Over the 12 runs", "",
           "- MRS stop reasons: " + ", ".join(f"{k} x{v}" for k, v in sorted(reasons.items())),
           f"- Oracle checkpoint past 600 steps in {moved} of {len(t)} runs: at the 4x cap in "
           f"{at_cap}, one check before it in {before}.",
           f"- Means: fixed {np.mean([r['fixed'] for r in t]):.3f}, 2x oracle "
           f"{np.mean([r['oracle2'] for r in t if r['oracle2'] is not None]):.3f}, 4x oracle "
           f"{np.mean([r['oracle'] for r in t]):.3f}, MRS {np.mean([r['mrs'] for r in t]):.3f}; "
           f"compute: fixed {np.mean([r['cost_fixed'] for r in t]):.1%}, 4x oracle "
           f"{np.mean([r['cost_oracle'] for r in t]):.1%} "
           f"[{min(r['cost_oracle'] for r in t):.1%}, {max(r['cost_oracle'] for r in t):.1%}], "
           f"MRS {np.mean([r['cost_mrs'] for r in t]):.1%} of a retrain.",
           f"- The primary variant's |g| is within the band at {sum(r['n_in_band'] for r in t)} "
           f"of {sum(r['n_checks'] for r in t)} checks, g > 0 throughout in "
           f"{sum(r['g_positive'] for r in t)} of {len(t)} runs; lowest g / epsilon "
           f"{min(r['g_eps_min'] for r in t):+.2f}.",
           f"- The declared tail variant (class x difficulty, 0012) is within its band at "
           f"{sum(r['tail_in_band'] for r in t)} checks and stops in band in {len(tail_band)} "
           "runs" + (": " + "; ".join(
               f"{r['cell']} seed {r['seed']} at {r['tail_step']}"
               + (f" ({r['tail_mrs'] / r['floor']:.1f} floors)" if r["floor"] else "")
               for r in tail_band) if tail_band else "") + ".",
           f"- Utility guard (1 point): first fires in "
           f"{sum(r['utility_at'] is not None for r in t)} of {len(t)} runs; drift guard "
           f"(delta_M, {PATIENCE} checks): in {sum(r['drift_at'] is not None for r in t)}.", ""]
    return "\n".join(md)
