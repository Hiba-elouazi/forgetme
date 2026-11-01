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

ARM = "mrs_classdiff_auc"  # the primary variant (0007), 1-point utility guard
METHOD = "neggrad_plus"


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
        old = e2_curves.get(seed)
        n = len(old["steps"]) if old else 0
        same = (bool(old) and c["steps"][:n] == old["steps"] and
                bool(np.array_equal(np.asarray(c["w1_log1p"][:n]), np.asarray(old["w1_log1p"]))))
        variant = c[ARM]
        g = np.asarray(variant["g"], dtype=float)
        k = c["steps"].index(oracle["step"])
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
          "Decision 0016, timing laptop, 1 Nov. The same originals, retrained models, forget "
          "sets, settings, band and drift guard (delta_M 0.05145) as the E2 runs of #28; the "
          "cap is 1,200 steps instead of 600. MRS is the primary variant (class x difficulty, "
          "AUC) with the 1-point utility guard. **Outside the pre-registered verdict:** "
          "criterion 7.5 on the unseen conditions stays NOT MET (#28), and nothing here "
          "enters it, H7a-H7d or any confirmatory table.", "",
          f"**Reproduction check.** The first checks reproduce #28's runs bit for bit in "
          f"{sum(r['reproduces'] for r in t)} of {len(t)} runs (W1 of log(1 + loss) at each "
          f"of the first {max(r['n_checked'] for r in t)} checks).", "",
          "## Where MRS stops, and why", "",
          "| Cell | Seed | MRS model (step) | Decided at | Why | Probe: original, lowest, at 1,200 "
          "| Oracle step, 2x -> 4x cap | g / epsilon at the 4x oracle |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    md += [f"| {r['cell']} | {r['seed']} | {r['mrs_step']} | {r['decided']} | {r['reason']} | "
           f"{r['probe_orig']:.3f}, {r['probe_min']:.3f}, {r['probe_end']:.3f} | "
           f"{_f(r['oracle2_step'], '{}')} -> {r['oracle_step']} | {r['g_eps_oracle']:+.1f} |"
           for r in t]
    md += ["", "## Distance to retraining and compute", "",
           "W1 of log(1 + loss) on the forget set to the retrained model (decision 0010), and "
           "in units of the seed's noise floor; compute in passes as a share of a retrain.", "",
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
    at_cap = sum(r["oracle_step"] >= r["cap"] - 50 for r in t)
    md += ["", "## Over the 12 runs", "",
           "- MRS stop reasons: " + ", ".join(f"{k} x{v}" for k, v in sorted(reasons.items())),
           f"- Oracle checkpoint past 600 steps in {moved} of {len(t)} runs; within one check of "
           f"the 4x cap in {at_cap}.",
           f"- Means: fixed {np.mean([r['fixed'] for r in t]):.3f}, 2x oracle "
           f"{np.mean([r['oracle2'] for r in t if r['oracle2'] is not None]):.3f}, 4x oracle "
           f"{np.mean([r['oracle'] for r in t]):.3f}, MRS {np.mean([r['mrs'] for r in t]):.3f}; "
           f"compute: fixed {np.mean([r['cost_fixed'] for r in t]):.1%}, 4x oracle "
           f"{np.mean([r['cost_oracle'] for r in t]):.1%}, MRS "
           f"{np.mean([r['cost_mrs'] for r in t]):.1%} of a retrain.",
           f"- |g| enters the band (|g| <= epsilon) at some check in "
           f"{sum(r['in_band'] for r in t)} of {len(t)} runs; lowest g / epsilon "
           f"{min(r['g_eps_min'] for r in t):+.1f}.", ""]
    return "\n".join(md)
