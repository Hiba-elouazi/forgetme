"""H7a, calibration of the MRS indicator on the E1/E2 conditions. Owner: Nourhane (N8).

    python -m forgetme.calibrate.h7a configs/e1_mvp.yaml configs/e2/random_05.yaml ...

Protocol section 7, H7a: "the indicator accepts the retrained model in at least 90% of
draws and rejects the original model; report rejection power as a function of forget-set
size." For every condition and seed this scores, with every MRS variant, the cached
original model and two independently retrained ones (the oracle and the noise-floor
retrain that the runner trains for every seed), exactly as E5 scores a checkpoint:
float64 losses on the forget set and H_cal, the condition's strata.

The band is the frozen rule's, read from the condition's E5 curves (decision 0008):
epsilon = max(tau at the run's first check, |g of the retrained dev model|), one per method
run. The verdict is signed, as MRS reads it: `accepted` (|g| <= every run's band),
`rejected` (g above every band: the forget set still looks like training data), `overshoot`
(g below minus every band: MRS would rewind, not reject), or `mixed` (depends on which
method's band). E1's random 1% condition takes its bands from E5 at random 1%, which runs
on the same forget sets and models.

Power by forget-set size (protocol: "as a function of forget-set size"): random subsets of
each forget set (n = 50, 100, 250 by default), scored on the same models. E5 has no run at
those sizes, so their band is max(tau of the subset on the scored model, |g of the
retrained dev model|): a declared approximation of the rule.

Evaluation only: nothing is trained. A model, a band or a set of difficulty scores that is
not cached is listed as missing, and the rows that need it are skipped; an atypical
condition is skipped before its forget set is drawn, since drawing it would train the
difficulty models. Only the forget set and H_cal are read, as for every stopping decision.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from forgetme.calibrate.indicator import make_strata, stratified_gap
from forgetme.config import ExperimentConfig, load_config
from forgetme.data.datasets import normalization_stats, to_dataset
from forgetme.data.difficulty import DifficultyScores
from forgetme.models import build_model
from forgetme.models.cache import ModelCache
from forgetme.reporting.mvp import keep_notes
from forgetme.runner import _spec, load_data, make_forget_ids
from forgetme.seeding import derive_seed
from forgetme.stopping import VARIANTS
from forgetme.stopping import _scores as e5_scores

ROLES = ("original", "retrain-oracle", "retrain-noise-floor")
Q = 0.9  # tail statistic's quantile, as in E5
SIZES = (50, 100, 250)
N_SUB = 10  # subsets per size, model and seed
# E1 has no E5 run of its own; E5 at random 1% has the same forget sets and strata. Its
# curves come from the cloud, but the band is set by tau, which for the AUC depends on
# the strata sizes, not on the model.
BANDS_FROM = {"e1_mvp": "e5_random"}
PRIMARY_VARIANT = "mrs_classdiff_auc"  # decision 0007


def verdict(g: float, eps: dict[str, float]) -> str:
    """The signed reading of a gap against every method run's band."""
    lo, hi = min(eps.values()), max(eps.values())
    if abs(g) <= lo:
        return "accepted"
    if g > hi:
        return "rejected"
    if g < -hi:
        return "overshoot"
    return "mixed"


def in_bands(g: float, eps: dict[str, float]) -> float:
    """g in units of the band (mean over the method runs' bands)."""
    return g / float(np.mean(list(eps.values())))


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact binomial interval for k successes in n, by bisection on the binomial tail."""
    def tail(p: float, at_least: int) -> float:
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(at_least, n + 1))

    def solve(f, target: float) -> float:
        a, b = 0.0, 1.0
        for _ in range(60):
            m = (a + b) / 2
            a, b = (m, b) if f(m) < target else (a, m)
        return (a + b) / 2

    alpha = (1 - level) / 2
    lo = 0.0 if k == 0 else solve(lambda p: tail(p, k), alpha)
    hi = 1.0 if k == n else solve(lambda p: tail(p, k + 1), 1 - alpha)
    return lo, hi


def _difficulty(cfg: ExperimentConfig, splits, seed: int, cache: ModelCache):
    """Cached cross-fitted difficulty scores (runner.difficulty_scores' path), or None."""
    path = Path(cfg.artifacts_dir) / "difficulty" / (
        cache.key(_spec(cfg, splits, "difficulty-scores", seed)) + ".npz")
    return DifficultyScores.from_npz(path) if path.exists() else None


def _strata(cfg, raw, splits, seed, f_ids, cache) -> dict[bool, tuple]:
    y_f, y_m = raw.y_train[f_ids], raw.y_train[splits.h_cal]
    out = {False: (make_strata(y_f), make_strata(y_m))}
    if cfg.dataset != "fashion_mnist":  # synthetic: class only, as in forgetme.stopping
        out[True] = out[False]
        return out
    scores = _difficulty(cfg, splits, seed, cache)
    if scores is not None:
        out[True] = (make_strata(y_f, scores.lookup(f_ids)),
                     make_strata(y_m, scores.lookup(splits.h_cal)))
    return out


def _load(cache: ModelCache, cfg, spec) -> Any | None:
    key = cache.key(spec)
    return cache.load(key, build_model(cfg.model.arch))[0] if cache.has(key) else None


def diverged(curve: dict) -> bool:
    """A run whose distances are not finite diverged (decision 0015)."""
    series = curve.get("w1_log1p", curve.get("w1", []))
    return not np.all(np.isfinite(np.asarray(series, dtype=float)))


def bands(experiment: str, curves: list[dict],
          keep_diverged: bool = False) -> tuple[str, dict[tuple[int, str], dict]]:
    """(source, {(seed, variant): {method: epsilon}}) from a condition's E5 curve rows.

    A diverged run (decision 0015, read from its `w1_log1p` series by `diverged`) has no
    band: its tau comes from the permutation null of a model with NaN weights (0 to
    1.1e-16), so its epsilon is only the dev term. Such runs (SCRUB at 5% and 10%) are left
    out (0019, point 2); `keep_diverged` gives the other version 0019 also reports.
    """
    source = BANDS_FROM.get(experiment, experiment)
    out: dict[tuple[int, str], dict[str, float]] = {}
    for c in curves:
        if c.get("experiment") != source or (diverged(c) and not keep_diverged):
            continue
        for name, _, _ in VARIANTS:
            if name in c:
                out.setdefault((int(c["seed"]), name), {})[c["method"]] = float(
                    c[name]["epsilon"])
    return source, out


def _dev_band_terms(cfg, raw, splits, cache, ds, reference) -> dict[str, float] | None:
    """|g| of the retrained dev model per variant, as E5's `calibrate` computes it."""
    if cfg.dataset != "fashion_mnist":
        return {name: 0.0 for name, _, _ in VARIANTS}  # as E5 off Fashion-MNIST
    dev = replace(cfg, forget=replace(cfg.forget, type="dev"))
    f_dev = make_forget_ids(dev, raw, splits, 0)
    oracle = _load(cache, cfg, _spec(dev, splits, "retrain-oracle", 0, f_dev))
    strata = _strata(dev, raw, splits, 0, f_dev, cache)
    if oracle is None or True not in strata:
        return None
    fl, rl = e5_scores(oracle, ds(f_dev))[0], e5_scores(oracle, reference)[0]
    return {name: abs(stratified_gap(fl, rl, *strata[by_d], statistic, Q, 1000, seed=0)[0])
            for name, statistic, by_d in VARIANTS}


def measure(cfg: ExperimentConfig, curves: list[dict], n_perm: int = 1000,
            sizes: tuple[int, ...] = SIZES, n_sub: int = N_SUB
            ) -> tuple[list[dict], list[dict], list[str]]:
    """(one row per seed x model x variant, power rows on subsets, missing cache entries)."""
    source, band = bands(cfg.experiment, curves)
    if not band:
        return [], [], [f"{cfg.experiment}: E5 bands (no {source}_curves rows)"]
    raw, splits = load_data(cfg)
    mean, std = normalization_stats(raw.x_train[splits.h_cal])  # H_cal only
    cache = ModelCache(Path(cfg.artifacts_dir) / "models")

    def ds(ids):
        return to_dataset(raw.x_train, raw.y_train, ids, mean, std)

    reference = ds(splits.h_cal)
    rows: list[dict] = []
    power: list[dict] = []
    missing: list[str] = []
    dev: dict[str, dict[str, float] | None] = {}
    for seed in cfg.seeds:
        if cfg.forget.type == "atypical" and _difficulty(cfg, splits, seed, cache) is None:
            missing.append(f"{cfg.experiment} seed {seed}: difficulty scores")
            continue  # drawing the forget set would train the difficulty models
        f_ids = make_forget_ids(cfg, raw, splits, seed)
        strata = _strata(cfg, raw, splits, seed, f_ids, cache)
        if True not in strata:
            missing.append(f"{cfg.experiment} seed {seed}: difficulty scores")
        forget = ds(f_ids)
        loaded = {}
        for role in ROLES:
            spec = (_spec(cfg, splits, role, seed) if role == "original"
                    else _spec(cfg, splits, role, seed, f_ids))
            model = _load(cache, cfg, spec)
            if model is None:
                missing.append(f"{cfg.experiment} seed {seed}: {role}")
                continue
            loaded[role] = (e5_scores(model, forget)[0], e5_scores(model, reference)[0])
        for role, (fl, rl) in loaded.items():
            for name, statistic, by_difficulty in VARIANTS:
                eps = band.get((seed, name))
                if by_difficulty not in strata or not eps:
                    continue
                g = stratified_gap(fl, rl, *strata[by_difficulty], statistic, Q, 1, seed=0)[0]
                rows.append({"experiment": cfg.experiment, "n_forget": len(f_ids),
                             "seed": seed, "role": role, "variant": name, "g": g,
                             "epsilon": eps, "band_source": source,
                             "verdict": verdict(g, eps)})
        if loaded and sizes:
            if "g_dev" not in dev:  # once per config: every condition shares the dev band
                dev["g_dev"] = _dev_band_terms(cfg, raw, splits, cache, ds, reference)
                if dev["g_dev"] is None:
                    missing.append("dev band term (retrained dev model or its difficulty "
                                   "scores): no power rows")
            if dev["g_dev"] is not None:
                power += _power(cfg, seed, f_ids, strata, loaded, sizes, n_sub, n_perm,
                                dev["g_dev"])
    return rows, power, missing


def _power(cfg, seed, f_ids, strata, loaded, sizes, n_sub, n_perm,
           g_dev: dict[str, float]) -> list[dict]:
    """Subsets of the forget set at each size, scored on the same models (no training)."""
    out = []
    for n in (s for s in sizes if s < len(f_ids)):
        for j in range(n_sub):
            rng = np.random.default_rng(derive_seed("h7a-subset", cfg.experiment, seed, n, j))
            sub = np.sort(rng.choice(len(f_ids), n, replace=False))  # same draw for all models
            for role, (fl, rl) in loaded.items():
                for name, statistic, by_difficulty in VARIANTS:
                    if by_difficulty not in strata:
                        continue
                    s_f, s_m = strata[by_difficulty]
                    g, tau = stratified_gap(fl[sub], rl, np.asarray(s_f)[sub], s_m, statistic,
                                            Q, n_perm, seed=derive_seed("h7a-subset-tau",
                                                                        cfg.experiment, seed,
                                                                        n, j, name))
                    eps = max(tau, g_dev[name])
                    out.append({"experiment": cfg.experiment, "seed": seed, "role": role,
                                "variant": name, "n": n, "subset": j, "g": g, "tau": tau,
                                "epsilon": eps, "verdict": verdict(g, {"band": eps})})
    return out


def _count(sel: pd.DataFrame, what: str) -> str:
    k = int((sel.verdict == what).sum())
    return f"{k} of {len(sel)} ({k / len(sel):.0%})" if len(sel) else "–"


def _kept_line(kept: pd.DataFrame | None, variant: str) -> str:
    """The same counts with the diverged runs' bands included (0019 reports both)."""
    if kept is None or kept.empty:
        return ""
    k = kept[kept.variant == variant]
    rt, og = k[k.role != "original"], k[k.role == "original"]
    return (f"; with the diverged runs' bands included (0019): "
            f"{int((rt.verdict == 'accepted').sum())} of {len(rt)} accepted, "
            f"{int((og.verdict == 'rejected').sum())} of {len(og)} rejected")


def report(rows: list[dict], power: list[dict], curves: list[dict] | None = None) -> str:
    """Markdown: acceptance of retrained models, signed rejection of the original, the
    retrained draws not accepted, and power by forget-set size.

    With `curves`, every row's band is read again from them (`bands`), so a row stored
    before a fix to the band (diverged runs left out) is scored by the current rule.
    """
    kept = None  # the version with the diverged runs' bands included (0019, point 3)
    if curves is not None:
        cache = {e: bands(e, curves)[1] for e in {r["experiment"] for r in rows}}
        full = {e: bands(e, curves, keep_diverged=True)[1] for e in cache}
        kept = pd.DataFrame([{**r, "verdict": verdict(r["g"], full[r["experiment"]][key])}
                             for r in rows
                             if (key := (r["seed"], r["variant"])) in full[r["experiment"]]])
        rows = [{**r, "epsilon": cache[r["experiment"]][(r["seed"], r["variant"])]}
                for r in rows if (r["seed"], r["variant"]) in cache[r["experiment"]]]
    t = pd.DataFrame(rows)
    t["verdict"] = [verdict(g, e) for g, e in zip(t.g, t.epsilon, strict=True)]  # recomputed
    md = ["# H7a: does the indicator accept retrained models and reject the original?", "",
          "Each condition's cached models, scored as E5 scores a checkpoint (float64 losses "
          "on the forget set and H_cal, the condition's strata). The band is the frozen "
          "rule's, read from the condition's E5 curves: epsilon = max(tau at the run's "
          "first check, |g of the retrained dev model|), one per method run (0008). "
          "**Accepted:** |g| <= every run's band. **Rejected:** g above every band (the "
          "forget set still looks like training data). **Overshoot:** g below minus every "
          "band (MRS would rewind, not reject). A diverged run has no band (its tau comes "
          "from a model with NaN weights), so the 12 diverged SCRUB runs (0015) are left out "
          "of the bands. Retrained draws: the oracle and the "
          "noise-floor retrain of every seed. The two draws of a seed share its forget set "
          "and strata, so draws are not independent.", ""]
    variants = [v for v, _, _ in VARIANTS if v in set(t.variant)]
    for variant in variants:
        tv = t[t.variant == variant]
        md += [f"## {variant}", "",
               "| Condition | Forget examples | Retrained accepted | Original rejected (g > "
               "epsilon) | Original overshoot (g < -epsilon) |", "| --- | --- | --- | --- | --- |"]
        for (exp, n), g in tv.groupby(["experiment", "n_forget"], sort=True):
            rt, og = g[g.role != "original"], g[g.role == "original"]
            md.append(f"| {exp} | {n} | {_count(rt, 'accepted')} | {_count(og, 'rejected')} | "
                      f"{int((og.verdict == 'overshoot').sum())} of {len(og)} |")
        rt, og = tv[tv.role != "original"], tv[tv.role == "original"]
        a = int((rt.verdict == "accepted").sum())
        ci = clopper_pearson(a, len(rt)) if len(rt) else (float("nan"),) * 2
        md += ["", f"All conditions: retrained accepted {a} of {len(rt)}"
               + (f" ({a / len(rt):.1%}; 95% Clopper-Pearson {ci[0]:.0%}-{ci[1]:.0%})"
                  if len(rt) else "")
               + f"; original rejected {int((og.verdict == 'rejected').sum())} of {len(og)}, "
               f"overshoot {int((og.verdict == 'overshoot').sum())} of {len(og)}"
               + _kept_line(kept, variant) + ".", ""]
        miss = rt[rt.verdict != "accepted"]
        if 0 < len(miss) <= 8:
            md += ["Retrained draws not accepted:", "",
                   "| Condition | Seed | Role | g | epsilon (method runs) | g / epsilon |",
                   "| --- | --- | --- | --- | --- | --- |"]
            md += [f"| {r.experiment} | {r.seed} | {r.role} | {r.g:+.4f} | "
                   f"{min(r.epsilon.values()):.4f}-{max(r.epsilon.values()):.4f} | "
                   f"{in_bands(r.g, r.epsilon):+.2f} |" for r in miss.itertuples()]
            md.append("")
        elif len(miss):
            ratio = [in_bands(r.g, r.epsilon) for r in miss.itertuples()]
            md += [f"{len(miss)} retrained draws not accepted; g / epsilon median "
                   f"{np.median(ratio):+.2f}, range {min(ratio):+.2f} to {max(ratio):+.2f}.", ""]
    if power:
        p = pd.DataFrame(power)
        md += ["## Power by forget-set size", "",
               f"Random subsets of each forget set ({p.subset.nunique()} per size, seed and "
               "model), scored on the same cached models. E5 has no run at these sizes, so "
               "the band is max(tau of the subset on the scored model, |g of the retrained "
               "dev model|): a declared approximation of the rule. The full-size rows are the "
               "tables above.", "",
               "| Variant | Condition | n | Originals rejected | Retrained accepted | "
               "Originals' g / epsilon, median |", "| --- | --- | --- | --- | --- | --- |"]

        def line(variant: str, cond: str, n: int, sel: pd.DataFrame) -> str:
            o, r = sel[sel.role == "original"], sel[sel.role != "original"]
            ratio = (o.g / o.epsilon).median() if len(o) else float("nan")
            return (f"| {variant} | {cond} | {n} | {_count(o, 'rejected')} | "
                    f"{_count(r, 'accepted')} | {ratio:+.2f} |")

        prim = p[p.variant == PRIMARY_VARIANT]
        for (exp, n), sel in prim.groupby(["experiment", "n"], sort=True):
            md.append(line(PRIMARY_VARIANT, exp, n, sel))
        for (variant, n), sel in p.groupby(["variant", "n"], sort=False):
            md.append(line(variant, "all conditions", n, sel))
        md.append("")
    return "\n".join(md)


def _curves(results: Path) -> list[dict]:
    """Every E5 curve row: the results store, then local *_curves.jsonl not yet collected."""
    from forgetme.reporting import store

    out, seen = [], set()
    for s in store.sources(results):
        if s.endswith("_curves"):
            out += store.read(results, s)
            seen.add(s)
    for path in sorted(results.glob("*_curves.jsonl")):
        if path.stem not in seen:
            out += [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("configs", nargs="+")
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--sizes", type=int, nargs="*", default=list(SIZES))
    p.add_argument("--n-sub", type=int, default=N_SUB)
    args = p.parse_args(argv)
    cfg = load_config(args.configs[0])
    results = Path(cfg.results_dir)
    curves = _curves(results)
    rows, power, missing = [], [], []
    for path in args.configs:
        cfg = load_config(path)
        r, pw, m = measure(cfg, curves, args.n_perm, tuple(args.sizes), args.n_sub)
        rows += r
        power += pw
        missing += m
        print(f"{cfg.experiment}: {len(r)} rows, {len(pw)} power rows"
              + (f", missing: {m}" if m else ""), flush=True)
    if not rows:
        raise SystemExit("Nothing cached to score: run the configs and E5 first.")
    for name, data in (("h7a", rows), ("h7a_power", power)):
        with (results / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, default=float) + "\n")
    summary = results / "summary" / "h7a_calibration.md"
    summary.parent.mkdir(parents=True, exist_ok=True)
    md = report(rows, power, curves) + ("\nMissing from the cache: " + "; ".join(missing) + "\n"
                                if missing else "")
    summary.write_text(keep_notes(summary, md), encoding="utf-8")  # Reading kept
    print(f"-> {results / 'h7a.jsonl'}\n-> {results / 'h7a_power.jsonl'}\n-> {summary}")


if __name__ == "__main__":
    main()
