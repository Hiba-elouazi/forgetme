"""E5: stopping arms read off one checkpointed run per method (section 7.5). Owner: Hiba (H6).

    python -m forgetme.stopping configs/e5_random.yaml
    python -m forgetme.stopping configs/e2/random_05.yaml   # a runner config works too

A runner config (E1, E2) is read in E5 form: each iterative method's `steps` is its
fixed (dev-tuned) budget, and its run goes to the cap, 2 x steps (decision 0008).
Configs written for E5 give `dev_budget` and the cap as `steps` explicitly. Output goes
to results/<experiment>_arms.jsonl, next to the runner's own results file.

Each method runs once to its hard cap (twice the dev-tuned budget, `steps`), with a
checkpoint every `monitor.check_every` steps. Every checkpoint is scored once, and the
per-example losses are stored as a trajectory, so every arm is a pure function of it:

* fixed:   the transferred fixed budget (`dev_budget`), RQ7's baseline;
* oracle:  the checkpoint with the smallest primary metric to the retrained model
           (`primary_metric`: W1 of log(1 + loss) under decision 0010, raw W1 by
           default), an upper bound that is unavailable in practice; `oracle_w1` is raw
           W1's own oracle, kept for the raw-W1 sensitivity analysis when they differ;
* scrub_r: SCRUB+R-style rewind after the full run, to the checkpoint whose forget error
           is closest to the final model's class-matched H_cal error;
* mrs_<match>_<statistic>: the section 7.3 rules (`controller.replay_detail`) on the
           indicator's gap, with class or class x difficulty strata and the AUC or tail
           statistic. The primary variant is class x difficulty with the AUC (0007); the
           other three are declared sensitivity analyses (0012);
* mrs_<match>_<statistic>_guard2: the same with a 2-point utility guard instead of 1
           (0012, sensitivity only: it separates what the indicator does from what the
           guard does).

Every arm row keeps raw W1, W1 of log(1 + loss) and KS next to `primary` (the configured
metric), and the gap closed under both the primary metric and raw W1 (0012).

Stopping decisions use only the forget set, H_cal and a retained probe; the retrained
model is used for the oracle arm and for scoring, never for a stopping decision. Each
arm is charged the passes up to the check where it decided, plus its monitor's forward
passes (1/3 each). The band follows section 7.3: epsilon = max(tau of the condition,
|g| of the retrained dev model), and the drift guard delta_M is set on the dev condition
(decision 0009, which amends 0008) and must hold for `patience` consecutive checks.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from forgetme.calibrate.arms import class_matched_error, fixed_budget, oracle_select, scrub_r_select
from forgetme.calibrate.controller import Check, Rules, replay_detail
from forgetme.calibrate.indicator import make_strata, stratified_gap
from forgetme.config import ExperimentConfig, MethodConfig, load_config, stable_hash
from forgetme.data.datasets import ArrayDataset, normalization_stats, to_dataset
from forgetme.evaluation.similarity import PRIMARY, ks_distance, wasserstein1, wasserstein1_log1p
from forgetme.evaluation.utility import logits
from forgetme.models import build_model
from forgetme.models.cache import ModelCache
from forgetme.models.train import init_and_train
from forgetme.runner import (
    ITERATIVE,
    _spec,
    _train_or_load,
    budget_for,
    difficulty_scores,
    load_data,
    log,
    make_forget_ids,
    unlearn,
)
from forgetme.seeding import derive_seed
from forgetme.unlearning.base import UnlearnRequest
from forgetme.unlearning.iterative import load_checkpoint
from forgetme.unlearning.retrain import Retrain

PROBE_SIZE = 1000  # retained probe of the utility guard (section 7.3, rule 6)
VARIANTS = [(f"mrs_{m}_{s}", s, m == "classdiff") for m in ("class", "classdiff")
            for s in ("auc", "tail")]
GUARDS = [("", 0.01), ("_guard2", 0.02)]  # utility guard: 1 point (primary), 2 (0012)


@dataclass
class Trajectory:
    """Per-example scores at every checkpoint of one run, plus the original model's."""

    steps: np.ndarray  # (C,)
    passes: np.ndarray  # (C,) cumulative example passes at each checkpoint
    forget_loss: np.ndarray  # (C, n_F)
    forget_correct: np.ndarray  # (C, n_F) bool
    ref_loss: np.ndarray  # (C, n_M) H_cal
    ref_correct: np.ndarray  # (C, n_M) bool
    probe_acc: np.ndarray  # (C,)
    orig_ref_loss: np.ndarray  # (n_M,)
    orig_probe_acc: float

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **{k: np.asarray(v) for k, v in vars(self).items()})
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Trajectory:
        with np.load(path) as z:
            d = {k: z[k] for k in z.files}
        d["orig_probe_acc"] = float(d["orig_probe_acc"])
        return cls(**d)


def _scores(model, data: ArrayDataset) -> tuple[np.ndarray, np.ndarray]:
    z = logits(model, data).double()
    loss = torch.nn.functional.cross_entropy(z, data.y, reduction="none").numpy()
    return loss, (z.argmax(1) == data.y).numpy()


def record(model_factory, checkpoints: list[Path], original, forget: ArrayDataset,
           reference: ArrayDataset, probe: ArrayDataset) -> Trajectory:
    """Score every checkpoint once on F, H_cal and the probe."""
    rows: dict[str, list] = {k: [] for k in ("steps", "passes", "fl", "fc", "rl", "rc", "pa")}
    for path in checkpoints:
        model = model_factory()
        blob = load_checkpoint(path, model)
        model.eval()
        fl, fc = _scores(model, forget)
        rl, rc = _scores(model, reference)
        for k, v in zip(("steps", "passes", "fl", "fc", "rl", "rc"),
                        (blob["step"], blob["passes"], fl, fc, rl, rc), strict=True):
            rows[k].append(v)
        rows["pa"].append(float(_scores(model, probe)[1].mean()))
    orig_rl, _ = _scores(original, reference)
    return Trajectory(np.array(rows["steps"]), np.array(rows["passes"], dtype=float),
                      np.stack(rows["fl"]), np.stack(rows["fc"]), np.stack(rows["rl"]),
                      np.stack(rows["rc"]), np.array(rows["pa"]), orig_rl,
                      float(_scores(original, probe)[1].mean()))


def checks(traj: Trajectory, s_f: np.ndarray, s_m: np.ndarray, statistic: str,
           n_perm: int = 1000) -> list[Check]:
    """The indicator's gap at every checkpoint (losses stored, so no forward pass)."""
    out = []
    for i in range(len(traj.steps)):
        g, tau = stratified_gap(traj.forget_loss[i], traj.ref_loss[i], s_f, s_m, statistic,
                                0.9, n_perm, seed=derive_seed("e5-tau", i))
        drift = float(traj.ref_loss[i].mean() - traj.orig_ref_loss.mean())
        out.append(Check(int(traj.steps[i]), g, tau, drift, float(traj.probe_acc[i])))
    return out


@dataclass
class Band:
    """Dev-condition calibration of one MRS variant (section 7.3, rules 2 and 5)."""

    g_dev_oracle: float
    delta_m: float


def arms(traj: Trajectory, oracle_forget_loss: np.ndarray, ref_labels: np.ndarray,
         forget_labels: np.ndarray, strata: dict[bool, tuple[np.ndarray, np.ndarray]],
         bands: dict[str, Band], dev_budget: int, patience: int,
         n_probe: int, curves: dict[str, Any] | None = None,
         metric: str = "w1") -> dict[str, dict[str, Any]]:
    """Every arm's chosen checkpoint, decision point and charged passes.

    If `curves` is given, it is filled with the per-check series the arms were read from
    (W1 to the retrained model, reference drift, probe accuracy, and g, tau, epsilon per
    MRS variant): the data behind the E5 figure and H7b.
    """
    n_checks = len(traj.steps)
    w1 = [wasserstein1(traj.forget_loss[i], oracle_forget_loss) for i in range(n_checks)]
    w1_log1p = [wasserstein1_log1p(traj.forget_loss[i], oracle_forget_loss)
                for i in range(n_checks)]
    primary = {"w1": w1, "w1_log1p": w1_log1p}.get(metric) or [
        PRIMARY[metric](traj.forget_loss[i], oracle_forget_loss) for i in range(n_checks)]
    if curves is not None:
        curves.update(steps=[int(x) for x in traj.steps], w1=w1, w1_log1p=w1_log1p,
                      primary_metric=metric,
                      ref_drift=[float(traj.ref_loss[i].mean() - traj.orig_ref_loss.mean())
                                 for i in range(n_checks)],
                      probe_acc=[float(x) for x in traj.probe_acc],
                      orig_probe_acc=traj.orig_probe_acc)
    forget_err = 1.0 - traj.forget_correct.mean(1)
    chosen: dict[str, dict[str, Any]] = {}
    i = fixed_budget(list(traj.steps), dev_budget)
    chosen["fixed"] = {"index": i, "decided_at": i, "reason": "budget",
                       "passes": traj.passes[i]}
    i = oracle_select(primary)
    chosen["oracle"] = {"index": i, "decided_at": i, "reason": "oracle",
                        "passes": traj.passes[i]}
    if metric != "w1":  # raw W1's own oracle, for the raw-W1 sensitivity analysis (0012)
        i = oracle_select(w1)
        chosen["oracle_w1"] = {"index": i, "decided_at": i, "reason": "oracle",
                               "passes": traj.passes[i]}
    ref_err = class_matched_error(1.0 - traj.ref_correct[-1], ref_labels, forget_labels)
    i = scrub_r_select(list(forget_err), ref_err)  # needs the full run, then rewinds
    chosen["scrub_r"] = {"index": i, "decided_at": n_checks - 1, "reason": "rewind",
                         "passes": traj.passes[-1] + (n_checks * len(forget_labels)
                                                      + len(ref_labels)) / 3.0}
    per_check = (len(forget_labels) + len(ref_labels) + n_probe) / 3.0
    for name, statistic, by_difficulty in VARIANTS:
        s_f, s_m = strata[by_difficulty]
        history = checks(traj, s_f, s_m, statistic)
        eps = max(history[0].tau, abs(bands[name].g_dev_oracle))
        if curves is not None:
            curves[name] = {"g": [c.g for c in history], "tau": [c.tau for c in history],
                            "epsilon": eps, "delta_m": bands[name].delta_m}
        for suffix, max_drop in GUARDS:
            rules = Rules(epsilon=eps, patience=patience, delta_m=bands[name].delta_m,
                          max_utility_drop=max_drop, original_probe_acc=traj.orig_probe_acc,
                          guard_patience=patience)
            end, decided, decision = replay_detail(history, rules)
            chosen[name + suffix] = {
                "index": end, "decided_at": decided, "reason": decision.reason,
                "passes": traj.passes[decided] + (decided + 1) * per_check,
                "epsilon": eps, "g_at_stop": history[end].g}
    for arm in chosen.values():
        k = arm["index"]
        arm.update(step=int(traj.steps[k]), w1=w1[k], w1_log1p=w1_log1p[k],
                   primary=primary[k], primary_metric=metric,
                   ks=ks_distance(traj.forget_loss[k], oracle_forget_loss),
                   forget_acc=float(traj.forget_correct[k].mean()),
                   probe_acc=float(traj.probe_acc[k]))
    return chosen


def gap_closed(fixed: float, arm: float, oracle: float) -> float | None:
    """Share of the fixed-budget-to-oracle gap in a distance that an arm closes (H7c)."""
    return None if fixed - oracle <= 1e-12 else (fixed - arm) / (fixed - oracle)


def _strata(raw, splits, scores, forget_ids: np.ndarray) -> dict[bool, tuple]:
    y_f, y_m = raw.y_train[forget_ids], raw.y_train[splits.h_cal]
    return {False: (make_strata(y_f), make_strata(y_m)),
            True: (make_strata(y_f, scores.lookup(forget_ids)),
                   make_strata(y_m, scores.lookup(splits.h_cal)))}


def calibrate(cfg: ExperimentConfig, raw, splits, ds, cache: ModelCache,
              delta_m: float | None = None) -> dict[str, Band]:
    """Band and drift guard of every variant on the dev condition (seed 0's original).

    g_dev_oracle (rule 2): the gap the retrained dev model shows. delta_M (rule 5,
    decision 0009): the largest reference drift that legitimate unlearning shows on the
    dev condition, i.e. over every method's dev run up to the checkpoint closest to the
    retrained dev model (smallest W1). Dev data only; the oracle is allowed there (6.4).
    A given `delta_m` is used as is and the dev runs are skipped (decision 0016).
    """
    dev = replace(cfg, forget=replace(cfg.forget, type="dev"))
    f_ids = make_forget_ids(dev, raw, splits, 0)
    retain_ids = np.setdiff1d(splits.train, f_ids)
    forget, reference = ds(f_ids), ds(splits.h_cal)
    retain, probe = ds(retain_ids), _probe(ds, retain_ids, 0)
    original = _train_or_load(cache, _spec(dev, splits, "original", 0), cfg.model,
                              _trainer(cfg, ds(splits.train), 0))[0]
    oracle = _train_or_load(cache, _spec(dev, splits, "retrain-oracle", 0, f_ids), cfg.model,
                            _trainer(cfg, retain, Retrain(cfg.model).seed_for(0)))[0]
    fl, _ = _scores(oracle, forget)
    rl, _ = _scores(oracle, reference)
    fixed, delta_m = delta_m is not None, delta_m or 0.0
    for method, _ in [] if fixed else e5_methods(cfg):
        traj = trajectory(dev, splits, cache, method, 0, f_ids, original, forget, retain,
                          reference, probe)[0]
        best = oracle_select([wasserstein1(traj.forget_loss[i], fl)
                              for i in range(len(traj.steps))])
        drift = traj.ref_loss[: best + 1].mean(1) - traj.orig_ref_loss.mean()
        delta_m = max(delta_m, float(drift.max()))
        log(f"dev   {method.name:<12} best check {best} (step {traj.steps[best]}), "
            f"max drift up to it {drift.max():.4f}")
    strata = _strata(raw, splits, difficulty_scores(dev, raw, splits, 0), f_ids)
    bands = {}
    for name, statistic, by_difficulty in VARIANTS:
        s_f, s_m = strata[by_difficulty]
        g, _ = stratified_gap(fl, rl, s_f, s_m, statistic, 0.9, 1000, seed=0)
        bands[name] = Band(g_dev_oracle=g, delta_m=delta_m)
    return bands


def condition_strata(cfg: ExperimentConfig, raw, splits, seed: int,
                     f_ids: np.ndarray) -> dict[bool, tuple]:
    """{by difficulty: (forget strata, H_cal strata)}; class only on synthetic data."""
    if cfg.dataset == "fashion_mnist":
        return _strata(raw, splits, difficulty_scores(cfg, raw, splits, seed), f_ids)
    return {b: (make_strata(raw.y_train[f_ids]), make_strata(raw.y_train[splits.h_cal]))
            for b in (False, True)}


def _probe(ds, retain_ids: np.ndarray, seed: int) -> ArrayDataset:
    rng = np.random.default_rng(derive_seed("e5", "probe", seed))
    return ds(np.sort(rng.choice(retain_ids, min(PROBE_SIZE, len(retain_ids)), replace=False)))


def trajectory(cfg: ExperimentConfig, splits, cache: ModelCache, method, seed: int,
               f_ids: np.ndarray, original, forget, retain, reference,
               probe) -> tuple[Trajectory, dict, dict]:
    """Run `method` once to its cap and score every checkpoint, or load the stored run."""
    params = {k: v for k, v in method.params.items() if k != "dev_budget"}
    spec = {**_spec(cfg, splits, f"trajectory-{method.name}", seed, f_ids),
            "params": params, "check_every": budget_for(cfg, params, 1).check_every}
    key = cache.key(spec)
    path = Path(cfg.artifacts_dir) / "trajectories" / f"{key}.npz"
    if path.exists():
        log(f"load  trajectory {method.name} seed={seed}")
        return Trajectory.load(path), spec, params
    log(f"start trajectory {method.name} seed={seed} (to the cap, every check)")
    req = UnlearnRequest(original, forget, retain, budget_for(cfg, params, len(retain)), seed)
    res = unlearn(cfg, method.name, params, req,
                  Path(cfg.artifacts_dir) / "checkpoints" / f"trajectory-{key}")
    traj = record(lambda: build_model(cfg.model.arch), res.checkpoints, original, forget,
                  reference, probe)
    traj.save(path)
    return traj, spec, params


def _trainer(cfg: ExperimentConfig, data, seed: int):
    def fn():
        r = init_and_train(cfg.model.arch, data, cfg.model, seed, cfg.threads)
        return r.model, r.cost
    return fn


def e5_methods(cfg: ExperimentConfig) -> list[tuple[MethodConfig, int]]:
    """Iterative methods in E5 form: (method with `steps` = the cap, fixed budget)."""
    out = []
    for m in cfg.methods:
        if m.name not in ITERATIVE:
            continue  # original, retrain, noise floor: nothing to stop
        drop = ("seeds", "check_every") if cfg.monitor else ("seeds",)  # monitor sets K
        params = {k: v for k, v in m.params.items() if k not in drop}
        if "dev_budget" in params:
            budget = int(params.pop("dev_budget"))
        else:  # a runner config: `steps` is the fixed budget, the cap is twice it (0008)
            budget = int(params["steps"])
            params["steps"] = 2 * budget
        out.append((MethodConfig(m.name, params), budget))
    return out


def run(cfg: ExperimentConfig, delta_m: float | None = None) -> Path:
    """E5 arms for `cfg`. `delta_m` fixes the drift guard instead of recalibrating it on
    the dev condition: an exploratory run reuses the value its confirmatory run used (0016).
    """
    if cfg.primary_metric not in PRIMARY:  # checked before any model is loaded
        raise ValueError(f"primary_metric must be one of {sorted(PRIMARY)}")
    raw, splits = load_data(cfg)
    mean, std = normalization_stats(raw.x_train[splits.h_cal])
    cache = ModelCache(Path(cfg.artifacts_dir) / "models")

    def ds(ids):
        return to_dataset(raw.x_train, raw.y_train, ids, mean, std)

    bands = calibrate(cfg, raw, splits, ds, cache, delta_m) \
        if cfg.dataset == "fashion_mnist" else {
            name: Band(0.0, float("inf") if delta_m is None else delta_m)
            for name, _, _ in VARIANTS}
    log("bands " + json.dumps({k: round(v.g_dev_oracle, 4) for k, v in bands.items()})
        + f" delta_M {next(iter(bands.values())).delta_m:.4f}")
    patience = cfg.monitor.patience if cfg.monitor else 2
    out = Path(cfg.results_dir) / f"{cfg.experiment}_arms.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("", encoding="utf-8")  # arms are cheap to replay: always rewrite
    curves_out = out.with_name(f"{cfg.experiment}_curves.jsonl")
    curves_out.write_text("", encoding="utf-8")
    reference = ds(splits.h_cal)
    for seed in cfg.seeds:
        f_ids = make_forget_ids(cfg, raw, splits, seed)
        r_ids = np.setdiff1d(splits.train, f_ids)
        forget, retain = ds(f_ids), ds(r_ids)
        probe = _probe(ds, r_ids, seed)

        original, _ = _train_or_load(cache, _spec(cfg, splits, "original", seed), cfg.model,
                                     _trainer(cfg, ds(splits.train), seed))
        oracle, retrain_cost = _train_or_load(
            cache, _spec(cfg, splits, "retrain-oracle", seed, f_ids), cfg.model,
            _trainer(cfg, retain, Retrain(cfg.model).seed_for(seed)))
        oracle_fl, _ = _scores(oracle, forget)
        strata = condition_strata(cfg, raw, splits, seed, f_ids)
        for method, budget in e5_methods(cfg):
            traj, spec, params = trajectory(cfg, splits, cache, method, seed, f_ids, original,
                                            forget, retain, reference, probe)
            curves: dict[str, Any] = {}
            chosen = arms(traj, oracle_fl, raw.y_train[splits.h_cal], raw.y_train[f_ids],
                          strata, bands, budget, patience, len(probe), curves,
                          cfg.primary_metric)
            with curves_out.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"experiment": cfg.experiment, "seed": seed,
                                    "method": method.name, "n_forget": len(f_ids),
                                    "stops": {a: c["step"] for a, c in chosen.items()},
                                    **curves}, default=float) + "\n")
            fixed, best = chosen["fixed"]["primary"], chosen["oracle"]["primary"]
            # raw W1 gap, from raw W1's own oracle (declared sensitivity, 0012)
            fixed_w1, best_w1 = chosen["fixed"]["w1"], chosen.get("oracle_w1",
                                                                  chosen["oracle"])["w1"]
            with out.open("a", encoding="utf-8") as f:
                for arm, c in chosen.items():
                    row = {"experiment": cfg.experiment, "seed": seed, "method": method.name,
                           "params": params, "arm": arm, "n_forget": len(f_ids),
                           "cost_fraction": c["passes"] / retrain_cost.passes,
                           "gap_closed": gap_closed(fixed, c["primary"], best),
                           "gap_closed_w1": gap_closed(fixed_w1, c["w1"], best_w1),
                           "trajectory": stable_hash(spec), **c}
                    f.write(json.dumps(row, default=float) + "\n")
            log(f"done  {method.name:<12} seed={seed} {cfg.primary_metric}: fixed {fixed:.3f} "
                f"oracle {best:.3f} " + " ".join(
                    f"{a}={chosen[a]['primary']:.3f}@{chosen[a]['step']}"
                    for a in chosen if a.startswith("mrs") and not a.endswith("_guard2")))
    return out


def main(argv: list[str] | None = None) -> None:
    import sys

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("config")
    p.add_argument("--delta-m", type=float, default=None,
                   help="fix the drift guard (e.g. the confirmatory run's) instead of "
                        "recalibrating it on the dev condition (decision 0016)")
    args = p.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)
    print(f"arms -> {run(load_config(args.config), args.delta_m)}")


if __name__ == "__main__":
    main()
