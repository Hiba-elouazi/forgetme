"""Re-score a dev tuning grid under a new primary metric (0010, point 4). Owner: Nourhane (N4).

    python -m forgetme.evaluation.rescore_tuning configs/dev.yaml --frozen configs/e1_mvp.yaml

Tuning rows keep the per-example forget losses of every checkpoint (decision 0006), so a
metric adopted later is applied to the whole grid without training anything. For each
method this reports the winner under the old and the new metric, chosen with the rule of
`forgetme.tune.select` (smallest distance, at most 1 point of retained-probe accuracy
lost), and how far apart the two winners are under each metric, as a paired 95% bootstrap
over the forget examples. The question it answers is whether re-selecting would pick a
measurably better setting, not only a different one. With --frozen, the settings and budgets
an experiment config froze are scored the same way. Dev condition only: the retrained dev
model is the reference, as in tuning; H_eval and the test set are never read.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from forgetme.calibrate.controller import drop_exceeds  # one rule for "more than 1 point" (0020)
from forgetme.config import ExperimentConfig, load_config
from forgetme.data.datasets import normalization_stats, to_dataset
from forgetme.evaluation.cost import environment
from forgetme.evaluation.similarity import PRIMARY, paired_excess
from forgetme.evaluation.utility import per_example_loss
from forgetme.models import build_model
from forgetme.models.cache import ModelCache
from forgetme.runner import _spec, load_data, make_forget_ids
from forgetme.tune import MAX_RETAIN_DROP, expand, select, tuning_run_id

GRID_CONSTANTS = ("epochs", "steps", "check_every", "seeds")  # not part of a "setting"
Gap = tuple[float, float, float]  # point, 2.5%, 97.5%


def setting(params: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in params.items() if k not in GRID_CONSTANTS}


def frozen_points(cfg: ExperimentConfig) -> dict[str, tuple[dict[str, Any], int]]:
    """Method -> (frozen setting, budget in steps), from an experiment config's methods."""
    return {m.name: (setting(m.params), int(m.params["steps"]))
            for m in cfg.methods if "steps" in m.params}


def compare(rows: list[dict[str, Any]], reference: np.ndarray, orig_probe_acc: float,
            old: str = "w1", new: str = "w1_log1p",
            frozen: dict[str, tuple[dict[str, Any], int]] | None = None,
            n_boot: int = 1000, seed: int = 0) -> dict[str, dict[str, Any]]:
    """Per method: the winners under `old` and `new`, and the gaps between them."""
    ref = np.asarray(reference)
    rows = [{**r, **{m: PRIMARY[m](np.asarray(r["forget_losses"]), ref) for m in (old, new)}}
            for r in rows]

    def gap(metric: str, worse: dict, better: dict) -> Gap:
        return paired_excess(PRIMARY[metric], np.asarray(worse["forget_losses"]),
                             np.asarray(better["forget_losses"]), ref, n_boot, seed)

    out: dict[str, dict[str, Any]] = {}
    for method in dict.fromkeys(r["method"] for r in rows):
        rs = [r for r in rows if r["method"] == method]
        a, b = select(rs, orig_probe_acc, old), select(rs, orig_probe_acc, new)
        if a is None or b is None:
            out[method] = {"old_winner": a, "new_winner": b, "n_feasible_settings": 0}
            continue
        best_by_setting: dict[str, float] = {}
        for r in rs:
            if not drop_exceeds(orig_probe_acc, r["probe_acc"], MAX_RETAIN_DROP):
                key = json.dumps(setting(r["params"]), sort_keys=True)
                best_by_setting[key] = min(best_by_setting.get(key, np.inf), r[new])
        ranked = sorted(best_by_setting, key=best_by_setting.__getitem__)
        res = {"old_winner": a, "new_winner": b, "n_feasible_settings": len(ranked),
               "same_setting": setting(a["params"]) == setting(b["params"]),
               "old_setting_rank_under_new":
                   ranked.index(json.dumps(setting(a["params"]), sort_keys=True)) + 1,
               "new_gap": gap(new, a, b), "old_gap": gap(old, b, a)}
        if frozen is not None and method in frozen:
            params, step = frozen[method]
            f = next((r for r in rs if r["step"] == step
                      and all(r["params"].get(k) == v for k, v in params.items())), None)
            res["frozen"] = f
            if f is not None:
                res["frozen_feasible"] = not drop_exceeds(orig_probe_acc, f["probe_acc"],
                                                         MAX_RETAIN_DROP)
                res["frozen_new_gap"], res["frozen_old_gap"] = gap(new, f, b), gap(old, f, a)
        out[method] = res
    return out


def _fmt_gap(g: Gap) -> str:
    return f"{g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}]"


def _fmt_point(r: dict[str, Any], old: str, new: str) -> str:
    return (f"{json.dumps(setting(r['params']))} @ {r['step']}: {old} {r[old]:.4f}, "
            f"{new} {r[new]:.4f}, forget acc {r['forget_acc']:.3f}, probe {r['probe_acc']:.4f}")


def report(result: dict[str, dict[str, Any]], scale: dict[str, dict[str, float]],
           meta: dict[str, Any], old: str, new: str) -> str:
    lines = [f"# Dev tuning re-scored: {old} vs {new}", "",
             f"{meta['n_rows']} checkpoints from `{meta['rows']}`; machine: "
             f"{meta['env']['processor']}, {meta['env']['system']}, {meta['env']['threads']} "
             f"threads. Selection: smallest distance with retained-probe accuracy at least "
             f"{meta['orig_probe_acc'] - MAX_RETAIN_DROP:.4f} (original "
             f"{meta['orig_probe_acc']:.4f} minus {MAX_RETAIN_DROP:.0%}).", "",
             "Scale, forget-set distance to the retrained dev model:", "",
             f"| Model | {old} | {new} |", "| --- | --- | --- |"]
    lines += [f"| {name} | {v[old]:.4f} | {v[new]:.4f} |" for name, v in scale.items()]
    lines += ["", "Gaps are paired 95% bootstrap intervals over the forget examples. An "
              "interval containing 0 means the metric cannot tell the two checkpoints apart.",
              "", f"| Method | Feasible settings | Winner by {old} | Winner by {new} | Same "
              f"setting | Rank of the {old} winner's setting under {new} | {new}: {old} winner "
              f"minus {new} winner | {old}: {new} winner minus {old} winner |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for method, r in result.items():
        if not r["n_feasible_settings"]:
            lines.append(f"| {method} | 0 | none | none | | | | |")
            continue
        lines.append(f"| {method} | {r['n_feasible_settings']} | "
                     f"{_fmt_point(r['old_winner'], old, new)} | "
                     f"{_fmt_point(r['new_winner'], old, new)} | "
                     f"{'yes' if r['same_setting'] else 'no'} | {r['old_setting_rank_under_new']}"
                     f" | {_fmt_gap(r['new_gap'])} | {_fmt_gap(r['old_gap'])} |")
    if any("frozen" in r for r in result.values()):
        lines += ["", f"Frozen settings and budgets (experiment `{meta['frozen_config']}`):", "",
                  f"| Method | Frozen point | Feasible here | {new}: frozen minus {new} winner "
                  f"| {old}: frozen minus {old} winner |", "| --- | --- | --- | --- | --- |"]
        for method, r in result.items():
            f = r.get("frozen")
            if "frozen" not in r:
                continue
            if f is None:
                lines.append(f"| {method} | not in the grid | | | |")
                continue
            lines.append(f"| {method} | {_fmt_point(f, old, new)} | "
                         f"{'yes' if r['frozen_feasible'] else 'no'} | "
                         f"{_fmt_gap(r['frozen_new_gap'])} | {_fmt_gap(r['frozen_old_gap'])} |")
    return "\n".join(lines) + "\n"


def run(cfg: ExperimentConfig, frozen_cfg: ExperimentConfig | None = None, old: str = "w1",
        new: str = "w1_log1p", n_boot: int = 1000) -> Path:
    """Re-score `forgetme.tune`'s rows for `cfg` from its cached models; no training."""
    for m in (old, new):
        if m not in PRIMARY:
            raise ValueError(f"metric must be one of {sorted(PRIMARY)}")
    rows_path = Path(cfg.results_dir) / f"{cfg.experiment}.jsonl"
    summary = Path(cfg.results_dir) / "summary" / f"{cfg.experiment}.csv"
    if not rows_path.exists() or not summary.exists():
        raise FileNotFoundError(f"run `python -m forgetme.tune` on this config first ({rows_path})")
    with summary.open(encoding="utf-8") as fh:  # tune's baseline, measured on the same machine
        orig_probe = float(next(csv.DictReader(fh))["original_probe_acc"])
    raw, splits = load_data(cfg)
    mean, std = normalization_stats(raw.x_train[splits.h_cal])  # H_cal only
    cache = ModelCache(Path(cfg.artifacts_dir) / "models")
    seed = cfg.seeds[0]
    forget_ids = make_forget_ids(cfg, raw, splits, seed)
    forget = to_dataset(raw.x_train, raw.y_train, forget_ids, mean, std)

    def losses(name: str, with_forget: bool) -> np.ndarray:
        key = cache.key(_spec(cfg, splits, name, seed, forget_ids) if with_forget
                        else _spec(cfg, splits, name, seed))
        if not cache.has(key):
            raise FileNotFoundError(f"{name} is not cached: run `python -m forgetme.tune` first")
        model, _ = cache.load(key, build_model(cfg.model.arch))
        return per_example_loss(model, forget).numpy()

    ref = losses("retrain-oracle", True)
    scale = {name: {m: PRIMARY[m](loss, ref) for m in (old, new)}
             for name, loss in (("original (untouched)", losses("original", False)),
                                ("second retrain (noise floor)",
                                 losses("retrain-noise-floor", True)))}
    # only the config's current grid: the file also keeps rows of superseded method versions
    current = {tuning_run_id(cfg, m.name, p, seed, forget_ids)
               for m in cfg.methods for p in expand(m.params)}
    rows = [r for r in (json.loads(line) for line in
                        rows_path.read_text(encoding="utf-8").splitlines() if line)
            if r["run_id"] in current]
    frozen = frozen_points(frozen_cfg) if frozen_cfg is not None else None
    result = compare(rows, ref, orig_probe, old, new, frozen, n_boot)
    meta = {"rows": rows_path.as_posix(), "n_rows": len(rows), "orig_probe_acc": orig_probe,
            "env": environment(), "frozen_config": frozen_cfg.experiment if frozen_cfg else ""}
    out = summary.parent / f"{cfg.experiment}_rescore_{new}.md"
    out.write_text(report(result, scale, meta, old, new), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("config", help="the tuning config (dev condition)")
    p.add_argument("--frozen", help="an experiment config whose methods hold the frozen budgets")
    p.add_argument("--old", default="w1")
    p.add_argument("--new", default="w1_log1p")
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args(argv)
    frozen = load_config(args.frozen) if args.frozen else None
    out = run(load_config(args.config), frozen, args.old, args.new, args.n_boot)
    print(out.read_text(encoding="utf-8"))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
