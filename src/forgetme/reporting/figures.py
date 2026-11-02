"""Report figures built from the results store. Owner: Nourhane (N8).

Each figure is a pure function of stored rows, drawn only when its sources are in the
store, so `python -m forgetme.reporting.build` reproduces it from a fresh clone (byte for
byte on the same machine; fonts differ across systems). `build_all` is the one entry point
`build` calls.

* `fig_e2_floors.png`: distance to retraining in noise floors, per E2 cell, one panel per
  method, the untouched original in grey on every panel (RQ2, RQ6). Built on the grid's own
  rules (`e2.per_seed`: each seed's floor, the cell's mean floor when a seed has none, and
  `mvp.diverged`), so it cannot drift from `e2_grid.md`.
* `fig_e4_intervals.png`: E4 LRT accuracy minus the retrain-vs-retrain reference on the
  forget set, with paired 95% intervals over examples (RQ4; `e4_intervals.md`).
* `fig_x0016.png`: decision 0016 (exploratory, post hoc), NegGrad+ to 4x its budget: the
  distance to retraining at every check in each seed's own noise floors, and where MRS
  stops (`x0016_exploratory.md`). No verdict, as 0016 has none.

Colours are the repo's (`mvp.SERIES`, `mvp.REFERENCE_GRAY`): a method keeps its colour in
every figure. SSD, which `mvp` does not draw, gets one more slot here. Light mode, for
print: 2px lines, markers of at least 8px with a surface ring, hairline grid.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from forgetme.reporting import e2 as e2_grid
from forgetme.reporting.mvp import GRID, INK, INK_2, REFERENCE_GRAY, SERIES, SURFACE

COLORS = {**SERIES, "ssd": "#8f5bd6"}  # SSD (0018): a fourth slot, apart from the three
METHODS = [("finetune", "Fine-tune"), ("neggrad_plus", "NegGrad+"),
           ("scrub", "SCRUB (max_epochs 1)"), ("ssd", "SSD (stretch, 0018)")]
E4_NAMES = {"original": "Original (no unlearning)", "finetune": "Fine-tune",
            "neggrad_plus": "NegGrad+", "scrub": "SCRUB (max_epochs 1)"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.linewidth": 1.0, "axes.labelcolor": INK_2,
        "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
        "legend.frameon": False, "svg.hashsalt": "forgetme", "path.simplify": False})
    return plt


def _save(fig, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", metadata={"Software": None})
    import matplotlib.pyplot as plt

    plt.close(fig)
    return out


def _finite(x) -> bool:
    return x is not None and bool(np.isfinite(x))


def _n_diverged(runs: list[dict]) -> int:
    """Runs whose distance is NaN, as `e2.per_seed` writes for `mvp.diverged` (0015). A run
    with no floor at all has `x_floor` None: not drawn, but not diverged either."""
    return sum(r["x_floor"] is not None and bool(np.isnan(r["x_floor"])) for r in runs)


def e2_floors(grid: dict[str, list[dict]], out: Path) -> Path | None:
    """`grid`: E2 sources (E1 as random 1%, `e2ssd_*` for SSD) -> deduplicated runner rows,
    as `build` passes them to `e2.report`. Distance to retraining over the seed's floor."""
    cells = e2_grid.cells(grid)  # the grid's own grouping: core rows plus SSD's own rows
    if not any(cell != ("random", 1) for cell in cells):
        return None  # E1 alone is not a grid
    data = {cell: e2_grid.per_seed(rows)[0] for cell, rows in cells.items()}
    methods = [(m, lab) for m, lab in METHODS if any(m in recs for recs in data.values())]
    if not methods:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, len(methods), figsize=(2.6 * len(methods), 2.9), sharey=True,
                             sharex=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(data))[::-1]
    for ax, (method, label) in zip(axes, methods, strict=True):
        for yi, recs in zip(y, data.values(), strict=True):
            orig = [r["x_floor"] for r in recs.get("original", []) if _finite(r["x_floor"])]
            runs = recs.get(method, [])
            vals = [r["x_floor"] for r in runs if _finite(r["x_floor"])]
            diverged = _n_diverged(runs)
            ax.scatter(orig, [yi + 0.12] * len(orig), s=28, facecolor="none",
                       edgecolor=REFERENCE_GRAY, linewidth=1.2, zorder=3)
            ax.scatter(vals, [yi - 0.12] * len(vals), s=36, color=COLORS[method],
                       edgecolor=SURFACE, linewidth=1.5, zorder=4)
            if diverged:
                ax.text(1.15, yi - 0.12, f"diverged ({diverged} of {len(runs)})",
                        va="center", fontsize=7.5, color=INK_2)
        ax.axvline(1.0, color=INK_2, linewidth=1.0, zorder=2)
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
        ax.minorticks_off()
        ax.set_title(label, fontsize=9, color=COLORS[method], loc="left")
        ax.set_yticks(y, [f"{kind} {pct}%" for kind, pct in data])
        ax.grid(axis="y", visible=False)
    fig.supxlabel("distance to retraining, in noise floors (log scale)", fontsize=9,
                  color=INK_2, y=-0.04)
    fig.subplots_adjust(wspace=0.12)
    axes[0].legend(handles=[
        plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="none",
                   markeredgecolor=REFERENCE_GRAY, markersize=6, label="Original (no unlearning)"),
        plt.Line2D([], [], marker="o", linestyle="", color=INK_2, markersize=6,
                   label="Method (panel colour), one dot per seed")],
        loc="upper center", bbox_to_anchor=(0.5 * len(methods), -0.3), ncol=2, fontsize=8)
    fig.suptitle("Distance to retraining in noise floors (W1 of log(1 + loss), forget set; "
                 "1 = as close as a second retrain)", x=0.01, y=1.04, ha="left", fontsize=9.5)
    return _save(fig, out)


def e4_intervals(table: pd.DataFrame, out: Path) -> Path | None:
    """`table`: `paired_vs_reference` rows (forget points only are drawn)."""
    t = table[table.points == "forget"]
    if t.empty:
        return None
    plt = _plt()
    kinds = list(dict.fromkeys(t.forget_set))
    fig, axes = plt.subplots(1, len(kinds), figsize=(3.6 * len(kinds), 2.4), sharex=True,
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, kind in zip(axes, kinds, strict=True):
        g = t[t.forget_set == kind].set_index("ensemble")
        ens = [e for e in E4_NAMES if e in g.index]
        y = np.arange(len(ens))[::-1]
        for yi, e in zip(y, ens, strict=True):
            r = g.loc[e]
            color = REFERENCE_GRAY if e == "original" else COLORS[e]
            ax.plot([r.lrt_lo, r.lrt_hi], [yi, yi], color=color, linewidth=2,
                    solid_capstyle="round", zorder=3)
            ax.scatter([r.lrt_diff], [yi], s=40, color=color, edgecolor=SURFACE, linewidth=1.5,
                       zorder=4)
            ax.text(r.lrt_diff, yi + 0.22, f"{r.lrt_diff:+.3f}", ha="center", fontsize=7.5,
                    color=INK_2)
        ax.axvline(0.0, color=INK_2, linewidth=1.0, zorder=2)
        ax.set_yticks(y, [E4_NAMES[e] for e in ens])
        ax.set_title(f"{kind} forget set", fontsize=9, loc="left")
        ax.set_ylim(y[-1] - 0.5, y[0] + 0.6)
        ax.grid(axis="y", visible=False)
    fig.supxlabel("LRT accuracy minus the retrain-vs-retrain reference (0 = indistinguishable); "
                  "95% bootstrap over examples, model sampling not covered",
                  fontsize=9, color=INK_2, y=-0.06)
    fig.subplots_adjust(wspace=0.08)
    fig.suptitle("E4, per-example LRT on the forget set (16 models per side, 8 vs 8 per "
                 "comparison)", x=0.01, y=1.04, ha="left", fontsize=9.5)
    return _save(fig, out)


SEED_STYLES = ("-", "--", ":")  # seeds 0, 1, 2: one line style each, the method's colour


def x0016_runs(rows: dict[str, list[dict]], out: Path) -> Path | None:
    """Decision 0016 (exploratory, post hoc): NegGrad+ to 4x its budget, the distance to
    retraining at every check in units of the seed's own noise floor, and where MRS stops.
    The stops are the stored arms, re-decided under 0020 (the store's `arms_replay` lists
    none for these runs). No verdict: 0016 has none."""
    from forgetme.reporting import x0016

    cells = [c for c in ("random_05", "random_10", "atypical_05", "atypical_10")
             if f"x0016_{c}_curves" in rows]
    if not cells:
        return None
    plt = _plt()
    color = COLORS[x0016.METHOD]
    fig, axes = plt.subplots(1, len(cells), figsize=(2.5 * len(cells), 2.8))
    axes = np.atleast_1d(axes)
    for ax, cell in zip(axes, cells, strict=True):
        recs = {r["seed"]: r for r in x0016.cell_rows(rows, cell)}
        for c in sorted(rows[f"x0016_{cell}_curves"], key=lambda c: c["seed"]):
            r = recs[c["seed"]]
            if not _finite(r["floor"]) or r["floor"] <= 0:
                continue
            y = np.asarray(c["w1_log1p"], dtype=float) / r["floor"]
            ax.plot(c["steps"], y, color=color, linewidth=1.6,
                    linestyle=SEED_STYLES[c["seed"] % 3], zorder=3)
            ax.scatter([r["mrs_step"]], [r["mrs"] / r["floor"]], s=46, marker="D", color=INK,
                       edgecolor=SURFACE, linewidth=1.2, zorder=5)
        ax.axhline(1.0, color=REFERENCE_GRAY, linewidth=1.0, zorder=2)
        for x, lab in ((300, "fixed"), (600, "2x cap")):
            ax.axvline(x, color=INK_2, linewidth=0.8, zorder=2)
            ax.text(x + 15, 0.98, lab, fontsize=7, color=INK_2, va="top",
                    transform=ax.get_xaxis_transform())
        kind, pct = cell.split("_")
        ax.set_title(f"{kind} {int(pct)}%", fontsize=9, loc="left")
        ax.set_xlabel("NegGrad+ steps")
        ax.set_xticks([0, 300, 600, 900, 1200])
        ax.set_xlim(-20, 1260)
        ax.set_ylim(bottom=0)
    fig.subplots_adjust(wspace=0.32)
    axes[0].set_ylabel("distance to retraining,\nin the seed's noise floors")
    handles = [plt.Line2D([], [], color=color, linewidth=1.6, linestyle=st, label=f"seed {i}")
               for i, st in enumerate(SEED_STYLES)]
    handles += [plt.Line2D([], [], marker="D", linestyle="", color=INK, markersize=6,
                           label="where MRS stops (after 0020)"),
                plt.Line2D([], [], color=REFERENCE_GRAY, linewidth=1.0,
                           label="1 floor: a second retrain")]
    axes[0].legend(handles=handles, loc="upper center", ncol=5, fontsize=8,
                   bbox_to_anchor=(len(cells) / 2 + 0.2, -0.3))
    fig.suptitle("Decision 0016: NegGrad+ to 4x its budget, W1 of log(1 + loss) on the forget "
                 "set. Exploratory, post hoc, outside the 7.5 verdict", x=0.01, y=1.05,
                 ha="left", fontsize=9.5)
    return _save(fig, out)


def build_all(rows: dict[str, list[dict]], grid: dict[str, list[dict]],
              summary: Path) -> list[Path]:
    """Every report figure whose sources are stored; returns the files written.

    `rows`: every source in the store; `grid`: the E2 runner sources as `build` gives them
    to `e2.report` (deduplicated). The H7a power figure joins #31 with its sources.
    """
    out = [e2_floors(grid, summary / "fig_e2_floors.png")]
    if any(s.startswith("x0016_") and s.endswith("_curves") for s in rows):  # 0016
        out.append(x0016_runs(rows, summary / "fig_x0016.png"))
    if rows.get("e4_ensembles_examples"):
        from forgetme.evaluation.ensemble import paired_vs_reference

        out.append(e4_intervals(paired_vs_reference(pd.DataFrame(rows["e4_ensembles_examples"])),
                                summary / "fig_e4_intervals.png"))
    return [o for o in out if o is not None]
