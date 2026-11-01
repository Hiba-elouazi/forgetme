"""Report figures built from the results store. Owner: Nourhane (N8).

Each figure is a pure function of stored rows, drawn only when its sources are in the
store, so `python -m forgetme.reporting.build` reproduces it from a fresh clone (byte for
byte on the same machine; fonts differ across systems).

* `fig_e2_floors.png`: distance to retraining in noise floors, per E2 cell, one panel per
  method, the untouched original in grey on every panel (RQ2, RQ6).
* `fig_e4_intervals.png`: E4 LRT accuracy minus the retrain-vs-retrain reference on the
  forget set, with paired 95% intervals over examples (RQ4; `e4_intervals.md`).
* `fig_h7a_power.png`: share of originals the primary indicator rejects, and of retrained
  draws it accepts, by forget-set size (H7a; `h7a_calibration.md`).
* `fig_x0016.png`: NegGrad+ to 4x its budget (decision 0016, exploratory): distance at
  every check per seed, the fixed budget, the 2x cap, and where MRS stops.

Style follows the reference palette of the dataviz method (light mode, for print): the
first three categorical slots (which validate all-pairs), grey for references, 2px lines,
markers of at least 8px with a surface ring, hairline grid, legend for two or more series.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # categorical slots 1-3
REF_GRAY, SURFACE, INK, INK_2, GRID = "#8a8984", "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
METHODS = [("finetune", "Fine-tune"), ("neggrad_plus", "NegGrad+"),
           ("scrub", "SCRUB (max_epochs 1)"), ("ssd", "SSD (stretch, 0018)")]
CELLS = ["random_01", "random_05", "random_10", "atypical_01", "atypical_05", "atypical_10"]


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


def _cell_label(cell: str) -> str:
    kind, pct = cell.split("_")
    return f"{kind} {int(pct)}%"


def e2_floors(cells: dict[str, list[dict]], out: Path) -> Path | None:
    """`cells`: cell -> deduplicated runner rows (E1 as random_01). Distance / own floor."""
    def ratio(r):
        d, f = r.get("w1log_forget_vs_retrain"), r.get("w1log_forget_noise_floor")
        return d / f if d is not None and f and np.isfinite(d) else None

    present = [c for c in CELLS if c in cells]
    methods = [(m, lab) for m, lab in METHODS
               if any(r["method"] == m for c in present for r in cells[c])]
    if not present or not methods:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, len(methods), figsize=(2.6 * len(methods), 2.9), sharey=True,
                             sharex=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(present))[::-1]
    for ax, (method, label) in zip(axes, methods, strict=True):
        for yi, cell in zip(y, present, strict=True):
            orig = [ratio(r) for r in cells[cell] if r["method"] == "original"]
            vals = [ratio(r) for r in cells[cell] if r["method"] == method]
            orig = [v for v in orig if v is not None]
            diverged = sum(v is None for v in vals)
            vals = [v for v in vals if v is not None]
            ax.scatter(orig, [yi + 0.12] * len(orig), s=28, facecolor="none",
                       edgecolor=REF_GRAY, linewidth=1.2, zorder=3,
                       label="Original" if yi == y[0] else None)
            ax.scatter(vals, [yi - 0.12] * len(vals), s=36, color=BLUE, edgecolor=SURFACE,
                       linewidth=1.5, zorder=4, label=label if yi == y[0] else None)
            if diverged:
                ax.text(1.15, yi - 0.12, f"diverged ({diverged} of {diverged + len(vals)})",
                        va="center", fontsize=7.5, color=INK_2)
        ax.axvline(1.0, color=INK_2, linewidth=1.0, zorder=2)
        ax.set_xscale("log")
        ax.set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
        ax.minorticks_off()
        ax.set_title(label, fontsize=9, color=INK, loc="left")
        ax.set_yticks(y, [_cell_label(c) for c in present])
        ax.grid(axis="y", visible=False)
    fig.supxlabel("distance to retraining, in noise floors (log scale)", fontsize=9,
                  color=INK_2, y=-0.04)
    fig.subplots_adjust(wspace=0.12)
    axes[0].legend(handles=[
        plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="none",
                   markeredgecolor=REF_GRAY, markersize=6, label="Original (no unlearning)"),
        plt.Line2D([], [], marker="o", linestyle="", color=BLUE, markersize=6,
                   label="Method, one dot per seed")],
        loc="upper center", bbox_to_anchor=(0.5 * len(methods), -0.3), ncol=2, fontsize=8)
    fig.suptitle("Distance to retraining in noise floors (W1 of log(1 + loss), forget set; "
                 "1 = as close as a second retrain)", x=0.01, y=1.04, ha="left", fontsize=9.5)
    return _save(fig, out)


def e4_intervals(table, out: Path) -> Path | None:
    """`table`: `paired_vs_reference` rows (forget points only are drawn)."""
    t = table[table.points == "forget"]
    if t.empty:
        return None
    plt = _plt()
    kinds = list(dict.fromkeys(t.forget_set))
    order = ["original", "finetune", "neggrad_plus", "scrub"]
    names = {"original": "Original (no unlearning)", "finetune": "Fine-tune",
             "neggrad_plus": "NegGrad+", "scrub": "SCRUB (max_epochs 1)"}
    fig, axes = plt.subplots(1, len(kinds), figsize=(3.6 * len(kinds), 2.4), sharex=True,
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, kind in zip(axes, kinds, strict=True):
        g = t[t.forget_set == kind].set_index("ensemble")
        ens = [e for e in order if e in g.index]
        y = np.arange(len(ens))[::-1]
        for yi, e in zip(y, ens, strict=True):
            r = g.loc[e]
            color = REF_GRAY if e == "original" else BLUE
            ax.plot([r.lrt_lo, r.lrt_hi], [yi, yi], color=color, linewidth=2,
                    solid_capstyle="round", zorder=3)
            ax.scatter([r.lrt_diff], [yi], s=40, color=color, edgecolor=SURFACE, linewidth=1.5,
                       zorder=4)
            ax.text(r.lrt_diff, yi + 0.22, f"{r.lrt_diff:+.3f}", ha="center", fontsize=7.5,
                    color=INK_2)
        ax.axvline(0.0, color=INK_2, linewidth=1.0, zorder=2)
        ax.set_yticks(y, [names[e] for e in ens])
        ax.set_title(f"{kind} forget set", fontsize=9, loc="left")
        ax.set_ylim(y[-1] - 0.5, y[0] + 0.6)
        ax.grid(axis="y", visible=False)
    fig.supxlabel("LRT accuracy minus the retrain-vs-retrain reference (0 = indistinguishable)",
                  fontsize=9, color=INK_2, y=-0.06)
    fig.subplots_adjust(wspace=0.08)
    fig.suptitle("E4, per-example test on the forget set (16 vs 16 models, paired 95% "
                 "intervals over examples)", x=0.01, y=1.04, ha="left", fontsize=9.5)
    return _save(fig, out)


def _kind(experiment: str) -> str:
    """random or atypical; E1 (`e1_mvp`) is the random 1% condition."""
    return "random" if experiment == "e1_mvp" or "random" in experiment else "atypical"


def h7a_power(rows: list[dict], power: list[dict], out: Path,
              variant: str = "mrs_classdiff_auc") -> Path | None:
    """Rejection of originals and acceptance of retrains by size, random vs atypical sets.

    Full-size verdicts are recomputed by the caller with the frozen bands (0019) and passed
    in `rows` with a `verdict` field; subsets carry their own verdict.
    """
    p = [r for r in power if r["variant"] == variant]
    full = [r for r in rows if r["variant"] == variant]
    if not p or not full:
        return None
    plt = _plt()
    sizes = sorted({r["n"] for r in p})
    xs = list(range(len(sizes) + 1))
    xt = [str(n) for n in sizes] + ["full\n(500-5,000)"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for kind, color in (("random", BLUE), ("atypical", ORANGE)):
        def share(sel, what):
            return 100.0 * np.mean([r["verdict"] == what for r in sel]) if sel else np.nan

        rej = [share([r for r in p if r["n"] == n and r["role"] == "original"
                      and _kind(r["experiment"]) == kind], "rejected") for n in sizes]
        acc = [share([r for r in p if r["n"] == n and r["role"] != "original"
                      and _kind(r["experiment"]) == kind], "accepted") for n in sizes]
        k_full = [r for r in full if _kind(r["experiment"]) == kind]
        rej.append(share([r for r in k_full if r["role"] == "original"], "rejected"))
        acc.append(share([r for r in k_full if r["role"] != "original"], "accepted"))
        for ax, ys in ((axes[0], rej), (axes[1], acc)):
            ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"{kind} sets")
    axes[0].set_title("Originals rejected (g > band)", fontsize=9, loc="left")
    axes[1].set_title("Retrained draws accepted (|g| <= band)", fontsize=9, loc="left")
    axes[1].axhline(90, color=INK_2, linewidth=1.0)
    axes[1].text(0, 86, "H7a: 90%", fontsize=7.5, color=INK_2, va="top")
    for ax in axes:
        ax.set_xticks(xs, xt)
        ax.set_xlim(-0.3, xs[-1] + 0.3)
        ax.set_ylim(0, 104)
        ax.set_xlabel("forget examples scored")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("% of draws")
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("H7a, primary indicator (class x difficulty, AUC): power falls with the "
                 "size of a random request", x=0.01, y=1.04, ha="left", fontsize=9.5)
    return _save(fig, out)


def x0016(rows: dict[str, list[dict]], out: Path) -> Path | None:
    """Decision 0016's runs: distance at every check, fixed budget, 2x cap, MRS's stop."""
    cells = [c for c in ("random_05", "random_10", "atypical_05", "atypical_10")
             if f"x0016_{c}_curves" in rows]
    if not cells:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, len(cells), figsize=(2.4 * len(cells), 2.6))
    axes = np.atleast_1d(axes)
    for ax, cell in zip(axes, cells, strict=True):
        arms = {(r["seed"], r["arm"]): r for r in rows[f"x0016_{cell}_arms"]}
        for c in rows[f"x0016_{cell}_curves"]:
            ax.plot(c["steps"], c["w1_log1p"], color=BLUE, linewidth=1.5, alpha=0.8,
                    zorder=3)
            m = arms[(c["seed"], "mrs_classdiff_auc")]
            ax.scatter([m["step"]], [m["w1_log1p"]], s=40, color=ORANGE, edgecolor=SURFACE,
                       linewidth=1.5, zorder=5)
        for x, lab in ((300, "fixed"), (600, "2x cap")):
            ax.axvline(x, color=INK_2, linewidth=1.0, zorder=2)
            ax.text(x + 15, ax.get_ylim()[1], lab, fontsize=7, color=INK_2, va="top")
        ax.set_title(_cell_label(cell), fontsize=9, loc="left")
        ax.set_xlabel("NegGrad+ steps")
        ax.set_xticks([0, 300, 600, 900, 1200])
        ax.set_xlim(-20, 1260)
    fig.subplots_adjust(wspace=0.38)
    axes[0].set_ylabel("W1 log(1 + loss) to retrain")
    axes[0].legend(handles=[
        plt.Line2D([], [], color=BLUE, linewidth=1.5, label="one seed, every check"),
        plt.Line2D([], [], marker="o", linestyle="", color=ORANGE, markersize=6,
                   label="where MRS stops")], loc="upper center",
        bbox_to_anchor=(len(cells) / 2, -0.3), ncol=2, fontsize=8)
    fig.suptitle("Decision 0016 (exploratory): NegGrad+ to 4x its budget; distance keeps "
                 "falling to the cap", x=0.01, y=1.04, ha="left", fontsize=9.5)
    return _save(fig, out)
