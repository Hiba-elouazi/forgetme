"""Insert the figures, append the appendices and references, escape pipes in tables."""
from __future__ import annotations

import re
import sys
from pathlib import Path

P, LANG = Path(sys.argv[1]), sys.argv[2]
s = P.read_text(encoding="utf-8")
CAP = {
    "en": {
        "e2": "Figure 1. Distance to retraining in noise floors: W1 of log(1 + loss) on the forget "
              "set over the seed's retrain-vs-retrain distance, per E2 cell and method, one point "
              "per seed; the untouched original in grey; 1 = as close as a second retrain "
              "(`e2_grid.md`).",
        "e4": "Figure 2. E4, per-example LRT on the forget set: accuracy minus the "
              "retrain-vs-retrain reference, with paired 95% bootstrap intervals over examples "
              "(16 models per side, 8 vs 8 per comparison; `e4_intervals.md`).",
        "h7a": "Figure 3. H7a by forget-set size: originals rejected and retrained draws accepted "
               "on subsets of 50-250 examples (each against its own band) and on the full sets, "
               "under both versions of decision 0019, with 95% Clopper-Pearson intervals "
               "(`h7a_calibration.md`).",
        "x16": "Figure 4. Decision 0016 (exploratory, post hoc): NegGrad+ run to four times its "
               "budget; distance to retraining in each seed's noise floors at every check, and "
               "the checkpoint MRS returns after decision 0020, hollow when a guard stopped it (`x0016_exploratory.md`).",
    },
    "fr": {
        "e2": "Figure 1. Distance au réentraînement en planchers de bruit : W1 de log(1 + perte) "
              "sur le forget set divisée par la distance entre deux réentraînements de la même "
              "graine, par cellule E2 et par méthode, un point par graine ; l’original en gris ; "
              "1 = aussi proche qu’un second réentraînement (`e2_grid.md`). Figures en anglais, "
              "telles que produites par le code.",
        "e4": "Figure 2. E4, test LRT par exemple sur le forget set : précision moins la "
              "référence réentraînement contre réentraînement, avec intervalles bootstrap "
              "appariés à 95 % sur les exemples (16 modèles par côté, 8 contre 8 par "
              "comparaison ; `e4_intervals.md`).",
        "h7a": "Figure 3. H7a selon la taille du forget set : originaux rejetés et réentraînements "
               "acceptés sur des sous-ensembles de 50 à 250 exemples (chacun contre sa propre "
               "bande) et sur les forget sets entiers, dans les deux versions de la décision "
               "0019, avec intervalles de Clopper-Pearson à 95 % (`h7a_calibration.md`).",
        "x16": "Figure 4. Décision 0016 (exploratoire, a posteriori) : NegGrad+ poussé à quatre "
               "fois son budget ; distance au réentraînement en planchers de bruit de chaque "
               "graine à chaque contrôle, et arrêt de MRS après la décision 0020 "
               "(`x0016_exploratory.md`).",
    },
}[LANG]


def fig(key: str, path: str) -> str:
    return f"\n![{CAP[key]}](figures/{path}){{width=100%}}\n"


ANCHORS = {
    "en": [
        ("one random 5% seed at the\nboundary.\n", "e2", "fig_e2_floors.png", "after"),
        ("| SCRUB (max_epochs 1) | +0.085 [+0.059, +0.112] | +0.174 [+0.145, +0.203] |\n", "e4",
         "fig_e4_intervals.png", "after"),
        ("### H7b: |g| tracks", "h7a", "fig_h7a_power.png", "before"),
        ("guard at 550-900 steps on atypical sets, under 0020.\n", "x16", "fig_x0016.png", "after"),
    ],
}.get(LANG, [])
for anchor, key, path, where in ANCHORS:
    assert s.count(anchor) == 1, anchor[:60]
    s = s.replace(anchor, anchor + fig(key, path) if where == "after" else fig(key, path) + "\n"
                  + anchor)

# pipes inside table cells: |g|, |g_t|, |g| / epsilon
out = []
for line in s.splitlines():
    if line.lstrip().startswith("|"):
        line = re.sub(r"(?<![\\|])\|(g(?:_t)?)\|", r"\\|\1\\|", line)
    out.append(line)
s = "\n".join(out) + "\n"
P.write_text(s, encoding="utf-8")
