# Privacy and utility results (RQ1-RQ4, RQ6) (first draft, Nourhane)

Draft of 31 Oct, revised after Hiba's review of #29. The sources are the following summaries:
- E1: `mvp.md`;
- E2: `e2_grid.md` (#28, merged);
- E4: `e4_intervals.md` (#29), and the population attacks on the same E4 models (#35, pending
  the cloud run).

All rows are from the timing laptop except E4 (cloud, 0011). Methods run at their
transferred dev-tuned budgets: fine-tuning 450 steps, NegGrad+ 300, SCRUB (max_epochs 1) 774.

## Status of the research questions

| RQ | Prediction (protocol) | Verdict |
| --- | --- | --- |
| RQ1 | At random 1%, NegGrad+ and SCRUB bring population membership to the retrained level; fine-tuning does not | **inconclusive**: the attacks barely separate the original from retraining at 1% |
| RQ2 | On test data the methods are inside the noise floor; on the forget set they are not | **supported on the forget set; mostly on test**: test agreement stays within about 1 point of the floor, except SCRUB |
| RQ3 | Test-accuracy loss grows with forget-set size and is largest for ascent-based methods | **not supported** at the transferred budgets: the loss does not grow with size, and the largest is SCRUB's |
| RQ4 | Population attacks report less residual signal than per-example ensemble tests | **supported across experiments**; the same-model comparison is pending (#35) |
| RQ6 | Atypical forget sets leave more residual signal than random ones at equal utility | **supported** |

## RQ1: population membership attacks

At random 1%, the loss attack gives the following AUCs, means over 3 seeds, each with an
example-bootstrap interval of about ±0.025:

| Model | AUC |
| --- | --- |
| original | 0.529 |
| retrained | 0.512 |
| fine-tuning | 0.528 |
| NegGrad+ | 0.521 |
| SCRUB | 0.527 |

The confidence and entropy attacks agree. TPR at 1% FPR is at chance for every model. The
attacks barely separate the untouched original from retraining (gate G1 as written failed
on every machine; 0005), so they cannot tell which method reaches the retrained level.
NegGrad+ moves the AUC furthest toward it. At random 5% and 10%, every AUC is within 0.02
of the retrained model's, for the original as well.

## RQ2: test data vs forget set

**On the test set**, agreement with the retrained model is compared with the noise floor
(two retrains). For the original, the gap to the floor is between −0.9 and +0.5 points
across all cells. The yardstick is therefore about a point.
- Fine-tuning and NegGrad+ stay within it at random 1% to 10%: −0.6 to +0.1 points.
- On atypical sets they reach −1.2 points (NegGrad+, atypical 10%).
- SCRUB at random 1% is outside it: −0.9 to −2.0 points, with a JS divergence above the floor
  on every seed.

**On the forget set**, the primary distance separates every method from retraining at
every size, except NegGrad+ at random 1%, whose paired excess interval contains 0 on all
three seeds (`mvp.md`). Prediction agreement is coarser. At random 1%, even the original's
agreement excess contains 0. From 5% on, and on every atypical set, it excludes 0 for the
original and for nearly every method run. The exceptions are NegGrad+ on one atypical 1% seed,
and one random 5% seed at the boundary.

## RQ3: utility

| Method | Test accuracy minus the retrained model's |
| --- | --- |
| fine-tuning | means between −0.3 and +0.5 points in every cell |
| NegGrad+ | means between −0.5 and +0.2 points in every cell |
| SCRUB (max_epochs 1) at 1% | −1.1 (random) and −0.3 (atypical) points |
| SCRUB (max_epochs 1) at 5% and 10% | diverged in every run (0015) |

At the transferred budgets, the loss does not grow with size, because the methods barely
move beyond 1% (`e2_grid.md`, reading point 1). RQ3's prediction assumed budgets that
reach retraining. Retained accuracy tells the same story: SCRUB loses more than 1 point
on two of three E1 seeds (1.86 and 2.65), the other methods less than 0.7.

## RQ4: per-example ensemble tests see what population attacks do not

E4 compares, example by example, ensembles of 16 unlearned models with 16 retrained ones.
Each ensemble is reported against the retrain-vs-retrain reference, which sits at chance
(LRT accuracy 0.497-0.514). Paired 95% intervals over 200 examples:

| Ensemble (forget set) | LRT accuracy minus reference, random 1% | Atypical 1% |
| --- | --- | --- |
| original | +0.074 [+0.047, +0.102] | +0.232 [+0.200, +0.264] |
| fine-tuning | +0.070 [+0.045, +0.097] | +0.207 [+0.176, +0.240] |
| NegGrad+ | +0.046 [+0.024, +0.071] | +0.133 [+0.108, +0.159] |
| SCRUB (max_epochs 1) | +0.085 [+0.059, +0.112] | +0.174 [+0.145, +0.203] |

- **Every interval excludes 0: no method reaches retraining, example by example.**
- **What each method removes, against the original on the same points** (paired):
  - NegGrad+ removes a measurable part: -0.028 [-0.043, -0.013] at random and -0.098
    [-0.122, -0.075] at atypical, i.e. 38% and 42% of the original's excess as point
    estimates. It removes more than both other methods on both forget sets (e.g. NegGrad+
    minus SCRUB -0.039 [-0.056, -0.021] at random).
  - Fine-tuning removes nothing measurable at random (-0.004 [-0.015, +0.007]) and a small,
    real part at atypical (-0.025 [-0.034, -0.014]).
  - SCRUB is not distinguishable from the original at random (+0.011 [-0.009, +0.030]) and
    removes -0.058 [-0.073, -0.042] at atypical.
  - KLoM-lite is harsher: by KLoM, no method brings the forget margins measurably closer to
    retraining than the original's.
- **Population-level closeness is not sufficient.** At random 1%, NegGrad+'s single-model
  loss distribution is within the noise floor on all three timing-laptop seeds, and the loss
  AUCs overlap; on the cloud machine its raw-W1 interval excluded 0 on two seeds, so even
  that verdict depends on the weights. The ensemble test detects NegGrad+ in E4. Nothing here
  shows that passing a population-level test is necessary.
- **Read changes on other points against the original as well.** At atypical, the original
  itself departs from retraining on retained points (KLoM +0.045 [+0.004, +0.081]), and
  fine-tuning is no different from it there (+0.005 [-0.009, +0.018]). Unlearning does
  change other points for NegGrad+ at atypical (retained, +0.028 [+0.007, +0.048] minus the
  original) and for SCRUB everywhere (random: retained +0.084, never-seen +0.069 minus the
  original). Test accuracy differs from retraining by at most 0.007, so only the per-example
  test shows it.
- 48 minus-reference intervals are reported in `e4_intervals.md` without a correction for
  multiple comparisons, so about 2 could exclude 0 by chance; the borderline ones (named
  there) carry little weight alone.

Caveat: E4 trains on the pool P (20,000 examples) with 200 forget examples, and budgets are
transferred as epochs (0011). The population results above (E1, E2) and the per-example
results therefore come from different models. RQ4 asks for the same models: #35 runs the
population attacks on every cached E4 model, with no training, and this section is updated
when it has run.

## RQ6: atypical deletions leave more signal

At equal size, the original is 4-5 times farther from retraining on atypical sets than on
random ones: 4.2x at 5% (primary distance 0.394 against 0.095) and 4.4x at 10% (0.420
against 0.095) in the confirmatory cells, and 4.9x at 1%, seen before the freeze (0.409
against 0.084). The E4 excess is three
times larger (+0.232 against +0.074). Every method leaves more residual signal on atypical
sets, both as a remaining distance (`e2_grid.md`) and in the ensemble test (table above).
Test accuracy is comparable (within 0.5 point for fine-tuning and NegGrad+). The prediction
holds at this scale, as Zhao et al. (2024) report for larger models.

## What this section does not claim

These are empirical results on Fashion-MNIST with one small CNN and three methods at
transferred budgets. No result is a formal guarantee of forgetting for a neural network,
and nothing here is a statement about legal compliance.
