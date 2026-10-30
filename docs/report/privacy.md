# Privacy and utility results (RQ1-RQ4, RQ6) (first draft, Nourhane)

Draft of 31 Oct. The sources are the following summaries:
- E1: `mvp.md`;
- E2: `e2_grid.md` (#28);
- E4: `e4_intervals.md` (#29).

All rows are from the timing laptop except E4 (cloud, 0011). Methods run at their
transferred dev-tuned budgets: fine-tuning 450 steps, NegGrad+ 300, SCRUB (max_epochs 1) 774.

## Status of the research questions

| RQ | Prediction (protocol) | Verdict |
| --- | --- | --- |
| RQ1 | At random 1%, NegGrad+ and SCRUB bring population membership to the retrained level; fine-tuning does not | **inconclusive**: the attacks barely separate the original from retraining at 1% |
| RQ2 | On test data the methods are inside the noise floor; on the forget set they are not | **supported on the forget set; mostly on test**: test agreement stays within about 1 point of the floor, except SCRUB |
| RQ3 | Test-accuracy loss grows with forget-set size and is largest for ascent-based methods | **not supported** at the transferred budgets: the loss does not grow with size, and the largest is SCRUB's |
| RQ4 | Population attacks report less residual signal than per-example ensemble tests | **supported**, across experiments (see the caveat below) |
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

- **Every interval excludes 0: no method reaches retraining, example by example.** NegGrad+
  removes the most, 38% (random) and 43% (atypical) of the original's excess. Fine-tuning
  removes 5% and 11%. SCRUB ends above the original at random.
- **The population view misses this.** At random 1%, NegGrad+'s single-model loss distribution
  is within the noise floor on all three seeds, and the loss AUCs overlap. The ensemble test
  still detects it.
- **Collateral change.** SCRUB departs from retraining on retained (+0.073) and never-seen
  (+0.050) points, and NegGrad+ on retained points at atypical (+0.048). Test accuracy
  differs from retraining by at most 0.007, so only the per-example test shows it.

Caveat: E4 trains on the pool P (20,000 examples) with 200 forget examples, and budgets are
transferred as epochs (0011). The population and per-example results therefore come from
different models. RQ4 asks for the same models, and that comparison is not made here; it is
a follow-up that needs no training (population attacks on the cached E4 models).

## RQ6: atypical deletions leave more signal

At equal size, the original is about five times farther from retraining on atypical sets
than on random ones (primary distance 0.409 against 0.084 at 1%). The E4 excess is three
times larger (+0.232 against +0.074). Every method leaves more residual signal on atypical
sets, both as a remaining distance (`e2_grid.md`) and in the ensemble test (table above).
Test accuracy is comparable (within 0.5 point for fine-tuning and NegGrad+). The prediction
holds at this scale, as Zhao et al. (2024) report for larger models.

## What this section does not claim

These are empirical results on Fashion-MNIST with one small CNN and three methods at
transferred budgets. No result is a formal guarantee of forgetting for a neural network,
and nothing here is a statement about legal compliance.
