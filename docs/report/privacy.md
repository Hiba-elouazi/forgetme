# Privacy and utility results (RQ1-RQ4, RQ6) (first draft, Nourhane)

Draft of 31 Oct, revised 1 and 2 Nov after Hiba's reviews of #29 and #34, and on 2 Nov with
the same-model population attacks (#35). The sources are the following summaries, all on
main:
- E1: `mvp.md`;
- E2: `e2_grid.md` (#28);
- E4: `e4_intervals.md` (#29), and the population attacks on the same E4 models,
  `e4_ensembles_population.md` (#35, run by Hiba in the cloud on 1 Nov, no training);
- the replication of E1 on Hiba's laptop (#9).

The atypical 1% condition was seen before the protocol freeze; pooled statements that
include it say so.

All rows are from the timing laptop except E4 (cloud, 0011). Methods run at their
transferred dev-tuned budgets: fine-tuning 450 steps, NegGrad+ 300, SCRUB (max_epochs 1) 774.

## Status of the research questions

| RQ | Prediction (protocol) | Verdict |
| --- | --- | --- |
| RQ1 | At random 1%, NegGrad+ and SCRUB bring population membership to the retrained level; fine-tuning does not | **not supported on E4's ensembles**: no method reaches the retrained ensemble's AUC (NegGrad+ +0.021, SCRUB +0.024, fine-tuning +0.028, all intervals excluding 0); **inconclusive on single models** (E1): a 0.02-AUC gap, too small to rank the methods |
| RQ2 | On test data the methods are inside the noise floor; on the forget set they are not | **supported on the forget set** (exceptions: NegGrad+ on 3 of 3 seeds and SCRUB on 1 of 3 at random 1%); **inconclusive on test data**, except SCRUB at random 1% (2 of 3 seeds) |
| RQ3 | Test-accuracy loss grows with forget-set size and is largest for ascent-based methods | **not supported for fine-tuning and NegGrad+** at the transferred budgets; SCRUB's ascent pass collapses the model at 5% and 10% (0015) |
| RQ4 | Population attacks report less residual signal than per-example ensemble tests | **not supported** on the same E4 models: the population attack also separates every ensemble from retraining, on both forget sets, and leaves a share of the original's gap close to the per-example test's for fine-tuning and NegGrad+ |
| RQ6 | Atypical forget sets leave more residual signal than random ones at equal utility | **supported** in the paired excess on every seed (4.1-4.7x at 5% and 10%); smaller in noise-floor units, and reversed on one seed |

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

The confidence and entropy attacks agree. TPR at 1% FPR is at chance for every model. Gate
G1 as written (non-overlapping intervals) failed on the cloud and on the timing laptop
(0005). The **paired** loss-AUC difference between the original and the retrained model does
exclude 0 on all three timing-laptop seeds, and the restated G1 (tail share) passes on all
three (`mvp.md`, `gate_g1.csv`). So the attack does see the original, but the difference is
about 0.02 AUC, too small to tell which method reaches the retrained level; NegGrad+ moves
the AUC furthest toward it. At random 5% and 10%, every AUC is within 0.02 of the retrained
model's, for the original as well.

**The same attack on E4's ensembles** (`e4_ensembles_population.md`, random forget set,
200 points, 16 models per ensemble, loss-attack AUC against the same H_eval sample) has
the power a single model lacks. Two halves of the retrained ensemble differ by -0.005
[-0.012, +0.002]. Every other ensemble sits measurably above the retrained one:

| Ensemble | AUC minus the retrained ensemble's [95%, examples] |
| --- | --- |
| original | +0.029 [+0.019, +0.040] |
| fine-tuning | +0.028 [+0.019, +0.038] |
| NegGrad+ | +0.021 [+0.013, +0.029] |
| SCRUB (max_epochs 1) | +0.024 [+0.015, +0.032] |

No method, NegGrad+ and SCRUB included, brings population membership to the retrained
level, so RQ1's prediction is not supported on these models. E4's budgets are transferred
as epochs on a 20,000-example pool (0011), so these are not E1's models.

## RQ2: test data vs forget set

**On the test set** the result is inconclusive, except for SCRUB at random 1%. Test
agreement with the retrained model has no interval, and the only yardstick is the original's
own spread around the noise floor (−0.9 to +0.5 points across cells). That yardstick of
"about a point" was chosen after seeing the data.
- Fine-tuning and NegGrad+ stay within it at random 1% to 10% (−0.6 to +0.1 points). On
  atypical sets, including atypical 1%, which was seen before the freeze, they reach −1.2
  points (NegGrad+, atypical 10%).
- SCRUB at random 1% is the clearest case: −0.85, −1.76 and −2.02 points, beyond the
  original's spread on 2 of 3 seeds.
- Test JS divergence does not single SCRUB out. Over the six cells (atypical 1% included,
  seen before the freeze), it is above its floor in 18 of 18 runs for NegGrad+, 15 of 18
  for fine-tuning, 10 of 18 for the original, and 6 of 6 non-diverged runs for SCRUB (12
  diverged, 0015).

**On the forget set**, the primary distance separates every method from retraining at every
size (non-diverged runs; 12 SCRUB runs diverged, 0015), with two exceptions at random 1%
(`mvp.md`): NegGrad+, whose paired excess interval
contains 0 on all three seeds, and SCRUB on seed 1 (+0.011 [−0.014, +0.034]). Prediction
agreement is coarser. At random 1%, even the original's agreement excess contains 0. From 5%
on, and on every atypical set (atypical 1% was seen before the freeze), it excludes 0 for
the original and for nearly every method run. The exceptions are NegGrad+ on one atypical 1% seed, and one random 5% seed at the
boundary.

## RQ3: utility

| Method | Test accuracy minus the retrained model's |
| --- | --- |
| fine-tuning | means between −0.3 and +0.5 points in every cell |
| NegGrad+ | means between −0.5 and +0.2 points in every cell |
| SCRUB (max_epochs 1) at 1% | −1.1 (random) and −0.3 (atypical) points |
| SCRUB (max_epochs 1) at 5% and 10% | diverged in every run: test accuracy 0.10 (0015) |

The rows pool random and atypical cells (atypical 1% was seen before the freeze). For
fine-tuning and NegGrad+, the loss does not grow with size at the transferred budgets,
because the methods barely move beyond 1% (`e2_grid.md`, reading point 1); RQ3's prediction
assumed budgets that reach retraining. SCRUB is a size effect of a different kind: its
ascent (max) pass is inert at 1% and collapses the model at 5% and 10% (0015), so its
1.1-point loss at 1% is not ascent-driven. Retained accuracy tells the same story: SCRUB
loses more than 1 point on two of three E1 seeds (1.86 and 2.65), the other methods less
than 0.7.

## RQ4: per-example ensemble tests and population attacks, on the same models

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
- **The protocol's test: the population attack on the same models**
  (`e4_ensembles_population.md`). It separates every ensemble from retraining on both forget sets, against floors of
  -0.005 [-0.012, +0.002] (random) and -0.001 [-0.008, +0.006] (atypical), e.g. NegGrad+
  +0.021 [+0.013, +0.029] and +0.045 [+0.034, +0.058]. On a common scale, the share of the
  original's gap that each method leaves (population: with a 95% interval; per-example
  LRT: a ratio of the point estimates above, no interval):

  | Forget set | Method | Population attack | Per-example LRT |
  | --- | --- | --- | --- |
  | random | fine-tuning | 96% [90%, 103%] | 95% |
  | random | NegGrad+ | 72% [61%, 81%] | 62% |
  | random | SCRUB | 81% [65%, 97%] | 115% |
  | atypical | fine-tuning | 92% [89%, 95%] | 89% |
  | atypical | NegGrad+ | 59% [50%, 67%] | 57% |
  | atypical | SCRUB | 83% [76%, 88%] | 75% |

  **RQ4's prediction is not supported here.** On the same 16-model ensembles the population
  attack detects every method, and both audits find that NegGrad+ removes the most. For
  fine-tuning and NegGrad+ the two shares are close. Only SCRUB at random
  differs in the predicted direction: the per-example ratio is above 100% (115%), the
  population attack 81%. That 115% is a ratio of point estimates: SCRUB minus the original
  is +0.011 [-0.009, +0.030] (`e4_intervals.md`), so SCRUB is not measurably above the
  original. Hayes et al. found the opposite at larger scale;
  here the population AUC is averaged over 16 models.
- **On single models the population picture is weaker** (E1, different models from E4). At
  random 1%, the original and the retrained model differ by about 0.02 AUC (RQ1), and
  NegGrad+'s loss distribution is within the noise floor on all three timing-laptop seeds
  (W1, not a membership attack); on the cloud machine its raw-W1 interval excluded 0 on two
  seeds. A single-model audit therefore says less than either ensemble test.
- **Read changes on other points against the original as well.** At atypical, the original
  itself departs from retraining on retained points (KLoM +0.045 [+0.004, +0.081]). Against
  the original, every method changes other points measurably (LRT accuracy, retained and
  never-seen points):
  - fine-tuning: random retained +0.021 [+0.008, +0.034]; nothing measurable on the other
    three (atypical retained +0.005 [-0.009, +0.018]);
  - NegGrad+: all four, random retained +0.022 [+0.007, +0.034] and never-seen +0.020
    [+0.008, +0.032], atypical retained +0.028 [+0.007, +0.048] and never-seen +0.023
    [+0.005, +0.041];
  - SCRUB: all four, and the most (random retained +0.084, never-seen +0.069; atypical
    +0.047 and +0.042).

  Test accuracy differs from retraining by at most 0.007, so only the per-example test
  shows it.
- `e4_intervals.md` holds 120 intervals (72 against the reference, 36 against the original,
  12 between methods), with no correction for multiple comparisons, so about 6 could exclude
  0 by chance. The borderline ones carry little weight alone.

Caveat: E4 trains on the pool P (20,000 examples) with 200 forget examples, and budgets are
transferred as epochs (0011). Its two audits come from the same models, as RQ4 asks; the
single-model population results (E1, E2) come from other models and are not compared with
them example by example.

## RQ6: atypical deletions leave more signal

At equal size, the original is 4-5 times farther from retraining on atypical sets than on
random ones: 4.2x at 5% (primary distance 0.394 against 0.095; per seed 4.1-4.3x) and 4.4x
at 10% (0.420 against 0.095; per seed 4.2-4.6x) in the confirmatory cells, and 4.9x at 1%,
seen before the freeze (0.409 against 0.084, with floors of 0.024 and 0.015).
- **In the protocol's paired excess** (the distance minus the second retrain's, on the same
  resampled examples), the ratio is 4.2-4.3x at 5% and 4.1-4.7x at 10% per seed. Every
  atypical lower bound (at least 0.339) is above every random upper bound (at most 0.106).
- **In noise-floor units** the comparison is noisier, because the floor is larger on
  atypical sets (0.014 and 0.018, against 0.006 and 0.005 at random 5% and 10%) and each
  seed has one second retrain. The mean ratio shrinks to 1.9x at 5% (31.8 against 16.4
  floors) and 1.3x at 10% (25.4 against 20.1). Per seed it is 2.7, 2.1 and 1.0 at 5% and
  0.9, 1.8 and 1.3 at 10%: on seed 0 at 10% it reverses (18.0 against 20.5 floors).

The E4 excess is three times larger (+0.232 against +0.074).
Every method leaves more residual signal on atypical sets, both as a remaining distance
(`e2_grid.md`) and in the ensemble test (table above). Test accuracy is comparable (within
0.5 point for fine-tuning and NegGrad+). The prediction holds at this scale, as Zhao et al.
(2024) report for larger models.

## What this section does not claim

These are empirical results on Fashion-MNIST with one small CNN and three methods at
transferred budgets. No result is a formal guarantee of forgetting for a neural network, and
nothing here is a statement about legal compliance.
