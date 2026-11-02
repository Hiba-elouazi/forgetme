# Experimental protocol: FROZEN (proposal 6.6, gate G2)

Status: **frozen (29 Oct).** Signed off by: Hiba ☑ (28 Oct, with 0014) Nourhane ☑
(28 Oct; re-confirmed 29 Oct with 0014). Prepared with Claude Code from decisions 0001-0014. After the freeze, any
change needs a decision record signed by both, and anything added is labelled
**exploratory**. Section numbers refer to the proposal.

## What had been seen before the freeze

The freeze comes after the MVP, so some results were known when it was written. They are
reported as such and are never presented as confirmatory evidence for a rule that was
changed after them:

| Seen before the freeze | Where | Rules changed after seeing it |
| --- | --- | --- |
| E1 (random 1%, original / retrain / noise floor / three unlearners) | `results/summary/mvp.md`, `gate_g1.csv` | G1 restated (0005) |
| E3 (Newton removal) | `results/summary/week1.md` | Newton criterion revised (0004) |
| Dev tuning (KS, then W1) | `results/summary/dev_tuning*.csv` | Primary metric KS -> W1 (0006) |
| Indicator study (dev) | `results/summary/indicator_study.md` | 0007 (proposed) |
| E5, random 1% (v1, v2) | `results/summary/e5_random_v1.md`, `e5_random.md` | Drift guard and averaging (0009) |
| E5, atypical 1% | `results/summary/e5_atypical.md` | none (rules frozen before it) |
| Dev noise floor, 5 retrains (dev) | `results/summary/dev_tuning_noise_floor.md` | Primary metric W1 -> W1 of log(1 + loss) (0010, proposed before any E5 run) |
| MRS trajectories on dev (dev) | review of #10, commit `ca9c3cf` | 2-point utility guard as a declared sensitivity analysis (0012, proposed before any E5 run) |
| E4 pilot, 6 models per side (3 vs 3) | `results/summary/e4_ensembles_n6.md` | E4 comparison design (0011 addendum: size-matched LRT, n/2 vs n/2 cross-fitted), decided on the reference comparisons only |
| Dev tuning grid re-run and re-scored under W1 of log(1 + loss) (dev, after the freeze answers) | `results/summary/dev_tuning_rescore_w1_log1p.md` | none: the winner changes for NegGrad+ within noise (and for SCRUB v1, superseded by 0013); settings and budgets stay frozen (0010, point 4) |
| E5 at 1% (both), at the choice of the primary MRS statistic | `e5_random.md`, `e5_atypical.md` | 0007 final: back to the pre-registered AUC x class x difficulty |
| SCRUB v1 in E1 and E5 at 1% (bug in its max pass) | decision 0013 | SCRUB fixed and re-tuned on dev (0013); its E1 and E5 rows recomputed |

**Not seen at the freeze (confirmatory):** E2 at random 5%, 10% and atypical 5%, 10%;
E3 at random 5% and 10% (0014);
the E4 campaign (8 vs 8 models; only the 3-vs-3 pilot was seen); every H7a/H7b measurement
outside the dev condition.

## Data (6.1)
Fashion-MNIST, frozen splits `splits/v1.json` (sha256 f238f46e...): D_train 50,000; H_cal
5,000; H_eval 5,000; test 10,000; pool P 20,000 ⊂ D_train. Normalization from H_cal only.
Only evaluation code reads H_eval and the test set (tested).

## Models (6.2)
- CNN, 421,642 parameters, padding 1, SGD momentum 0.9, batch 128, weight decay 5e-4,
  cosine schedule, no augmentation, **20 epochs** (0004; every original passed 99.5%
  training accuracy on seeds 0-2).
- Logistic regression on 14×14 pooled images plus bias input, summed loss, **L2 = 1.0** on
  all parameters, fit to gradient norm < 1e-8 (0004).
- Retrained models: fresh seed `derive_seed(seed, "retrain")`; noise-floor retrains
  `derive_seed(seed, "retrain", "noise-floor")`.
- Newton removal check (H3): closes ≥ 90% of the original-to-retrain parameter distance
  and cuts the retained gradient norm ≥ 10× at random 1% (0004; revised from a
  provisional 100×, **post hoc**). Met on seeds 0-2.

## Forget sets (6.3)
Random and atypical at 1%, 5%, 10% of D_train (500, 2,500, 5,000); whole class (sanity);
dev (random 1% under its own seed, tuning only). Atypical: uniform from the hardest
within-class quintile of a cross-fitted difficulty proxy (two half-size models per
seed), class-balanced as D_train (N6). Composition caveat (0007): about 40% of an
atypical 1% set has low out-of-sample loss, because easy classes have no truly hard
examples; reported with the results. A global-hardest variant is exploratory only.

## Gate G1 (0005, post hoc)
Passes when, on every E1 seed, the paired example-bootstrap 95% interval of the tail-share
difference (share of forget losses above H_eval's 90th loss percentile, retrained minus
original) excludes 0. Passed on seeds 0-2, on two machines. The proposal's AUC criterion
failed and is reported as such.

## Methods and dev-tuned settings (6.4, 0006)
Tuned on the dev condition only (oracle allowed there), smallest W1 subject to at most
1 point of retained-probe accuracy lost; settings then frozen and transferred unchanged
to every condition (the RQ7 fixed budget):

| Method | Setting | Fixed budget (steps of 128 retained examples) |
| --- | --- | --- |
| Fine-tune | lr 0.01 | 450 |
| NegGrad+ | lr 0.01, beta 0.95 | 300 |
| SCRUB v2 | lr 0.02, max_epochs 1 (alpha 0.001, gamma 0.99, T 4); takes no effective max-step at 1% (0013), diverges at 5% and 10% (0015) | 774 (re-tuned, 0013) |
| Newton removal (convex track) | closed form, precomputed full-data Hessian | - |

## Primary metric (6.4, 0006, 0010; both changed before any E5 or E2 data)
1-Wasserstein distance between the distributions of **log(1 + loss)** on the forget set,
unlearned vs retrained model. Used for the oracle-chosen stopping point and the MRS success
criterion. History:
- KS (proposal) did not separate the original model from retraining. Over 5 dev retrains its
  separation is 0.92, below 1 (0006, 0010).
- Raw W1 (0006) separates them (3.3) but is carried by a few exploding losses: 10 of 500
  examples hold 57% of it.
- W1 of log(1 + loss) separates best (4.6) (0010).

Raw W1 and KS are reported as secondary. The dev-tuned settings and budgets stay frozen
(0010, point 4).

## Secondary metrics (6.5)
- Utility: accuracy and mean loss on F, the retained set and D_test; per-class test accuracy.
- Population attacks: loss, top-1 confidence and entropy thresholds; AUC with an
  example-bootstrap 95% interval and TPR at 1% FPR; F vs H_eval, and a fixed
  5,000-example retained sample vs H_eval; tail share (0005).
- Similarity, each against the retrained model AND for a second retrain against the same
  retrained model (noise floor): agreement and mean JS divergence (bits) on F and D_test;
  W1 and KS of forget-set losses; relative parameter distance (CNN: diagnostic only).
  Paired bootstrap intervals of the excess over the noise floor for W1 and agreement on F.
- E4: KLoM-lite and the fixed-forget-set likelihood-ratio test (N7).
- Cost: example passes (forward-only 1/3), FLOPs for logistic regression, wall-clock
  as the median of 3 unlearning runs on one laptop (Nourhane's, 0002), peak memory.

## Experiments
- **E1**: random 1%, seeds 0-2, noise floor on every seed (`configs/e1_mvp.yaml`).
- **E2**: random 5%, 10%; atypical 1%, 5%, 10%; seeds 0-2; noise floor on seed 0 per cell
  (`configs/e2/*.yaml`, `docs/runbook-e2.md`).
- **E3**: logistic regression, random 1%, 5% and 10%, seeds 0-2 (`configs/e3_convex.yaml`,
  `configs/e3/random_05.yaml`, `configs/e3/random_10.yaml`; 0014). H3's thresholds apply at
  1%; 5% and 10% measure how Newton removal's cost and closeness change with |F| (RQ5),
  against the FLOP predictions written in 0014.
- **E4**: 16 originals and 2 × 16 retrains on the pool P, random 1% and atypical 1% of P
  (proposal 6.7, N7; `configs/e4_ensembles.yaml`, `python -m forgetme.e4`). Budgets are
  transferred as epochs over the retained set (0011). Every comparison is 8 vs 8 models,
  cross-fitted over the halves of the retrained ensemble, with a size-matched
  leave-one-out LRT. The chance reference is retrained vs retrained (0011 addendum).
- **E5**: every stopping arm read off one run per (condition, seed, method) to twice the
  fixed budget, from E1 and E2 (`forgetme.stopping`, 0008).

## MRS (7.3, 0008, 0009)
- Checks every **K = 50** steps; hard cap **2 × the fixed budget**.
- References: all of H_cal in the strata F occupies, weighted as in F. Strata: class, or
  class × difficulty quintile.
- Statistic: stratified AUC gap or tail gap (q = 0.9); tau = 95th percentile of |g| over
  1,000 within-stratum permutations.
- **Band** epsilon = max(tau at the run's first check, |g| of the retrained dev model for
  that variant); **patience 2** checks in band to stop; rewind to the smallest |g| on
  overshoot (g < -epsilon).
- **Drift guard**: delta_M = the largest reference drift legitimate unlearning reaches on
  the dev condition up to each method's best dev checkpoint (measured: **0.0445**, re-measured
  under 0013; 0.0476 with SCRUB v1), firing
  only after **2 consecutive checks** (0009, **post hoc** after E5 v1).
- **Utility guard**: 1 point of accuracy on a fixed 1,000-example retained probe, below
  the original's; kept unchanged after E5 at 1% (0009 addendum). It fires on a drop of
  **more than** 1 point (proposal 7.3, rule 6); until 0020 the code also fired on exactly
  1 point (float rounding), found after E2 and E5 had been seen.
- Charging: passes up to the check where MRS decided, plus F + H_cal + probe forward
  passes per check (1/3 each).
- **Primary statistic: the stratified AUC with class × difficulty matching** (0007 final,
  the design pre-registered in 7.3 and 7.5). The tail × class × difficulty, AUC × class and
  tail × class variants are computed on every run and reported as sensitivity (0012).

## Statistics (6.6)
Units of replication are (seed, forget-set draw) pairs. Example-bootstrap 95% intervals
within runs; every seed plotted, mean and range across seeds; no significance tests on 3
seeds. Paired comparisons: every method starts from the same original and forget set.

## Hypotheses (section 2 and 7.5, verbatim)

| RQ | Hypothesis | Primary measurement | Block |
| --- | --- | --- | --- |
| RQ1 | On random 1% forget sets, NegGrad+ and SCRUB bring forget-vs-unseen distinguishability to the retrained model's level; fine-tuning does not. | Membership AUC and TPR at 1% FPR, forget set vs never-seen set | E2, E4 |
| RQ2 | On test data all methods fall inside the retrain-vs-retrain noise floor; on the forget set they do not. | Prediction agreement, output divergence, loss-distribution distance, each vs the noise floor | E2 |
| RQ3 | Test-accuracy loss grows with forget-set size and is largest for ascent-based methods. | Accuracy on retain and test sets, gap to retrain | E2 |
| RQ4 | Population-level attacks report less residual signal than per-example ensemble tests, as Hayes et al. 2024 found at larger scale. | Population MIA vs per-example ensemble tests on the same models | E4 |
| RQ5 | Approximate methods need a small fraction of retraining's gradient evaluations at 1%; the advantage shrinks as the forget set grows. For logistic regression, building the Hessian costs about as much as an L-BFGS retrain, so Newton removal pays off only with a precomputed full-data Hessian, and then its cost grows with forget-set size. | Gradient evaluations, wall-clock, peak memory; speed-up vs retrain | E2, E3 |
| RQ6 | Atypical (hard-to-learn) forget sets leave more residual signal than random ones at equal utility, as Zhao et al. 2024 report for larger models. | All of the above, by forget-set type and size | E2 |
| RQ7 | Matched-reference stopping comes closer to oracle-tuned budgets than a fixed budget transferred from another condition, most of all on atypical forget sets. | Gap to oracle-tuned result on oracle metrics; compute used | E5 |

- **H7a, calibration.** The indicator accepts the retrained model in at least 90% of
  draws and rejects the original model; report rejection power as a function of
  forget-set size. How a condition's method-run bands combine, and what a diverged run's
  band is, are set in 0019 (post hoc).
- **H7b, validity.** Across checkpoints, |g_t| rank-correlates with oracle distance:
  loss-distribution distance to the retrained model in E2, KLoM-lite in E4. Reported
  descriptively next to a step-counter baseline; the E4 half is specified in 0017.
- **H7c, usefulness.** MRS with difficulty matching ends closer to retraining than the
  transferred fixed budget at no more compute, and matches rewind at less compute.
- **H7d, why difficulty matters.** On atypical forget sets, class-only matching stops too
  early: typical never-seen examples have lower loss than a retrained model gives atypical
  ones. Difficulty matching should close that gap; on random sets the two should agree.

**Pre-registered success criterion.** For at least two of the three methods, MRS with
difficulty matching closes at least half of the gap in the primary metric (section 6.4)
between the transferred fixed budget and the oracle-chosen stopping point, averaged over
conditions, without using more compute. If it does not, report that clearly; with H7a and
H7b measured it is still a useful negative result.

Operationalized (0006, 0009, 0010): the primary metric is W1 of log(1 + loss); "averaged over conditions" is the
ratio of means over all (condition, seed) runs of E1 and E2; "without more compute" holds
on every run. The verdict is computed by `python -m forgetme.reporting.e5`, and reported
both over all six conditions and over the four not seen at the freeze.

## Declared sensitivity analyses (0012)
1. The utility guard at 2 points (proposed on dev before any E5 run).
2. Raw W1 for the oracle arm and the criterion.
3. The three non-primary MRS variants.
4. Atypical sets from the global hardest quintile (exploratory).

They are reported after the primary results and never change the verdict of 7.5.

## Deviations from the proposal (all recorded)
0004 (Newton criterion, post hoc), 0005 (G1 statistic, post hoc), 0006 (primary metric W1,
before any E2/E5 data), 0007 (primary MRS statistic, chosen after E5 at 1% was seen; it
returns to the pre-registered design), 0008 (arm definitions and calibration, before E5),
0009 (drift guard and averaging, post hoc after E5 v1), 0010 (primary metric W1 of
log(1 + loss), proposed before E5), 0011 (E4 budgets; comparison design after the pilot's
reference comparisons), 0012 (declared sensitivity analyses), 0013 (SCRUB max pass fixed
and SCRUB re-tuned on dev, after E1 and E5 at 1%, before E2 and E4), 0014 (E3 at 5% and 10%,
before any run of them), 0015 (SCRUB diverges at 5% and 10%; diverged runs counted, a
reporting rule set after one E2 row), 0020 (the utility guard fired on a drop of exactly
1 point through float rounding; fixed to the written rule after E2 and E5 had been seen,
both versions reported). Proposal 6.6's "freeze at the end of week 4,
before the main grid runs" holds for E2 and E4; it does not hold for E1, E3 and the two
1% E5 conditions, which are labelled above.
