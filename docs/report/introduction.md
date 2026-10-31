# Introduction and contribution (first draft, Hiba side; both own it, proposal 9.5)

Numbers come from `results/summary/` (E2 from #28, E3 at 5% and 10% from #21, E4 from
#25). The contribution claim follows the novelty check
(`docs/literature/novelty-check.md`, repeated at G2) and is meant to stay this narrow.

## The problem

A deletion request asks that a trained model behave as if some training examples had
never been seen. The reference answer is to retrain without them, which is exact by
construction and too expensive to repeat for every request. Approximate unlearning
methods (fine-tuning on the retained data, gradient ascent on the forget set as in
NegGrad+, teacher-student schemes as in SCRUB) cost a small fraction of a retrain, but
whether they reach the retrained model's behaviour is an empirical question, and the
answer depends on a choice every iterative method leaves open: **when to stop**.

Stopping too early leaves the forget set looking like training data; stopping too late
over-unlearns, and the forget set then looks less familiar than it would to a retrained
model, which is itself a membership signal. In published evaluations the number of steps
is tuned against a retrained model, the very oracle that unlearning is meant to avoid.
Hayes et al. (2024) show that per-example stopping criteria fail and that
population-level membership attacks overstate forgetting, and Mavrothalassitis et al.
(2025) name the missing "stopping criterion" as a reason ascent-based methods fail.
SCRUB+R (Kurmanji et al. 2023) avoids the oracle by rewinding, after a full run, to the
checkpoint whose forget error is closest to the error on held-out examples of the same
classes. A practitioner who cannot retrain needs a rule that decides online, from data
they have.

## What we do

We study the question where retraining is affordable, so that every decision can be
audited against oracles: Fashion-MNIST, a small CNN (421,642 parameters) and an L2
logistic regression, on laptop CPUs. Every unlearned model is compared with retrained
models from fresh seeds, and every similarity number is shown next to the
retrain-vs-retrain noise floor, since two retrains are not identical either. The
protocol, hypotheses and success criterion were written down before the confirmatory
runs (`docs/protocol.md`); every rule changed after a measurement is recorded and
disclosed (decisions 0004-0014).

On this testbed we propose and test **matched-reference stopping (MRS)**. At every check,
the unlearning model's losses on the forget set are compared with its losses on
never-seen calibration examples (H_cal) of the same class and the same difficulty
quintile; the stratified AUC of that comparison is the gap g. The run stops once |g| has
stayed within a tolerance band for two consecutive checks, rewinds to the checkpoint
with the smallest |g| on overshoot, and does the same if accuracy on a retained probe
drops by more than one point or the reference losses drift too far. The band and the
drift guard are calibrated once, on a development condition; nothing in the rule uses a
retrained model at deployment.

## Contribution, scoped

1. **A stopping rule that is method-agnostic, online and validated against oracles.**
   MRS extends SCRUB+R's idea, a class-matched held-out reference in place of a retrained
   model, from a rewind after a full run of one method to an online rule for several.
   Retrain-free stopping or selection rules also exist, each tied to its own method or
   setting: MU-Mis (Cheng et al., ICLR 2026) and PURGE (2026) stop their own objectives,
   MASC (2026) does so for language models, and UnAct (2026) selects an operating point
   offline for class removal, where a retrained model's forget accuracy is known to be
   zero. Held-out references have been used as unlearning *objectives*
   (Reference-Guided MU, Mirlach et al. 2026; RAUL, Khosrowshahli et al. 2026), and a
   rank test against never-learned probes as a *post-hoc screen* of finished language
   models (Yang & Yeung 2026). To our knowledge, after screening the papers citing SCRUB,
   Hayes et al. and Zhao et al. (`docs/literature/novelty-check.md`), MRS is the first
   rule that combines four properties: one rule for several iterative methods
   (fine-tuning, NegGrad+, SCRUB); per-example losses compared with never-seen references
   matched on class and difficulty, by a stratified AUC rather than one aggregate error; a
   tolerance from a permutation test, held for two checks; and an evaluation of every stop
   against retraining oracles. A retrain-free stopping rule is not new by itself; this
   combination is the claim.
2. **An oracle-audited comparison at small scale.** Fine-tuning, NegGrad+ and SCRUB
   against retraining on random and atypical forget sets of 1-10% (E2), with population
   and per-example ensemble membership tests on the same models (E4), costs counted in
   example passes and seconds, and the result replicated on three machines.
3. **A positive control.** For the L2 logistic regression, one Newton step from the
   original optimum is compared with the exact retrained optimum, so the pipeline is
   shown to recognise near-exact unlearning when it happens.

No result here is a formal guarantee of forgetting for the CNN, and no claim of legal
compliance is made (`limitations.md`).

## What we find so far

- **Methods vs retraining at random 1%** (E1, timing laptop, 3 seeds; the primary metric,
  W1 of log(1 + loss) on the forget set, as the excess over a second retrain with a paired
  bootstrap interval): NegGrad+ is not measurably further from retraining than a second
  retrain on any of the three seeds (excess +0.009, -0.004, +0.014, every interval
  containing 0), at 7.8% of a retrain's passes. This depends on the weights: on the cloud
  machine, NegGrad+'s raw-W1 interval contained 0 on one seed of three. Fine-tuning stays
  measurably far on every seed, and SCRUB as tuned reaches the noise level on one seed,
  where it loses the most retained accuracy (2.65 points). The ranking NegGrad+ < SCRUB <
  fine-tuning is the same on three machines, each against its own noise floor.
- **The membership signal at 1% is small.** The original model's loss AUC on the forget
  set is 0.517-0.545 against 0.501-0.530 for the retrained model, so gate G1 as written
  failed on every machine; the restated tail-share statistic (decision 0005, post hoc)
  separates them on every seed. Small deletion requests are hard to audit with
  population attacks, the regime RQ4 asks about.
- **Close on average is not the same as forgotten** (E4, 16 models per side, 8 vs 8,
  cloud; #25). A per-example likelihood-ratio test still detects NegGrad+ on the forget
  set: accuracy 0.556 at random 1% and 0.636 at atypical 1%, against 0.510 and 0.503 for
  retrained models compared with each other, although NegGrad+ is within the
  single-model noise floor above. Population-level closeness to retraining is necessary,
  not sufficient, which is the reason for auditing against retraining oracles. Paired
  intervals for these differences are pending (`e4.py`).
- **The positive control works, and its cost grows with the request.** Newton removal
  closes 96.4% of the distance to the exact optimum at 1%, 93.0% at 5% and 88.6% at 10%;
  a request costs 2.2%, 6.5% and 12.5% of a retrain in FLOPs, and more than a retrain
  once the full-data Hessian it needs is counted (103-124%), as RQ5 predicted (E3,
  decision 0014).
- **Beyond 1%, the transferred budgets buy almost no forgetting** (E2, timing laptop, 3
  seeds per cell). At random 5%, NegGrad+ leaves forget accuracy at 0.988 (original 0.997,
  retrained 0.928). Atypical forget sets are 4-5x farther from retraining than random ones
  of the same size. Our SCRUB diverges to NaN weights at 5% and 10% in all 12 runs: its
  dev-tuned max pass does not transfer (decision 0015).
- **MRS does not meet its pre-registered criterion** (section 7.5), neither at 1% nor on
  the four conditions not seen at the freeze, which decide the verdict:
  - At 1% (E5, random and atypical, 6 runs per method), the primary variant closes 59% of
    the fixed-to-oracle gap for fine-tuning but at more compute than the fixed budget. It
    ends farther from retraining than the fixed budget for NegGrad+ (-370%) and SCRUB
    (-179%). The utility guard ends all 6 SCRUB runs and 4 of 6 NegGrad+ runs, before they
    have moved far from the original.
  - On the unseen conditions (random and atypical 5% and 10%, 12 runs per method;
    `e5_unseen_conditions.md`), MRS recovers 87% of the oracle's improvement for NegGrad+,
    but at 18.9% of a retrain against the fixed budget's 8.3%. The transferred budget is
    too short there: the oracle checkpoint is at the 2x cap in 7 of 12 runs. Fine-tuning has
    almost nothing to close, since its gap is below the noise floor in 7 of 12 runs. SCRUB
    fails by divergence.
  - What the result shows is less about the indicator than about how fixed budgets transfer
    across deletion sizes. A longer cap is studied as an exploratory, post-hoc analysis
    (decision 0016) and does not change the verdict.
- **Difficulty matching is what makes the rule work on atypical deletions** (H7d, unseen
  conditions). On random sets, class-only and class x difficulty matching take the same
  decisions in all 12 runs. On atypical sets, class-only matching stops at the first check
  on overshoot in all 12 runs, while class x difficulty keeps going and closes 89% of the
  gap for NegGrad+.

## Outline

Section 2 relates MRS to the work above; section 3 describes models, methods, cost
accounting and the controller (`methods.md`); section 4 the evaluation protocol and the
noise floor; section 5 the results (methods vs oracles, membership, cost, MRS); section 6
the limitations (`limitations.md`); section 7 concludes.
