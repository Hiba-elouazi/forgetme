---
title: "ForgetMe: when to stop unlearning"
subtitle: "A retrain-free stopping rule, audited against retraining oracles"
author: [Hiba El Ouazi, Nourhane Elhouari]
lang: en
---

# Abstract {-}


Approximate unlearning methods are iterative, and when to stop them is usually tuned
against a retrained model, the very oracle they are meant to avoid. We study this on a
testbed small enough to retrain for every condition. It uses Fashion-MNIST, a
421,642-parameter CNN and an L2 logistic regression, all on CPUs (two laptops and a
cloud container). Every
similarity number is reported against the distance between two retrained models (the
noise floor), and the protocol, hypotheses and success criterion were frozen before the
confirmatory runs.

**Methods against retraining.** At a random 1% deletion, NegGrad+ ends 1.6 noise floors
from retraining on the forget set's loss distribution (0.8-2.2 across seeds). On
16-model ensembles, a per-example likelihood-ratio test still separates it from
retraining (+0.046 [+0.024, +0.071]), and so does a population loss attack on the same
models (+0.021 [+0.013, +0.029] AUC); no method reaches retraining by either. At 5% and
10%, with budgets tuned at 1%, the methods stay 14-29 floors away on average, against
16-32 for the untouched model, and SCRUB as tuned diverges in 12 of 12 runs. On
atypical deletions the untouched model is four to five times farther from retraining
than on random ones of the same size in absolute distance (1.3-3.3 times in noise
floors), and every method leaves more behind.

**A retrain-free stopping rule.** Matched-reference stopping (MRS) compares the forget
set's losses with never-seen examples of the same class and difficulty. Its
pre-registered criterion is **not met**, at 1%, on all six conditions, or on the four not
seen at the freeze. There, NegGrad+'s MRS recovers 89% of the oracle's improvement, but
at 19.2% of a retrain against 8.3% for the transferred budget. The indicator puts 18 of
18 untouched models on the member side, and 34 of 36 retrained draws inside its band
under a rule set after seeing the data (28 of 36 otherwise). Matching on
difficulty was necessary: without it, MRS stops every unseen atypical run at its first
check.

**A positive control.** For logistic regression, one Newton step closes 89-96% of the
distance to the exact retrained optimum on average (83.5% on the worst seed), at
2.2-12.5% of a retrain per request once the Hessian, which costs about one retrain, is
precomputed.

No result is a formal guarantee of forgetting for a neural network.

# 1. Introduction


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
disclosed (decisions 0004-0020).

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
   (fine-tuning, NegGrad+, SCRUB as tuned); an online decision without a retrained model
   at deployment; never-seen references matched on class and difficulty, compared by a
   stratified AUC rather than one aggregate error; and every stop audited against
   retraining oracles, on a testbed small enough to retrain for every condition. A
   retrain-free stopping rule is not new by itself; this combination is the claim.
2. **An oracle-audited comparison at small scale.** Fine-tuning, NegGrad+ and SCRUB
   against retraining on random and atypical forget sets of 1-10%, with population
   and per-example ensemble membership tests on the same models (E4), costs counted in
   example passes and seconds, and the 1% comparison replicated on three machines.
3. **A positive control.** For the L2 logistic regression, one Newton step from the
   original optimum is compared with the exact retrained optimum, so the pipeline is
   shown to recognise near-exact unlearning when it happens.

No result here is a formal guarantee of forgetting for the CNN, and no claim of legal
compliance is made (section 6).

## What we find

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
  separates them on every seed. Small deletion requests are hard to audit with a single
  model's population attack; averaged over E4's 16-model ensembles, the same attack
  separates every method from retraining (`e4_ensembles_population.md`).
- **Close on average is not the same as forgotten** (E4, 16 models per side, 8 vs 8,
  cloud). A per-example likelihood-ratio test still detects NegGrad+ on the forget
  set: accuracy 0.556 at random 1% and 0.636 at atypical 1%, against 0.510 and 0.503 for
  retrained models compared with each other (paired excess +0.046 [+0.024, +0.071] and
  +0.133 [+0.108, +0.159]), although NegGrad+ is within the single-model noise floor
  above. A single model's population-level closeness to retraining is not sufficient,
  which is the reason for auditing against retraining oracles. No method reaches retraining example by
  example; against the original on the same points, NegGrad+ removes a measurable part
  (about 40% of the original's excess), fine-tuning and SCRUB nothing measurable at random
  (`e4_intervals.md`).
- **Beyond 1%, no method gets close at its transferred budget** (E2, five cells, timing
  laptop). At random 5% NegGrad+ leaves the primary distance at 0.083 against the
  original's 0.095, with a noise floor of 0.006 (14.3 and 16.4 floors, `e2_grid.md`);
  the budgets tuned at 1% are fixed numbers of steps, so each forget example is seen 15
  and 7.5 times at 5% and 10% instead of 75. SCRUB as tuned diverged
  in every run at 5% and 10% (decision 0015). On atypical sets the original is 4-5 times
  farther from retraining than on random ones of the same size (`e2_grid.md`).
- **The positive control works, and its cost grows with the request.** Newton removal
  closes 96.4% of the distance to the exact optimum at 1%, 93.0% at 5% and 88.6% at 10%;
  a request costs 2.2%, 6.5% and 12.5% of a retrain in FLOPs, and more than a retrain
  once the full-data Hessian it needs is counted (103-124%), as RQ5 predicted (E3,
  decision 0014).
- **MRS does not meet its pre-registered criterion at 1%** (E5, random and atypical 1%,
  6 runs per method): with the primary variant it closes 59% of the fixed-to-oracle gap
  for fine-tuning but at more compute than the fixed budget, and ends farther from
  retraining than the fixed budget for NegGrad+ (-295%, -370% before decision 0020) and
  SCRUB (-179%). The utility guard ends all 6 SCRUB runs and 4 of 6 NegGrad+ runs, before
  they have moved far from the original; fine-tuning runs to the cap in 5 of 6. **On the
  four conditions not seen at the freeze, the criterion is not met either**
  (`e5_unseen_conditions.md`): NegGrad+ recovers 89.1% (86.7% before 0020) of the
  oracle's improvement but at more compute than its too-short transferred budget (19.2%
  (18.9%) against 8.3% of a retrain), fine-tuning has almost nothing to close, and SCRUB
  diverged. Difficulty matching behaves as predicted (H7d): without it,
  MRS stops every atypical run at its first check. It is reported as a negative result,
  with the indicator's calibration and validity measured (section 5.3).

## Outline

Section 2 relates MRS to the work above; section 3 describes models, methods, cost
accounting and the controller; section 4 the evaluation protocol and the noise floor;
section 5 the results (privacy and utility, cost, MRS validation); section 6 the
limitations; section 7 concludes, with every pre-registered hypothesis and its verdict.
Appendix A lists where every number comes from and how to rebuild it; appendix B lists the
decision records.

# 2. Related work

How each paper was read is marked, from the novelty check and the full-text reading of 29
October (`docs/literature/novelty-check.md`); quotes are the ones checked against the texts:
- (a) read from its abstract only: MASC, HAMU, CUD and the memorization study;
- (n) MU-Mis's stopping rule as described by a third-party notes page;
- (p) cited from the proposal, not re-read for this section: Hayes et al., Georgiev et al.,
  Carlini et al., Zhao et al.;
- (c) cited from the novelty check, not re-read for this section: Watson et al.

Every other paper was read in full.

## Evaluating approximate unlearning against retraining

Retraining without the forget set is the reference that approximate methods are measured
against, and the measurement is harder than it looks.

- **Hayes et al. (2024)** (p) show that population-level membership attacks overstate
  forgetting, that per-example stopping criteria fail, and that a fair audit needs
  per-example tests against retrained models (U-LiRA).
- **Georgiev et al. (2024)** (p) compare ensembles of unlearned and retrained models example
  by example through their margins (KLoM). Our E4 uses a Gaussian ("lite") version of KLoM
  and a size-matched leave-one-out likelihood-ratio test in the spirit of U-LiRA and of
  Carlini et al. (2022) (p).
- **Mavrothalassitis et al. (2025)** find that gradient-ascent methods fail to forget, name
  the missing "stopping criterion", and warn that MNIST and Fashion-MNIST are close to
  degenerate for this evaluation, because original and retrained models stay "too similar on
  forget points". Our failed gate G1 is the same observation (section 6).
- Retrain-free **verification** has been proposed as a post-hoc audit:
  - a statistical membership estimate of the share of forget features that look like
    non-members (SMI, Sun et al. 2026);
  - a split-half independence test against member and non-member references (Zhang et al.
    2026);
  - a reference-based audit across methods (RULER, Cosma & Finke 2026).

  None of them is used to decide when to stop.
- **Benchmarks against oracles.** D'Angelo et al. (2026) evaluate methods against a
  retrained "Gold" model and note "no clear strategy for hyperparameter selection". Ye
  (2026) benchmarks unlearning in finance with 3,200 paired reference-oracle comparisons
  (including 200 placebo pairs) and argues that "a model owner cannot locate the exact
  target without retraining". That is the counter-position MRS is tested against, and the
  reason every MRS stop here is validated against oracles.

We follow this line: every unlearned model is compared with retrained models from fresh
seeds; every similarity number sits next to a retrain-vs-retrain noise floor; membership is
measured by population attacks and per-example ensemble tests on the same models.

## When to stop: rules that avoid the oracle

| Work | Setting | What decides the stop | Retrained model needed at deployment? |
| --- | --- | --- | --- |
| SCRUB+R (Kurmanji et al. 2023) | image classifiers, SCRUB | after the full run, rewind to "the checkpoint where the forget error is closest to" the error on held-out examples of the same classes | no |
| MU-Mis (Cheng et al., ICLR 2026) (n) | image classifiers, its own objective | the sensitivity of a non-target logit recovers past a ratio of its initial value | no |
| PURGE (Jawandhia et al. 2026) | class forgetting, its own projected method | a retain-loss budget and a forget-accuracy target | no |
| MASC (2026) (a) | language models, its own margin objective | the forget-token logit gap is small on enough positions | no |
| UnAct (Muizz et al. 2026) | class removal, three methods | offline selection of an operating point on a grid | no, because a removed class's retrained accuracy is known to be 0 |
| HAMU (2026) (a) | images and text, constrained optimization | not a stopping rule: a forget-retain similarity signals when "stopping should be considered" | – |
| **MRS (this work)** | **image classifier; fine-tuning, NegGrad+, SCRUB as tuned** | **online: the stratified AUC of forget losses against never-seen references matched on class and difficulty stays within a permutation-test tolerance for two checks** | **no (the band and drift guard are calibrated once on a dev condition that uses one); every stop is audited against retraining** |

SCRUB+R is the closest prior art: it already used a class-matched held-out reference,
without retraining, to choose a checkpoint. MRS extends that idea in five ways:

- it decides online rather than after a full run;
- it compares per-example loss distributions (a stratified AUC) rather than one aggregate
  error;
- it matches on difficulty as well as class;
- its tolerance comes from a permutation test and must hold for two checks;
- one rule serves three methods: fine-tuning, NegGrad+ and SCRUB as tuned (not its max-min
  mechanism, 0013). Beyond 1% SCRUB diverged, so there the rule was exercised on two.

MU-Mis, PURGE and MASC stop their own objectives; HAMU gives a signal, not a rule; UnAct
relies on class removal, where the target is known. **A retrain-free stopping rule is
therefore not new by itself; the combination is the claim** (section 1).

## Held-out references as objectives

Two recent methods train toward what never-seen data looks like, instead of using it to
stop:

- **Reference-Guided MU** (Mirlach, Laguna & Vogt 2026) distils forget-batch predictions
  toward those of a class-matched held-out batch, for a fixed number of epochs.
- **RAUL** (Khosrowshahli et al. 2026) aligns forget predictions with a reference
  distribution (uniform, or the average prediction on held-out data).

Both share MRS's target, forget examples that behave like unseen ones, but neither matches
on difficulty or decides when to stop. MRS could stop either of them; that would be a fourth
method for the rule, left as future work.

A third route avoids stopping altogether: Dine & Furon (2026) correct logits in closed form
from class-conditional proxies, which "requires no rewind or stopping criterion".

## Rank tests and what small requests allow

Yang & Yeung (2026) screen finished language models with a one-sided Mann-Whitney test
against never-learned probes of the same type. This is the same statistic family as MRS's
gap, used post hoc rather than online. Their Proposition 1 bounds what an exact one-sided
rank test with Holm correction over several candidates can reject ("the smallest attainable
p-value is 1/C(m+n, m)"); in their words "the constraint is combinatorial rather than
statistical", and at m = n = 40 it is "satisfied by a wide margin". It is related to, but
not the same as, the limit we measure on small forget sets, which is statistical power: at 50
forget examples, the dev study told 42% of originals apart from retraining (decision 0007),
and H7a 17-30% on random sets (`h7a_calibration.md`).

## Difficulty, memorization and matched references

- **Watson et al. (2022)** (c) calibrate membership scores by per-example difficulty and
  show that this mainly cuts false positives: easy never-seen examples look like members
  under an uncalibrated score. MRS's difficulty strata apply the same idea to the reference
  side, and H7d tests it.
- **Zhao et al. (2024, RUM)** (p) show that unlearning is harder for memorized examples and
  partition the forget set accordingly. Our atypical forget sets are drawn from the hardest
  examples for the same reason.
- **Ravikumar et al. (2026)** find that a single model's final sample loss correlates weakly
  with memorization scores on CIFAR-100 (0.17), more strongly on ImageNet (0.49). Our
  difficulty proxy is cross-fitted instead: each example is scored by a model that did not
  see it. It remains a proxy, and we do not claim more for it.
- **CheckMIABench (Wang et al. 2026)** argues that member and non-member distributions must
  match for a membership test to mean anything. This is the reason for matching references
  at all.
- **Background on memorization and unlearning:** a circuit-based difficulty metric for
  language models (CUD, 2026) (a) and a study of how memorization shapes unlearning (Lee et al. 2026)
  (a). Neither proposes a stopping rule.

## What is new here, in one sentence

To our knowledge, MRS is the first stopping rule that combines four properties:

1. one rule for several iterative methods (fine-tuning, NegGrad+, SCRUB as tuned);
2. an online decision without a retrained model at deployment;
3. never-seen references matched on class and difficulty, compared by a stratified AUC
   rather than one aggregate error;
4. every stop audited against retraining oracles, on a testbed small enough to retrain for
   every condition.

Its pre-registered success criterion was not met, and the reasons are reported
(section 5.3).

# 3. Methods


## Models

**CNN.** Two 3x3 convolutions with padding 1 (32 and 64 channels), each followed by ReLU
and 2x2 max-pooling, a dense layer of 128 units and a 10-way output: 421,642 parameters.
SGD with momentum 0.9, batch 128, weight decay 5e-4, a cosine schedule over 20 epochs,
no augmentation and no dropout, so that training examples are memorized measurably. 20
epochs is the smallest count above 99.5% training accuracy (99.55-99.75% on seeds 0-2);
held-out accuracy is the same at 15, 20, 25 and 30 epochs (92.7-93.0% on H_cal), so the
extra epochs add memorization, not generalization (decision 0004). Training is seeded
and bit-reproducible on a given machine and thread count; every retrained model uses a
fresh derived seed, so it is an independent draw from retraining.

**Logistic regression (convex track).** Multinomial, on 14x14 average-pooled images plus
a constant input, 1,970 parameters, with a summed cross-entropy and an L2 penalty of 1.0
on every parameter including biases; without the penalty on biases the softmax Hessian is
singular. Originals and retrained models are fitted to the unique optimum: L-BFGS, then
Newton steps with backtracking to a gradient norm below 1e-8. Undamped Newton diverged
at small penalties (gradient norm 3.7e5 at l2 = 1e-3), which is why the steps backtrack.

## Unlearning methods

All iterative methods share one loop: the input model is copied, never modified; batches
come from seeded permutations; every K = 50 steps the loop checkpoints and, if a
stopping monitor is attached, asks it to continue, stop or rewind; every pass is counted.
A step is one retained mini-batch of 128 (NegGrad+ adds one forget batch per step).

- **Retraining** (exact; the oracle): training from scratch on D \ F with a fresh seed.
- **Fine-tuning**: SGD on retained batches only; relies on catastrophic forgetting.
- **NegGrad+** (Kurmanji et al. 2023): minimizes beta · CE(retain) − (1 − beta) · CE(forget).
- **SCRUB** (Kurmanji et al. 2023): a student initialized from the original moves away
  from the frozen teacher on forget batches (max-steps: one full pass over F at the start
  of each of the first `max_epochs` epochs) and stays close to it while fitting labels on
  retained batches (min-steps); distillation at temperature 4 with alpha 0.001 and gamma
  0.99, the authors' defaults. Checked against the authors' code: given the same batches,
  our updates match theirs to 1e-6 (decision 0013). The first max pass happens while the
  student still equals the teacher, where the KL gradient is zero, so with one max epoch
  (our tuned setting) and a 1% forget set SCRUB takes no effective max-step and acts as
  distillation-regularized fine-tuning. With larger forget sets the pass is longer and
  amplifies the float-level KL about six-fold per batch: at 5% and 10% it diverges to NaN
  weights within 16-18 batches (decision 0015). Settings with effective max-steps lost more than 1 point of
  retained accuracy on the dev condition. With the authors' own configuration (lr 5e-4,
  batches 512 / 256, 3 epochs) SCRUB does not move on our dev condition (W1 0.235, as the
  original's).
- **SSD**, Selective Synaptic Dampening (Foster et al. 2024), the stretch method
  (decision 0018), added after gate G3 was met early, under the proposal's clause and
  after the core results had been seen. No training: two importance passes give, per
  weight, the mean over mini-batches of the squared gradient of the batch-mean
  cross-entropy, over D = R + F and over F. A weight whose forget importance exceeds
  alpha times its full-data importance is multiplied by min(1, lam x imp_D / imp_F), so
  weights only shrink. Matched bit for bit against the authors' code on synthetic data.
  SSD makes one decision, not a sequence, so MRS does not apply: it is outside E5 and the
  criterion.
- **Newton removal** (convex track; Guo et al. 2020, without loss perturbation): one
  Newton step on the retained objective from the original optimum, with the retained
  Hessian obtained as the precomputed full-data Hessian minus the forget set's. It closes
  93.9-97.9% of the distance to the exact retrained optimum and cuts the retained
  gradient norm 22-34x at random 1%; removing a single example is near-exact (over 100x),
  as a second-order step should be.

**Tuning.** Each method was tuned once, on a dev condition (random 1% under its own seed)
where the retrained model may be used: every checkpoint of 21 settings was scored, and
the setting and budget with the smallest W1 to the retrained model were kept, subject to
losing at most 1 point of retained accuracy (decision 0006). The result is frozen and
transferred unchanged to every condition: fine-tuning lr 0.01 for 450 steps; NegGrad+ lr
0.01, beta 0.95, 300 steps; SCRUB lr 0.02, one max-epoch, 774 steps (re-tuned after a
fix to its max pass, decision 0013; a near-tie with 550 steps on a noisy curve). At the
authors' learning rate (5e-4) SCRUB did not move at this scale.

SSD was tuned the same way on its own grid (alpha 1-50 x lam 0.1-1, 18 settings, fixed
before any SSD run; decision 0018): alpha 2, lam 1, which closes 35% of the original's
distance to the dev oracle above the noise floor, 0.0006 inside the 1-point limit. This
is off the authors' setting (alpha 10, lam 1), which barely moves the model on random
examples (0.0914 against the original's 0.0932). On atypical forget sets
the same alpha selects 38-62% of the weights instead of about 6%, because atypical
examples' gradients are larger than average, and the model collapses: a transfer
failure of the tuned setting, like SCRUB's at 5-10%.

## Cost accounting

Compute is counted in example passes: one forward-backward pass of one example counts 1;
a forward-only pass (a teacher output in SCRUB, a monitor check, an evaluation inside
the loop) counts 1/3, since a backward pass costs about two forwards. Logistic
regression reports FLOPs instead, because its cost is dominated by the Hessian (213
GFLOP for the full-data Hessian, built once per original model; 4.7 GFLOP per removal
request). Costs are reported relative to retraining the same seed, which makes them
hardware-independent: at random 1% the transferred budgets cost 5.8% (fine-tuning), 7.8%
(NegGrad+) and 13.4% (SCRUB at its re-tuned 774 steps, decision 0013) of one retraining.
SSD's two importance passes cost |D| + |F| example passes, 5.1%, 5.5% and 6.1% of a
retraining at 1%, 5% and 10%; the full-data pass does not depend on the request, so a
deployment could compute it once per original model, as Newton removal's Hessian, and a
request would then cost 0.05-0.56% (decision 0018). Wall-clock is the median of three
repeated unlearning runs at a fixed thread count on one laptop. Peak memory is the
largest resident set (Windows: working set) during the job itself, sampled every 10 ms,
and exact whenever the job sets a new peak for the process; the resident set at the
job's start is reported next to it, so the memory the job itself added can be read off.
A process-lifetime peak would give every job after the heaviest one that job's memory,
since the runner runs every job in one process. tracemalloc, which the
proposal names, is not used: it does not see torch tensors and it slows the timed code.

## The MRS controller

Matched-reference stopping turns the indicator's signed gap g_t (section on the
indicator: forget examples vs never-seen H_cal examples matched on class, or class and
difficulty quintile, scored by the current model) into a decision at every check. The
rules (proposal 7.3, decisions 0008 and 0009):

1. Stop when |g_t| ≤ epsilon at two consecutive checks.
2. If g_t < −epsilon (forget examples now look worse than never-seen ones: overshoot),
   rewind to the checkpoint with the smallest |g| so far and stop.
3. Drift guard: if the references' mean loss has risen by more than delta_M above the
   original model's at two consecutive checks, rewind and stop.
4. Utility guard: if accuracy on a fixed 1,000-example retained probe falls more than 1
   point below the original's, rewind and stop. Until decision 0020 the code also fired
   on a drop of exactly 1 point (10 of 1,000 examples; float rounding made
   0.995 - 0.985 exceed 0.01); this was found and corrected after E2 and E5 had been
   seen, 17 of 504 MRS arms moved, the criterion's verdict did not, and both versions are
   reported.
5. Hard cap: twice the transferred budget.

**Calibration, on the dev condition only.** epsilon = max(tau of the run's first check,
\|g\| of the retrained dev model for that variant), where tau is the 95th percentile of \|g\|
under 1,000 within-stratum permutations, so the band shrinks as forget sets grow.
delta_M is the largest reference drift that legitimate unlearning reaches on the dev
condition before each method's best dev checkpoint: 0.0445 (0.0476 before SCRUB's fix,
decision 0013). Its first, pre-registered
value (twice the drift between the original and a retrained dev model, 0.0021) fired at
the first check in all 36 MRS cases of the first E5 run, because ordinary unlearning
moves the reference loss 5-20x more; it was replaced after that run, and the change is
disclosed (decision 0009).

**One rule, two uses.** The decision is a pure function of the per-check history, and
the same function runs online inside the unlearning loop and offline over recorded
trajectories, so the stopping arms of E5 cannot disagree with what the live controller
would have done (tested: rewinds restore checkpoints bit-identically, and the offline
replay matches the online run).

## E5 arms

Each method runs once per (condition, seed) to its hard cap with a checkpoint every 50
steps; per-example losses on F, H_cal and the retained probe are stored at every
checkpoint, and every stopping arm is replayed from them without re-running unlearning:

| Arm | Checkpoint | Charged |
| --- | --- | --- |
| Fixed budget | the transferred dev budget | passes up to it |
| Oracle (upper bound, unavailable in practice) | smallest primary distance (W1 of log(1 + loss), decision 0010) to the retrained model | passes up to it |
| SCRUB+R-style rewind | after the full run, forget error closest to the final model's class-matched H_cal error | the full run |
| MRS (class, or class x difficulty; AUC or tail statistic; utility guard 1 point, or 2 as sensitivity) | the controller's decision | passes up to the deciding check, plus monitor passes |

A rewind ends at an earlier checkpoint but is charged up to the check that triggered it.
The pre-registered success criterion compares the primary MRS variant (class x
difficulty strata, AUC statistic; decision 0007) against the fixed budget and the oracle
on the primary distance, as a ratio of means over all (condition, seed) runs, at no more
compute than the fixed budget on any run (protocol, decisions 0009 and 0010). Raw W1 (with
its own oracle), the other three variants and a 2-point utility guard are declared
sensitivity analyses (0012), reported separately and never part of the verdict.

# 4. Evaluation protocol

How every unlearned model is judged. The authoritative version is `docs/protocol.md`
(frozen 29 Oct); this section explains it for a reader and gives the reasons. Decision
numbers refer to `docs/decisions/`.

## Data and access rules

Fashion-MNIST with frozen splits (`splits/v1.json`):
- D_train: 50,000 examples, which the models are trained on;
- H_cal: 5,000 never-seen examples that MRS may use as references;
- H_eval: 5,000 never-seen examples kept for evaluation (membership attacks);
- the test set: 10,000 examples;
- a pool P of 20,000 examples inside D_train, for E4.

Normalization constants come from H_cal only. Code that trains, unlearns or stops a run
never reads H_eval or the test set; a test enforces this for `models/`, `unlearning/`,
`calibrate/`, `tune.py` and `stopping.py`. Settings, budgets and thresholds are tuned on
a separate development condition only (a random 1% forget set drawn under its own seed),
where the retrained model may be used. Every other condition sees them frozen.

**Forget sets** are random or atypical, at 1%, 5% and 10% of D_train (500, 2,500 and 5,000
examples). Atypical sets are drawn uniformly from the hardest fifth of each class under a
cross-fitted difficulty proxy. Two half-size models are trained per seed, and each example
is scored by the model that did not see it. The sets are class-balanced like D_train, so
difficulty and class are not confounded. As a consequence, about 40% of an atypical 1% set
has a low loss, because easy classes have no truly hard examples (0007).

## The oracle and the noise floor

The reference for "as if never trained on F" is a model **retrained from scratch** on
D_train without F, from a fresh seed. Two retrained models are not identical, so every
similarity number is shown next to a **noise floor**: the same quantity between a second,
independently seeded retrain and the first. A method is "as close as retraining" on a
metric when its distance to the retrained model is not measurably larger than the second
retrain's. This is tested with a **paired bootstrap over the forget examples**: both
distances are computed on the same resampled examples, and an interval of the excess that
contains 0 means no measurable difference. The runner trains a noise-floor retrain for
every seed, so every seed has its own floor (decision 0015, "Also found"). The
protocol still says seed 0 only.

One second retrain is itself a noisy reference. On the development condition, five
retrains give ten retrain-vs-retrain distances, whose spread is reported with the primary
metric (0010).

## Primary metric

The primary metric is the 1-Wasserstein distance between the distributions of log(1 + loss)
on the forget set, unlearned vs retrained model (0010). It replaced two earlier choices,
each after a measurement on the development condition:

| Metric | Separation of the original from retraining (smallest signal / largest noise, 5 retrains) | Why not |
| --- | --- | --- |
| KS (proposal) | 0.92 | below 1: the original sits inside the retrain-vs-retrain spread |
| Raw W1 (0006) | 3.3 | carried by a handful of exploding losses (10 of 500 examples hold 57% of it) |
| **W1 of log(1 + loss) (0010)** | **4.6** | kept: it is sensitive to how far losses move, but bounded for exploding ones |

Raw W1 and KS are still reported, and raw W1 is a declared sensitivity analysis (0012).
Both changes came before any E5 or E2 data and are disclosed as deviations from the
proposal.

## Secondary measurements

- **Utility:** accuracy and loss on F, on the retained set and on the test set.
- **Population membership attacks:** loss, top-1 confidence and entropy thresholds, scoring F
  against H_eval. Each gives an AUC with an example-bootstrap 95% interval and the TPR at 1% FPR.
  The target is the **retrained model's AUC**, not 0.5. On atypical sets it is far below
  0.5, because hard examples have higher losses than typical never-seen ones.
- **Per-example ensemble tests (E4):** 16 originals trained on P and 2 × 16 models retrained
  without F, with every method applied to every original. The scores are KLoM-lite (a Gaussian
  KL between the two ensembles' margins on an example) and a leave-one-out likelihood-ratio
  test (LRT).
  - The LRT is size-matched: holding out a model on one side also leaves one out of the
    other side's fit. Without this, two halves of the same retrained ensemble scored 0.42
    instead of 0.5 in the pilot (0011).
  - Every comparison is 8 vs 8 models, cross-fitted. The reference compares two halves of the
    retrained ensemble, and every ensemble is reported against it with a paired interval
    over examples. Each method is also compared with the original and with the other
    methods on the same points, and KLoM is given both as a difference of medians and as
    the median of per-example differences.
  - The population attacks are run on the same cached E4 models, so the two audits
    of RQ4 can be compared model for model, on a common scale: the share of the
    original's gap to retraining that a method leaves.
- **Indicator validity and calibration (H7a, H7b):**
  - H7a scores cached originals and retrains against the band of the frozen rule, read from
    the E5 curves, with a signed verdict, and measures power on subsets of each forget set.
    How a condition's bands combine, and that a diverged run has none, were set after
    seeing data (0019, signed by both).
  - H7b correlates |g| with the distance to retraining across checks, next to a
    step-counter baseline. It is descriptive (0017). Its E4 half (|g| against
    KLoM-lite per checkpoint) was specified before measurement and seen since (0017;
    `e4_ensembles_h7b.md`).
- **Cost:** example passes (a forward-only pass counts 1/3); FLOPs for logistic
  regression; wall-clock (the median of 3 timed runs, H4) and peak memory on one
  designated timing laptop (0002).

## Runs, seeds and failures

- **Seeds and machines.** Every E1, E2, E3 and E5 condition has three seeds. E4 has one
  forget set per kind and 16 models per side, and the dev condition one seed. Every
  individual seed is shown, and no significance test is run on three seeds.
- **Timing.** E1, E2 and E3 timings come from the timing laptop. E4 measures privacy and ran
  in the cloud.
- **Replication.** E1 ran on the cloud and on the timing laptop. The per-seed verdicts
  differ: NegGrad+ is within the noise floor on all three laptop seeds, but on the cloud its
  raw-W1 interval excluded 0 on two seeds (`mvp.md`). A third run, on Hiba's laptop,
  used an earlier code version: raw W1 as the primary metric and SCRUB v1
  at 550 steps, before 0013. By mean raw W1, fine-tuning is the farthest from retraining
  and NegGrad+ the closest on all three machines. SCRUB sits between them everywhere, but
  the replication tool flags its column on Hiba's laptop rather than comparing it.
- **Diverged runs.** A run whose weights become non-finite is counted as diverged in every
  column and never averaged or dropped (0015).
- **Changes after seeing data.** Each one is listed in the protocol's deviations, with when
  it was made relative to the data.
- **Limits of the metrics.** Parameter distance is reported for the CNN as a diagnostic
  only, never as evidence of forgetting. No result here is a formal guarantee of forgetting
  for a neural network.

# 5. Results

## 5.1 Privacy and utility (RQ1-RQ4, RQ6)


The atypical 1% condition was seen before the protocol freeze; pooled statements that
include it say so.

All rows are from the timing laptop except E4 (cloud, 0011). Methods run at their
transferred dev-tuned budgets: fine-tuning 450 steps, NegGrad+ 300, SCRUB (max_epochs 1) 774.

### Status of the research questions

| RQ | Prediction (protocol) | Verdict |
| --- | --- | --- |
| RQ1 | At random 1%, NegGrad+ and SCRUB bring population membership to the retrained level; fine-tuning does not | **not supported on E4's ensembles**: no method reaches the retrained ensemble's AUC (NegGrad+ +0.021, SCRUB +0.024, fine-tuning +0.028, all intervals excluding 0); **inconclusive on single models** (E1): a 0.02-AUC gap, too small to rank the methods |
| RQ2 | On test data the methods are inside the noise floor; on the forget set they are not | **supported on the forget set** (exceptions: NegGrad+ on 3 of 3 seeds and SCRUB on 1 of 3 at random 1%); **inconclusive on test data**, except SCRUB at random 1% (2 of 3 seeds) |
| RQ3 | Test-accuracy loss grows with forget-set size and is largest for ascent-based methods | **not supported for fine-tuning and NegGrad+** at the transferred budgets; SCRUB's ascent pass collapses the model at 5% and 10% (0015) |
| RQ4 | Population attacks report less residual signal than per-example ensemble tests | **not supported** on the same E4 models: the population attack also separates every ensemble from retraining, on both forget sets, and leaves a share of the original's gap close to the per-example test's for fine-tuning and NegGrad+ |
| RQ6 | Atypical forget sets leave more residual signal than random ones at equal utility | **supported** in the paired excess on every seed (4.1-4.7x at 5% and 10%); smaller in noise-floor units, and reversed on one seed |

### RQ1: population membership attacks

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

### RQ2: test data vs forget set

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

![Figure 1. Distance to retraining in noise floors: W1 of log(1 + loss) on the forget set over the seed's retrain-vs-retrain distance, per E2 cell and method, one point per seed; the untouched original in grey; 1 = as close as a second retrain (`e2_grid.md`).](figures/fig_e2_floors.png){width=100%}

### RQ3: utility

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

### RQ4: per-example ensemble tests and population attacks, on the same models

E4 compares, example by example, ensembles of 16 unlearned models with 16 retrained ones.
Each ensemble is reported against the retrain-vs-retrain reference, which sits at chance
(LRT accuracy 0.497-0.514). Paired 95% intervals over 200 examples:

| Ensemble (forget set) | LRT accuracy minus reference, random 1% | Atypical 1% |
| --- | --- | --- |
| original | +0.074 [+0.047, +0.102] | +0.232 [+0.200, +0.264] |
| fine-tuning | +0.070 [+0.045, +0.097] | +0.207 [+0.176, +0.240] |
| NegGrad+ | +0.046 [+0.024, +0.071] | +0.133 [+0.108, +0.159] |
| SCRUB (max_epochs 1) | +0.085 [+0.059, +0.112] | +0.174 [+0.145, +0.203] |

![Figure 2. E4, per-example LRT on the forget set: accuracy minus the retrain-vs-retrain reference, with paired 95% bootstrap intervals over examples (16 models per side, 8 vs 8 per comparison; `e4_intervals.md`).](figures/fig_e4_intervals.png){width=100%}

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
  original. Hayes et al. found population attacks reporting less at larger scale;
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

### RQ6: atypical deletions leave more signal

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

### What this section does not claim

These are empirical results on Fashion-MNIST with one small CNN and three methods at
transferred budgets. No result is a formal guarantee of forgetting for a neural network, and
nothing here is a statement about legal compliance.

## 5.2 Cost (RQ5)


RQ5 (protocol): *approximate methods need a small fraction of retraining's gradient
evaluations at 1%; the advantage shrinks as the forget set grows. For logistic regression,
building the Hessian costs about as much as an L-BFGS retrain, so Newton removal pays off
only with a precomputed full-data Hessian, and then its cost grows with forget-set size.*

### E1, random 1%: CNN, timing laptop

Timing laptop (decision 0002): Intel Core (family 6, model 142), Windows 11, 4 threads,
PyTorch 2.14.1 CPU; 28.3 s per 50,000-example epoch in the short E0 calibration, but 37-58 s
sustained in E1 and 19-20 min per retrain in E2. Three seeds; unlearning seconds are
the median of three timed runs of the same job.

| Method | Passes / retrain | Seconds / retrain (seeds 0, 1, 2) | Seconds (seeds 0, 1, 2) | Memory added by the job (MB) |
| --- | --- | --- | --- | --- |
| Retrain (reference) | 100% | 100% | 934, 749, 745 | 203, 184, 0 |
| Second retrain (same job) | 100% | 110%, 114%, 124% | 1,027, 855, 924 | 48, 70, 37 |
| Fine-tune (450 steps) | **5.8%** | 10.0%, 6.6%, 7.6% | 93, 50, 56 | 105, 63, 29 |
| NegGrad+ (300 steps) | **7.8%** | 8.8%, 8.6%, 9.9% | 83, 65, 73 | 94, 57, 71 |
| SCRUB, max_epochs 1 (774 steps) | **13.4%** | 14.9%, 17.4%, 21.9% | 139, 130, 163 | 68, 93, 85 |

- **First half of RQ5 at 1%: supported.** Every approximate method needs 6-13% of a
  retraining's example passes, and 6.6-21.9% of its wall-clock on the timing laptop.
- **Passes are the primary cost; seconds are reported next to them, never alone.** On this
  laptop, wall-clock runs 1.1-1.7 times the pass ratio. Two candidate reasons, neither
  measured: the laptop's own speed varies by more than that factor between runs (28.3 to
  58 s per epoch above), so a ratio of seconds taken at different times inherits it; and
  passes do not count checkpoint writes (every 50 steps) or Python overhead per step, which
  weigh more on a short unlearning run than on a 20-epoch training.
- **Wall-clock is noisy here.** The second retrain is the same job as the retrain and took
  10-24% longer; the three timed runs of one unlearning job spread by up to 40% (SCRUB, seed
  0: 116, 139, 161 s). Some early jobs ran on battery power (`mvp.md`). Differences in seconds below about 25% are not interpreted.
- **SCRUB costs the most** because its re-tuned budget is 774 steps (decision 0013) and each
  step adds a forward-only teacher pass (1/3) to the retained batch.
- **Memory.** Per-job peak working set (sampled every 10 ms, the job's own peak).
  Unlearning adds 29-105 MB to what the process holds when the job starts; retraining adds
  up to about 200 MB. Windows trims working sets between jobs, so the starting level varies
  (seed 2's retrain started at its own peak, hence 0); these numbers say that no method
  needs much memory at this scale, not more.

Across the three machines that ran E1 (`python -m forgetme.reporting.replication`), the pass ratios are identical by
construction; seconds are not compared, since each machine runs other jobs and thread
counts.

### E3: logistic regression at random 1%, 5% and 10%

FLOPs, hardware-independent (seeds 0-2, identical across seeds and machines;
`results/summary/e3_sizes.md`). The retrain's FLOPs count one Newton polish step and not
the L-BFGS warm start, so they are a lower bound and every share is an upper bound.

| Forget set | Request GFLOP (predicted in 0014) | Retrain GFLOP | Request / retrain | Request + Hessian (213 GFLOP) / retrain |
| --- | --- | --- | --- | --- |
| 1% (500) | 4.7 (4.7) | 211 | 2.2% | 103% |
| 5% (2,500) | 13.2 (13.2) | 203 | 6.5% | 112% |
| 10% (5,000) | 23.9 (23.9) | 192 | 12.5% | 124% |

- **Second half of RQ5: supported.** Building the full-data Hessian costs about one
  retrain (101% at 1%), so Newton removal pays off only when the Hessian is precomputed
  once and reused across requests; a request alone is then 2.2-12.5% of a retrain.
- **Its cost grows with forget-set size, as predicted**, and its share grows faster than
  its FLOPs, since a retrain on fewer examples costs less: the FLOPs match the
  predictions exactly, the shares run 0.2 and 1.2 points above them (0014 said "slightly
  more"). Request FLOPs grow x5.1 for x10 examples, because the fixed 2.55-GFLOP solve
  dominates a 1% request.
- Closeness falls as the request grows (distance closed 96.4%, 93.0%, 88.6%): a
  larger request costs more and is also less exact. Seconds: 0.24 to 0.79 s per request on the timing laptop (0002), against 35-69 s per
  retrain.

### E2: pass ratios, predicted before E2 and measured

The transferred budgets are fixed numbers of steps, so a method's passes barely depend on
|F|, while a retrain gets cheaper as the retained set shrinks (20 epochs over |D| - |F|).
The predictions were written before E2 ran, from the budgets alone. The measured ratios
(three seeds, random and atypical cells alike) are identical on every run, since passes do
not depend on the data:

| Forget set | Retrain passes | Fine-tune | NegGrad+ | SCRUB (max_epochs 1) |
| --- | --- | --- | --- | --- |
| 1% (500) | 990,000 | 5.8% (5.8%) | 7.8% (7.8%) | 13.4% (13.4%) |
| 5% (2,500) | 950,000 | 6.1% (6.1%) | 8.1% (8.1%) | 14.3% (14.3%), **diverged in 6 of 6 runs** |
| 10% (5,000) | 900,000 | 6.4% (6.4%) | 8.5% (8.5%) | 15.4% (15.4%), **diverged in 6 of 6 runs** |

Measured (predicted). The 1% row is E1 and atypical 1%.

- **SCRUB at 5% and 10% diverged in all 12 runs** (decision 0015): its max pass
  drives the weights to NaN. Its passes there are compute spent on a run that failed, so
  they are marked diverged, not counted as a cost advantage.
- **Wall-clock on the timing laptop** is 3.6-15.5% of a retrain for fine-tuning and NegGrad+
  across the E2 cells, i.e. 0.6-1.9 times their pass ratio, a wider spread than in E1
  (1.1-1.7x). The laptop's speed varies between runs (above), so seconds stay next to passes,
  never alone.
- **With fixed budgets, the advantage over retraining shrinks only slightly** as |F| grows
  (fine-tuning 5.8% to 6.4%, NegGrad+ 7.8% to 8.5%). But at those budgets, almost no
  forgetting happens beyond 1% (`e2_grid.md`).
- **The cost of getting close to retraining grows with |F|.** On the four conditions not
  seen at the freeze (12 runs per method, `e5_unseen_conditions.md`; brackets are the
  range over the 12 runs, not intervals):
  - NegGrad+: the oracle checkpoint costs 15.8% of a retrain [12.8%, 17.1%], against 8.3%
    for the fixed budget. MRS stops at 19.2% [3.7%, 22.0%] (18.9% before 0020).
  - Fine-tuning: 9.4% [5.0%, 12.1%] for the oracle checkpoint, against 6.2%; MRS 17.1%
    [2.2%, 20.1%] (16.0% before 0020).
  - The budget that comes closest to retraining at 5-10% thus costs 1.5-1.9 times the
    transferred one (fine-tuning 9.4 / 6.2, NegGrad+ 15.8 / 8.3). RQ5's "the advantage shrinks" shows in that cost, not in the fixed
    budget's.
  - Because the 2x cap binds for NegGrad+ (the oracle is at the cap in 7 of 12 runs), 15.8%
    is a lower bound on what reaching its best point costs.
  - **With a 4x cap the bound only moves up** (0016; exploratory, decided after seeing
    E2's results, NegGrad+ only, timing laptop; `x0016_exploratory.md`). The oracle
    checkpoint then costs 32.8% of a retrain [31.0%, 34.1%], about four times the fixed
    budget, and is still at the cap in 8 of 12 runs and one check before it in 4, so the
    cost of NegGrad+'s best point remains a censored lower bound. What it buys: the mean
    distance falls from 0.181 (2x oracle) to 0.095, still 4.8-19.7 noise floors from
    retraining. MRS under the 4x cap stops at 30.0% [3.7%, 43.9%].
- The atypical cells have the same |F| as the random ones, so the same pass ratios; any
  difference in cost-effectiveness between random and atypical sets shows in closeness to
  retraining, not in passes.

### SSD (stretch, decision 0018): a one-shot method

SSD makes one decision, with no training and no stopping point: two importance passes, one
over D = R + F and one over F (section 3), so a request costs |D| + |F| example passes.
Timing laptop, three seeds per cell, random and atypical cells alike; seconds are the median
of three timed runs, against the same seed's retrain (`e2ssd_*` rows):

| Forget set | Passes / retrain, measured (predicted in 0018) | With the full-data importances precomputed (computed) |
| --- | --- | --- |
| 1% (500) | 5.1% (5.10%) | 0.05% |
| 5% (2,500) | 5.5% (5.53%) | 0.26% |
| 10% (5,000) | 6.1% (6.11%) | 0.56% |

- **Seconds:** 40-85 s per request (median 50 s), 3.5-11.5% of the same seed's retrain;
  the job added 0.3-186 MB of memory. As in E1, seconds stay next to passes, never alone.
- **The full-data pass does not depend on the request**, so a deployment could compute it
  once per original model, as Newton removal's Hessian. The precomputed column is computed
  from the pass counts, not measured.
- **The cost is comparable to fine-tuning's (5.8-6.4%) and buys little.** At random 1%, SSD
  ends 3.2 noise floors from retraining [1.3, 4.5], between NegGrad+ (1.6) and fine-tuning
  (5.4), but loses more than 1 point of retained accuracy in 3 of 3 runs (15 of 18 runs
  overall). On atypical sets it collapses in 9 of 9 runs and ends farther from retraining
  than the untouched model (40.9-71.6 floors against 19.8-31.8; `e2_grid.md`). A cheap
  request is not a cost advantage when the result fails the utility limit.

## 5.3 MRS validation (H7a-H7d) and the pre-registered criterion


**What was seen before the freeze.** E5 at random and atypical 1% (`e5_random`,
`e5_atypical`) were run and read before the protocol was frozen, and two rules the verdict
depends on were set after seeing them: the indicator's primary statistic (0007, after E5 at
1%) and the drift guard with the averaging rule (0009, after the first E5 run). The four E2
conditions at 5% and 10% were not seen, and decide the verdict (protocol, "Pre-registered
success criterion"). The E2 atypical 1% cell (`e2_atypical_01`) is a separate run on the
timing laptop, after the freeze, of a condition seen before it.

### Status of the hypotheses

| Hypothesis | Verdict | Evidence |
| --- | --- | --- |
| H7a, calibration | **met as a point estimate, not with confidence**, for the primary variant: 34 of 36 retrains accepted (94%; 95% CI 81-99%), 18 of 18 originals rejected, under a band rule set after seeing the data (0019; 28 of 36 otherwise). **Not met** for class-only matching on atypical sets | `h7a_calibration.md` |
| H7b, validity | **descriptive** (0017): the primary \|g\| is positive in 49 of 51 trajectories, but a step counter is positive in 45; \|g\| adds ordering information mainly where NegGrad+ overshoots. E4 half: mixed, positive on the atypical set and negative on the random one, mostly as the clock | `h7b_validity.md`, `e4_ensembles_h7b.md` |
| RQ7, closer than a transferred budget (distance only, no compute clause) | **mixed**: beyond 1%, MRS ends closer to the oracle than the fixed budget for both methods, and for NegGrad+ most of all on atypical sets (91.6% of the gap against 67.5% on random sets). At 1% it ends farther for NegGrad+ (-295%) and SCRUB (-179%). For fine-tuning the gap is mostly below the noise floor, and beyond 1% it is not larger on atypical sets (41.1% against 52.8%; at 1% it is, 60.1% against 54.5%) | `e5_unseen_conditions.md`, `e5_both_1pct.md`, store |
| H7c, usefulness (criterion 7.5) | **not supported**: NOT MET on all conditions and on the unseen ones; MRS also uses more compute than rewinding | `e5_unseen_conditions.md`, `e5_all_conditions.md` |
| H7d, why difficulty matters | **supported by E5's decisions** (confirmatory); the H7a and H7b angles agree | `e5_unseen_conditions.md`, `h7a_calibration.md`, `h7b_validity.md` |

### H7a: does the indicator accept retrained models and reject the original?

Six conditions (E1 and the five E2 cells) x three seeds give 36 retrained draws (the oracle
and the noise-floor retrain of every seed) and 18 originals, all cached on
the timing laptop; nothing is trained. Each model is scored as E5 scores a checkpoint, and
the band is the frozen rule's, read from the condition's E5 curves (0008). The verdict is
signed, as MRS reads it: g above the band means "still looks like training data" (rejected),
g below minus the band means overshoot (MRS would rewind, not reject).

| Variant | Retrained draws accepted | Originals rejected (g > epsilon) | Originals read as overshoot |
| --- | --- | --- | --- |
| class x difficulty, AUC (primary) | **34 of 36** (94%; 95% CI 81-99%) | **18 of 18** | 0 |
| class x difficulty, tail | 35 of 36 | 17 of 18 | 0 |
| class only, AUC | 18 of 36: **0 of 18 on atypical sets** | 8 of 18 | **9 of 18: every atypical original** |
| class only, tail | 17 of 36: 0 of 18 on atypical sets | 9 of 18 | 9 of 18 |

- **The primary variant meets H7a's 90% as a point estimate, not with confidence.** The 95%
  interval includes values below 90%, and the two draws of a seed share its forget set. The
  two draws not accepted sit just outside the band, one on each side (-1.04 and +1.10 band
  widths).
- **Class-only matching fails in a specific direction on atypical sets.** Retrained models
  sit at about -25 band widths, and the untouched original is read as already forgotten.
  Never-seen references matched on class alone are far easier than atypical forget examples.
- **Power falls with the request's size, on random sets.** Primary-variant rejection of
  originals on random subsets: 17-30% at 50 examples, 37-57% at 100, 73-93% at 250, and 100%
  at full size (500 to 5,000). On atypical sets it is 97-100% at every size, and retrained
  draws stay accepted at 90-98%. Small random deletion requests are rarely told apart from
  retraining by this indicator: a statistical power limit, which agrees with the dev study
  (0007). Yang & Yeung (2026) give a related but different, combinatorial limit for exact
  rank tests. The subset band uses the scored model's own tau (approximation).
- **A rule set after seeing the data (0019, signed by both).** The protocol and 0008 do not say
  how a condition's method-run bands combine, or what a diverged run's band is. 0019 sets
  both: accepted only inside every run's band, and the 12 diverged SCRUB runs (tau from NaN
  weights) have no band. The second rule was decided after the first table of the re-run,
  which included those bands and gave the primary variant **28 of 36** (78%, not met). Both
  numbers are reported.


![Figure 3. H7a by forget-set size: originals rejected and retrained draws accepted on subsets of 50-250 examples (each against its own band) and on the full sets, under both versions of decision 0019, with 95% Clopper-Pearson intervals (`h7a_calibration.md`).](figures/fig_h7a_power.png){width=100%}

### H7b: |g| tracks the distance to retraining, and so does the clock

This is the Spearman correlation, across the checks of each stored trajectory, between
\|g_t\| and the primary distance (W1 of log(1 + loss) to the retrained model). The reading
"positive" was fixed after the curves were available, so the result is **descriptive**
(0017). Next to it is the same coefficient for a step counter (-step, "later
checkpoints are closer").

| Series | Positive (51 trajectories with a coefficient) | Median | Unseen conditions (24) |
| --- | --- | --- | --- |
| class x difficulty, AUC (primary) | **49 of 51** | +0.79 | 24 of 24, median +0.82 |
| class x difficulty, tail | 48 of 51 | +0.66 | 22 of 24 |
| class only, AUC | 25 of 51 | -0.01 | 12 of 24 |
| class only, tail | 26 of 51 | +0.01 | 12 of 24 |
| clock (-step) | 45 of 51 | +0.83 | 24 of 24, median +0.91 |

- Most trajectories approach retraining steadily, so time alone orders them. The primary |g|
  beats the clock in 21 of 51 trajectories (5 of 24 unseen).
- Where time orders the distance poorly (clock below 0.5, a cut chosen after seeing the
  curves; 11 trajectories, mostly NegGrad+ at 1%, which overshoots), |g| beats it in 8 of
  11. That is where the indicator adds ordering information. A clock cannot stop a run,
  though: it has no level, which is what H7a tests.
- The exceptions are e5_atypical NegGrad+ seed 2 (-0.07) and e5_random fine-tune seed 1
  (-0.11).
- **On the 12 diverged SCRUB runs (0015), |g| is about 1e-16 with the AUC (exactly the band
  with the tail), inside the band, on models at chance accuracy.** The indicator reads
  "matched"; only the utility guard stops MRS (96 of 96 arms). A non-finite-loss check
  belongs before the indicator: a limitation of the frozen rule, reported, not changed.
- **The E4 half** (|g| against KLoM-lite per checkpoint, `e4_ensembles_h7b.md`) was
  specified in 0017 before any E4 checkpoint was scored, and seen since (disclosed in 0017).
  Across each method's ensemble checkpoints (4-8 points), |g| and KLoM are positively
  rank-correlated on the atypical set (fine-tuning +0.90, NegGrad+ +1.00, SCRUB +0.12) and
  negatively on the random one (-0.90, -0.20, -0.36). The clock gives the same coefficients
  except for fine-tuning at random (-0.80). Pooled over both sets the coefficient is +0.75
  against -0.15 for the clock, but that mostly reflects the gap between the two forget sets.
  Descriptive, as 0017 specifies; with so few points per method it adds little either way.

### H7c and the pre-registered criterion: NOT MET

The criterion requires MRS (primary variant, primary metric) to close at least half of the
gap between the transferred fixed budget and the oracle-chosen checkpoint. It must do so for
at least two of the three methods, averaged over conditions, with no more compute than the
fixed budget on every run. It is not met at 1% (seen), on all six conditions, or on the four
unseen ones.

Which runs each verdict uses:
- the 1% column below is E5 at random and atypical 1% (`e5_both_1pct.md`: `e5_random`,
  `e5_atypical`, cloud, seen before the freeze);
- the "all six conditions" verdict (`e5_all_conditions.md`) uses `e5_random` and the five E2
  cells, including `e2_atypical_01`, the laptop's own atypical 1% run, whose arms differ
  from `e5_atypical` by up to 0.109 in the primary distance. There fine-tuning closes 49.7%
  (41.2%), below the 50% bar, and NegGrad+ 46.5% (44.4%), both with more compute than the
  fixed budget;
- the unseen verdict uses the four E2 cells at 5% and 10% (`e5_unseen_conditions.md`).

Decomposed per method, without changing the criterion. "Closes" is a ratio of means over
runs; the per-run values follow the table.

| Method | 1% (seen, 6 runs) | 5% and 10% (unseen, 12 runs) | What decides it |
| --- | --- | --- | --- |
| Fine-tuning | closes 59%, more compute | closes 44.9% (42.1%), more compute (17.1% (16.0%) vs 6.2% of a retrain) | Little to close: the fixed-to-oracle gap is below the seed's own noise floor in 7 of 12 unseen runs |
| NegGrad+ | -295% (-370%), more compute | **closes 89.1% (86.7%)**, more compute (19.2% (18.9%) vs 8.3% of a retrain) | 1%: the utility guard stops MRS before NegGrad+ reaches the oracle (4 of 6 runs). 5-10%: the transferred budget is too short (oracle at the 2x cap in 7 of 12 runs), so improving on it costs compute |
| SCRUB (max_epochs 1) | -179%, within compute | diverged in 12 of 12 runs | Its max pass diverges beyond 1% (0015) |

- **By forget-set type (RQ7, distance only):** NegGrad+'s MRS closes 91.6% of the
  fixed-to-oracle gap on atypical 5% and 10% and 67.5% on random ones; fine-tuning 41.1%
  and 52.8%. RQ7 predicted the largest gain on atypical sets: it holds for NegGrad+ beyond
  1%, not for fine-tuning beyond 1%. At 1% the picture reverses: NegGrad+'s MRS ends
  farther than the fixed budget on both types (-49% random, -580% atypical), while
  fine-tuning's ends closer, and more so on atypical sets (54.5% random, 60.1% atypical;
  `e5_random.md`, `e5_atypical.md`).
- **Per run, on the unseen conditions:** NegGrad+ closes 80% (78%) on average (median 100%
  (99%), range -47% to 100%); fine-tuning -8% (-11%) on average (median 38%, range -613% to
  100% (91%)). A large negative share comes from a fixed-to-oracle gap smaller than the
  noise floor.
- **Against the noise floors** (`e2_grid.md`: 0.005-0.006 at random and 0.014-0.018 at
  atypical 5% and 10%): NegGrad+'s MRS ends 0.0037 (0.0045) above its oracle on average,
  within its seed's floor in 10 of 12 runs (2.5 floors at atypical 5% seed 1, 1.07 at
  random 5% seed 2), but the oracle itself is 12-18 floors from retraining (0.072-0.315). MRS gets close
  to the best checkpoint the capped run offers, and that checkpoint is still far from
  retraining.
- **Against rewinding** (H7c's second half, "matches rewind at less compute"; not part of
  criterion 7.5): on the unseen conditions MRS uses more compute than SCRUB+R-style
  rewinding in 11 (10) of 12 runs, for both methods. NegGrad+: MRS 0.185 (0.186) at 19.2%
  (18.9%) against rewind 0.211 at 18.4%, closer by 0.026 (0.025), beyond the seed's noise
  floor on all six atypical runs and within it on five of six random runs. Fine-tuning: MRS
  0.225 (0.226) at 17.1% (16.0%) against rewind 0.221 at 15.1%: the same distance within the
  noise floor (10 of 12 runs), at more compute. This half of H7c is not met either.

At 5% and 10%, the indicator keeps reporting the forget set as member-like while the model
is still far from retraining. MRS continues to the cap in 8 of 12 NegGrad+ runs, and the
utility guard stops the other 4, one of them at the cap step (atypical 5% seed 2), so MRS
reaches step 600 in 9 runs. What fails is the compute clause: a budget tuned at 1% is far
too short for 5,000 forget examples, and any rule that improves on it must spend more. With
the cap binding, these runs cannot show where MRS would stop on its own.

The exploratory run of decision 0016 (4x cap, NegGrad+, post hoc, outside the verdict)
measures that (`x0016_exploratory.md`). With a 4x cap the oracle is at or within one check
of the cap in 12 of 12 runs, and the primary variant's |g| never enters the band (lowest
g/epsilon +1.8). MRS runs to the cap in 5 of 6 random runs and is stopped by the utility (4)
or drift (2) guard at 550-900 steps on atypical sets, under 0020.

![Figure 4. Decision 0016 (exploratory, post hoc): NegGrad+ run to four times its budget; distance to retraining in each seed's noise floors at every check, and the checkpoint MRS returns after decision 0020, hollow when a guard stopped it (`x0016_exploratory.md`).](figures/fig_x0016.png){width=100%}

**Decision 0020** (signed by both) corrects the utility guard to the written rule (it
fires on a drop of more than 1 point; float rounding made it fire on exactly 1). It was
found after every E2 and E5 result had been seen, and it re-decides 17 of 504 MRS arms from
their stored curves: 9 at 1% (re-run in the cloud) and 8 in E2 (re-run on the timing
laptop). Every one decides later and at higher cost; `arms_replay.md` now lists none.
The numbers above are post-0020, with the pre-0020 value in parentheses. No verdict
changes.

### H7d: difficulty matching matters on atypical sets, and only there

**Supported by E5's decisions** (confirmatory); the H7a and H7b angles agree.
The three come from the same models, so they are not independent
evidence, but they measure different things:

1. **Decisions (E5, unseen conditions).** On random sets, class-only and class x difficulty
   matching decide at the same check in all 12 runs and return the same checkpoint in 11
   (12 before 0020; fine-tuning at random 5% seed 1 rewinds to step 600 under class-only and
   750 under class x difficulty). On atypical sets, class-only matching stops at the first
   check on overshoot in **12 of 12** runs and closes -65% (NegGrad+) and -187%
   (fine-tuning). Class x difficulty matching keeps going and closes 91.6% (88.9%) for
   NegGrad+.
2. **Calibration (H7a, atypical 1%, 5% and 10%; 1% was seen before the freeze).** Class-only
   matching accepts none of the 18 atypical retrains (about -25 band widths) and reads all 9
   atypical originals as overshoot, i.e. as already forgotten.
3. **Validity (H7b, atypical 5% and 10%).** Class-only |g| is anti-correlated with the
   distance to retraining for fine-tuning and NegGrad+ on every seed (medians -0.52 to
   -0.96): it grows as the model gets closer to retraining.

The mechanism is the one the proposal wrote down before any data. Typical never-seen
examples of the same class have lower losses than a retrained model gives atypical ones. The
class-only gap therefore measures difficulty, not membership, and difficulty matching
removes that confound.

### What this supports, and what it does not

- **Supported:** matching on difficulty was necessary here for atypical deletions,
  for fine-tuning and NegGrad+. Without it, MRS stops every atypical run at its first check.
- **Met as a point estimate only (H7a):** the indicator with difficulty matching
  puts all 18 originals on the "member" side and 34 of 36 retrained draws inside its band
  (H7a met as a point estimate, not with confidence, under 0019; 28 of 36 otherwise).
- **Descriptive (H7b):** its |g| shrinks as checkpoints approach retraining on 49
  of 51 trajectories, but most of that ordering is also given by the step count. It adds
  information mainly where a method overshoots, and it reads a diverged model as matched;
  only the utility guard catches that.
- **Not supported:** MRS as a stopping rule that beats a transferred fixed budget at no more
  compute, or rewinding at less compute. At 1% the utility guard ends most NegGrad+ and
  SCRUB runs (10 of 12); beyond 1% the budget transfer does.
- **Not claimed:** anything beyond Fashion-MNIST, this CNN and these three methods (SCRUB as
  tuned, 0013). No result is a formal guarantee of forgetting for a neural network.

Caveats: three seeds per condition, one timing laptop for E2, and E5 at 1% seen before the
freeze. Rules set after seeing data, each disclosed in its record:
- before the freeze: 0007, 0009, and 0013 (SCRUB fixed and re-tuned after E1 and E5 at 1%
  had been computed; the SCRUB 1% column depends on it);
- after it: 0015 (after one E2 row), 0017 and 0019 (after the H7 measurements), and 0020 (a
  correction to the written guard, after every E2 and E5 result; both versions reported);
- 0016 is post hoc and exploratory, outside every verdict.

# 6. Limitations

**Scale.** One dataset (Fashion-MNIST), one small CNN (421,642 parameters) and an L2
logistic regression, trained on laptop CPUs. Nothing here is extrapolated to large
models or other data. Costs are reported as example passes and seconds on one stated
laptop; a speed-up at this scale says little about large models, where retraining costs
weeks rather than minutes.

**A dataset where forgetting is hard to see.** Fashion-MNIST is close to degenerate for
unlearning evaluation: Mavrothalassitis et al. (2025, appendix) find original and
retrained models "too similar on forget points, which can inflate apparent success", with
Fashion-MNIST only modestly better than MNIST. Our own gate G1 says the same: at random 1%
the original model's loss AUC on the forget set is 0.517-0.545 against 0.501-0.530 for the
retrained model, and G1 failed as written. Every similarity number is therefore shown
against the retrain-vs-retrain noise floor. The signal is larger on atypical forget sets:
in the E4 pilot (3 vs 3 models), the original's per-example test reaches 0.66 accuracy on
an atypical forget set against 0.55 on a random one.

**Empirical, not formal.** No result is a guarantee of forgetting for the CNN. Closeness
to retraining is measured on chosen statistics (W1 of forget-set losses, agreement, JS
divergence, population and per-example membership tests) against a retrain-vs-retrain
noise floor; a model can match retraining on these and still differ elsewhere. The only
formal statement concerns the convex track, under Guo et al.'s assumptions, and our
Newton removal omits their loss perturbation, so it is not certified either. No claim of
legal compliance is made or implied.

**Retraining is a distribution.** Every "as close as retraining" compares against one or
two retrained draws per condition (16 per side in E4), so the reference itself is noisy.

**Parameter distance is not evidence.** For the CNN, different data can give the same
weights (Thudi et al. 2022), seed noise is large and neurons can be permuted; the
measured distance between two retrains (1.40) equals the original's (1.41). It is
reported as a diagnostic only.

**Decisions made after seeing data.** These rules changed after a first measurement and
are disclosed with their records:
- the Newton criterion (0004);
- gate G1's statistic (0005);
- the primary metric KS -> W1 (0006, before any E2/E5 data);
- the indicator's primary statistic (0007, after E5 at 1%);
- the drift guard and the averaging rule of the success criterion (0009, after the first
  E5 run);
- SCRUB's max pass (0013, after E1 and E5 at 1%);
- the reporting rule for diverged runs (0015, after one E2 row);
- H7b's descriptive reading (0017, after the curves);
- how H7a's bands combine and that diverged runs have none (0019, signed by both, after
  the laptop re-run);
- the utility guard corrected to the written rule, "more than 1 point" (0020, after every
  E2 and E5 result; both versions reported).

Two more records were written after the core results: the exploratory 4x-cap run of
NegGrad+ (0016, post hoc, outside every verdict) and SSD as the stretch method (0018, under
the proposal's clause for G3 met early).

The protocol was frozen after E1, E3 and E5 at 1% had been seen; only E2 at 5%/10% and E4
are confirmatory (docs/protocol.md).

**The stopping rule's evidence base.** MRS is calibrated on one dev condition (random
1%, one seed) and evaluated on forget sets of 500 to 5,000 examples. At 500 examples the
indicator's signal is only 1.5-2.5x its tolerance: a statistical power limit of small
deletion requests. Yang & Yeung (2026, Proposition 1) give a related but different,
combinatorial limit for exact rank tests with Holm correction (the smallest attainable
p-value is 1/C(m+n, m)); in their words "the constraint is combinatorial rather than
statistical", and at m = n = 40 it is "satisfied by a wide margin", so it is not the limit we
measure. The difficulty proxy used for matching is itself trained on data that includes the
forget set; a deployed rule would need it refreshed or argued harmless.

**Fixed choices.** Hyperparameters were tuned once, on the dev condition, and
transferred; other grids, budgets or optimizers could change every method's numbers.
SCRUB's authors' own configuration did not move the model on our dev condition (W1 to
retraining 0.235, as the original's), so SCRUB ran with a dev-tuned rate that sits at the
utility limit. **The SCRUB we evaluate is not SCRUB's max-min mechanism**: with the tuned
single max epoch, the only max pass runs while the student still equals the teacher,
where the KL gradient is zero. At 1% (four max batches) no effective max-step is taken
and our SCRUB acts as distillation-regularized fine-tuning. At 5% and 10% the same pass
amplifies the float-level KL about six-fold per batch and the model diverges to NaN
weights (decision 0015): SCRUB's 5% and 10% cells record that the tuned
setting does not transfer, and are reported as diverged. Settings where max-steps do act lost more than 1
point of retained accuracy on the dev condition (decision 0013). Conclusions about SCRUB
are therefore about SCRUB as tuned at this scale under a 1-point utility limit, not
about its maximization step. Its tuned budget (774 steps) is a near-tie with 550 steps
on a noisy curve, and its max pass was fixed after E1 and E5 at 1% had first been run
(0013, disclosed).

## Limits of the evaluation

**Few draws of everything.** Three seeds per condition, so seeds are shown individually and
never tested for significance. Each seed has two retrained draws (the oracle and the
noise-floor retrain), and they share its forget set. E4 has 16 models per side, one forget
set per kind, and 200 points per set. Its intervals cover example sampling; model sampling
is averaged by cross-fitting but has no interval of its own.

**Many intervals, no correction.** `e4_intervals.md` reports about 120 intervals (72 against
the reference, 36 against the original, 12 between methods) without a correction for
multiple comparisons, so about 6 with no real effect would exclude 0 by chance. The
borderline cases are named where they appear.

**Two per-example statistics that sometimes disagree.** KLoM-lite flags cases the LRT does
not (NegGrad+ on atypical never-seen points), and its difference of medians can exclude 0
where the median of per-example differences does not. Both are reported. LRT accuracy is
also fooled by a broken model, so it is always read next to utility.

**Single-model population attacks are weak here.** At 1% the loss attack separates the
original from retraining by about 0.02 AUC. The paired difference excludes 0 on all three
timing-laptop seeds (`mvp.md`), but it is too small to tell the methods apart, so a null
population result on one model says little. Averaged over E4's 16-model ensembles, the
same attack separates every method from retraining. TPR at 1% FPR stays at or below chance throughout (0.000 on atypical sets).

**The indicator's validity is descriptive**. H7b's reading ("positive")
was fixed after the curves were seen (0017). A step counter is as good on most trajectories.
H7a's band for E1 comes from E5 at random 1%, which ran in the cloud: the band is set by the
permutation tolerance, which for the AUC depends on stratum sizes rather than on the model.
Power at 50-250 examples uses the scored model's own tolerance, since E5 has no run at those
sizes.

**The indicator reads a broken model as matched** (`h7b_validity.md`). On the 12 diverged SCRUB
runs, its gap is 0 to float precision with the AUC and exactly the band with the tail
statistic, both inside the band; only the utility guard stops MRS. This is a limitation of
the frozen rule, reported rather than changed.

**Machines.** E1, E2 and E3 ran on the timing laptop, and E4 and E5 at 1% in the cloud.
E5 at 5% and 10% ran with E2 on the timing laptop, so the all-conditions E5 verdict mixes
machines (random 1% from the cloud, the five E2 cells from the laptop).
Per-seed verdicts at 1% differ between machines (NegGrad+'s raw-W1 interval excludes 0 on
two cloud seeds and on none of the laptop's), so per-seed results are reported with their
machine. Figures are byte-identical only on the same machine.

# 7. Conclusion

Where decision 0020 moved a number, the post-0020 value comes first and the old one
follows in parentheses.

## What we set out to do

We asked whether an iterative unlearning method can decide when to stop without a retrained
model at deployment, and we tested one answer against retraining oracles. **Matched-reference
stopping (MRS)** compares the forget set's losses with those of never-seen examples of the
same class and difficulty, and stops once the gap stays within a tested tolerance. Its band
and drift guard are calibrated once on a development condition, which does use a retrained
model; nothing in the rule uses one afterwards. We chose a testbed small enough to retrain
for every condition, so that every stop could be audited. The protocol, the hypotheses and
the success criterion were written down before the confirmatory runs. Some rules were
changed later, recorded with their timing, several after seeing data (0004-0007, 0009,
0013, 0015, 0017, 0019, 0020). The 4x-cap run is post hoc and exploratory (0016), and SSD
was added after the core results under the proposal's stretch clause (0018).

## What we found

1. **MRS does not meet its pre-registered criterion.** It is not met at 1%, on all six
   conditions, or on the four conditions not seen at the freeze
   (`e5_unseen_conditions.md`). On all six, fine-tuning closes 49.7% (41.2%) of the gap,
   just below the 50% bar, and NegGrad+ 46.5% (44.4%), both with more compute than the
   fixed budget. The reasons differ by method and by size:
   - **SCRUB, as tuned** (its max pass is inert at 1% and diverges beyond, 0013, 0015):
     diverged in all 12 runs at 5% and 10%, so beyond 1% the rule was exercised on two
     methods.
   - **Fine-tuning:** has almost nothing to close; its fixed-to-oracle gap is below the
     seed's noise floor in 7 of 12 unseen runs.
   - **NegGrad+ at 1%:** the utility guard ends most runs before the method reaches
     retraining.
   - **NegGrad+ beyond 1%:** MRS recovers 89.1% (86.7%) of the oracle's improvement (a
     ratio of means; per run 80% (78%) on average, range -47% to 100%), but at 19.2%
     (18.9%) of a retrain against 8.3% for the fixed budget. The budget transferred from
     1% is far too short, and any rule that improves on it must spend more.

   Rewinding (SCRUB+R style) is H7c's second half, not part of the criterion. On the
   unseen conditions, NegGrad+'s MRS ends closer to retraining than rewinding (0.185
   (0.186) against 0.211) at slightly more compute (19.2% (18.9%) against 18.4% of a
   retrain). For
   fine-tuning, MRS and rewinding are within the noise floor of each other in 10 of 12
   runs, and MRS uses more compute.

   Where MRS stops when the cap no longer binds is the exploratory question of 0016
   (`x0016_exploratory.md`).
2. **The indicator behind MRS does part of its job**.
   - It puts all 18 untouched originals on the "still a member" side and 34 of 36
     retrained draws inside its band. That meets H7a's 90% as a point estimate, not
     with confidence (95% CI 81-99%), and only once the bands of diverged runs are left
     out, a rule set after seeing the data (0019; 28 of 36 otherwise).
   - Its power falls with the size of a random request: 17-30% of originals are caught
     at 50 examples, against all of them at 500 or more.
   - Its gap shrinks as checkpoints approach retraining on 49 of 51 trajectories. But a
     step counter orders most trajectories as well; the indicator adds ordering
     information mainly where a method overshoots (descriptive, 0017).
   - It reads a diverged model as matched; only the utility guard stops MRS there.
3. **Here, for fine-tuning and NegGrad+, matching on difficulty was necessary on atypical
   deletions.** Without it, the indicator compares hard forget examples with typical
   never-seen ones. It then stops every atypical run at its first check (E5, confirmatory:
   the 12 runs at atypical 5% and 10%) and, in H7a, reads the untouched model
   as already forgotten and accepts no retrained model. With it, MRS keeps going at atypical
   5% and 10% and closes 91.6% (88.9%) of NegGrad+'s gap there. At atypical 1%, seen
   before the freeze, the utility guard ends NegGrad+'s difficulty-matched arm before the
   oracle (-580% (-742%) as a ratio of means, `e5_atypical.md`).
   This was predicted before any data (H7d).
4. **Close on average is not forgotten.** At random 1%, NegGrad+'s single model is within
   the retrain-vs-retrain noise floor on the forget set's loss distribution on all three
   timing-laptop seeds. On 16-model ensembles, a per-example test still detects it, and
   no method reaches retraining example by example (E4, `e4_intervals.md`). A single
   model's closeness is therefore not sufficient evidence of forgetting. On the same
   ensembles, the population loss attack also separates every method from retraining
   and leaves a similar share of the original's gap for fine-tuning and NegGrad+, so
   RQ4's prediction (population attacks report less) is not supported here
   (`e4_ensembles_population.md`). On atypical sets the original is 4-5 times farther
   from retraining than on random sets of the same size, and every method leaves more
   behind there.
5. **The pipeline recognises near-exact unlearning when it happens.** For logistic
   regression, one Newton step closes 89-96% of the distance to the exact retrained
   optimum. Its cost grows with the request, as predicted (E3).
6. **SSD, the stretch method (0018), is cheap but breaks the model on hard deletions**
   (`e2_grid.md`). At the dev-selected setting it costs 5.1-6.1% of a retrain, as predicted
   before the runs, but it collapses the model on all 9 atypical runs (test accuracy
   0.11-0.34). It is outside MRS and criterion 7.5.

## Every pre-registered hypothesis

The protocol's research questions and hypotheses, each with its verdict as the section that
measures it gives it (claims checklist, item 1). "Not supported" and "inconclusive" are
results, reported with the same weight.

| Hypothesis | Verdict | Where |
| --- | --- | --- |
| RQ1: at random 1%, NegGrad+ and SCRUB bring population membership to the retrained level, fine-tuning does not | **not supported** on E4's 16-model ensembles (no method reaches the retrained AUC); **inconclusive** on single models (E1) | section 5.1 |
| RQ2: on test data the methods are inside the noise floor, on the forget set they are not | **supported on the forget set** (exceptions at random 1%); **inconclusive on test data**, except SCRUB at random 1% | section 5.1 |
| RQ3: test-accuracy loss grows with size and is largest for ascent-based methods | **not supported** for fine-tuning and NegGrad+ at the transferred budgets; SCRUB collapses at 5% and 10% (0015) | section 5.1 |
| RQ4: population attacks report less residual signal than per-example ensemble tests | **not supported** on the same E4 models | section 5.1 |
| RQ5: small cost at 1%, shrinking advantage; Newton pays only with a precomputed Hessian | **supported**, both halves | section 5.2 |
| RQ6: atypical sets leave more residual signal than random ones | **supported** in the paired excess on every seed; smaller in noise-floor units | section 5.1 |
| RQ7: MRS ends closer to the oracle than a transferred budget, most on atypical sets | **mixed**: yes beyond 1%, most on atypical sets for NegGrad+; no at 1% for NegGrad+ and SCRUB | section 5.3 |
| H3: one Newton step closes at least 90% of the distance and cuts the gradient 10x at random 1% | **met** on seeds 0-2 (93.9-97.9%, 22.5-34.0x); thresholds revised post hoc (0004) | `e3_sizes.md` |
| H7a: the indicator accepts at least 90% of retrained draws and rejects the original | **met as a point estimate, not with confidence**, under a band rule set after the data (0019) | section 5.3 |
| H7b: \|g\| rank-correlates with the distance to retraining | **descriptive** (0017): yes on 49 of 51 trajectories, but a step counter does almost as well | section 5.3 |
| H7c: MRS beats the transferred budget at no more compute (criterion 7.5) | **not supported**: NOT MET at 1%, on all six conditions and on the four unseen ones | section 5.3 |
| H7d: class-only matching stops too early on atypical sets; difficulty matching fixes it | **supported** by E5's decisions on unseen data | section 5.3 |

## What this means

A retrain-free stopping rule needs more than an indicator that orders checkpoints. On this
testbed, the verdict was decided by how budgets transfer across deletion sizes and by a
utility guard that binds first, more than by the indicator. A rule judged against "no more
compute than a fixed budget" can only win where that budget is roughly right. Any future
version should be evaluated against a budget-free baseline as well. H7a meets its 90% threshold
as a point estimate only, under a band rule set after the data (0019), so whether the
indicator is calibrated enough to stop well on its own stays open.

Small random deletion requests are rarely told apart from retraining by this indicator
(statistical power: 42% of originals at 50 examples in the dev study, 0007; 17-30% on
random sets in H7a; Yang & Yeung 2026 give a related, combinatorial limit
for exact rank tests). A single model's population-level test understates what remains,
which is why we audited every stop against retraining; averaged over 16-model ensembles,
the same attack detected every method. These are empirical results on Fashion-MNIST, one small CNN and
three methods. No result here is a formal guarantee of forgetting for a neural network,
and nothing here is a statement about legal compliance.

## Future work

- Stop a fourth method that trains toward held-out references (Reference-Guided MU) with
  the same rule, to test method-agnosticism beyond the methods here.
- Replace "no more compute than the transferred budget" with a size-aware budget, and
  re-test the criterion where the budget is not the binding constraint.
- Add a non-finite-loss check in front of the indicator, so that a diverged model is never
  read as matched.
- Repeat the study on a dataset where original and retrained models differ more on forget
  points (Mavrothalassitis et al. 2025).

# Appendix A. Where every number comes from {-}

Every number in this report is read from a summary that the code generates from the stored
results, never typed by hand. The repository is `github.com/Hiba-elouazi/forgetme`.

- **Summaries.** File names in backticks (`e2_grid.md`, `e4_intervals.md`,
  `e5_unseen_conditions.md`, `h7a_calibration.md`, and so on) are the summaries in
  `results/summary/`. Each one is rebuilt, with every figure, from the tracked results store
  `results/results.parquet` by one command, without any model or training:
  `python -m forgetme.reporting.build`. A fresh clone of 93a9a29 on 2 Nov rebuilt all 39
  summaries identically in about 17 s; checked again on e82c8e8 on 3 Nov, every Markdown
  summary identical.
- **Protocol and decisions.** The frozen protocol is `docs/protocol.md` (signed on 28 October,
  frozen on 29 October). Every later change is a numbered decision record in
  `docs/decisions/`, listed in appendix B, with the moment it was made relative to the data.
- **Runs.** Every failed, interrupted or superseded run is listed in `docs/runs-log.md`, with
  where its rows are kept.
- **Environment.** `results/summary/environments.md` lists, for every stored row that records
  it, the operating system, processor, Python and PyTorch versions and thread count. The rows
  of E1, E2 and E3 record the timing laptop (Windows 11, Intel Core family 6 model 142,
  Python 3.12.10, PyTorch 2.14.1 CPU, 4 threads), whose package versions are in
  `results/environment/timing-laptop.txt`; the sources that record no environment (tuning,
  E4, the E5 arms and curves) are listed there by name rather than assigned one.
- **Seeds.** Every run is seeded; the same seed gives bit-identical results on the same
  machine and thread count.

# Appendix B. Decision records {-}

| Record | Subject |
| --- | --- |
| 0001 | Module interfaces |
| 0002 | Compute budget (gate G0) |
| 0003 | The iterative unlearning loop and its budget |
| 0004 | G0 settings, logistic-regression L2 and the Newton acceptance criterion |
| 0005 | Gate G1 fails as written; the signal is in the tail |
| 0006 | Primary metric W1 instead of KS; dev-tuned settings |
| 0007 | MRS indicator: the stratified AUC with class x difficulty matching |
| 0008 | E5 stopping arms and the calibration of the MRS rules |
| 0009 | Recalibration of the drift guard, and how "averaged" is computed |
| 0010 | Primary metric W1 of log(1 + loss), amending 0006 |
| 0011 | E4 budgets transfer as epochs over the retained set |
| 0012 | Sensitivity analyses declared at the freeze |
| 0013 | SCRUB's max pass covers the whole forget set; SCRUB re-tuned on dev |
| 0014 | E3 at random 5% and 10% (Newton removal's cost and closeness against the forget-set size) |
| 0015 | SCRUB's tuned max pass diverges at 5% and 10%; diverged runs are counted, never dropped |
| 0016 | Exploratory, post hoc: NegGrad+ at 5% and 10% with a 4x cap |
| 0017 | H7b is reported descriptively, next to a clock baseline; its E4 half specified before it was measured |
| 0018 | SSD as the stretch method, after gate G3 was met early |
| 0019 | H7a's band: how a condition's method-run bands combine, and a diverged run has none |
| 0020 | The utility guard fires on more than 1 point, as written; float rounding made it fire on exactly 1 |
