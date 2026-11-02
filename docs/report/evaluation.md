# Evaluation protocol (first draft, Nourhane)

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
every seed, so every seed has its own floor (#24; decision 0015, "Also found"). The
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
    over examples (#29). Each method is also compared with the original and with the other
    methods on the same points, and KLoM is given both as a difference of medians and as
    the median of per-example differences.
  - The population attacks are run on the same cached E4 models (#35), so the two audits
    of RQ4 can be compared model for model, on a common scale: the share of the
    original's gap to retraining that a method leaves.
- **Indicator validity and calibration (H7a, H7b):**
  - H7a scores cached originals and retrains against the band of the frozen rule, read from
    the E5 curves, with a signed verdict, and measures power on subsets of each forget set.
    How a condition's bands combine, and that a diverged run has none, were set after
    seeing data (0019, proposed) [unmerged PR #31].
  - H7b correlates |g| with the distance to retraining across checks, next to a
    step-counter baseline. It is descriptive (0017, #30). Its E4 half (|g| against
    KLoM-lite per checkpoint) was specified before measurement and seen since (0017;
    `e4_ensembles_h7b.md`, #35).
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
  raw-W1 interval excluded 0 on two seeds (`mvp.md`). A third run, on Hiba's laptop
  (#9, merged 2 Nov), used an earlier code version: raw W1 as the primary metric and SCRUB v1
  at 550 steps, before 0013. By mean raw W1, fine-tuning is the farthest from retraining
  and NegGrad+ the closest on all three machines. SCRUB sits between them everywhere, but
  the replication tool flags its column on Hiba's laptop rather than comparing it.
- **Diverged runs.** A run whose weights become non-finite is counted as diverged in every
  column and never averaged or dropped (0015, #27).
- **Changes after seeing data.** Each one is listed in the protocol's deviations, with when
  it was made relative to the data.
- **Limits of the metrics.** Parameter distance is reported for the CNN as a diagnostic
  only, never as evidence of forgetting. No result here is a formal guarantee of forgetting
  for a neural network.
