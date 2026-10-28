# 0007: MRS indicator: the stratified AUC with class x difficulty matching (answer to 0005)

Status: **final proposal for the freeze** (28 Oct) by Nourhane, prepared with Claude Code.
Accepted at the freeze (28 Oct). Signed: Nourhane ☑ Hiba ☑. History, all kept below:
- **First proposal** (27 Oct, dev): AUC with class x difficulty matching.
- **Amendment** (27 Oct, dev): the tail gap with class matching.
- **Final** (28 Oct): back to the pre-registered AUC with class x difficulty matching, for the
  reasons in the last section. Two of those reasons rest on E5 at 1%, which was seen before
  this choice, and the protocol says so.

## Question

Decision 0005 found that the forget-vs-never-seen loss AUC barely separates the original
model from a retrained one (0.51-0.54), although memorization is large, and asked N8 to
compare a tail-sensitive gap with the AUC gap on the dev condition.

Hypothesis tested here: the weakness is a missing **difficulty calibration**, not the AUC
itself. Easy examples have near-zero loss whether or not they were trained on; the signal
is in hard examples, which a model fits only if it saw them (Watson et al., ICLR 2022;
the reason LiRA calibrates per example). The MRS design already matches on difficulty
(section 7.3, H7d), but 0005 was measured before the difficulty proxy (N6) existed.

## Method (`python -m forgetme.calibrate.indicator_study configs/dev.yaml`)

Dev forget set (500 examples), references = H_cal (5,000), seed-0 original, the retrained
dev oracle and an independent noise-floor retrain. No H_eval or test data. Six variants:
statistic (stratified AUC gap / tail gap at q = 0.9) x matching (class / class x
cross-fitted difficulty quintile) x loss (raw / minus the cross-fitted difficulty loss).
tau = 95th percentile of |g| under 1,000 within-stratum relabellings;
epsilon = max(tau, |g oracle|), the band of section 7.3. Power: 40 random subsets of the
dev forget set per size. Full tables: `results/summary/indicator_study.md`.

## Results

| Variant | g original | g oracle | g noise floor | epsilon | original / epsilon | rejects original at n = 50 / 100 / 250 |
| --- | --- | --- | --- | --- | --- | --- |
| AUC, class (proposal default without N6) | +0.039 | +0.010 | +0.018 | 0.026 | 1.5 | 10% / 20% / 68% |
| **AUC, class x difficulty (pre-registered design)** | **+0.069** | **+0.007** | **+0.022** | **0.026** | **2.7** | **42% / 70% / 100%** |
| AUC, class, calibrated loss | +0.060 | +0.004 | +0.006 | 0.026 | 2.4 | 38% / 45% / 95% |
| Tail, class (0005's proposal) | +0.064 | +0.008 | +0.012 | 0.026 | 2.5 | 17% / 55% / 100% |
| Tail, class x difficulty | +0.048 | −0.002 | +0.010 | 0.032 | 1.5 | 20% / 25% / 65% |
| Tail, class, calibrated loss | +0.048 | +0.004 | +0.010 | 0.026 | 1.9 | 10% / 17% / 75% |

On the full set every variant rejects the original and accepts both retrains. The
variants differ in margin and in power on small forget sets.

**Where the signal sits** (class-stratified AUC gap within each difficulty quintile, original
vs oracle): +0.036 / +0.042 / +0.024 / **+0.084** / **+0.166** from easiest to hardest, against
−0.001 to +0.015 for the oracle (tau ≈ 0.05-0.06 per quintile). Forget accuracy is 100% for
the original in every quintile; for the oracle it is 100% in the three easiest, 96% and
65% in the two hardest. Memorization is a property of hard examples, which is what the
difficulty matching targets.

**Difficulty proxy (N6):** the seed-0 and seed-1 half-model scores have Spearman rank
correlation 0.90, but only 52% of examples land in the same quintile (72% for the hardest
quintile). Atypical sets therefore depend on the proxy's seed, as the proposal already
assumes (each seed uses its own scores).

## First proposal (superseded by the amendment below)

1. **MRS indicator: stratified AUC gap with class x difficulty matching**, i.e. the
   proposal's pre-registered design. Its margin over the band is the largest (2.7x) and its
   power on small forget sets is the highest (42% at n = 50, 70% at n = 100).
2. **The tail gap with class matching stays as a pre-declared secondary arm.** It is
   proxy-free and nearly as strong from n = 100 up, so it shows whether conclusions depend on
   the difficulty proxy.
3. Calibrated-loss variants are exploratory only.
4. epsilon follows section 7.3 per condition: tau by permutation (it shrinks as the forget
   set grows) and |g| of the dev oracle (0.007 here, so epsilon = tau = 0.026 at n = 500).

## Amendment after review (27 Oct): the tail gap with class matching (superseded on 28 Oct)

Two independent checks, both on the dev condition only:

1. **Replication on other weights (Hiba, review of #4).** Same code and seeds on her laptop.
   Different hardware gives different weights, so this is an independent replication.

   | | AUC, class x difficulty | Tail, class |
   | --- | --- | --- |
   | original / epsilon, Nourhane's models → Hiba's | 2.67 → 2.28 | 2.46 → 2.42 |
   | independent retrain rejected, n = 250 subsets | 15% → **40%** | 2.5% → 5% |
   | independent retrain rejected, full dev set | no → **yes** (g 0.028 > epsilon 0.027) | no → no |
   | original rejected, n = 100 / 250 | 70% / 100% → 62.5% / 100% | 55% / 100% → 65% / 100% |

   H7a requires accepting retrained models in at least 90% of draws. Only the tail gap meets
   it on both machines.
2. **Trajectories (Nourhane, evidence posted in the review of #10).** Fine-tuning, NegGrad+
   and SCRUB were run to twice their dev budgets, with every checkpoint scored. On NegGrad+, the
   only method that reaches retraining, the AUC (class x difficulty) falls monotonically
   through the optimum and stops late (step 500 with the band alone). The tail gap stops at
   step 350, close to the optimum under W1, W1 of log(1 + loss) and the forget-accuracy gap.
   A rank statistic is carried by the bulk of F, while overshoot happens in a tail of a few
   dozen examples.

Decision:

1. **Primary MRS indicator: the tail gap with class matching**, g = (1 − q) − share of F
   above its class's q-quantile of H_cal losses, q = 0.9. It calibrates on independent
   retrains on both machines, tracks the stopping optimum on dev, and needs no difficulty proxy.
2. **Secondary arm: the stratified AUC with class x difficulty matching.** It tests H7d
   (does difficulty matching matter on atypical sets?) and is reported in full. Its
   miscalibration on independent retrains is a result to report, not hide.
3. The class-only AUC and the calibrated-loss variants are sensitivity analyses.
4. epsilon follows section 7.3 per condition: max(tau of the condition, |g| of the dev
   retrained model under the tail gap, 0.008 here).

Not changed: the atypical-set definition. Hiba agrees with keeping the pre-registered one and
adding the global-hardest variant as a labelled exploratory cell.

## Final decision (28 Oct, at the protocol freeze): the pre-registered design

Hiba asked at the freeze whether the primary indicator should be difficulty-matched
(her recommendation) or class-only. **Primary: the stratified AUC gap with class x
difficulty matching**, exactly as sections 7.3 and 7.5 pre-registered it. The other three
variants (tail x class x difficulty, AUC x class, tail x class) are reported as
sensitivity analyses. All four are computed on every run (0008).

Why the amendment does not stand:

1. **Class-only matching fails the case the contribution is about.** On atypical 1% (E5,
   `results/summary/e5_atypical.md`), both class-only variants stop at the first check in
   9 of 9 runs: atypical forget examples immediately look worse than typical class-matched
   references (overshoot). That is H7d, written in the proposal before any data, and it
   was the reason difficulty matching was there in the first place. The amendment relied
   on random sets only, where H7d predicts the two matchings agree.
2. **Of the two difficulty-matched statistics, the tail gap is too weak to stop on.** On dev
   it rejects the original model in only 20–25% of subsets of 50–100 examples
   (`indicator_power.csv`), and on E5 random 1% it stops every method within the first two
   checks (steps 50–100), before NegGrad+ has forgotten anything (forget accuracy 0.985
   against 0.961 at the fixed budget). A rule that stops early fails silently, in the direction
   that matters for privacy.
3. **The AUC (class x difficulty) errs on the strict side.** On Hiba's weights it rejects an
   independent retrain in 40% of 250-example subsets (15% on Nourhane's), against at most 10%
   for H7a. That is reported as an H7a result, not hidden. A too-strict rule keeps unlearning
   longer and is charged for it in H7c.

Disclosure: points 1 and 2 use E5 at 1%, which was seen before this choice. The choice goes
back to the pre-registered design rather than to the best-scoring variant, and on both 1%
conditions the success criterion is NOT MET for both difficulty-matched variants (Hiba's
`e5_*.md`), so no 1% verdict depends on it. The confirmatory evidence is E2 at 5% and 10%
and E4, none of which is seen yet.

## N6 inspection, and an open point for the protocol freeze

`python -m forgetme.data.inspect_atypical` saves 50 examples of the seed-0 atypical 1% set
to `results/summary/atypical_seed0.png`. Claude's reading of the picture, to be confirmed
by both of us: most are genuine but unusual items; roughly a dozen are ambiguous between
neighbouring classes (shirt / T-shirt / pullover / dress / coat), and about three or four
look mislabelled (e.g. #35 and #36 labelled Shirt, #46 labelled Ankle boot). So atypical
deletion is not mainly a label-noise study.

The picture also shows a property of the proposal's definition (hardest quintile *within
each class*, class-balanced): **40% of the atypical set has an out-of-sample loss below 0.1**,
because in easy classes even the hardest fifth is easy (median proxy loss: Trouser 0.000,
Bag 0.004, Sandal 0.002, Ankle boot 0.017, against Shirt 3.75 and Coat 2.00). The atypical
condition is therefore half hard, half merely unusual, which dilutes RQ6. Options, to decide
before the freeze at G2: keep the definition and report its composition (class balance kept,
difficulty and class not confounded), or draw from the hardest quintile over all of D_train
(truly hard, but 24% Shirt, 17% Coat and under 3% for Trouser, Sandal and Bag).
Recommendation: keep the pre-registered definition for E2 and add the global variant as a
labelled exploratory cell if compute allows.

## Caveats to carry into the report

- **The difficulty proxy is fitted on the data being deleted** (review of #4). The two
  half-models are trained on halves of D_train that include F, so the AUC (class x difficulty)
  arm relies on models that saw the forget set. A real deletion would have to refresh
  them, or argue that a per-class quintile label leaks little. The primary tail gap does
  not use the proxy.
- One dev forget set and one seed. Subsets of one 500-example set overlap, so rejection
  rates near n = 500 are not independent replicates.
- The noise-floor retrain is rejected in 12% and 15% of the n = 100 and n = 250 subsets
  with the chosen variant (its full-set g, 0.022, is close to tau). H7a's "accepts the
  retrained model in at least 90% of draws" is therefore borderline for an independent
  retrain and must be re-checked on the E2/E4 conditions before it is claimed.
- Below about 100 forget examples no variant has much power: small deletion requests are
  hard to calibrate without an oracle, a finding the proposal anticipates (section 7.3).
- This choice was made after seeing dev data, as decision 0005 prescribes; it uses neither
  H_eval nor the test set.
