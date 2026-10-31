# MRS validation (H7a-H7d) and the pre-registered criterion (first draft, Nourhane)

Draft of 31 Oct, revised after Hiba's reviews of #29-#31. Every number comes from a generated
summary, cited next to it. Sources are on main or in an open PR: E2 and E5 on the four unseen
conditions (#28, merged), H7b in #30 (decision 0017), H7a in #31, E4's H7b half in #35.
"Seen" conditions were looked at before the protocol freeze (E5 at random and atypical 1%);
the four E2 conditions at 5% and 10% were not, and decide the verdict (protocol,
"Pre-registered success criterion").

## Status of the hypotheses

| Hypothesis | Verdict | Evidence |
| --- | --- | --- |
| H7a, calibration | **met as a point estimate, not with confidence**, for the primary variant: 34 of 36 retrains accepted (94%; 95% CI 81-99%), 18 of 18 originals rejected. **Not met** for class-only matching on atypical sets | `h7a_calibration.md` |
| H7b, validity | **descriptive** (0017): the primary |g| is positive in 49 of 51 trajectories, but a step counter is positive in 45; |g| adds ordering information mainly where NegGrad+ overshoots. E4 half specified, measured in #35 | `h7b_validity.md`, `e4_ensembles_h7b.md` |
| H7c, usefulness (criterion 7.5) | **not supported**: NOT MET on all conditions and on the unseen ones | `e5_unseen_conditions.md`, `e5_all_conditions.md` |
| H7d, why difficulty matters | **supported**, from three independent angles | `e5_unseen_conditions.md`, `h7a_calibration.md`, `h7b_validity.md` |

## H7a: does the indicator accept retrained models and reject the original?

Six conditions (E1 and the five E2 cells) x three seeds give 36 independently retrained
draws (the oracle and the noise-floor retrain of every seed) and 18 originals, all cached on
the timing laptop; nothing is trained. Each model is scored as E5 scores a checkpoint, and
the band is the frozen rule's, read from the condition's E5 curves (0008). The verdict is
signed, as MRS reads it: g above the band means "still looks like training data"
(rejected), g below minus the band means overshoot (MRS would rewind, not reject).

| Variant | Retrained draws accepted | Originals rejected (g > epsilon) | Originals read as overshoot |
| --- | --- | --- | --- |
| class x difficulty, AUC (primary) | **34 of 36** (94%; 95% CI 81-99%) | **18 of 18** | 0 |
| class x difficulty, tail | 35 of 36 | 17 of 18 | 0 |
| class only, AUC | 18 of 36: **0 of 18 on atypical sets** | 8 of 18 | **9 of 18: every atypical original** |
| class only, tail | 17 of 36: 0 of 18 on atypical sets | 9 of 18 | 9 of 18 |

- **The primary variant meets H7a's 90% as a point estimate, not with confidence.** The
  95% interval includes values below 90%, and the two draws of a seed share its forget set.
  The two draws not accepted sit just outside the band, one on each side (-1.04 and +1.10
  band widths).
- **Class-only matching fails in a specific direction on atypical sets.** Retrained models
  sit at about -25 band widths, and the untouched original is read as already forgotten.
  Never-seen references matched on class alone are far easier than atypical forget
  examples.
- **Power falls with the request's size, on random sets.** Primary-variant rejection of
  originals on random subsets: 17-30% at 50 examples, 37-57% at 100, 73-93% at 250, and
  100% at full size (500 to 5,000). On atypical sets it is 97-100% at every size, and
  retrained draws stay accepted at 90-98%. Small random deletion requests cannot be told
  apart from retraining at a useful rate without an oracle, in line with Yang & Yeung's
  bound on rank tests. The subset band uses the scored model's own tau (approximation).
- **Disclosed fix.** A first table of this re-run also used the bands of the 12 diverged
  SCRUB runs, whose tau comes from NaN weights; that gave the primary variant 28 of 36.
  Those bands are now left out (`h7a_calibration.md`, reading).

## H7b: |g| tracks the distance to retraining, and so does the clock

This is the Spearman correlation, across the checks of each stored trajectory, between
|g_t| and the primary distance (W1 of log(1 + loss) to the retrained model). The reading
"positive" was fixed after the curves were available, so the result is **descriptive**
(0017). Next to it is the same coefficient for a step counter (-step, "later checkpoints
are closer").

| Series | Positive (51 trajectories with a coefficient) | Median | Unseen conditions (24) |
| --- | --- | --- | --- |
| class x difficulty, AUC (primary) | **49 of 51** | +0.79 | 24 of 24, median +0.82 |
| class x difficulty, tail | 48 of 51 | +0.66 | 22 of 24 |
| class only, AUC | 25 of 51 | -0.01 | 12 of 24 |
| class only, tail | 26 of 51 | +0.01 | 12 of 24 |
| clock (-step) | 45 of 51 | +0.83 | 24 of 24, median +0.91 |

- Most trajectories approach retraining steadily, so time alone orders them. The primary
  |g| beats the clock in 21 of 51 trajectories (5 of 24 unseen).
- Where time orders the distance poorly (clock below 0.5, a cut chosen after seeing the
  curves; 11 trajectories, mostly NegGrad+ at 1%, which overshoots), |g| beats it in 8 of 11.
  That is where the indicator adds ordering information. A clock cannot stop a run, though:
  it has no level, which is what H7a tests.
- The exceptions are e5_atypical NegGrad+ seed 2 (-0.07) and e5_random fine-tune seed 1
  (-0.11).
- **On the 12 diverged SCRUB runs (0015), |g| is about 1e-16, inside the band, on models at
  chance accuracy.** The indicator reads "matched"; only the utility guard stops MRS (96 of 96
  arms). A non-finite-loss check belongs before the indicator: a limitation of the frozen
  rule, reported, not changed.
- The E4 half (|g| against KLoM-lite per checkpoint) is specified in 0017 before any E4
  checkpoint was scored, and runs on the cached E4 checkpoints (#35).

## H7c and the pre-registered criterion: NOT MET

The criterion requires MRS (primary variant, primary metric) to close at least half of the
gap between the transferred fixed budget and the oracle-chosen checkpoint. It must do so
for at least two of the three methods, averaged over conditions, with no more compute than
the fixed budget on every run. It is not met at 1% (seen), on all six conditions, or on the
four unseen ones. Decomposed per method, without changing the criterion:

| Method | 1% (seen, 6 runs) | 5% and 10% (unseen, 12 runs) | What decides it |
| --- | --- | --- | --- |
| Fine-tuning | closes 59%, more compute | closes 42%, more compute | Little to close: the fixed-to-oracle gap is below the seed's own noise floor in 7 of 12 unseen runs |
| NegGrad+ | -370%, more compute | **closes 87%**, more compute (18.9% vs 8.3% of a retrain) | 1%: the utility guard stops MRS before NegGrad+ reaches the oracle. 5-10%: the transferred budget is too short (oracle at the 2x cap in 7 of 12 runs), so improving on it costs compute |
| SCRUB (max_epochs 1) | -179%, within compute | diverged in 12 of 12 runs | Its max pass diverges beyond 1% (0015) |

At 5% and 10%, the indicator keeps reporting the forget set as member-like while the model is
still far from retraining, and MRS continues in 8 of 12 NegGrad+ runs. What fails is the compute clause. A budget tuned at 1% is far too short
for 5,000 forget examples, and any rule that improves on it must spend more. With the
cap binding, these runs cannot show where MRS would stop on its own. The exploratory run
of decision 0016 (4x cap, NegGrad+, post hoc) measures that, outside the verdict.

## H7d: difficulty matching matters on atypical sets, and only there

Three measurements agree, all taken on the unseen conditions:

1. **Decisions (E5).** On random sets, class-only and class x difficulty matching stop at
   identical steps in all 12 runs. On atypical sets, class-only matching stops at the first
   check on overshoot in **12 of 12** runs and closes -65% (NegGrad+) and -187% (fine-tuning).
   Class x difficulty matching keeps going and closes 89% for NegGrad+.
2. **Calibration (H7a).** On atypical sets, class-only matching accepts none of the 18
   retrained models (about -25 band widths) and reads all 9 originals as overshoot,
   i.e. as already forgotten.
3. **Validity (H7b).** On atypical sets at 5% and 10%, class-only |g| is anti-correlated with
   the distance to retraining for every method and seed (medians -0.52 to -0.96): it grows
   as the model gets closer to retraining.

The mechanism is the one the proposal wrote down before any data. Typical never-seen
examples of the same class have lower losses than a retrained model gives atypical ones.
The class-only gap therefore measures difficulty, not membership, and difficulty matching
removes that confound.

## What this supports, and what it does not

- **Supported:** without using a retrained model, the matched-reference indicator with
  difficulty matching puts all 18 originals on the "member" side and 34 of 36 independent
  retrains inside its band (H7a met as a point estimate). Its |g| shrinks
  as checkpoints approach retraining on 49 of 51 trajectories. Matching on difficulty is
  necessary for atypical deletions: without it, the indicator reads the untouched model as
  already forgotten.
- **Weaker than it looks:** most of H7b's ordering is also given by the step count. The
  indicator adds information mainly where a method overshoots, and it reads a diverged
  model as matched; only the utility guard catches that.
- **Not supported:** MRS as a stopping rule that beats a transferred fixed budget at no
  more compute. At 1% the utility guard ends most NegGrad+ and SCRUB runs (10 of 12);
  beyond 1% the budget transfer does.
- **Not claimed:** anything beyond Fashion-MNIST, this CNN and these three methods. No
  result is a formal guarantee of forgetting for a neural network.

Caveats: three seeds per condition, one timing laptop for E2, and E5 at 1% seen before
the freeze. The reporting rule for diverged runs (0015) was set after one E2 row had been
seen, and is disclosed as such.
