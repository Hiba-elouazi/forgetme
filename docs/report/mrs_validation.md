# MRS validation (H7a-H7d) and the pre-registered criterion (first draft, Nourhane)

Draft of 31 Oct, revised 1 and 2 Nov after Hiba's reviews of #29-#33. Every number comes
from a generated summary, cited next to it. Sources: E2 and E5 on main (#28, and #49 for E5
at 1% under 0020); H7b in #30 (decision 0017); H7a in #31 (decision 0019, proposed); E4's H7b
half in #35; E2's arms under 0020 in #53; the 4x-cap run of 0016 in #42. Results from open
PRs are marked [pending #n].

**What was seen before the freeze.** E5 at random and atypical 1% (`e5_random`,
`e5_atypical`) were run and read before the protocol was frozen, and two rules the verdict
depends on were set after seeing them: the indicator's primary statistic (0007, after E5 at
1%) and the drift guard with the averaging rule (0009, after the first E5 run). The four E2
conditions at 5% and 10% were not seen, and decide the verdict (protocol, "Pre-registered
success criterion"). The E2 atypical 1% cell (`e2_atypical_01`) is a separate run on the
timing laptop, after the freeze, of a condition seen before it.

## Status of the hypotheses

| Hypothesis | Verdict | Evidence |
| --- | --- | --- |
| H7a, calibration | [pending #31] **met as a point estimate, not with confidence**, for the primary variant: 34 of 36 retrains accepted (94%; 95% CI 81-99%), 18 of 18 originals rejected, under a band rule set after seeing the data (0019; 28 of 36 otherwise). **Not met** for class-only matching on atypical sets | `h7a_calibration.md` |
| H7b, validity | [pending #30] **descriptive** (0017): the primary |g| is positive in 49 of 51 trajectories, but a step counter is positive in 45; |g| adds ordering information mainly where NegGrad+ overshoots. E4 half pending #35 | `h7b_validity.md` |
| H7c, usefulness (criterion 7.5) | **not supported**: NOT MET on all conditions and on the unseen ones; MRS also uses more compute than rewinding | `e5_unseen_conditions.md`, `e5_all_conditions.md` |
| H7d, why difficulty matters | **supported by E5's decisions** (confirmatory); the H7a and H7b angles agree [pending #31, #30] | `e5_unseen_conditions.md`, `h7a_calibration.md`, `h7b_validity.md` |

## H7a: does the indicator accept retrained models and reject the original? [pending #31]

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
- **A rule set after seeing the data (0019, proposed).** The protocol and 0008 do not say
  how a condition's method-run bands combine, or what a diverged run's band is. 0019 sets
  both: accepted only inside every run's band, and the 12 diverged SCRUB runs (tau from NaN
  weights) have no band. The second rule was decided after the first table of the re-run,
  which included those bands and gave the primary variant **28 of 36** (78%, not met). Both
  numbers are reported.

## H7b: |g| tracks the distance to retraining, and so does the clock [pending #30]

This is the Spearman correlation, across the checks of each stored trajectory, between
|g_t| and the primary distance (W1 of log(1 + loss) to the retrained model). The reading
"positive" was fixed after the curves were available, so the result is **descriptive**
(0017, #30). Next to it is the same coefficient for a step counter (-step, "later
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
- The E4 half (|g| against KLoM-lite per checkpoint) was specified in 0017 before any E4
  checkpoint was scored, since seen (disclosed in 0017), and runs on the cached E4
  checkpoints. E4 half pending #35.

## H7c and the pre-registered criterion: NOT MET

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
  from `e5_atypical` by up to 0.109 in the primary distance;
- the unseen verdict uses the four E2 cells at 5% and 10% (`e5_unseen_conditions.md`).

Decomposed per method, without changing the criterion. "Closes" is a ratio of means over
runs; the per-run values follow the table.

| Method | 1% (seen, 6 runs) | 5% and 10% (unseen, 12 runs) | What decides it |
| --- | --- | --- | --- |
| Fine-tuning | closes 59%, more compute | closes 42%, more compute | Little to close: the fixed-to-oracle gap is below the seed's own noise floor in 7 of 12 unseen runs |
| NegGrad+ | -295%, more compute | **closes 87%**, more compute (18.9% vs 8.3% of a retrain) | 1%: the utility guard stops MRS before NegGrad+ reaches the oracle (4 of 6 runs). 5-10%: the transferred budget is too short (oracle at the 2x cap in 7 of 12 runs), so improving on it costs compute |
| SCRUB (max_epochs 1) | -179%, within compute | diverged in 12 of 12 runs | Its max pass diverges beyond 1% (0015) |

- **Per run, on the unseen conditions:** NegGrad+ closes 78% on average (median 99%, range
  -47% to 100%); fine-tuning -11% on average (median 38%, range -613% to 91%). A large
  negative share comes from a fixed-to-oracle gap smaller than the noise floor.
- **Against the noise floors** (`e2_grid.md`: 0.005-0.006 at random and 0.014-0.018 at
  atypical 5% and 10%): NegGrad+'s MRS ends 0.0045 above its oracle on average, within its
  seed's floor in 10 of 12 runs (2.5 floors at atypical 5% seed 1, 1.07 at random 5% seed
  2), but the oracle itself is 12-18 floors from retraining (0.072-0.315). MRS gets close
  to the best checkpoint the capped run offers, and that checkpoint is still far from
  retraining.
- **Against rewinding** (H7c's second half, "matches rewind at less compute"; not part of
  criterion 7.5): on the unseen conditions MRS uses more compute than SCRUB+R-style
  rewinding in 10 of 12 runs, for both methods. NegGrad+: MRS 0.186 at 18.9% against rewind
  0.211 at 18.4%, closer by 0.025, beyond the seed's noise floor on all six atypical runs
  and within it on five of six random runs. Fine-tuning: MRS 0.226 at 16.0% against rewind
  0.221 at 15.1%: the same distance within the noise floor (10 of 12 runs), at more compute.
  This half of H7c is not met either.

At 5% and 10%, the indicator keeps reporting the forget set as member-like while the model
is still far from retraining. MRS continues to the cap in 8 of 12 NegGrad+ runs, and the
utility guard stops the other 4, one of them at the cap step (atypical 5% seed 2), so MRS
reaches step 600 in 9 runs. What fails is the compute clause: a budget tuned at 1% is far
too short for 5,000 forget examples, and any rule that improves on it must spend more. With
the cap binding, these runs cannot show where MRS would stop on its own.

The exploratory run of decision 0016 (4x cap, NegGrad+, post hoc, outside the verdict)
measures that [pending #42]. With a 4x cap the oracle is at or within one check of the cap
in 12 of 12 runs, and the primary variant's |g| never enters the band (lowest g/epsilon
+1.8). MRS runs to the cap in 5 of 6 random runs and is stopped by the utility (4) or drift
(2) guard at 550-900 steps on atypical sets, under 0020 [pending #42].

**Decision 0020** (#47, signed by both) corrects the utility guard to the written rule (it
fires on a drop of more than 1 point; float rounding made it fire on exactly 1). It was
found after every E2 and E5 result had been seen, and it re-decides 17 of 504 MRS arms from
their stored curves. The 1% column above already includes it (#49). On the unseen
conditions, the E2 re-run [pending #53] moves fine-tuning to 44.9% and NegGrad+ to 89.1%,
MRS's compute to 17.1% and 19.2% of a retrain, and MRS uses more compute than rewinding in
11 of 12 runs for both methods. No verdict changes.

## H7d: difficulty matching matters on atypical sets, and only there

**Supported by E5's decisions** (confirmatory, on main); the H7a and H7b angles agree
[pending #31, #30]. The three come from the same models, so they are not independent
evidence, but they measure different things:

1. **Decisions (E5, unseen conditions).** On random sets, class-only and class x difficulty
   matching stop at identical steps in all 12 runs. On atypical sets, class-only matching
   stops at the first check on overshoot in **12 of 12** runs and closes -65% (NegGrad+) and
   -187% (fine-tuning). Class x difficulty matching keeps going and closes 89% for NegGrad+.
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

## What this supports, and what it does not

- **Supported (on main):** matching on difficulty was necessary here for atypical deletions,
  for fine-tuning and NegGrad+. Without it, MRS stops every atypical run at its first check.
- **Pending #31 and #30:** the indicator with difficulty matching puts all 18 originals on
  the "member" side and 34 of 36 retrained draws inside its band (H7a met as a point
  estimate, not with confidence, under 0019; 28 of 36 otherwise). Its |g| shrinks as checkpoints approach retraining on 49 of 51
  trajectories, but most of that ordering is also given by the step count. It adds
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
