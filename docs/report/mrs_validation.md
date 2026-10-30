# MRS validation (H7a-H7d) and the pre-registered criterion (first draft, Nourhane)

Draft of 31 Oct. Every number comes from a generated summary, cited next to it. Sources
are on main or in an open PR: E2 and E5 on the four unseen conditions in #28, H7b in #30,
H7a in #31. "Seen" conditions were looked at before the protocol freeze (E5 at random and
atypical 1%); the four E2 conditions at 5% and 10% were not, and decide the verdict
(protocol, "Pre-registered success criterion").

## Status of the hypotheses

| Hypothesis | Verdict | Evidence |
| --- | --- | --- |
| H7a, calibration | **supported** for the primary variant; **not supported** for class-only matching on atypical sets | `h7a_calibration.md` |
| H7b, validity | **supported** for the primary variant (loss-distribution half); E4 half not measured | `h7b_validity.md` |
| H7c, usefulness (criterion 7.5) | **not supported**: NOT MET on all conditions and on the unseen ones | `e5_unseen_conditions.md`, `e5_all_conditions.md` |
| H7d, why difficulty matters | **supported**, from three independent angles | `e5_unseen_conditions.md`, `h7a_calibration.md`, `h7b_validity.md` |

## H7a: the indicator accepts retrained models and rejects the original

Six conditions (E1 and the five E2 cells) x three seeds give 36 independently retrained
draws (the oracle and the noise-floor retrain of every seed) and 18 originals. The models
are the timing laptop's cached ones; nothing was trained. A model is accepted when |g| <= epsilon,
the band of section 7.3.

| Variant | Retrained draws accepted | Originals rejected |
| --- | --- | --- |
| class x difficulty, AUC (primary) | **34 of 36** (94%; 95% CI 81-99%) | **18 of 18** |
| class x difficulty, tail | 33 of 36 | 18 of 18 |
| class only, AUC | 18 of 36: **0 of 18 on atypical sets** | 17 of 18 |
| class only, tail | 17 of 36: 0 of 18 on atypical sets | 18 of 18 |

- The primary variant meets H7a's 90% at every size from 500 to 5,000 forget examples.
- Power on subsets of one forget set was measured on the dev condition (0007): it falls below
  50% under about 100 examples. Small deletion requests remain hard to audit without an oracle,
  as Yang & Yeung's resolution bound predicts.

## H7b: |g| tracks the distance to retraining, check by check

This is the Spearman correlation, across the checks of each stored trajectory, between
|g_t| and the primary distance (W1 of log(1 + loss) to the retrained model).

| Variant | Median over trajectories | Positive |
| --- | --- | --- |
| class x difficulty, AUC (primary) | +0.79 | **49 of 51** |
| class x difficulty, tail | +0.66 | 48 of 51 |
| class only, AUC | -0.01 | 25 of 51 |
| class only, tail | +0.01 | 26 of 51 |

- On the unseen conditions, the primary variant's correlation is +0.80 to +0.98 for NegGrad+ and
  +0.64 to +0.87 for fine-tuning.
- Its weak spot is NegGrad+ at 1% (+0.08 to +0.52). There, the method reaches its best checkpoint
  early and then overshoots.
- The 12 diverged SCRUB runs (decision 0015) have no coefficient.
- H7b's E4 half (KLoM-lite per checkpoint) is not measured, because E4 scores final models only.

## H7c and the pre-registered criterion: NOT MET

The criterion requires MRS (primary variant, primary metric) to close at least half of the
gap between the transferred fixed budget and the oracle-chosen checkpoint. It must do so
for at least two of the three methods, averaged over conditions, with no more compute than
the fixed budget on every run. It is not met at 1% (seen), on all six conditions, or on the
four unseen ones. Decomposed per method, without changing the criterion:

| Method | 1% (seen, 6 runs) | 5% and 10% (unseen, 12 runs) | What decides it |
| --- | --- | --- | --- |
| Fine-tuning | closes 59%, more compute | closes 42%, more compute | Little to close: the fixed-to-oracle gap is below the noise floor in 8 of 12 unseen runs |
| NegGrad+ | -370%, more compute | **closes 87%**, more compute (18.9% vs 8.3% of a retrain) | 1%: the utility guard stops MRS before NegGrad+ reaches the oracle. 5-10%: the transferred budget is too short (oracle at the 2x cap in 7 of 12 runs), so improving on it costs compute |
| SCRUB (max_epochs 1) | -179%, within compute | diverged in 12 of 12 runs | Its max pass diverges beyond 1% (0015) |

At 5% and 10%, the indicator does what H7a and H7b say: it keeps reporting the forget set
as member-like while the model is still far from retraining, and MRS continues in 8 of
12 NegGrad+ runs. What fails is the compute clause. A budget tuned at 1% is far too short
for 5,000 forget examples, and any rule that improves on it must spend more. With the
cap binding, these runs cannot show where MRS would stop on its own. The exploratory run
of decision 0016 (4x cap, NegGrad+, post hoc) measures that, outside the verdict.

## H7d: difficulty matching matters on atypical sets, and only there

Three measurements agree, all taken on the unseen conditions:

1. **Decisions (E5).** On random sets, class-only and class x difficulty matching stop at
   identical steps in all 12 runs. On atypical sets, class-only matching stops at the first
   check on overshoot in **12 of 12** runs and closes -65% (NegGrad+) and -187% (fine-tuning).
   Class x difficulty matching keeps going and closes 89% for NegGrad+.
2. **Calibration (H7a).** Class-only matching rejects every retrained model on atypical sets.
3. **Validity (H7b).** On atypical sets, class-only |g| is anti-correlated with the distance
   to retraining (-0.52 to -0.96): it grows as the model gets closer to retraining.

The mechanism is the one the proposal wrote down before any data. Typical never-seen
examples of the same class have lower losses than a retrained model gives atypical ones.
The class-only gap therefore measures difficulty, not membership, and difficulty matching
removes that confound.

## What this supports, and what it does not

- **Supported:** the matched-reference indicator, with difficulty matching, is calibrated
  against independent retrains and valid as a checkpoint-by-checkpoint signal of distance
  to retraining, on every condition tested, without using a retrained model. Matching on
  difficulty is necessary for atypical deletions.
- **Not supported:** MRS as a stopping rule that beats a transferred fixed budget at no
  more compute. At 1% the utility guard ends most NegGrad+ and SCRUB runs (10 of 12); beyond 1% the budget
  transfer does.
- **Not claimed:** anything beyond Fashion-MNIST, this CNN and these three methods. No
  result is a formal guarantee of forgetting for a neural network.

Caveats: three seeds per condition, one timing laptop for E2, and E5 at 1% seen before
the freeze. The reporting rule for diverged runs (0015) was set after one E2 row had been
seen, and is disclosed as such.
