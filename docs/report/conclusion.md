# Conclusion (first draft, Nourhane; both own it, proposal 9.5)

Draft of 31 Oct. Items marked [pending] wait for runs that need no training:
- population attacks and H7b's E4 half on the cached E4 models (#35, cloud);
- the exploratory 4x cap of decision 0016 (#32, timing laptop).

## What we set out to do

We asked whether an iterative unlearning method can decide when to stop without a retrained
model, and we tested one answer against retraining oracles. **Matched-reference stopping
(MRS)** compares the forget set's losses with those of never-seen examples of the same
class and difficulty, and stops once the gap stays within a tested tolerance. We chose a
testbed small enough to retrain for every condition, so that every stop could be audited.
The protocol, the hypotheses and the success criterion were written down before the
confirmatory runs.

## What we found

1. **MRS does not meet its pre-registered criterion.** It is not met at 1%, on all six
   conditions, or on the four conditions not seen at the freeze
   (`e5_unseen_conditions.md`). The reasons differ by method and by size:
   - **SCRUB, as tuned:** diverged at 5% and 10% (decision 0015).
   - **Fine-tuning:** has almost nothing to close; its fixed-to-oracle gap is below the
     noise floor in 7 of 12 unseen runs.
   - **NegGrad+ at 1%:** the utility guard ends most runs before the method reaches
     retraining.
   - **NegGrad+ beyond 1%:** MRS recovers 87% of the oracle's improvement, but not within
     the fixed budget's compute. The budget transferred from 1% is far too short, and any
     rule that improves on it must spend more.

   Where MRS would stop if allowed to run further is the exploratory question of 0016
   [pending].
2. **The indicator behind MRS does part of its job.**
   - It puts all 18 untouched originals on the "still a member" side and 34 of 36
     independent retrains inside its band. That meets H7a's 90% as a point estimate, not
     with confidence (95% CI 81-99%).
   - Its power falls with the size of a random request: about a quarter of originals are
     caught at 50 examples, against all of them at 500 or more.
   - Its gap shrinks as checkpoints approach retraining on 49 of 51 trajectories.
   - But a step counter orders most trajectories as well. The indicator adds ordering
     information mainly where a method overshoots (H7b, descriptive, decision 0017).
   - It reads a diverged model as matched; only the utility guard stops MRS there.
3. **Matching on difficulty is necessary for atypical deletions.** Without it, the
   indicator compares hard forget examples with typical never-seen ones. It then reads
   the untouched model as already forgotten and accepts no retrained model (H7a), and it
   stops every atypical run at its first check. With it, MRS keeps going and closes 89% of NegGrad+'s
   gap. This was predicted before any data (H7d), and three measurements agree.
4. **Close on average is not forgotten.** At random 1%, NegGrad+ is within the
   retrain-vs-retrain noise floor on the population-level loss distribution on all three
   timing-laptop seeds. A per-example ensemble test still detects it on the forget set,
   and no method reaches retraining example by example (E4). Population-level closeness
   is therefore not sufficient evidence of forgetting [the same comparison on the same E4
   models: pending]. On atypical sets the original is 4-5 times farther from retraining
   than on random sets of the same size, and every method leaves more behind there.
5. **The pipeline recognises near-exact unlearning when it happens.** For logistic
   regression, one Newton step closes 89-96% of the distance to the exact retrained
   optimum. Its cost grows with the request, as predicted (E3).

## What this means

A retrain-free stopping rule needs more than a calibrated indicator. On this testbed, the
indicator and difficulty matching behaved largely as designed. The verdict was decided
instead by how budgets transfer across deletion sizes and by a utility guard that binds
first. A rule judged against "no more compute than a fixed budget" can only win where that
budget is roughly right. Any future version should be evaluated against a budget-free
baseline as well.

Small deletion requests remain hard to audit without an oracle, for any rank test (Yang &
Yeung 2026). Population-level tests understate what remains, which is why we audited every
stop against retraining. These are empirical results on Fashion-MNIST, one small CNN and
three methods. No result here is a formal guarantee of forgetting for a neural network,
and nothing here is a statement about legal compliance.

## Future work

- Stop a fourth method that trains toward held-out references (Reference-Guided MU) with
  the same rule, to test method-agnosticism beyond the three methods here.
- Replace "no more compute than the transferred budget" with a size-aware budget, and
  re-test the criterion where the budget is not the binding constraint.
- Add a non-finite-loss check in front of the indicator, so that a diverged model is never
  read as matched.
- Repeat the study on a dataset where original and retrained models differ more on forget
  points (Mavrothalassitis et al. 2025).
