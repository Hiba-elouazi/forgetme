# Conclusion (first draft, Nourhane; both own it, proposal 9.5)

Draft of 31 Oct, revised 1 and 2 Nov after Hiba's reviews of #38. Items marked [pending]
wait for an open PR:
- H7a under the frozen band (#31, decision 0019 proposed);
- the exploratory 4x cap of decision 0016 (run on 1 Nov; results in review, #42);
- SSD, the stretch method, on the E2 grid (#48).

On main: H7b (#30, decision 0017, signed by both), the same-model population attacks and
H7b's E4 half (#35), and both re-runs of decision 0020 (#49, #53). Where 0020 moved a
number, the post-0020 value comes first and the old one follows in parentheses.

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
2. **The indicator behind MRS does part of its job** [H7a pending #31; H7b on main, #30].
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
   the 12 runs at atypical 5% and 10%) and, in H7a [pending #31], reads the untouched model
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
| RQ1: at random 1%, NegGrad+ and SCRUB bring population membership to the retrained level, fine-tuning does not | **not supported** on E4's 16-model ensembles (no method reaches the retrained AUC); **inconclusive** on single models (E1) | `privacy.md` |
| RQ2: on test data the methods are inside the noise floor, on the forget set they are not | **supported on the forget set** (exceptions at random 1%); **inconclusive on test data**, except SCRUB at random 1% | `privacy.md` |
| RQ3: test-accuracy loss grows with size and is largest for ascent-based methods | **not supported** for fine-tuning and NegGrad+ at the transferred budgets; SCRUB collapses at 5% and 10% (0015) | `privacy.md` |
| RQ4: population attacks report less residual signal than per-example ensemble tests | **not supported** on the same E4 models | `privacy.md` |
| RQ5: small cost at 1%, shrinking advantage; Newton pays only with a precomputed Hessian | **supported**, both halves | `cost.md` |
| RQ6: atypical sets leave more residual signal than random ones | **supported** in the paired excess on every seed; smaller in noise-floor units | `privacy.md` |
| RQ7: MRS ends closer to the oracle than a transferred budget, most on atypical sets | **mixed**: yes beyond 1%, most on atypical sets for NegGrad+; no at 1% for NegGrad+ and SCRUB | `mrs_validation.md` |
| H3: one Newton step closes at least 90% of the distance and cuts the gradient 10x at random 1% | **met** on seeds 0-2 (93.9-97.9%, 22.5-34.0x); thresholds revised post hoc (0004) | `e3_sizes.md` |
| H7a: the indicator accepts at least 90% of retrained draws and rejects the original | **met as a point estimate, not with confidence**, under a band rule set after the data (0019) [pending #31] | `mrs_validation.md` |
| H7b: \|g\| rank-correlates with the distance to retraining | **descriptive** (0017): yes on 49 of 51 trajectories, but a step counter does almost as well | `mrs_validation.md` |
| H7c: MRS beats the transferred budget at no more compute (criterion 7.5) | **not supported**: NOT MET at 1%, on all six conditions and on the four unseen ones | `mrs_validation.md` |
| H7d: class-only matching stops too early on atypical sets; difficulty matching fixes it | **supported** by E5's decisions on unseen data | `mrs_validation.md` |

## What this means

A retrain-free stopping rule needs more than an indicator that orders checkpoints. On this
testbed, the verdict was decided by how budgets transfer across deletion sizes and by a
utility guard that binds first, more than by the indicator. A rule judged against "no more
compute than a fixed budget" can only win where that budget is roughly right. Any future
version should be evaluated against a budget-free baseline as well. Whether the indicator
is calibrated enough to stop well on its own is pending #31.

Small random deletion requests are rarely told apart from retraining by this indicator
(statistical power: 42% of originals at 50 examples in the dev study, 0007; 17-30% on
random sets in H7a [pending #31]; Yang & Yeung 2026 give a related, combinatorial limit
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
