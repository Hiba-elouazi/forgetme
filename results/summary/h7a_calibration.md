# H7a: does the indicator accept retrained models and reject the original?

Each condition's cached models, scored against H_cal with the condition's strata. Accepted: |g| <= epsilon = max(tau, |g of the retrained dev model|) (section 7.3). Retrained draws: the oracle and the noise-floor retrain of every seed, two independent retrains. H7a expects at least 90% of retrained draws accepted and the original rejected; power is the share of originals rejected.

## mrs_class_auc

| Condition | Forget examples | Retrained accepted | Original rejected |
| --- | --- | --- | --- |
| e1_mvp | 500 | 6 of 6 (100%) | 2 of 3 (67%) |
| e2_atypical_01 | 500 | 0 of 6 (0%) | 3 of 3 (100%) |
| e2_atypical_05 | 2500 | 0 of 6 (0%) | 3 of 3 (100%) |
| e2_atypical_10 | 5000 | 0 of 6 (0%) | 3 of 3 (100%) |
| e2_random_05 | 2500 | 6 of 6 (100%) | 3 of 3 (100%) |
| e2_random_10 | 5000 | 6 of 6 (100%) | 3 of 3 (100%) |

All conditions: retrained accepted 18 of 36, original rejected 17 of 18.

## mrs_class_tail

| Condition | Forget examples | Retrained accepted | Original rejected |
| --- | --- | --- | --- |
| e1_mvp | 500 | 6 of 6 (100%) | 3 of 3 (100%) |
| e2_atypical_01 | 500 | 0 of 6 (0%) | 3 of 3 (100%) |
| e2_atypical_05 | 2500 | 0 of 6 (0%) | 3 of 3 (100%) |
| e2_atypical_10 | 5000 | 0 of 6 (0%) | 3 of 3 (100%) |
| e2_random_05 | 2500 | 5 of 6 (83%) | 3 of 3 (100%) |
| e2_random_10 | 5000 | 6 of 6 (100%) | 3 of 3 (100%) |

All conditions: retrained accepted 17 of 36, original rejected 18 of 18.

## mrs_classdiff_auc

| Condition | Forget examples | Retrained accepted | Original rejected |
| --- | --- | --- | --- |
| e1_mvp | 500 | 6 of 6 (100%) | 3 of 3 (100%) |
| e2_atypical_01 | 500 | 5 of 6 (83%) | 3 of 3 (100%) |
| e2_atypical_05 | 2500 | 6 of 6 (100%) | 3 of 3 (100%) |
| e2_atypical_10 | 5000 | 6 of 6 (100%) | 3 of 3 (100%) |
| e2_random_05 | 2500 | 6 of 6 (100%) | 3 of 3 (100%) |
| e2_random_10 | 5000 | 5 of 6 (83%) | 3 of 3 (100%) |

All conditions: retrained accepted 34 of 36, original rejected 18 of 18.

## mrs_classdiff_tail

| Condition | Forget examples | Retrained accepted | Original rejected |
| --- | --- | --- | --- |
| e1_mvp | 500 | 6 of 6 (100%) | 3 of 3 (100%) |
| e2_atypical_01 | 500 | 4 of 6 (67%) | 3 of 3 (100%) |
| e2_atypical_05 | 2500 | 6 of 6 (100%) | 3 of 3 (100%) |
| e2_atypical_10 | 5000 | 6 of 6 (100%) | 3 of 3 (100%) |
| e2_random_05 | 2500 | 5 of 6 (83%) | 3 of 3 (100%) |
| e2_random_10 | 5000 | 6 of 6 (100%) | 3 of 3 (100%) |

All conditions: retrained accepted 33 of 36, original rejected 18 of 18.

## Reading (30 Oct, timing laptop)

Nourhane, prepared with Claude Code. Six conditions (E1 and the five E2 cells) x three seeds:
36 independently retrained draws (the oracle and the noise-floor retrain of every seed)
and 18 originals per variant, from the timing laptop's cached models; nothing was trained.

1. **H7a holds for the primary variant (class x difficulty, AUC).** It accepts **34 of 36**
   retrained draws (94%; 95% Clopper-Pearson interval 81-99%) and rejects **18 of 18**
   originals, at every size from 500 to 5,000 forget examples. The two rejected retrains are
   one at atypical 1% and one at random 10%. The tail statistic with difficulty matching
   is close behind (33 of 36, 18 of 18).
2. **Class-only matching is miscalibrated on atypical sets.** It rejects **every** retrained
   draw at atypical 1%, 5% and 10% (0 of 18 accepted, both statistics): a model that never
   saw the forget set still looks "too unfamiliar" next to typical examples of the same
   class. A rule built on it can never accept a correct model there, which is why it stops
   at the first check on overshoot (E5, `e5_unseen_conditions.md`). On random sets it is
   calibrated (18 of 18 with the AUC, 17 of 18 with the tail). This is H7d's mechanism from the calibration side,
   after H7b's from the validity side (`h7b_validity.md`).
3. **Power.** Every variant with difficulty matching rejects every original at every size.
   Class-only AUC misses one E1 original (2 of 3). Power on smaller subsets of a forget set
   was measured on the dev condition (0007, `indicator_power.csv`): it falls below 50% under
   about 100 examples.

So the indicator behind the primary rule is calibrated and valid on these conditions (H7a,
H7b), and still the 7.5 criterion is not met: the verdict is decided by how budgets transfer
across deletion sizes, not by the indicator (`e5_unseen_conditions.md`). That is the useful
negative result the protocol anticipated.
