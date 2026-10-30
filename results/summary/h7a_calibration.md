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
