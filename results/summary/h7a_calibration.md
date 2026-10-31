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

## Reading (31 Oct): superseded, re-run pending

Nourhane, prepared with Claude Code. The tables above come from the first run (30 Oct), which
Hiba's review of #31 showed was not exactly the frozen rule:

- it counted |g| > epsilon as rejection, so an original that MRS would read as overshoot
  (g < -epsilon) was counted as rejected;
- it used float32 losses, and tau from each scored model's own permutation null, where E5
  uses float64 and the band of the run's first check.

`forgetme.calibrate.h7a` now reads every band from the condition's E5 curves and reports
signed verdicts, the retrained draws not accepted with g / epsilon, and power on subsets of
50, 100 and 250 examples. Hiba's recount of this first run with the sign: the primary variant
still rejects 18 of 18 originals with g > epsilon, while class-only matching rejects 8 of 18
(AUC) and 9 of 18 (tail); the other originals sit at g of about -0.27 on atypical sets,
i.e. class-only matching reads the untouched original as *already forgotten*. The tables and
this reading are rewritten after the re-run on the timing laptop, where the models are
cached. Nothing is trained.
