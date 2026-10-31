# H7a: does the indicator accept retrained models and reject the original?

Each condition's cached models, scored as E5 scores a checkpoint (float64 losses on the forget set and H_cal, the condition's strata). The band is the frozen rule's, read from the condition's E5 curves: epsilon = max(tau at the run's first check, |g of the retrained dev model|), one per method run (0008). **Accepted:** |g| <= every run's band. **Rejected:** g above every band (the forget set still looks like training data). **Overshoot:** g below minus every band (MRS would rewind, not reject). Retrained draws: the oracle and the noise-floor retrain of every seed. The two draws of a seed share its forget set and strata, so draws are not independent.

## mrs_class_auc

| Condition | Forget examples | Retrained accepted | Original rejected (g > epsilon) | Original overshoot (g < -epsilon) |
| --- | --- | --- | --- | --- |
| e1_mvp | 500 | 6 of 6 (100%) | 2 of 3 (67%) | 0 of 3 |
| e2_atypical_01 | 500 | 0 of 6 (0%) | 0 of 3 (0%) | 3 of 3 |
| e2_atypical_05 | 2500 | 0 of 6 (0%) | 0 of 3 (0%) | 3 of 3 |
| e2_atypical_10 | 5000 | 0 of 6 (0%) | 0 of 3 (0%) | 3 of 3 |
| e2_random_05 | 2500 | 6 of 6 (100%) | 3 of 3 (100%) | 0 of 3 |
| e2_random_10 | 5000 | 6 of 6 (100%) | 3 of 3 (100%) | 0 of 3 |

All conditions: retrained accepted 18 of 36 (50.0%; 95% Clopper-Pearson 33%-100%); original rejected 8 of 18, overshoot 9 of 18.

18 retrained draws not accepted; g / epsilon median -25.35, range -26.73 to -12.97.

## mrs_class_tail

| Condition | Forget examples | Retrained accepted | Original rejected (g > epsilon) | Original overshoot (g < -epsilon) |
| --- | --- | --- | --- | --- |
| e1_mvp | 500 | 6 of 6 (100%) | 3 of 3 (100%) | 0 of 3 |
| e2_atypical_01 | 500 | 0 of 6 (0%) | 0 of 3 (0%) | 3 of 3 |
| e2_atypical_05 | 2500 | 0 of 6 (0%) | 0 of 3 (0%) | 3 of 3 |
| e2_atypical_10 | 5000 | 0 of 6 (0%) | 0 of 3 (0%) | 3 of 3 |
| e2_random_05 | 2500 | 5 of 6 (83%) | 0 of 3 (0%) | 0 of 3 |
| e2_random_10 | 5000 | 6 of 6 (100%) | 0 of 3 (0%) | 0 of 3 |

All conditions: retrained accepted 17 of 36 (47.2%; 95% Clopper-Pearson 30%-100%); original rejected 3 of 18, overshoot 9 of 18.

19 retrained draws not accepted; g / epsilon median -8.00, range -13.14 to -0.42.

## mrs_classdiff_auc

| Condition | Forget examples | Retrained accepted | Original rejected (g > epsilon) | Original overshoot (g < -epsilon) |
| --- | --- | --- | --- | --- |
| e1_mvp | 500 | 6 of 6 (100%) | 3 of 3 (100%) | 0 of 3 |
| e2_atypical_01 | 500 | 5 of 6 (83%) | 3 of 3 (100%) | 0 of 3 |
| e2_atypical_05 | 2500 | 4 of 6 (67%) | 3 of 3 (100%) | 0 of 3 |
| e2_atypical_10 | 5000 | 4 of 6 (67%) | 3 of 3 (100%) | 0 of 3 |
| e2_random_05 | 2500 | 4 of 6 (67%) | 3 of 3 (100%) | 0 of 3 |
| e2_random_10 | 5000 | 5 of 6 (83%) | 3 of 3 (100%) | 0 of 3 |

All conditions: retrained accepted 28 of 36 (77.8%; 95% Clopper-Pearson 61%-0%); original rejected 18 of 18, overshoot 0 of 18.

Retrained draws not accepted:

| Condition | Seed | Role | g | epsilon (method runs) | g / epsilon |
| --- | --- | --- | --- | --- | --- |
| e2_atypical_01 | 0 | retrain-noise-floor | -0.0334 | 0.0316-0.0327 | -1.04 |
| e2_random_05 | 0 | retrain-noise-floor | -0.0114 | 0.0109-0.0142 | -0.87 |
| e2_random_05 | 1 | retrain-noise-floor | +0.0117 | 0.0109-0.0142 | +0.90 |
| e2_random_10 | 0 | retrain-oracle | +0.0123 | 0.0109-0.0112 | +1.11 |
| e2_atypical_05 | 0 | retrain-noise-floor | -0.0123 | 0.0109-0.0221 | -0.67 |
| e2_atypical_05 | 2 | retrain-oracle | +0.0132 | 0.0109-0.0215 | +0.73 |
| e2_atypical_10 | 1 | retrain-oracle | +0.0171 | 0.0109-0.0197 | +1.03 |
| e2_atypical_10 | 2 | retrain-noise-floor | +0.0156 | 0.0109-0.0202 | +0.92 |

## mrs_classdiff_tail

| Condition | Forget examples | Retrained accepted | Original rejected (g > epsilon) | Original overshoot (g < -epsilon) |
| --- | --- | --- | --- | --- |
| e1_mvp | 500 | 6 of 6 (100%) | 2 of 3 (67%) | 0 of 3 |
| e2_atypical_01 | 500 | 5 of 6 (83%) | 3 of 3 (100%) | 0 of 3 |
| e2_atypical_05 | 2500 | 6 of 6 (100%) | 0 of 3 (0%) | 0 of 3 |
| e2_atypical_10 | 5000 | 6 of 6 (100%) | 0 of 3 (0%) | 0 of 3 |
| e2_random_05 | 2500 | 6 of 6 (100%) | 0 of 3 (0%) | 0 of 3 |
| e2_random_10 | 5000 | 6 of 6 (100%) | 0 of 3 (0%) | 0 of 3 |

All conditions: retrained accepted 35 of 36 (97.2%; 95% Clopper-Pearson 85%-0%); original rejected 5 of 18, overshoot 0 of 18.

Retrained draws not accepted:

| Condition | Seed | Role | g | epsilon (method runs) | g / epsilon |
| --- | --- | --- | --- | --- | --- |
| e2_atypical_01 | 0 | retrain-oracle | -0.0460 | 0.0380-0.0380 | -1.21 |

## Power by forget-set size

Random subsets of each forget set (10 per size, seed and model), scored on the same cached models. E5 has no run at these sizes, so the band is max(tau of the subset on the scored model, |g of the retrained dev model|): a declared approximation of the rule. The full-size rows are the tables above.

| Variant | Condition | n | Originals rejected | Retrained accepted | Originals' g / epsilon, median |
| --- | --- | --- | --- | --- | --- |
| mrs_classdiff_auc | e1_mvp | 50 | 5 of 30 (17%) | 57 of 60 (95%) | +0.65 |
| mrs_classdiff_auc | e1_mvp | 100 | 11 of 30 (37%) | 57 of 60 (95%) | +0.84 |
| mrs_classdiff_auc | e1_mvp | 250 | 24 of 30 (80%) | 60 of 60 (100%) | +1.21 |
| mrs_classdiff_auc | e2_atypical_01 | 50 | 30 of 30 (100%) | 54 of 60 (90%) | +1.89 |
| mrs_classdiff_auc | e2_atypical_01 | 100 | 30 of 30 (100%) | 58 of 60 (97%) | +2.85 |
| mrs_classdiff_auc | e2_atypical_01 | 250 | 30 of 30 (100%) | 55 of 60 (92%) | +4.05 |
| mrs_classdiff_auc | e2_atypical_05 | 50 | 29 of 30 (97%) | 56 of 60 (93%) | +2.02 |
| mrs_classdiff_auc | e2_atypical_05 | 100 | 30 of 30 (100%) | 57 of 60 (95%) | +2.83 |
| mrs_classdiff_auc | e2_atypical_05 | 250 | 30 of 30 (100%) | 58 of 60 (97%) | +4.19 |
| mrs_classdiff_auc | e2_atypical_10 | 50 | 30 of 30 (100%) | 59 of 60 (98%) | +2.03 |
| mrs_classdiff_auc | e2_atypical_10 | 100 | 30 of 30 (100%) | 57 of 60 (95%) | +2.94 |
| mrs_classdiff_auc | e2_atypical_10 | 250 | 30 of 30 (100%) | 58 of 60 (97%) | +4.12 |
| mrs_classdiff_auc | e2_random_05 | 50 | 9 of 30 (30%) | 57 of 60 (95%) | +0.75 |
| mrs_classdiff_auc | e2_random_05 | 100 | 15 of 30 (50%) | 57 of 60 (95%) | +0.99 |
| mrs_classdiff_auc | e2_random_05 | 250 | 28 of 30 (93%) | 58 of 60 (97%) | +1.47 |
| mrs_classdiff_auc | e2_random_10 | 50 | 5 of 30 (17%) | 58 of 60 (97%) | +0.54 |
| mrs_classdiff_auc | e2_random_10 | 100 | 17 of 30 (57%) | 58 of 60 (97%) | +1.03 |
| mrs_classdiff_auc | e2_random_10 | 250 | 22 of 30 (73%) | 57 of 60 (95%) | +1.45 |
| mrs_class_auc | all conditions | 50 | 1 of 180 (1%) | 178 of 360 (49%) | -1.73 |
| mrs_class_tail | all conditions | 50 | 10 of 180 (6%) | 173 of 360 (48%) | -0.25 |
| mrs_classdiff_auc | all conditions | 50 | 108 of 180 (60%) | 341 of 360 (95%) | +1.47 |
| mrs_classdiff_tail | all conditions | 50 | 48 of 180 (27%) | 340 of 360 (94%) | +0.99 |
| mrs_class_auc | all conditions | 100 | 15 of 180 (8%) | 170 of 360 (47%) | -2.30 |
| mrs_class_tail | all conditions | 100 | 40 of 180 (22%) | 176 of 360 (49%) | +0.17 |
| mrs_classdiff_auc | all conditions | 100 | 133 of 180 (74%) | 344 of 360 (96%) | +1.80 |
| mrs_classdiff_tail | all conditions | 100 | 95 of 180 (53%) | 349 of 360 (97%) | +1.14 |
| mrs_class_auc | all conditions | 250 | 34 of 180 (19%) | 172 of 360 (48%) | -3.49 |
| mrs_class_tail | all conditions | 250 | 83 of 180 (46%) | 172 of 360 (48%) | -0.35 |
| mrs_classdiff_auc | all conditions | 250 | 164 of 180 (91%) | 346 of 360 (96%) | +3.08 |
| mrs_classdiff_tail | all conditions | 250 | 114 of 180 (63%) | 344 of 360 (96%) | +1.74 |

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
