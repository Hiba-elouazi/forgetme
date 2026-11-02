# H7a: does the indicator accept retrained models and reject the original?

Each condition's cached models, scored as E5 scores a checkpoint (float64 losses on the forget set and H_cal, the condition's strata). The band is the frozen rule's, read from the condition's E5 curves: epsilon = max(tau at the run's first check, |g of the retrained dev model|), one per method run (0008). **Accepted:** |g| <= every run's band. **Rejected:** g above every band (the forget set still looks like training data). **Overshoot:** g below minus every band (MRS would rewind, not reject). A diverged run has no band (its tau comes from a model with NaN weights), so the 12 diverged SCRUB runs (0015) are left out of the bands. Retrained draws: the oracle and the noise-floor retrain of every seed. The two draws of a seed share its forget set and strata, so draws are not independent.

## mrs_class_auc

| Condition | Forget examples | Retrained accepted | Original rejected (g > epsilon) | Original overshoot (g < -epsilon) |
| --- | --- | --- | --- | --- |
| e1_mvp | 500 | 6 of 6 (100%) | 2 of 3 (67%) | 0 of 3 |
| e2_atypical_01 | 500 | 0 of 6 (0%) | 0 of 3 (0%) | 3 of 3 |
| e2_atypical_05 | 2500 | 0 of 6 (0%) | 0 of 3 (0%) | 3 of 3 |
| e2_atypical_10 | 5000 | 0 of 6 (0%) | 0 of 3 (0%) | 3 of 3 |
| e2_random_05 | 2500 | 6 of 6 (100%) | 3 of 3 (100%) | 0 of 3 |
| e2_random_10 | 5000 | 6 of 6 (100%) | 3 of 3 (100%) | 0 of 3 |

All conditions: retrained accepted 18 of 36 (50.0%; 95% Clopper-Pearson 33%-67%); original rejected 8 of 18, overshoot 9 of 18; with the diverged runs' bands included (0019): 18 of 36 accepted, 8 of 18 rejected.

18 retrained draws not accepted; g / epsilon median -24.92, range -26.73 to -12.97.

## mrs_class_tail

| Condition | Forget examples | Retrained accepted | Original rejected (g > epsilon) | Original overshoot (g < -epsilon) |
| --- | --- | --- | --- | --- |
| e1_mvp | 500 | 6 of 6 (100%) | 3 of 3 (100%) | 0 of 3 |
| e2_atypical_01 | 500 | 0 of 6 (0%) | 0 of 3 (0%) | 3 of 3 |
| e2_atypical_05 | 2500 | 0 of 6 (0%) | 0 of 3 (0%) | 3 of 3 |
| e2_atypical_10 | 5000 | 0 of 6 (0%) | 0 of 3 (0%) | 3 of 3 |
| e2_random_05 | 2500 | 5 of 6 (83%) | 3 of 3 (100%) | 0 of 3 |
| e2_random_10 | 5000 | 6 of 6 (100%) | 3 of 3 (100%) | 0 of 3 |

All conditions: retrained accepted 17 of 36 (47.2%; 95% Clopper-Pearson 30%-65%); original rejected 9 of 18, overshoot 9 of 18; with the diverged runs' bands included (0019): 17 of 36 accepted, 3 of 18 rejected.

19 retrained draws not accepted; g / epsilon median -22.54, range -29.80 to -1.29.

## mrs_classdiff_auc

| Condition | Forget examples | Retrained accepted | Original rejected (g > epsilon) | Original overshoot (g < -epsilon) |
| --- | --- | --- | --- | --- |
| e1_mvp | 500 | 6 of 6 (100%) | 3 of 3 (100%) | 0 of 3 |
| e2_atypical_01 | 500 | 5 of 6 (83%) | 3 of 3 (100%) | 0 of 3 |
| e2_atypical_05 | 2500 | 6 of 6 (100%) | 3 of 3 (100%) | 0 of 3 |
| e2_atypical_10 | 5000 | 6 of 6 (100%) | 3 of 3 (100%) | 0 of 3 |
| e2_random_05 | 2500 | 6 of 6 (100%) | 3 of 3 (100%) | 0 of 3 |
| e2_random_10 | 5000 | 5 of 6 (83%) | 3 of 3 (100%) | 0 of 3 |

All conditions: retrained accepted 34 of 36 (94.4%; 95% Clopper-Pearson 81%-99%); original rejected 18 of 18, overshoot 0 of 18; with the diverged runs' bands included (0019): 28 of 36 accepted, 18 of 18 rejected.

Retrained draws not accepted:

| Condition | Seed | Role | g | epsilon (method runs) | g / epsilon |
| --- | --- | --- | --- | --- | --- |
| e2_atypical_01 | 0 | retrain-noise-floor | -0.0334 | 0.0316-0.0327 | -1.04 |
| e2_random_10 | 0 | retrain-oracle | +0.0123 | 0.0112-0.0112 | +1.10 |

## mrs_classdiff_tail

| Condition | Forget examples | Retrained accepted | Original rejected (g > epsilon) | Original overshoot (g < -epsilon) |
| --- | --- | --- | --- | --- |
| e1_mvp | 500 | 6 of 6 (100%) | 2 of 3 (67%) | 0 of 3 |
| e2_atypical_01 | 500 | 5 of 6 (83%) | 3 of 3 (100%) | 0 of 3 |
| e2_atypical_05 | 2500 | 6 of 6 (100%) | 3 of 3 (100%) | 0 of 3 |
| e2_atypical_10 | 5000 | 6 of 6 (100%) | 3 of 3 (100%) | 0 of 3 |
| e2_random_05 | 2500 | 6 of 6 (100%) | 3 of 3 (100%) | 0 of 3 |
| e2_random_10 | 5000 | 6 of 6 (100%) | 3 of 3 (100%) | 0 of 3 |

All conditions: retrained accepted 35 of 36 (97.2%; 95% Clopper-Pearson 85%-100%); original rejected 17 of 18, overshoot 0 of 18; with the diverged runs' bands included (0019): 35 of 36 accepted, 5 of 18 rejected.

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

## Reading (31 Oct, timing laptop)

Nourhane, prepared with Claude Code. Six conditions (E1 and the five E2 cells) x three seeds
of the timing laptop's cached models: 36 retrained draws and 18 originals per variant.
Nothing was trained. The rule is the frozen one: float64 losses, and the band of each method
run read from the condition's E5 curves (0008). This replaces the 30 Oct run, which used
float32 losses, each scored model's own tau, and |g| for rejection (Hiba, review of #31).

**A fix made after seeing a table, disclosed (decision 0019, proposed).** The first table of
this re-run (commit 8416354) also used the bands of the 12 diverged SCRUB runs at 5% and
10%. Their tau comes from a model with NaN weights (0 to 1.1e-16), so their epsilon was the
dev term alone, 0.0109. Because a draw counted as accepted only inside every run's band,
that table gave the primary variant 28 of 36. A band computed on a broken model is not a
band, so they are now left out (`h7a.bands`, tested); the stored rows are unchanged and the
report reads the bands again from the curves. With them left out, no verdict depends on
which method's band is used (no "mixed" case). 0019 reports both versions: with the diverged
bands included, the primary variant accepts 28 of 36 (78%) and H7a is not met.

1. **The primary variant (class x difficulty, AUC) accepts 34 of 36 retrained draws (28 of
   36 with the diverged bands, 0019) and puts 18 of 18 originals on the member side**
   (g > epsilon). 94% meets H7a's 90% as a point estimate, but its 95% Clopper-Pearson
   interval (81-99%) includes values below 90%, and the two draws of a seed share its
   forget set. **H7a is met as a point estimate, not with confidence.** The two draws not
   accepted sit just outside the band, on opposite sides: atypical 1% seed 0's noise-floor
   retrain at -1.04 band widths, and random 10% seed 0's oracle at +1.10.
2. **Class-only matching is miscalibrated on atypical sets, in a specific direction.** It
   accepts none of the 18 atypical retrains, which sit at about -25 band widths, and it
   reads every atypical original as overshoot (9 of 9), never as a member. Never-seen
   references matched on class only are much easier than atypical forget examples, so even a
   model that never saw them looks "too unfamiliar". On random sets class-only matching is
   calibrated (18 of 18 with the AUC, 17 of 18 with the tail) and rejects 8 of 9 originals
   with the AUC. This is H7d from the calibration side.
3. **Power falls with the size of the request, on random sets only.** At full size (500 to
   5,000 examples) the primary variant rejects every original. On random subsets of the same
   forget sets it rejects 17-30% of originals at 50 examples, 37-57% at 100 and 73-93% at
   250, depending on the condition; on atypical sets, 97-100% at every size. Retrained draws
   stay accepted at 90-98%. This agrees with the dev study (0007: below 50% under about 100
   examples): a small random deletion request is rarely told apart from retraining. Yang &
   Yeung (2026) give a related but different limit, a combinatorial one for exact rank tests
   with Holm correction; ours is statistical power. The subset band uses the scored model's
   own tau, since E5 has no run at those sizes (a declared approximation).
4. **The tail statistic with difficulty matching** accepts 35 of 36 retrains and rejects 17
   of 18 originals (5 of 18 with the diverged bands, 0019; one E1 original inside the
   band). At subset sizes it has less power than
   the AUC (pooled 27%, 53% and 63% at 50, 100 and 250, against 60%, 74% and 91%).

The band for E1 comes from E5 at random 1%, which ran in the cloud: the same forget sets and
strata, but the dev model's g and the tau in that band come from cloud models, while E1's
scores come from the timing laptop's models. For the AUC, tau depends almost only on stratum
sizes, so this mix of machines is very likely harmless (0019, point 4). H7b (validity) is in
`h7b_validity.md`; it is descriptive (0017).
