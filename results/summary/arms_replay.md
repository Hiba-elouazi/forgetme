# MRS arms re-decided from their stored curves (decision 0020)

504 MRS arms in the store; 17 decide differently under the current controller. Distance: the run's primary metric to the retrained model; cost: passes over the same seed's retrain.

Steps read "decided at / model from": after a guard or an overshoot the model is rewound to the smallest-|g| check, and compute is charged up to the decision.

| Source | Method | Seed | Arm | Stored | Replayed | Distance stored -> replayed | Cost stored -> replayed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| e2_atypical_01 | finetune | 1 | mrs_classdiff_auc | 350 / 250 (guard: utility) | 900 / 900 (budget) | 0.3539 -> 0.3404 | 6.1% -> 15.6% |
| e2_atypical_01 | finetune | 1 | mrs_classdiff_tail | 350 / 250 (guard: utility) | 900 / 900 (budget) | 0.3539 -> 0.3404 | 6.1% -> 15.6% |
| e2_atypical_10 | neggrad_plus | 1 | mrs_classdiff_auc | 450 / 450 (guard: utility) | 550 / 550 (guard: utility) | 0.2961 -> 0.2863 | 16.5% -> 20.1% |
| e2_atypical_10 | neggrad_plus | 1 | mrs_classdiff_tail | 450 / 400 (guard: utility) | 550 / 550 (guard: utility) | 0.3284 -> 0.2863 | 16.5% -> 20.1% |
| e2_random_05 | finetune | 1 | mrs_class_auc | 100 / 100 (guard: utility) | 750 / 600 (guard: utility) | 0.0784 -> 0.0835 | 1.9% -> 14.6% |
| e2_random_05 | finetune | 1 | mrs_class_tail | 100 / 50 (guard: utility) | 750 / 750 (guard: utility) | 0.0888 -> 0.0753 | 1.9% -> 14.6% |
| e2_random_05 | finetune | 1 | mrs_classdiff_auc | 100 / 100 (guard: utility) | 750 / 750 (guard: utility) | 0.0784 -> 0.0753 | 1.9% -> 14.6% |
| e2_random_05 | finetune | 1 | mrs_classdiff_tail | 100 / 50 (guard: utility) | 750 / 50 (guard: utility) | 0.0888 -> 0.0888 | 1.9% -> 14.6% |
| e5_atypical | neggrad_plus | 1 | mrs_classdiff_auc | 100 / 100 (guard: utility) | 150 / 150 (guard: utility) | 0.2759 -> 0.2069 | 3.0% -> 4.5% |
| e5_atypical | neggrad_plus | 1 | mrs_classdiff_tail | 100 / 100 (guard: utility) | 150 / 150 (guard: utility) | 0.2759 -> 0.2069 | 3.0% -> 4.5% |
| e5_random | scrub | 1 | mrs_class_auc_guard2 | 50 / 50 (guard: utility) | 100 / 100 (in band) | 0.0523 -> 0.0623 | 1.1% -> 2.2% |
| e5_random | scrub | 1 | mrs_class_tail_guard2 | 50 / 50 (guard: utility) | 400 / 200 (guard: utility) | 0.0523 -> 0.0557 | 1.1% -> 8.7% |
| e5_random | scrub | 1 | mrs_classdiff_auc_guard2 | 50 / 50 (guard: utility) | 400 / 350 (guard: utility) | 0.0523 -> 0.0459 | 1.1% -> 8.7% |
| e5_random | scrub | 1 | mrs_classdiff_tail_guard2 | 50 / 50 (guard: utility) | 250 / 250 (in band) | 0.0523 -> 0.0585 | 1.1% -> 5.5% |
| e5_random | scrub | 2 | mrs_class_auc | 150 / 100 (guard: utility) | 300 / 100 (guard: utility) | 0.0725 -> 0.0725 | 3.3% -> 6.6% |
| e5_random | scrub | 2 | mrs_class_tail | 150 / 150 (guard: utility) | 300 / 300 (guard: utility) | 0.0684 -> 0.0685 | 3.3% -> 6.6% |
| e5_random | scrub | 2 | mrs_classdiff_auc | 150 / 100 (guard: utility) | 300 / 100 (guard: utility) | 0.0725 -> 0.0725 | 3.3% -> 6.6% |

## Criterion 7.5, mrs_classdiff_auc: Unseen conditions (the verdict)

Stored: NOT MET

- finetune: w1_log1p fixed 0.230, oracle 0.221, mrs_classdiff_auc 0.226 -> gap closed 42.1% (12 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.215, oracle 0.181, mrs_classdiff_auc 0.186 -> gap closed 86.7% (12 runs), compute ABOVE the fixed budget -> does not meet
- scrub: all 12 runs diverged (decision 0015) -> does not meet

Replayed: NOT MET

- finetune: w1_log1p fixed 0.230, oracle 0.221, mrs_classdiff_auc 0.225 -> gap closed 44.9% (12 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.215, oracle 0.181, mrs_classdiff_auc 0.185 -> gap closed 89.1% (12 runs), compute ABOVE the fixed budget -> does not meet
- scrub: all 12 runs diverged (decision 0015) -> does not meet


## Criterion 7.5, mrs_classdiff_auc: All six conditions (e5_random and the E2 cells)

Stored: NOT MET

- finetune: w1_log1p fixed 0.229, oracle 0.219, mrs_classdiff_auc 0.225 -> gap closed 41.2% (18 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.166, oracle 0.141, mrs_classdiff_auc 0.155 -> gap closed 44.4% (18 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.182, oracle 0.152, mrs_classdiff_auc 0.211 -> gap closed -97.5% (18 runs; 12 of 18 runs diverged, means over the others), compute within the fixed budget -> does not meet

Replayed: NOT MET

- finetune: w1_log1p fixed 0.229, oracle 0.219, mrs_classdiff_auc 0.224 -> gap closed 49.7% (18 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.166, oracle 0.141, mrs_classdiff_auc 0.155 -> gap closed 46.5% (18 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.182, oracle 0.152, mrs_classdiff_auc 0.211 -> gap closed -97.5% (18 runs; 12 of 18 runs diverged, means over the others), compute within the fixed budget -> does not meet


## Criterion 7.5, mrs_classdiff_auc: 1% (e5_random, e5_atypical)

Stored: NOT MET

- finetune: w1_log1p fixed 0.217, oracle 0.207, mrs_classdiff_auc 0.212 -> gap closed 58.6% (6 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.067, oracle 0.052, mrs_classdiff_auc 0.124 -> gap closed -370.4% (6 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.163, oracle 0.143, mrs_classdiff_auc 0.201 -> gap closed -178.8% (6 runs), compute within the fixed budget -> does not meet

Replayed: NOT MET

- finetune: w1_log1p fixed 0.217, oracle 0.207, mrs_classdiff_auc 0.212 -> gap closed 58.6% (6 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.067, oracle 0.052, mrs_classdiff_auc 0.113 -> gap closed -295.0% (6 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.163, oracle 0.143, mrs_classdiff_auc 0.201 -> gap closed -178.8% (6 runs), compute within the fixed budget -> does not meet
