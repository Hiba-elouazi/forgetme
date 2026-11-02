# MRS arms re-decided from their stored curves (decision 0020)

600 MRS arms in the store; 0 decide differently under the current controller. Distance: the run's primary metric to the retrained model; cost: passes over the same seed's retrain.


## Criterion 7.5, mrs_classdiff_auc: Unseen conditions (the verdict)

Stored: NOT MET

- finetune: w1_log1p fixed 0.230, oracle 0.221, mrs_classdiff_auc 0.225 -> gap closed 44.9% (12 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.215, oracle 0.181, mrs_classdiff_auc 0.185 -> gap closed 89.1% (12 runs), compute ABOVE the fixed budget -> does not meet
- scrub: all 12 runs diverged (decision 0015) -> does not meet

Replayed: NOT MET

- finetune: w1_log1p fixed 0.230, oracle 0.221, mrs_classdiff_auc 0.225 -> gap closed 44.9% (12 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.215, oracle 0.181, mrs_classdiff_auc 0.185 -> gap closed 89.1% (12 runs), compute ABOVE the fixed budget -> does not meet
- scrub: all 12 runs diverged (decision 0015) -> does not meet


## Criterion 7.5, mrs_classdiff_auc: All six conditions (e5_random and the E2 cells)

Stored: NOT MET

- finetune: w1_log1p fixed 0.229, oracle 0.219, mrs_classdiff_auc 0.224 -> gap closed 49.7% (18 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.166, oracle 0.141, mrs_classdiff_auc 0.155 -> gap closed 46.5% (18 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.182, oracle 0.152, mrs_classdiff_auc 0.211 -> gap closed -97.5% (18 runs; 12 of 18 runs diverged, means over the others), compute within the fixed budget -> does not meet

Replayed: NOT MET

- finetune: w1_log1p fixed 0.229, oracle 0.219, mrs_classdiff_auc 0.224 -> gap closed 49.7% (18 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.166, oracle 0.141, mrs_classdiff_auc 0.155 -> gap closed 46.5% (18 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.182, oracle 0.152, mrs_classdiff_auc 0.211 -> gap closed -97.5% (18 runs; 12 of 18 runs diverged, means over the others), compute within the fixed budget -> does not meet


## Criterion 7.5, mrs_classdiff_auc: 1% (e5_random, e5_atypical)

Stored: NOT MET

- finetune: w1_log1p fixed 0.217, oracle 0.207, mrs_classdiff_auc 0.212 -> gap closed 58.6% (6 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.067, oracle 0.052, mrs_classdiff_auc 0.113 -> gap closed -295.0% (6 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.163, oracle 0.143, mrs_classdiff_auc 0.201 -> gap closed -178.8% (6 runs), compute within the fixed budget -> does not meet

Replayed: NOT MET

- finetune: w1_log1p fixed 0.217, oracle 0.207, mrs_classdiff_auc 0.212 -> gap closed 58.6% (6 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.067, oracle 0.052, mrs_classdiff_auc 0.113 -> gap closed -295.0% (6 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.163, oracle 0.143, mrs_classdiff_auc 0.201 -> gap closed -178.8% (6 runs), compute within the fixed budget -> does not meet
