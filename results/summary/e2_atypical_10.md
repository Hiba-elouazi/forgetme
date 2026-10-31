# E5: stopping arms (proposal 7.5)

Conditions: e2_atypical_10 (5000 forget examples); seeds [0, 1, 2]. Primary distance: w1_log1p (decisions 0006, 0010). Mean [min, max] over all runs (condition x seed). Gap closed: share of the fixed-budget-to-oracle gap in the primary distance (decisions 0008, 0009). The oracle arm is an upper bound, unavailable in practice.

## finetune

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.384 [0.368, 0.398] | 1.039 [1.007, 1.099] | 0.949 [0.943, 0.955] | 0.997 [0.995, 0.999] | 6.4% [6.4%, 6.4%] | 450 [450, 450] | 0% [0%, 0%] |
| oracle | 0.373 [0.345, 0.397] | 1.023 [0.970, 1.102] | 0.940 [0.922, 0.950] | 0.997 [0.994, 0.999] | 10.4% [7.8%, 12.1%] | 733 [550, 850] | 100% [100%, 100%] |
| oracle_w1 | 0.374 [0.345, 0.399] | 1.021 [0.970, 1.099] | 0.941 [0.922, 0.952] | 0.997 [0.994, 1.000] | 10.4% [8.5%, 12.1%] | 733 [600, 850] | 11% [-164%, 100%] |
| scrub_r | 0.373 [0.345, 0.398] | 1.023 [0.970, 1.099] | 0.940 [0.922, 0.950] | 0.996 [0.994, 0.999] | 16.3% [16.3%, 16.3%] | 617 [450, 850] | 67% [0%, 100%] |
| mrs_classdiff_auc | 0.380 [0.356, 0.402] | 1.036 [0.985, 1.109] | 0.949 [0.933, 0.958] | 0.997 [0.993, 1.000] | 20.1% [20.1%, 20.1%] | 900 [900, 900] | -181% [-613%, 54%] |
| mrs_classdiff_tail | 0.380 [0.356, 0.402] | 1.036 [0.985, 1.109] | 0.949 [0.933, 0.958] | 0.997 [0.993, 1.000] | 20.1% [20.1%, 20.1%] | 900 [900, 900] | -181% [-613%, 54%] |
| mrs_class_auc | 0.408 [0.388, 0.429] | 1.083 [1.046, 1.155] | 0.973 [0.965, 0.978] | 0.997 [0.994, 1.000] | 1.1% [1.1%, 1.1%] | 50 [50, 50] | -1637% [-4588%, -91%] |
| mrs_class_tail | 0.408 [0.388, 0.429] | 1.083 [1.046, 1.155] | 0.973 [0.965, 0.978] | 0.997 [0.994, 1.000] | 1.1% [1.1%, 1.1%] | 50 [50, 50] | -1637% [-4588%, -91%] |
| mrs_classdiff_auc_guard2 | 0.380 [0.356, 0.402] | 1.036 [0.985, 1.109] | 0.949 [0.933, 0.958] | 0.997 [0.993, 1.000] | 20.1% [20.1%, 20.1%] | 900 [900, 900] | -181% [-613%, 54%] |
| mrs_classdiff_tail_guard2 | 0.380 [0.356, 0.402] | 1.036 [0.985, 1.109] | 0.949 [0.933, 0.958] | 0.997 [0.993, 1.000] | 20.1% [20.1%, 20.1%] | 900 [900, 900] | -181% [-613%, 54%] |
| mrs_class_auc_guard2 | 0.408 [0.388, 0.429] | 1.083 [1.046, 1.155] | 0.973 [0.965, 0.978] | 0.997 [0.994, 1.000] | 1.1% [1.1%, 1.1%] | 50 [50, 50] | -1637% [-4588%, -91%] |
| mrs_class_tail_guard2 | 0.408 [0.388, 0.429] | 1.083 [1.046, 1.155] | 0.973 [0.965, 0.978] | 0.997 [0.994, 1.000] | 1.1% [1.1%, 1.1%] | 50 [50, 50] | -1637% [-4588%, -91%] |

MRS stop reasons: budget x6, overshoot x6

## neggrad_plus

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.361 [0.348, 0.373] | 1.002 [0.975, 1.051] | 0.931 [0.925, 0.941] | 0.993 [0.991, 0.995] | 8.5% [8.5%, 8.5%] | 300 [300, 300] | 0% [0%, 0%] |
| oracle | 0.315 [0.286, 0.332] | 0.890 [0.811, 0.961] | 0.888 [0.873, 0.902] | 0.991 [0.980, 0.997] | 16.6% [15.6%, 17.1%] | 583 [550, 600] | 100% [100%, 100%] |
| oracle_w1 | 0.316 [0.286, 0.335] | 0.885 [0.811, 0.946] | 0.890 [0.873, 0.902] | 0.988 [0.980, 0.995] | 15.2% [12.8%, 17.1%] | 533 [450, 600] | 98% [94%, 100%] |
| scrub_r | 0.359 [0.351, 0.373] | 0.994 [0.949, 1.051] | 0.928 [0.925, 0.933] | 0.995 [0.993, 0.997] | 19.5% [19.5%, 19.5%] | 350 [300, 400] | 6% [-4%, 23%] |
| mrs_classdiff_auc | 0.318 [0.296, 0.332] | 0.906 [0.859, 0.961] | 0.889 [0.876, 0.902] | 0.992 [0.985, 0.997] | 20.1% [16.5%, 22.0%] | 550 [450, 600] | 95% [84%, 100%] |
| mrs_classdiff_tail | 0.329 [0.327, 0.332] | 0.929 [0.899, 0.961] | 0.900 [0.890, 0.907] | 0.996 [0.995, 0.997] | 20.1% [16.5%, 22.0%] | 533 [400, 600] | 77% [32%, 100%] |
| mrs_class_auc | 0.398 [0.372, 0.422] | 1.063 [1.011, 1.144] | 0.962 [0.947, 0.971] | 0.996 [0.991, 0.999] | 1.8% [1.8%, 1.8%] | 50 [50, 50] | -88% [-122%, -38%] |
| mrs_class_tail | 0.398 [0.372, 0.422] | 1.063 [1.011, 1.144] | 0.962 [0.947, 0.971] | 0.996 [0.991, 0.999] | 1.8% [1.8%, 1.8%] | 50 [50, 50] | -88% [-122%, -38%] |
| mrs_classdiff_auc_guard2 | 0.321 [0.302, 0.332] | 0.913 [0.878, 0.961] | 0.892 [0.884, 0.902] | 0.994 [0.990, 0.997] | 22.0% [22.0%, 22.0%] | 600 [600, 600] | 91% [74%, 100%] |
| mrs_classdiff_tail_guard2 | 0.321 [0.302, 0.332] | 0.913 [0.878, 0.961] | 0.892 [0.884, 0.902] | 0.994 [0.990, 0.997] | 22.0% [22.0%, 22.0%] | 600 [600, 600] | 91% [74%, 100%] |
| mrs_class_auc_guard2 | 0.398 [0.372, 0.422] | 1.063 [1.011, 1.144] | 0.962 [0.947, 0.971] | 0.996 [0.991, 0.999] | 1.8% [1.8%, 1.8%] | 50 [50, 50] | -88% [-122%, -38%] |
| mrs_class_tail_guard2 | 0.398 [0.372, 0.422] | 1.063 [1.011, 1.144] | 0.962 [0.947, 0.971] | 0.996 [0.991, 0.999] | 1.8% [1.8%, 1.8%] | 50 [50, 50] | -88% [-122%, -38%] |

MRS stop reasons: budget x4, guard: utility x2, overshoot x6

## scrub (max_epochs 1: no effective max-step at 1%, decision 0013; diverges at 5% and 10%, issue #24)

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) |
| oracle | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) |
| oracle_w1 | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) |
| scrub_r | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) |
| mrs_classdiff_auc | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) |
| mrs_classdiff_tail | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) |
| mrs_class_auc | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) |
| mrs_class_tail | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) |
| mrs_classdiff_auc_guard2 | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) |
| mrs_classdiff_tail_guard2 | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) |
| mrs_class_auc_guard2 | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) |
| mrs_class_tail_guard2 | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) |

MRS stop reasons: guard: utility x12

## Pre-registered success criterion (7.5)

Primary MRS variant (0007) under the primary distance (0010).

**mrs_classdiff_auc (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.384, oracle 0.373, mrs_classdiff_auc 0.380 -> gap closed 29% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.361, oracle 0.315, mrs_classdiff_auc 0.318 -> gap closed 93% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_classdiff_auc nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

## Sensitivity (declared in 0012; never changes the verdict)

**mrs_classdiff_auc (w1): NOT MET**

- finetune: w1 fixed 1.039, oracle 1.021, mrs_classdiff_auc 1.036 -> gap closed 18% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1 fixed 1.002, oracle 0.885, mrs_classdiff_auc 0.906 -> gap closed 82% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1 fixed nan, oracle nan, mrs_classdiff_auc nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_classdiff_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.384, oracle 0.373, mrs_classdiff_tail 0.380 -> gap closed 29% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.361, oracle 0.315, mrs_classdiff_tail 0.329 -> gap closed 69% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_classdiff_tail nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_auc (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.384, oracle 0.373, mrs_class_auc 0.408 -> gap closed -226% (3 runs), compute within the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.361, oracle 0.315, mrs_class_auc 0.398 -> gap closed -80% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_class_auc nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.384, oracle 0.373, mrs_class_tail 0.408 -> gap closed -226% (3 runs), compute within the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.361, oracle 0.315, mrs_class_tail 0.398 -> gap closed -80% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_class_tail nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_classdiff_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.384, oracle 0.373, mrs_classdiff_auc_guard2 0.380 -> gap closed 29% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.361, oracle 0.315, mrs_classdiff_auc_guard2 0.321 -> gap closed 88% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_classdiff_auc_guard2 nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_classdiff_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.384, oracle 0.373, mrs_classdiff_tail_guard2 0.380 -> gap closed 29% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.361, oracle 0.315, mrs_classdiff_tail_guard2 0.321 -> gap closed 88% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_classdiff_tail_guard2 nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.384, oracle 0.373, mrs_class_auc_guard2 0.408 -> gap closed -226% (3 runs), compute within the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.361, oracle 0.315, mrs_class_auc_guard2 0.398 -> gap closed -80% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_class_auc_guard2 nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.384, oracle 0.373, mrs_class_tail_guard2 0.408 -> gap closed -226% (3 runs), compute within the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.361, oracle 0.315, mrs_class_tail_guard2 0.398 -> gap closed -80% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_class_tail_guard2 nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

