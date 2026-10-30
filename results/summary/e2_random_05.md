# E5: stopping arms (proposal 7.5)

Conditions: e2_random_05 (2500 forget examples); seeds [0, 1, 2]. Primary distance: w1_log1p (decisions 0006, 0010). Mean [min, max] over all runs (condition x seed). Gap closed: share of the fixed-budget-to-oracle gap in the primary distance (decisions 0008, 0009). The oracle arm is an upper bound, unavailable in practice.

## finetune

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.087 [0.084, 0.091] | 0.215 [0.196, 0.226] | 0.991 [0.991, 0.993] | 0.994 [0.992, 0.996] | 6.1% [6.1%, 6.1%] | 450 [450, 450] | 0% [0%, 0%] |
| oracle | 0.079 [0.075, 0.087] | 0.202 [0.179, 0.217] | 0.984 [0.981, 0.989] | 0.990 [0.983, 0.996] | 8.1% [5.4%, 10.1%] | 600 [400, 750] | 100% [100%, 100%] |
| oracle_w1 | 0.079 [0.075, 0.087] | 0.202 [0.179, 0.217] | 0.984 [0.981, 0.989] | 0.990 [0.983, 0.996] | 8.1% [5.4%, 10.1%] | 600 [400, 750] | 100% [100%, 100%] |
| scrub_r | 0.080 [0.075, 0.089] | 0.203 [0.179, 0.221] | 0.984 [0.981, 0.988] | 0.990 [0.983, 0.996] | 13.9% [13.9%, 13.9%] | 667 [400, 850] | 78% [33%, 100%] |
| mrs_classdiff_auc | 0.083 [0.078, 0.089] | 0.209 [0.191, 0.220] | 0.987 [0.982, 0.990] | 0.994 [0.985, 0.999] | 12.3% [1.9%, 17.5%] | 633 [100, 900] | 47% [33%, 65%] |
| mrs_classdiff_tail | 0.087 [0.083, 0.089] | 0.215 [0.191, 0.234] | 0.991 [0.988, 0.994] | 0.996 [0.993, 0.999] | 12.3% [1.9%, 17.5%] | 617 [50, 900] | 7% [-53%, 42%] |
| mrs_class_auc | 0.083 [0.078, 0.089] | 0.209 [0.191, 0.220] | 0.987 [0.982, 0.990] | 0.994 [0.985, 0.999] | 12.3% [1.9%, 17.5%] | 633 [100, 900] | 47% [33%, 65%] |
| mrs_class_tail | 0.087 [0.083, 0.089] | 0.215 [0.191, 0.234] | 0.991 [0.988, 0.994] | 0.996 [0.993, 0.999] | 12.3% [1.9%, 17.5%] | 617 [50, 900] | 7% [-53%, 42%] |
| mrs_classdiff_auc_guard2 | 0.084 [0.081, 0.089] | 0.211 [0.191, 0.223] | 0.989 [0.988, 0.990] | 0.997 [0.995, 0.999] | 17.5% [17.5%, 17.5%] | 900 [900, 900] | 37% [33%, 42%] |
| mrs_classdiff_tail_guard2 | 0.084 [0.081, 0.089] | 0.211 [0.191, 0.223] | 0.989 [0.988, 0.990] | 0.997 [0.995, 0.999] | 17.5% [17.5%, 17.5%] | 900 [900, 900] | 37% [33%, 42%] |
| mrs_class_auc_guard2 | 0.084 [0.081, 0.089] | 0.211 [0.191, 0.223] | 0.989 [0.988, 0.990] | 0.997 [0.995, 0.999] | 17.5% [17.5%, 17.5%] | 900 [900, 900] | 37% [33%, 42%] |
| mrs_class_tail_guard2 | 0.084 [0.081, 0.089] | 0.211 [0.191, 0.223] | 0.989 [0.988, 0.990] | 0.997 [0.995, 0.999] | 17.5% [17.5%, 17.5%] | 900 [900, 900] | 37% [33%, 42%] |

MRS stop reasons: budget x8, guard: utility x4

## neggrad_plus

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.083 [0.078, 0.087] | 0.208 [0.190, 0.216] | 0.988 [0.984, 0.992] | 0.993 [0.991, 0.995] | 8.1% [8.1%, 8.1%] | 300 [300, 300] | 0% [0%, 0%] |
| oracle | 0.072 [0.068, 0.078] | 0.188 [0.165, 0.199] | 0.979 [0.978, 0.981] | 0.995 [0.994, 0.997] | 15.3% [14.8%, 16.2%] | 567 [550, 600] | 100% [100%, 100%] |
| oracle_w1 | 0.072 [0.068, 0.078] | 0.188 [0.165, 0.199] | 0.979 [0.978, 0.981] | 0.995 [0.994, 0.997] | 15.3% [14.8%, 16.2%] | 567 [550, 600] | 100% [100%, 100%] |
| scrub_r | 0.072 [0.068, 0.078] | 0.188 [0.165, 0.199] | 0.979 [0.978, 0.981] | 0.995 [0.994, 0.997] | 17.4% [17.4%, 17.4%] | 567 [550, 600] | 100% [100%, 100%] |
| mrs_classdiff_auc | 0.075 [0.072, 0.078] | 0.192 [0.175, 0.202] | 0.982 [0.981, 0.982] | 0.996 [0.996, 0.997] | 19.7% [19.7%, 19.7%] | 600 [600, 600] | 80% [60%, 100%] |
| mrs_classdiff_tail | 0.075 [0.072, 0.078] | 0.192 [0.175, 0.202] | 0.982 [0.981, 0.982] | 0.996 [0.996, 0.997] | 19.7% [19.7%, 19.7%] | 600 [600, 600] | 80% [60%, 100%] |
| mrs_class_auc | 0.075 [0.072, 0.078] | 0.192 [0.175, 0.202] | 0.982 [0.981, 0.982] | 0.996 [0.996, 0.997] | 19.7% [19.7%, 19.7%] | 600 [600, 600] | 80% [60%, 100%] |
| mrs_class_tail | 0.075 [0.072, 0.078] | 0.192 [0.175, 0.202] | 0.982 [0.981, 0.982] | 0.996 [0.996, 0.997] | 19.7% [19.7%, 19.7%] | 600 [600, 600] | 80% [60%, 100%] |
| mrs_classdiff_auc_guard2 | 0.075 [0.072, 0.078] | 0.192 [0.175, 0.202] | 0.982 [0.981, 0.982] | 0.996 [0.996, 0.997] | 19.7% [19.7%, 19.7%] | 600 [600, 600] | 80% [60%, 100%] |
| mrs_classdiff_tail_guard2 | 0.075 [0.072, 0.078] | 0.192 [0.175, 0.202] | 0.982 [0.981, 0.982] | 0.996 [0.996, 0.997] | 19.7% [19.7%, 19.7%] | 600 [600, 600] | 80% [60%, 100%] |
| mrs_class_auc_guard2 | 0.075 [0.072, 0.078] | 0.192 [0.175, 0.202] | 0.982 [0.981, 0.982] | 0.996 [0.996, 0.997] | 19.7% [19.7%, 19.7%] | 600 [600, 600] | 80% [60%, 100%] |
| mrs_class_tail_guard2 | 0.075 [0.072, 0.078] | 0.192 [0.175, 0.202] | 0.982 [0.981, 0.982] | 0.996 [0.996, 0.997] | 19.7% [19.7%, 19.7%] | 600 [600, 600] | 80% [60%, 100%] |

MRS stop reasons: budget x12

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

- finetune: w1_log1p fixed 0.087, oracle 0.079, mrs_classdiff_auc 0.083 -> gap closed 46% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.083, oracle 0.072, mrs_classdiff_auc 0.075 -> gap closed 77% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_classdiff_auc nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

## Sensitivity (declared in 0012; never changes the verdict)

**mrs_classdiff_auc (w1): NOT MET**

- finetune: w1 fixed 0.215, oracle 0.202, mrs_classdiff_auc 0.209 -> gap closed 48% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1 fixed 0.208, oracle 0.188, mrs_classdiff_auc 0.192 -> gap closed 80% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1 fixed nan, oracle nan, mrs_classdiff_auc nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_classdiff_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.087, oracle 0.079, mrs_classdiff_tail 0.087 -> gap closed 3% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.083, oracle 0.072, mrs_classdiff_tail 0.075 -> gap closed 77% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_classdiff_tail nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_auc (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.087, oracle 0.079, mrs_class_auc 0.083 -> gap closed 46% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.083, oracle 0.072, mrs_class_auc 0.075 -> gap closed 77% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_class_auc nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.087, oracle 0.079, mrs_class_tail 0.087 -> gap closed 3% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.083, oracle 0.072, mrs_class_tail 0.075 -> gap closed 77% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_class_tail nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_classdiff_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.087, oracle 0.079, mrs_classdiff_auc_guard2 0.084 -> gap closed 35% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.083, oracle 0.072, mrs_classdiff_auc_guard2 0.075 -> gap closed 77% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_classdiff_auc_guard2 nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_classdiff_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.087, oracle 0.079, mrs_classdiff_tail_guard2 0.084 -> gap closed 35% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.083, oracle 0.072, mrs_classdiff_tail_guard2 0.075 -> gap closed 77% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_classdiff_tail_guard2 nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.087, oracle 0.079, mrs_class_auc_guard2 0.084 -> gap closed 35% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.083, oracle 0.072, mrs_class_auc_guard2 0.075 -> gap closed 77% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_class_auc_guard2 nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.087, oracle 0.079, mrs_class_tail_guard2 0.084 -> gap closed 35% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.083, oracle 0.072, mrs_class_tail_guard2 0.075 -> gap closed 77% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_class_tail_guard2 nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

