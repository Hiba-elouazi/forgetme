# E5: stopping arms (proposal 7.5)

Conditions: e2_random_10 (5000 forget examples); seeds [0, 1, 2]. Primary distance: w1_log1p (decisions 0006, 0010). Mean [min, max] over all runs (condition x seed). Gap closed: share of the fixed-budget-to-oracle gap in the primary distance (decisions 0008, 0009). The oracle arm is an upper bound, unavailable in practice.

## finetune

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.087 [0.082, 0.091] | 0.218 [0.196, 0.234] | 0.990 [0.989, 0.992] | 0.995 [0.992, 0.998] | 6.4% [6.4%, 6.4%] | 450 [450, 450] | 0% [0%, 0%] |
| oracle | 0.083 [0.077, 0.088] | 0.211 [0.189, 0.226] | 0.987 [0.985, 0.989] | 0.993 [0.991, 0.996] | 9.0% [5.0%, 12.1%] | 633 [350, 850] | 100% [100%, 100%] |
| oracle_w1 | 0.083 [0.077, 0.088] | 0.211 [0.189, 0.226] | 0.987 [0.985, 0.989] | 0.993 [0.991, 0.996] | 9.0% [5.0%, 12.1%] | 633 [350, 850] | 100% [100%, 100%] |
| scrub_r | 0.084 [0.078, 0.088] | 0.212 [0.189, 0.226] | 0.986 [0.984, 0.988] | 0.994 [0.992, 0.997] | 16.3% [16.3%, 16.3%] | 800 [750, 850] | 78% [55%, 100%] |
| mrs_classdiff_auc | 0.085 [0.079, 0.091] | 0.215 [0.192, 0.234] | 0.989 [0.985, 0.992] | 0.992 [0.984, 0.998] | 14.2% [2.2%, 20.1%] | 633 [100, 900] | 40% [-4%, 76%] |
| mrs_classdiff_tail | 0.085 [0.079, 0.091] | 0.215 [0.192, 0.234] | 0.989 [0.985, 0.992] | 0.992 [0.984, 0.998] | 14.2% [2.2%, 20.1%] | 633 [100, 900] | 40% [-4%, 76%] |
| mrs_class_auc | 0.085 [0.079, 0.091] | 0.215 [0.192, 0.234] | 0.989 [0.985, 0.992] | 0.992 [0.984, 0.998] | 14.2% [2.2%, 20.1%] | 633 [100, 900] | 40% [-4%, 76%] |
| mrs_class_tail | 0.085 [0.079, 0.091] | 0.215 [0.192, 0.234] | 0.989 [0.985, 0.992] | 0.992 [0.984, 0.998] | 14.2% [2.2%, 20.1%] | 633 [100, 900] | 40% [-4%, 76%] |
| mrs_classdiff_auc_guard2 | 0.085 [0.079, 0.091] | 0.215 [0.193, 0.234] | 0.990 [0.987, 0.992] | 0.997 [0.995, 0.999] | 20.1% [20.1%, 20.1%] | 900 [900, 900] | 40% [-4%, 76%] |
| mrs_classdiff_tail_guard2 | 0.085 [0.079, 0.091] | 0.215 [0.193, 0.234] | 0.990 [0.987, 0.992] | 0.997 [0.995, 0.999] | 20.1% [20.1%, 20.1%] | 900 [900, 900] | 40% [-4%, 76%] |
| mrs_class_auc_guard2 | 0.085 [0.079, 0.091] | 0.215 [0.193, 0.234] | 0.990 [0.987, 0.992] | 0.997 [0.995, 0.999] | 20.1% [20.1%, 20.1%] | 900 [900, 900] | 40% [-4%, 76%] |
| mrs_class_tail_guard2 | 0.085 [0.079, 0.091] | 0.215 [0.193, 0.234] | 0.990 [0.987, 0.992] | 0.997 [0.995, 0.999] | 20.1% [20.1%, 20.1%] | 900 [900, 900] | 40% [-4%, 76%] |

MRS stop reasons: budget x8, guard: utility x4

## neggrad_plus

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.084 [0.078, 0.092] | 0.213 [0.191, 0.235] | 0.988 [0.986, 0.992] | 0.994 [0.991, 0.995] | 8.5% [8.5%, 8.5%] | 300 [300, 300] | 0% [0%, 0%] |
| oracle | 0.081 [0.074, 0.087] | 0.207 [0.182, 0.227] | 0.986 [0.983, 0.989] | 0.993 [0.991, 0.995] | 15.2% [12.8%, 17.1%] | 533 [450, 600] | 100% [100%, 100%] |
| oracle_w1 | 0.081 [0.074, 0.087] | 0.207 [0.182, 0.227] | 0.986 [0.983, 0.989] | 0.993 [0.991, 0.996] | 15.6% [12.8%, 17.1%] | 550 [450, 600] | 99% [98%, 100%] |
| scrub_r | 0.082 [0.075, 0.089] | 0.208 [0.183, 0.228] | 0.985 [0.981, 0.987] | 0.996 [0.995, 0.997] | 19.5% [19.5%, 19.5%] | 567 [500, 600] | 78% [60%, 98%] |
| mrs_classdiff_auc | 0.083 [0.080, 0.087] | 0.211 [0.193, 0.227] | 0.987 [0.986, 0.989] | 0.991 [0.983, 0.996] | 15.9% [3.7%, 22.0%] | 433 [100, 600] | 50% [-47%, 100%] |
| mrs_classdiff_tail | 0.083 [0.080, 0.087] | 0.211 [0.193, 0.227] | 0.987 [0.986, 0.989] | 0.991 [0.983, 0.996] | 15.9% [3.7%, 22.0%] | 433 [100, 600] | 50% [-47%, 100%] |
| mrs_class_auc | 0.083 [0.080, 0.087] | 0.211 [0.193, 0.227] | 0.987 [0.986, 0.989] | 0.991 [0.983, 0.996] | 15.9% [3.7%, 22.0%] | 433 [100, 600] | 50% [-47%, 100%] |
| mrs_class_tail | 0.083 [0.080, 0.087] | 0.211 [0.193, 0.227] | 0.987 [0.986, 0.989] | 0.991 [0.983, 0.996] | 15.9% [3.7%, 22.0%] | 433 [100, 600] | 50% [-47%, 100%] |
| mrs_classdiff_auc_guard2 | 0.081 [0.075, 0.087] | 0.208 [0.183, 0.227] | 0.985 [0.981, 0.989] | 0.995 [0.993, 0.997] | 22.0% [22.0%, 22.0%] | 600 [600, 600] | 92% [77%, 100%] |
| mrs_classdiff_tail_guard2 | 0.081 [0.075, 0.087] | 0.208 [0.183, 0.227] | 0.985 [0.981, 0.989] | 0.995 [0.993, 0.997] | 22.0% [22.0%, 22.0%] | 600 [600, 600] | 92% [77%, 100%] |
| mrs_class_auc_guard2 | 0.081 [0.075, 0.087] | 0.208 [0.183, 0.227] | 0.985 [0.981, 0.989] | 0.995 [0.993, 0.997] | 22.0% [22.0%, 22.0%] | 600 [600, 600] | 92% [77%, 100%] |
| mrs_class_tail_guard2 | 0.081 [0.075, 0.087] | 0.208 [0.183, 0.227] | 0.985 [0.981, 0.989] | 0.995 [0.993, 0.997] | 22.0% [22.0%, 22.0%] | 600 [600, 600] | 92% [77%, 100%] |

MRS stop reasons: budget x8, guard: utility x4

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

- finetune: w1_log1p fixed 0.087, oracle 0.083, mrs_classdiff_auc 0.085 -> gap closed 41% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.084, oracle 0.081, mrs_classdiff_auc 0.083 -> gap closed 36% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_classdiff_auc nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

## Sensitivity (declared in 0012; never changes the verdict)

**mrs_classdiff_auc (w1): NOT MET**

- finetune: w1 fixed 0.218, oracle 0.211, mrs_classdiff_auc 0.215 -> gap closed 38% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1 fixed 0.213, oracle 0.207, mrs_classdiff_auc 0.211 -> gap closed 37% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1 fixed nan, oracle nan, mrs_classdiff_auc nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_classdiff_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.087, oracle 0.083, mrs_classdiff_tail 0.085 -> gap closed 41% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.084, oracle 0.081, mrs_classdiff_tail 0.083 -> gap closed 36% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_classdiff_tail nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_auc (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.087, oracle 0.083, mrs_class_auc 0.085 -> gap closed 41% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.084, oracle 0.081, mrs_class_auc 0.083 -> gap closed 36% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_class_auc nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.087, oracle 0.083, mrs_class_tail 0.085 -> gap closed 41% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.084, oracle 0.081, mrs_class_tail 0.083 -> gap closed 36% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_class_tail nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_classdiff_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.087, oracle 0.083, mrs_classdiff_auc_guard2 0.085 -> gap closed 40% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.084, oracle 0.081, mrs_classdiff_auc_guard2 0.081 -> gap closed 90% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_classdiff_auc_guard2 nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_classdiff_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.087, oracle 0.083, mrs_classdiff_tail_guard2 0.085 -> gap closed 40% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.084, oracle 0.081, mrs_classdiff_tail_guard2 0.081 -> gap closed 90% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_classdiff_tail_guard2 nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.087, oracle 0.083, mrs_class_auc_guard2 0.085 -> gap closed 40% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.084, oracle 0.081, mrs_class_auc_guard2 0.081 -> gap closed 90% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_class_auc_guard2 nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.087, oracle 0.083, mrs_class_tail_guard2 0.085 -> gap closed 40% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.084, oracle 0.081, mrs_class_tail_guard2 0.081 -> gap closed 90% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_class_tail_guard2 nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

