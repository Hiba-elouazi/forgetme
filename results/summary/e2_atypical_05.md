# E5: stopping arms (proposal 7.5)

Conditions: e2_atypical_05 (2500 forget examples); seeds [0, 1, 2]. Primary distance: w1_log1p (decisions 0006, 0010). Mean [min, max] over all runs (condition x seed). Gap closed: share of the fixed-budget-to-oracle gap in the primary distance (decisions 0008, 0009). The oracle arm is an upper bound, unavailable in practice.

## finetune

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.361 [0.343, 0.374] | 0.958 [0.947, 0.980] | 0.953 [0.947, 0.959] | 0.996 [0.995, 0.998] | 6.1% [6.1%, 6.1%] | 450 [450, 450] | 0% [0%, 0%] |
| oracle | 0.347 [0.330, 0.357] | 0.933 [0.919, 0.950] | 0.938 [0.926, 0.949] | 0.995 [0.993, 0.997] | 10.1% [9.4%, 10.8%] | 750 [700, 800] | 100% [100%, 100%] |
| oracle_w1 | 0.347 [0.330, 0.357] | 0.933 [0.919, 0.950] | 0.938 [0.926, 0.949] | 0.995 [0.993, 0.997] | 10.1% [9.4%, 10.8%] | 750 [700, 800] | 100% [100%, 100%] |
| scrub_r | 0.348 [0.330, 0.357] | 0.934 [0.919, 0.950] | 0.938 [0.926, 0.949] | 0.993 [0.990, 0.996] | 13.9% [13.9%, 13.9%] | 617 [400, 750] | 93% [80%, 100%] |
| mrs_classdiff_auc | 0.354 [0.331, 0.369] | 0.946 [0.924, 0.970] | 0.948 [0.934, 0.956] | 0.996 [0.994, 0.997] | 17.5% [17.5%, 17.5%] | 900 [900, 900] | 51% [28%, 91%] |
| mrs_classdiff_tail | 0.354 [0.331, 0.369] | 0.946 [0.924, 0.970] | 0.948 [0.934, 0.956] | 0.996 [0.994, 0.997] | 17.5% [17.5%, 17.5%] | 900 [900, 900] | 51% [28%, 91%] |
| mrs_class_auc | 0.381 [0.366, 0.395] | 0.993 [0.978, 1.014] | 0.971 [0.963, 0.976] | 0.996 [0.994, 0.998] | 1.0% [1.0%, 1.0%] | 50 [50, 50] | -158% [-172%, -134%] |
| mrs_class_tail | 0.381 [0.366, 0.395] | 0.993 [0.978, 1.014] | 0.971 [0.963, 0.976] | 0.996 [0.994, 0.998] | 1.0% [1.0%, 1.0%] | 50 [50, 50] | -158% [-172%, -134%] |
| mrs_classdiff_auc_guard2 | 0.354 [0.331, 0.369] | 0.946 [0.924, 0.970] | 0.948 [0.934, 0.956] | 0.996 [0.994, 0.997] | 17.5% [17.5%, 17.5%] | 900 [900, 900] | 51% [28%, 91%] |
| mrs_classdiff_tail_guard2 | 0.354 [0.331, 0.369] | 0.946 [0.924, 0.970] | 0.948 [0.934, 0.956] | 0.996 [0.994, 0.997] | 17.5% [17.5%, 17.5%] | 900 [900, 900] | 51% [28%, 91%] |
| mrs_class_auc_guard2 | 0.381 [0.366, 0.395] | 0.993 [0.978, 1.014] | 0.971 [0.963, 0.976] | 0.996 [0.994, 0.998] | 1.0% [1.0%, 1.0%] | 50 [50, 50] | -158% [-172%, -134%] |
| mrs_class_tail_guard2 | 0.381 [0.366, 0.395] | 0.993 [0.978, 1.014] | 0.971 [0.963, 0.976] | 0.996 [0.994, 0.998] | 1.0% [1.0%, 1.0%] | 50 [50, 50] | -158% [-172%, -134%] |

MRS stop reasons: budget x6, overshoot x6

## neggrad_plus

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.332 [0.319, 0.343] | 0.903 [0.890, 0.922] | 0.927 [0.924, 0.929] | 0.992 [0.990, 0.993] | 8.1% [8.1%, 8.1%] | 300 [300, 300] | 0% [0%, 0%] |
| oracle | 0.257 [0.233, 0.279] | 0.721 [0.685, 0.763] | 0.865 [0.848, 0.875] | 0.988 [0.983, 0.997] | 16.2% [16.2%, 16.2%] | 600 [600, 600] | 100% [100%, 100%] |
| oracle_w1 | 0.257 [0.233, 0.279] | 0.721 [0.685, 0.763] | 0.865 [0.848, 0.875] | 0.988 [0.983, 0.997] | 16.2% [16.2%, 16.2%] | 600 [600, 600] | 100% [100%, 100%] |
| scrub_r | 0.329 [0.318, 0.343] | 0.898 [0.877, 0.922] | 0.923 [0.920, 0.928] | 0.993 [0.990, 0.996] | 17.4% [17.4%, 17.4%] | 267 [250, 300] | 4% [0%, 10%] |
| mrs_classdiff_auc | 0.267 [0.260, 0.279] | 0.745 [0.714, 0.763] | 0.874 [0.871, 0.877] | 0.990 [0.985, 0.997] | 19.7% [19.7%, 19.7%] | 567 [500, 600] | 88% [65%, 100%] |
| mrs_classdiff_tail | 0.271 [0.263, 0.279] | 0.752 [0.733, 0.763] | 0.876 [0.875, 0.877] | 0.993 [0.989, 0.997] | 19.7% [19.7%, 19.7%] | 533 [500, 600] | 84% [65%, 100%] |
| mrs_class_auc | 0.374 [0.353, 0.393] | 0.979 [0.961, 1.009] | 0.963 [0.948, 0.973] | 0.995 [0.992, 0.998] | 1.6% [1.6%, 1.6%] | 50 [50, 50] | -57% [-77%, -39%] |
| mrs_class_tail | 0.374 [0.353, 0.393] | 0.979 [0.961, 1.009] | 0.963 [0.948, 0.973] | 0.995 [0.992, 0.998] | 1.6% [1.6%, 1.6%] | 50 [50, 50] | -57% [-77%, -39%] |
| mrs_classdiff_auc_guard2 | 0.257 [0.233, 0.279] | 0.721 [0.685, 0.763] | 0.865 [0.848, 0.875] | 0.988 [0.983, 0.997] | 19.7% [19.7%, 19.7%] | 600 [600, 600] | 100% [100%, 100%] |
| mrs_classdiff_tail_guard2 | 0.257 [0.233, 0.279] | 0.721 [0.685, 0.763] | 0.865 [0.848, 0.875] | 0.988 [0.983, 0.997] | 19.7% [19.7%, 19.7%] | 600 [600, 600] | 100% [100%, 100%] |
| mrs_class_auc_guard2 | 0.374 [0.353, 0.393] | 0.979 [0.961, 1.009] | 0.963 [0.948, 0.973] | 0.995 [0.992, 0.998] | 1.6% [1.6%, 1.6%] | 50 [50, 50] | -57% [-77%, -39%] |
| mrs_class_tail_guard2 | 0.374 [0.353, 0.393] | 0.979 [0.961, 1.009] | 0.963 [0.948, 0.973] | 0.995 [0.992, 0.998] | 1.6% [1.6%, 1.6%] | 50 [50, 50] | -57% [-77%, -39%] |

MRS stop reasons: budget x2, guard: utility x4, overshoot x6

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

- finetune: w1_log1p fixed 0.361, oracle 0.347, mrs_classdiff_auc 0.354 -> gap closed 50% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.332, oracle 0.257, mrs_classdiff_auc 0.267 -> gap closed 86% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_classdiff_auc nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

## Sensitivity (declared in 0012; never changes the verdict)

**mrs_classdiff_auc (w1): NOT MET**

- finetune: w1 fixed 0.958, oracle 0.933, mrs_classdiff_auc 0.946 -> gap closed 49% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1 fixed 0.903, oracle 0.721, mrs_classdiff_auc 0.745 -> gap closed 87% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1 fixed nan, oracle nan, mrs_classdiff_auc nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_classdiff_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.361, oracle 0.347, mrs_classdiff_tail 0.354 -> gap closed 50% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.332, oracle 0.257, mrs_classdiff_tail 0.271 -> gap closed 82% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_classdiff_tail nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_auc (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.361, oracle 0.347, mrs_class_auc 0.381 -> gap closed -156% (3 runs), compute within the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.332, oracle 0.257, mrs_class_auc 0.374 -> gap closed -56% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_class_auc nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.361, oracle 0.347, mrs_class_tail 0.381 -> gap closed -156% (3 runs), compute within the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.332, oracle 0.257, mrs_class_tail 0.374 -> gap closed -56% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_class_tail nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_classdiff_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.361, oracle 0.347, mrs_classdiff_auc_guard2 0.354 -> gap closed 50% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.332, oracle 0.257, mrs_classdiff_auc_guard2 0.257 -> gap closed 100% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_classdiff_auc_guard2 nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_classdiff_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.361, oracle 0.347, mrs_classdiff_tail_guard2 0.354 -> gap closed 50% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.332, oracle 0.257, mrs_classdiff_tail_guard2 0.257 -> gap closed 100% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_classdiff_tail_guard2 nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.361, oracle 0.347, mrs_class_auc_guard2 0.381 -> gap closed -156% (3 runs), compute within the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.332, oracle 0.257, mrs_class_auc_guard2 0.374 -> gap closed -56% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_class_auc_guard2 nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.361, oracle 0.347, mrs_class_tail_guard2 0.381 -> gap closed -156% (3 runs), compute within the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.332, oracle 0.257, mrs_class_tail_guard2 0.374 -> gap closed -56% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_class_tail_guard2 nan -> gap closed nan% (3 runs; 3 of 3 runs diverged, means over the others), compute within the fixed budget -> does not meet

