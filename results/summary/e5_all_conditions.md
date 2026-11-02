# E5: stopping arms (proposal 7.5)

Conditions: e2_atypical_01 (500 forget examples), e2_atypical_05 (2500 forget examples), e2_atypical_10 (5000 forget examples), e2_random_05 (2500 forget examples), e2_random_10 (5000 forget examples), e5_random (500 forget examples); seeds [0, 1, 2]. Primary distance: w1_log1p (decisions 0006, 0010). Mean [min, max] over all runs (condition x seed). Gap closed: share of the fixed-budget-to-oracle gap in the primary distance (decisions 0008, 0009). The oracle arm is an upper bound, unavailable in practice.

## finetune

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.229 [0.067, 0.398] | 0.609 [0.167, 1.099] | 0.971 [0.943, 0.996] | 0.995 [0.990, 0.999] | 6.1% [5.8%, 6.4%] | 450 [450, 450] | 0% [0%, 0%] |
| oracle | 0.219 [0.060, 0.397] | 0.589 [0.156, 1.102] | 0.961 [0.920, 0.994] | 0.993 [0.977, 0.999] | 9.1% [0.6%, 12.1%] | 672 [50, 900] | 100% [100%, 100%] |
| oracle_w1 | 0.219 [0.060, 0.399] | 0.589 [0.156, 1.099] | 0.961 [0.920, 0.994] | 0.993 [0.977, 1.000] | 9.1% [0.6%, 12.1%] | 672 [50, 900] | 85% [-164%, 100%] |
| scrub_r | 0.220 [0.060, 0.398] | 0.592 [0.156, 1.099] | 0.961 [0.922, 0.992] | 0.993 [0.977, 0.999] | 14.1% [12.1%, 16.3%] | 656 [50, 900] | 77% [0%, 100%] |
| mrs_classdiff_auc | 0.225 [0.060, 0.402] | 0.601 [0.156, 1.109] | 0.967 [0.930, 0.992] | 0.994 [0.977, 1.000] | 14.5% [0.9%, 20.1%] | 728 [50, 900] | 4% [-613%, 100%] |
| mrs_classdiff_tail | 0.226 [0.060, 0.402] | 0.603 [0.156, 1.109] | 0.968 [0.930, 0.996] | 0.994 [0.977, 1.000] | 13.0% [0.9%, 20.1%] | 636 [50, 900] | -13% [-613%, 100%] |
| mrs_class_auc | 0.238 [0.060, 0.429] | 0.625 [0.156, 1.155] | 0.978 [0.958, 0.992] | 0.993 [0.977, 1.000] | 6.7% [0.9%, 20.1%] | 339 [50, 900] | -294% [-4588%, 100%] |
| mrs_class_tail | 0.239 [0.060, 0.429] | 0.626 [0.156, 1.155] | 0.979 [0.958, 0.994] | 0.994 [0.977, 1.000] | 6.7% [0.9%, 20.1%] | 336 [50, 900] | -300% [-4588%, 100%] |
| mrs_classdiff_auc_guard2 | 0.225 [0.069, 0.402] | 0.600 [0.170, 1.109] | 0.967 [0.920, 0.996] | 0.996 [0.988, 1.000] | 17.7% [15.6%, 20.1%] | 900 [900, 900] | -1% [-613%, 100%] |
| mrs_classdiff_tail_guard2 | 0.225 [0.069, 0.402] | 0.601 [0.170, 1.109] | 0.968 [0.920, 0.996] | 0.996 [0.988, 1.000] | 16.2% [1.7%, 20.1%] | 811 [100, 900] | -12% [-613%, 100%] |
| mrs_class_auc_guard2 | 0.239 [0.070, 0.429] | 0.626 [0.171, 1.155] | 0.979 [0.958, 0.992] | 0.996 [0.990, 1.000] | 8.6% [0.9%, 20.1%] | 431 [50, 900] | -303% [-4588%, 76%] |
| mrs_class_tail_guard2 | 0.239 [0.069, 0.429] | 0.626 [0.170, 1.155] | 0.980 [0.958, 0.996] | 0.996 [0.990, 1.000] | 9.4% [0.9%, 20.1%] | 475 [50, 900] | -302% [-4588%, 76%] |

MRS stop reasons: budget x38, guard: utility x14, in band x2, overshoot x18

## neggrad_plus

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.166 [0.029, 0.373] | 0.470 [0.075, 1.051] | 0.923 [0.730, 0.992] | 0.991 [0.979, 0.998] | 8.1% [7.8%, 8.5%] | 300 [300, 300] | 0% [0%, 0%] |
| oracle | 0.141 [0.009, 0.332] | 0.410 [0.021, 0.961] | 0.900 [0.730, 0.989] | 0.990 [0.979, 0.997] | 13.6% [7.8%, 17.1%] | 497 [300, 600] | 100% [100%, 100%] |
| oracle_w1 | 0.143 [0.009, 0.335] | 0.391 [0.021, 0.946] | 0.906 [0.754, 0.989] | 0.990 [0.978, 0.997] | 13.1% [6.5%, 17.1%] | 481 [250, 600] | 99% [94%, 100%] |
| scrub_r | 0.204 [0.045, 0.373] | 0.579 [0.165, 1.051] | 0.941 [0.892, 0.987] | 0.993 [0.990, 0.997] | 17.6% [15.9%, 19.5%] | 394 [50, 600] | 5% [-331%, 100%] |
| mrs_classdiff_auc | 0.155 [0.032, 0.332] | 0.424 [0.075, 0.961] | 0.914 [0.754, 0.989] | 0.990 [0.978, 0.997] | 14.8% [1.5%, 22.0%] | 433 [50, 600] | 54% [-152%, 100%] |
| mrs_classdiff_tail | 0.167 [0.059, 0.332] | 0.455 [0.154, 0.961] | 0.923 [0.754, 0.989] | 0.991 [0.978, 0.997] | 14.1% [1.5%, 22.0%] | 397 [50, 600] | -14% [-777%, 100%] |
| mrs_class_auc | 0.223 [0.030, 0.422] | 0.593 [0.101, 1.144] | 0.966 [0.928, 0.989] | 0.993 [0.979, 0.999] | 8.1% [1.5%, 22.0%] | 242 [50, 600] | -9% [-152%, 100%] |
| mrs_class_tail | 0.222 [0.025, 0.422] | 0.590 [0.071, 1.144] | 0.965 [0.928, 0.989] | 0.993 [0.979, 0.999] | 8.2% [1.5%, 22.0%] | 244 [50, 600] | 0% [-152%, 100%] |
| mrs_classdiff_auc_guard2 | 0.146 [0.032, 0.332] | 0.436 [0.075, 0.961] | 0.902 [0.692, 0.989] | 0.990 [0.973, 0.997] | 17.0% [7.6%, 22.0%] | 503 [250, 600] | 71% [-52%, 100%] |
| mrs_classdiff_tail_guard2 | 0.153 [0.063, 0.332] | 0.422 [0.160, 0.961] | 0.912 [0.742, 0.989] | 0.992 [0.978, 0.997] | 15.8% [3.0%, 22.0%] | 461 [100, 600] | -1% [-777%, 100%] |
| mrs_class_auc_guard2 | 0.223 [0.030, 0.422] | 0.593 [0.101, 1.144] | 0.965 [0.928, 0.989] | 0.995 [0.990, 0.999] | 9.2% [1.5%, 22.0%] | 272 [50, 600] | -2% [-174%, 100%] |
| mrs_class_tail_guard2 | 0.218 [0.009, 0.422] | 0.582 [0.021, 1.144] | 0.962 [0.928, 0.989] | 0.995 [0.990, 0.999] | 9.8% [1.5%, 22.0%] | 292 [50, 600] | 25% [-122%, 100%] |

MRS stop reasons: budget x26, guard: utility x20, in band x8, overshoot x18

## scrub (max_epochs 1: no effective max-step at 1%, decision 0013; diverges at 5% and 10%, issue #24)

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.182 [0.038, 0.312] (12 of 18 diverged) | 0.529 [0.118, 0.950] (12 of 18 diverged) | 0.935 [0.890, 0.978] (12 of 18 diverged) | 0.984 [0.974, 0.991] (12 of 18 diverged) | 13.0% [13.0%, 13.0%] (12 of 18 diverged) | 750 [750, 750] (12 of 18 diverged) | 0% [0%, 0%] (12 of 18 diverged) |
| oracle | 0.152 [0.028, 0.269] (12 of 18 diverged) | 0.462 [0.090, 0.846] (12 of 18 diverged) | 0.906 [0.840, 0.968] (12 of 18 diverged) | 0.984 [0.970, 0.990] (12 of 18 diverged) | 23.2% [17.3%, 26.8%] (12 of 18 diverged) | 1341 [1000, 1548] (12 of 18 diverged) | 100% [100%, 100%] (12 of 18 diverged) |
| oracle_w1 | 0.152 [0.028, 0.269] (12 of 18 diverged) | 0.462 [0.090, 0.846] (12 of 18 diverged) | 0.906 [0.840, 0.968] (12 of 18 diverged) | 0.984 [0.970, 0.990] (12 of 18 diverged) | 23.2% [17.3%, 26.8%] (12 of 18 diverged) | 1341 [1000, 1548] (12 of 18 diverged) | 100% [100%, 100%] (12 of 18 diverged) |
| scrub_r | 0.199 [0.042, 0.355] (12 of 18 diverged) | 0.563 [0.126, 1.041] (12 of 18 diverged) | 0.944 [0.922, 0.968] (12 of 18 diverged) | 0.986 [0.972, 0.995] (12 of 18 diverged) | 27.4% [27.4%, 27.4%] (12 of 18 diverged) | 567 [100, 1300] (12 of 18 diverged) | -20% [-127%, 100%] (12 of 18 diverged) |
| mrs_classdiff_auc | 0.211 [0.052, 0.367] (12 of 18 diverged) | 0.581 [0.144, 1.041] (12 of 18 diverged) | 0.955 [0.914, 0.988] (12 of 18 diverged) | 0.981 [0.974, 0.989] (12 of 18 diverged) | 2.2% [1.1%, 6.6%] (12 of 18 diverged) | 67 [50, 100] (12 of 18 diverged) | -106% [-175%, -55%] (12 of 18 diverged) |
| mrs_classdiff_tail | 0.211 [0.052, 0.367] (12 of 18 diverged) | 0.581 [0.144, 1.041] (12 of 18 diverged) | 0.955 [0.914, 0.988] (12 of 18 diverged) | 0.981 [0.974, 0.989] (12 of 18 diverged) | 1.5% [1.1%, 2.2%] (12 of 18 diverged) | 67 [50, 100] (12 of 18 diverged) | -106% [-175%, -55%] (12 of 18 diverged) |
| mrs_class_auc | 0.213 [0.052, 0.373] (12 of 18 diverged) | 0.586 [0.144, 1.075] (12 of 18 diverged) | 0.957 [0.914, 0.988] (12 of 18 diverged) | 0.983 [0.974, 0.989] (12 of 18 diverged) | 2.0% [1.1%, 6.6%] (12 of 18 diverged) | 58 [50, 100] (12 of 18 diverged) | -112% [-175%, -55%] (12 of 18 diverged) |
| mrs_class_tail | 0.213 [0.052, 0.373] (12 of 18 diverged) | 0.585 [0.144, 1.075] (12 of 18 diverged) | 0.958 [0.914, 0.988] (12 of 18 diverged) | 0.982 [0.974, 0.989] (12 of 18 diverged) | 2.0% [1.1%, 6.6%] (12 of 18 diverged) | 92 [50, 300] (12 of 18 diverged) | -107% [-175%, -55%] (12 of 18 diverged) |
| mrs_classdiff_auc_guard2 | 0.204 [0.046, 0.362] (12 of 18 diverged) | 0.567 [0.134, 0.996] (12 of 18 diverged) | 0.950 [0.912, 0.984] (12 of 18 diverged) | 0.984 [0.974, 0.989] (12 of 18 diverged) | 10.0% [1.1%, 22.8%] (12 of 18 diverged) | 258 [50, 400] (12 of 18 diverged) | -73% [-161%, -15%] (12 of 18 diverged) |
| mrs_classdiff_tail_guard2 | 0.198 [0.058, 0.333] (12 of 18 diverged) | 0.559 [0.156, 0.950] (12 of 18 diverged) | 0.943 [0.886, 0.986] (12 of 18 diverged) | 0.980 [0.974, 0.989] (12 of 18 diverged) | 4.4% [1.1%, 9.8%] (12 of 18 diverged) | 200 [50, 450] (12 of 18 diverged) | -91% [-219%, 2%] (12 of 18 diverged) |
| mrs_class_auc_guard2 | 0.213 [0.062, 0.373] (12 of 18 diverged) | 0.587 [0.160, 1.075] (12 of 18 diverged) | 0.958 [0.914, 0.992] (12 of 18 diverged) | 0.985 [0.974, 0.989] (12 of 18 diverged) | 6.9% [1.1%, 22.8%] (12 of 18 diverged) | 142 [50, 350] (12 of 18 diverged) | -115% [-259%, -15%] (12 of 18 diverged) |
| mrs_class_tail_guard2 | 0.211 [0.051, 0.373] (12 of 18 diverged) | 0.581 [0.149, 1.075] (12 of 18 diverged) | 0.955 [0.914, 0.988] (12 of 18 diverged) | 0.983 [0.967, 0.990] (12 of 18 diverged) | 8.0% [1.1%, 22.8%] (12 of 18 diverged) | 317 [50, 1050] (12 of 18 diverged) | -96% [-191%, 75%] (12 of 18 diverged) |

MRS stop reasons: guard: utility x69, in band x1, overshoot x2

## Pre-registered success criterion (7.5)

Primary MRS variant (0007) under the primary distance (0010).

**mrs_classdiff_auc (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.229, oracle 0.219, mrs_classdiff_auc 0.225 -> gap closed 41.2% (18 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.166, oracle 0.141, mrs_classdiff_auc 0.155 -> gap closed 44.4% (18 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.182, oracle 0.152, mrs_classdiff_auc 0.211 -> gap closed -97.5% (18 runs; 12 of 18 runs diverged, means over the others), compute within the fixed budget -> does not meet

## Sensitivity (declared in 0012; never changes the verdict)

**mrs_classdiff_auc (w1): NOT MET**

- finetune: w1 fixed 0.609, oracle 0.589, mrs_classdiff_auc 0.601 -> gap closed 39.6% (18 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1 fixed 0.470, oracle 0.391, mrs_classdiff_auc 0.424 -> gap closed 58.4% (18 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1 fixed 0.529, oracle 0.462, mrs_classdiff_auc 0.581 -> gap closed -77.9% (18 runs; 12 of 18 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_classdiff_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.229, oracle 0.219, mrs_classdiff_tail 0.226 -> gap closed 31.4% (18 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.166, oracle 0.141, mrs_classdiff_tail 0.167 -> gap closed -2.3% (18 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.182, oracle 0.152, mrs_classdiff_tail 0.211 -> gap closed -97.5% (18 runs; 12 of 18 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_auc (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.229, oracle 0.219, mrs_class_auc 0.238 -> gap closed -82.6% (18 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.166, oracle 0.141, mrs_class_auc 0.223 -> gap closed -224.3% (18 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.182, oracle 0.152, mrs_class_auc 0.213 -> gap closed -107.1% (18 runs; 12 of 18 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.229, oracle 0.219, mrs_class_tail 0.239 -> gap closed -88.0% (18 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.166, oracle 0.141, mrs_class_tail 0.222 -> gap closed -219.5% (18 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.182, oracle 0.152, mrs_class_tail 0.213 -> gap closed -104.9% (18 runs; 12 of 18 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_classdiff_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.229, oracle 0.219, mrs_classdiff_auc_guard2 0.225 -> gap closed 42.1% (18 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.166, oracle 0.141, mrs_classdiff_auc_guard2 0.146 -> gap closed 80.7% (18 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.182, oracle 0.152, mrs_classdiff_auc_guard2 0.204 -> gap closed -75.5% (18 runs; 12 of 18 runs diverged, means over the others), compute ABOVE the fixed budget -> does not meet

**mrs_classdiff_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.229, oracle 0.219, mrs_classdiff_tail_guard2 0.225 -> gap closed 37.7% (18 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.166, oracle 0.141, mrs_classdiff_tail_guard2 0.153 -> gap closed 54.6% (18 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.182, oracle 0.152, mrs_classdiff_tail_guard2 0.198 -> gap closed -56.7% (18 runs; 12 of 18 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.229, oracle 0.219, mrs_class_auc_guard2 0.239 -> gap closed -89.6% (18 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.166, oracle 0.141, mrs_class_auc_guard2 0.223 -> gap closed -224.1% (18 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.182, oracle 0.152, mrs_class_auc_guard2 0.213 -> gap closed -106.3% (18 runs; 12 of 18 runs diverged, means over the others), compute ABOVE the fixed budget -> does not meet

**mrs_class_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.229, oracle 0.219, mrs_class_tail_guard2 0.239 -> gap closed -88.7% (18 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.166, oracle 0.141, mrs_class_tail_guard2 0.218 -> gap closed -207.4% (18 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.182, oracle 0.152, mrs_class_tail_guard2 0.211 -> gap closed -98.6% (18 runs; 12 of 18 runs diverged, means over the others), compute ABOVE the fixed budget -> does not meet

