# E5: stopping arms (proposal 7.5)

Conditions: e5_atypical (500 forget examples), e5_random (500 forget examples); seeds [0, 1, 2]. Primary distance: w1_log1p (decisions 0006, 0010). Mean [min, max] over all runs (condition x seed). Gap closed: share of the fixed-budget-to-oracle gap in the primary distance (decisions 0008, 0009). The oracle arm is an upper bound, unavailable in practice.

## finetune

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.217 [0.067, 0.369] | 0.573 [0.167, 1.018] | 0.973 [0.940, 0.996] | 0.995 [0.991, 0.998] | 5.8% [5.8%, 5.8%] | 450 [450, 450] | 0% [0%, 0%] |
| oracle | 0.207 [0.060, 0.358] | 0.554 [0.156, 1.003] | 0.966 [0.938, 0.994] | 0.990 [0.977, 0.995] | 8.1% [0.6%, 10.3%] | 625 [50, 800] | 100% [100%, 100%] |
| oracle_w1 | 0.208 [0.060, 0.358] | 0.554 [0.156, 1.003] | 0.966 [0.938, 0.994] | 0.990 [0.977, 0.995] | 7.9% [0.6%, 10.3%] | 608 [50, 800] | 90% [41%, 100%] |
| scrub_r | 0.212 [0.060, 0.369] | 0.561 [0.156, 1.018] | 0.964 [0.930, 0.992] | 0.991 [0.977, 0.998] | 12.1% [12.1%, 12.1%] | 533 [50, 900] | 57% [0%, 100%] |
| mrs_classdiff_auc | 0.212 [0.060, 0.367] | 0.560 [0.156, 1.014] | 0.967 [0.936, 0.992] | 0.990 [0.977, 0.997] | 13.1% [0.9%, 15.6%] | 758 [50, 900] | 50% [6%, 100%] |
| mrs_classdiff_tail | 0.213 [0.060, 0.367] | 0.563 [0.156, 1.014] | 0.969 [0.936, 0.996] | 0.991 [0.977, 0.997] | 8.5% [0.9%, 15.6%] | 492 [50, 900] | 19% [-96%, 100%] |
| mrs_class_auc | 0.223 [0.060, 0.386] | 0.582 [0.156, 1.041] | 0.978 [0.956, 0.992] | 0.990 [0.977, 0.997] | 5.8% [0.9%, 15.6%] | 333 [50, 900] | -42% [-203%, 100%] |
| mrs_class_tail | 0.223 [0.060, 0.386] | 0.582 [0.156, 1.041] | 0.978 [0.956, 0.992] | 0.990 [0.977, 0.997] | 5.8% [0.9%, 15.6%] | 333 [50, 900] | -42% [-203%, 100%] |
| mrs_classdiff_auc_guard2 | 0.213 [0.069, 0.367] | 0.562 [0.170, 1.014] | 0.970 [0.936, 0.996] | 0.993 [0.990, 0.997] | 15.6% [15.6%, 15.6%] | 900 [900, 900] | 31% [-16%, 81%] |
| mrs_classdiff_tail_guard2 | 0.214 [0.069, 0.367] | 0.565 [0.170, 1.014] | 0.971 [0.936, 0.996] | 0.994 [0.991, 0.997] | 11.0% [1.7%, 15.6%] | 633 [100, 900] | -1% [-96%, 81%] |
| mrs_class_auc_guard2 | 0.225 [0.070, 0.386] | 0.585 [0.171, 1.041] | 0.980 [0.956, 0.992] | 0.993 [0.990, 0.997] | 5.9% [0.9%, 15.6%] | 342 [50, 900] | -66% [-203%, 24%] |
| mrs_class_tail_guard2 | 0.225 [0.069, 0.386] | 0.585 [0.170, 1.041] | 0.980 [0.956, 0.996] | 0.994 [0.990, 0.997] | 8.2% [0.9%, 15.6%] | 475 [50, 900] | -62% [-203%, 24%] |

MRS stop reasons: budget x12, guard: utility x4, in band x2, overshoot x6

## neggrad_plus

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.067 [0.029, 0.126] | 0.249 [0.075, 0.506] | 0.850 [0.728, 0.964] | 0.989 [0.970, 0.998] | 7.8% [7.8%, 7.8%] | 300 [300, 300] | 0% [0%, 0%] |
| oracle | 0.052 [0.009, 0.124] | 0.142 [0.021, 0.288] | 0.850 [0.738, 0.952] | 0.989 [0.978, 0.994] | 8.6% [6.5%, 11.6%] | 333 [250, 450] | 100% [100%, 100%] |
| oracle_w1 | 0.055 [0.009, 0.124] | 0.130 [0.021, 0.281] | 0.860 [0.750, 0.952] | 0.989 [0.978, 0.993] | 8.2% [6.5%, 10.3%] | 317 [250, 400] | 100% [99%, 100%] |
| scrub_r | 0.180 [0.045, 0.337] | 0.560 [0.166, 0.957] | 0.917 [0.894, 0.932] | 0.992 [0.985, 0.998] | 15.9% [15.9%, 15.9%] | 317 [100, 550] | -2289% [-10509%, -70%] |
| mrs_classdiff_auc | 0.113 [0.032, 0.238] | 0.295 [0.075, 0.613] | 0.895 [0.784, 0.984] | 0.986 [0.979, 0.990] | 6.3% [1.5%, 10.6%] | 208 [50, 350] | -1378% [-6477%, 23%] |
| mrs_classdiff_tail | 0.127 [0.059, 0.238] | 0.334 [0.154, 0.613] | 0.904 [0.784, 0.988] | 0.987 [0.979, 0.993] | 4.0% [1.5%, 7.6%] | 133 [50, 250] | -1569% [-6477%, -152%] |
| mrs_class_auc | 0.192 [0.030, 0.360] | 0.518 [0.101, 0.987] | 0.951 [0.918, 0.984] | 0.991 [0.979, 0.996] | 4.8% [1.5%, 12.1%] | 158 [50, 400] | -2836% [-13548%, 39%] |
| mrs_class_tail | 0.189 [0.025, 0.360] | 0.508 [0.071, 0.987] | 0.948 [0.918, 0.984] | 0.991 [0.979, 0.996] | 5.0% [1.5%, 13.6%] | 167 [50, 450] | -2808% [-13548%, 100%] |
| mrs_classdiff_auc_guard2 | 0.078 [0.032, 0.135] | 0.318 [0.075, 0.695] | 0.845 [0.708, 0.970] | 0.985 [0.970, 0.992] | 9.3% [7.6%, 10.6%] | 308 [250, 350] | -6% [-52%, 23%] |
| mrs_classdiff_tail_guard2 | 0.086 [0.063, 0.126] | 0.297 [0.160, 0.506] | 0.862 [0.728, 0.988] | 0.988 [0.970, 0.993] | 6.0% [3.0%, 9.1%] | 200 [100, 300] | -222% [-777%, 0%] |
| mrs_class_auc_guard2 | 0.193 [0.030, 0.360] | 0.519 [0.101, 0.987] | 0.952 [0.918, 0.988] | 0.993 [0.990, 0.996] | 5.0% [1.5%, 12.1%] | 167 [50, 400] | -2840% [-13548%, 39%] |
| mrs_class_tail_guard2 | 0.180 [0.009, 0.360] | 0.486 [0.021, 0.987] | 0.941 [0.918, 0.952] | 0.993 [0.990, 0.996] | 6.8% [1.5%, 13.6%] | 225 [50, 450] | -2758% [-13548%, 100%] |

MRS stop reasons: guard: utility x10, in band x8, overshoot x6

## scrub (max_epochs 1: no effective max-step at 1%, decision 0013; diverges at 5% and 10%, issue #24)

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.163 [0.038, 0.288] | 0.472 [0.118, 0.876] | 0.928 [0.862, 0.978] | 0.983 [0.974, 0.991] | 13.0% [13.0%, 13.0%] | 750 [750, 750] | 0% [0%, 0%] |
| oracle | 0.143 [0.028, 0.261] | 0.420 [0.090, 0.722] | 0.913 [0.850, 0.968] | 0.978 [0.954, 0.989] | 19.9% [9.5%, 25.1%] | 1150 [550, 1450] | 100% [100%, 100%] |
| oracle_w1 | 0.143 [0.028, 0.261] | 0.415 [0.090, 0.722] | 0.910 [0.850, 0.968] | 0.977 [0.954, 0.987] | 18.0% [9.5%, 23.3%] | 1042 [550, 1350] | 98% [91%, 100%] |
| scrub_r | 0.182 [0.042, 0.332] | 0.510 [0.126, 0.902] | 0.945 [0.922, 0.968] | 0.983 [0.972, 0.988] | 27.4% [27.4%, 27.4%] | 592 [100, 1300] | -102% [-558%, 100%] |
| mrs_classdiff_auc | 0.201 [0.052, 0.348] | 0.544 [0.144, 0.935] | 0.959 [0.920, 0.988] | 0.983 [0.976, 0.989] | 2.9% [1.1%, 6.6%] | 100 [50, 300] | -223% [-721%, -74%] |
| mrs_classdiff_tail | 0.201 [0.052, 0.348] | 0.544 [0.144, 0.935] | 0.959 [0.920, 0.988] | 0.983 [0.976, 0.989] | 2.2% [1.1%, 6.6%] | 100 [50, 300] | -223% [-721%, -74%] |
| mrs_class_auc | 0.209 [0.052, 0.374] | 0.559 [0.144, 1.029] | 0.968 [0.942, 0.988] | 0.985 [0.976, 0.993] | 2.0% [1.1%, 6.6%] | 58 [50, 100] | -240% [-721%, -83%] |
| mrs_class_tail | 0.209 [0.052, 0.374] | 0.558 [0.144, 1.029] | 0.969 [0.942, 0.988] | 0.983 [0.976, 0.993] | 2.0% [1.1%, 6.6%] | 92 [50, 300] | -236% [-721%, -55%] |
| mrs_classdiff_auc_guard2 | 0.159 [0.046, 0.278] | 0.453 [0.134, 0.742] | 0.926 [0.850, 0.984] | 0.980 [0.954, 0.991] | 18.3% [8.7%, 33.5%] | 658 [250, 1548] | -23% [-101%, 100%] |
| mrs_classdiff_tail_guard2 | 0.168 [0.058, 0.304] | 0.472 [0.156, 0.796] | 0.933 [0.850, 0.986] | 0.981 [0.954, 0.991] | 12.7% [2.2%, 33.5%] | 533 [100, 1548] | -81% [-219%, 100%] |
| mrs_class_auc_guard2 | 0.209 [0.062, 0.374] | 0.559 [0.160, 1.029] | 0.969 [0.942, 0.992] | 0.987 [0.980, 0.993] | 6.9% [1.1%, 22.8%] | 142 [50, 350] | -244% [-721%, -15%] |
| mrs_class_tail_guard2 | 0.207 [0.051, 0.374] | 0.554 [0.149, 1.029] | 0.966 [0.942, 0.988] | 0.984 [0.967, 0.993] | 8.0% [1.1%, 22.8%] | 317 [50, 1050] | -225% [-721%, 75%] |

MRS stop reasons: guard: utility x21, in band x1, overshoot x2

## Pre-registered success criterion (7.5)

Primary MRS variant (0007) under the primary distance (0010).

**mrs_classdiff_auc (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.217, oracle 0.207, mrs_classdiff_auc 0.212 -> gap closed 58.6% (6 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.067, oracle 0.052, mrs_classdiff_auc 0.113 -> gap closed -295.0% (6 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.163, oracle 0.143, mrs_classdiff_auc 0.201 -> gap closed -178.8% (6 runs), compute within the fixed budget -> does not meet

## Sensitivity (declared in 0012; never changes the verdict)

**mrs_classdiff_auc (w1): NOT MET**

- finetune: w1 fixed 0.573, oracle 0.554, mrs_classdiff_auc 0.560 -> gap closed 66.6% (6 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1 fixed 0.249, oracle 0.130, mrs_classdiff_auc 0.295 -> gap closed -38.8% (6 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1 fixed 0.472, oracle 0.415, mrs_classdiff_auc 0.544 -> gap closed -124.9% (6 runs), compute within the fixed budget -> does not meet

**mrs_classdiff_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.217, oracle 0.207, mrs_classdiff_tail 0.213 -> gap closed 44.2% (6 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.067, oracle 0.052, mrs_classdiff_tail 0.127 -> gap closed -386.4% (6 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.163, oracle 0.143, mrs_classdiff_tail 0.201 -> gap closed -178.8% (6 runs), compute within the fixed budget -> does not meet

**mrs_class_auc (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.217, oracle 0.207, mrs_class_auc 0.223 -> gap closed -60.9% (6 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.067, oracle 0.052, mrs_class_auc 0.192 -> gap closed -817.1% (6 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.163, oracle 0.143, mrs_class_auc 0.209 -> gap closed -220.0% (6 runs), compute within the fixed budget -> does not meet

**mrs_class_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.217, oracle 0.207, mrs_class_tail 0.223 -> gap closed -60.9% (6 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.067, oracle 0.052, mrs_class_tail 0.189 -> gap closed -793.3% (6 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.163, oracle 0.143, mrs_class_tail 0.209 -> gap closed -216.8% (6 runs), compute within the fixed budget -> does not meet

**mrs_classdiff_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.217, oracle 0.207, mrs_classdiff_auc_guard2 0.213 -> gap closed 43.5% (6 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.067, oracle 0.052, mrs_classdiff_auc_guard2 0.078 -> gap closed -67.7% (6 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.163, oracle 0.143, mrs_classdiff_auc_guard2 0.159 -> gap closed 22.5% (6 runs), compute ABOVE the fixed budget -> does not meet

**mrs_classdiff_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.217, oracle 0.207, mrs_classdiff_tail_guard2 0.214 -> gap closed 29.1% (6 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.067, oracle 0.052, mrs_classdiff_tail_guard2 0.086 -> gap closed -122.7% (6 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.163, oracle 0.143, mrs_classdiff_tail_guard2 0.168 -> gap closed -20.8% (6 runs), compute ABOVE the fixed budget -> does not meet

**mrs_class_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.217, oracle 0.207, mrs_class_auc_guard2 0.225 -> gap closed -78.8% (6 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.067, oracle 0.052, mrs_class_auc_guard2 0.193 -> gap closed -821.9% (6 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.163, oracle 0.143, mrs_class_auc_guard2 0.209 -> gap closed -218.9% (6 runs), compute ABOVE the fixed budget -> does not meet

**mrs_class_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.217, oracle 0.207, mrs_class_tail_guard2 0.225 -> gap closed -75.9% (6 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.067, oracle 0.052, mrs_class_tail_guard2 0.180 -> gap closed -739.2% (6 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.163, oracle 0.143, mrs_class_tail_guard2 0.207 -> gap closed -207.9% (6 runs), compute ABOVE the fixed budget -> does not meet

