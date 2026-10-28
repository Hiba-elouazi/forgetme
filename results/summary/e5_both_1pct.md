# E5: stopping arms (proposal 7.5)

Conditions: e5_atypical (500 forget examples), e5_random (500 forget examples); seeds [0, 1, 2]. Mean [min, max] over all runs (condition x seed). Gap closed: share of the fixed-budget-to-oracle W1 gap (decisions 0008, 0009). The oracle arm is an upper bound, unavailable in practice.

## finetune

| Arm | W1 to retrain | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.573 [0.167, 1.018] | 0.973 [0.940, 0.996] | 0.995 [0.991, 0.998] | 5.8% [5.8%, 5.8%] | 450 [450, 450] | 0% [0%, 0%] |
| oracle | 0.554 [0.156, 1.003] | 0.966 [0.938, 0.994] | 0.990 [0.977, 0.995] | 7.9% [0.6%, 10.3%] | 608 [50, 800] | 100% [100%, 100%] |
| scrub_r | 0.561 [0.156, 1.018] | 0.964 [0.930, 0.992] | 0.991 [0.977, 0.998] | 12.1% [12.1%, 12.1%] | 533 [50, 900] | 53% [0%, 100%] |
| mrs_class_auc | 0.582 [0.156, 1.041] | 0.978 [0.956, 0.992] | 0.990 [0.977, 0.997] | 5.8% [0.9%, 15.6%] | 333 [50, 900] | -30% [-146%, 100%] |
| mrs_classdiff_auc | 0.560 [0.156, 1.014] | 0.967 [0.936, 0.992] | 0.990 [0.977, 0.997] | 13.1% [0.9%, 15.6%] | 758 [50, 900] | 55% [8%, 100%] |
| mrs_class_tail | 0.582 [0.156, 1.041] | 0.978 [0.956, 0.992] | 0.990 [0.977, 0.997] | 5.8% [0.9%, 15.6%] | 333 [50, 900] | -30% [-146%, 100%] |
| mrs_classdiff_tail | 0.563 [0.156, 1.014] | 0.969 [0.936, 0.996] | 0.991 [0.977, 0.997] | 8.5% [0.9%, 15.6%] | 492 [50, 900] | 25% [-101%, 100%] |

MRS stop reasons: budget x12, guard: utility x4, in band x2, overshoot x6

## neggrad_plus

| Arm | W1 to retrain | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.249 [0.075, 0.506] | 0.850 [0.728, 0.964] | 0.989 [0.970, 0.998] | 7.8% [7.8%, 7.8%] | 300 [300, 300] | 0% [0%, 0%] |
| oracle | 0.130 [0.021, 0.281] | 0.860 [0.750, 0.952] | 0.989 [0.978, 0.993] | 8.2% [6.5%, 10.3%] | 317 [250, 400] | 100% [100%, 100%] |
| scrub_r | 0.560 [0.166, 0.957] | 0.917 [0.894, 0.932] | 0.992 [0.985, 0.998] | 15.9% [15.9%, 15.9%] | 317 [100, 550] | -1135% [-4733%, -117%] |
| mrs_class_auc | 0.518 [0.101, 0.987] | 0.951 [0.918, 0.984] | 0.991 [0.979, 0.996] | 4.8% [1.5%, 12.1%] | 158 [50, 400] | -416% [-1309%, 34%] |
| mrs_classdiff_auc | 0.323 [0.075, 0.782] | 0.904 [0.784, 0.984] | 0.987 [0.979, 0.990] | 6.0% [1.5%, 10.6%] | 200 [50, 350] | -21% [-117%, 100%] |
| mrs_class_tail | 0.508 [0.071, 0.987] | 0.948 [0.918, 0.984] | 0.991 [0.979, 0.996] | 5.0% [1.5%, 13.6%] | 167 [50, 450] | -261% [-1309%, 100%] |
| mrs_classdiff_tail | 0.362 [0.154, 0.782] | 0.913 [0.784, 0.988] | 0.988 [0.979, 0.993] | 3.8% [1.5%, 7.6%] | 125 [50, 250] | -479% [-2536%, 100%] |

MRS stop reasons: guard: utility x10, in band x8, overshoot x6

## scrub (max_epochs 1: no effective max-step, decision 0013)

| Arm | W1 to retrain | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.472 [0.118, 0.876] | 0.928 [0.862, 0.978] | 0.983 [0.974, 0.991] | 13.0% [13.0%, 13.0%] | 750 [750, 750] | 0% [0%, 0%] |
| oracle | 0.415 [0.090, 0.722] | 0.910 [0.850, 0.968] | 0.977 [0.954, 0.987] | 18.0% [9.5%, 23.3%] | 1042 [550, 1350] | 100% [100%, 100%] |
| scrub_r | 0.510 [0.126, 0.902] | 0.945 [0.922, 0.968] | 0.983 [0.972, 0.988] | 27.4% [27.4%, 27.4%] | 592 [100, 1300] | -61% [-373%, 100%] |
| mrs_class_auc | 0.559 [0.144, 1.029] | 0.968 [0.942, 0.988] | 0.985 [0.976, 0.993] | 1.5% [1.1%, 3.3%] | 58 [50, 100] | -162% [-458%, -45%] |
| mrs_classdiff_auc | 0.544 [0.144, 0.935] | 0.959 [0.920, 0.988] | 0.983 [0.976, 0.989] | 2.4% [1.1%, 6.6%] | 100 [50, 300] | -152% [-458%, -38%] |
| mrs_class_tail | 0.558 [0.144, 1.029] | 0.968 [0.942, 0.988] | 0.984 [0.976, 0.993] | 1.5% [1.1%, 3.3%] | 67 [50, 150] | -159% [-458%, -45%] |
| mrs_classdiff_tail | 0.544 [0.144, 0.935] | 0.959 [0.920, 0.988] | 0.983 [0.976, 0.989] | 2.2% [1.1%, 6.6%] | 100 [50, 300] | -152% [-458%, -38%] |

MRS stop reasons: guard: utility x21, in band x1, overshoot x2

## Pre-registered success criterion (7.5)

**mrs_classdiff_auc: NOT MET**

- finetune: W1 fixed 0.573, oracle 0.554, mrs_classdiff_auc 0.560 -> gap closed 67% (6 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: W1 fixed 0.249, oracle 0.130, mrs_classdiff_auc 0.323 -> gap closed -63% (6 runs), compute ABOVE the fixed budget -> does not meet
- scrub: W1 fixed 0.472, oracle 0.415, mrs_classdiff_auc 0.544 -> gap closed -125% (6 runs), compute within the fixed budget -> does not meet

**mrs_classdiff_tail: NOT MET**

- finetune: W1 fixed 0.573, oracle 0.554, mrs_classdiff_tail 0.563 -> gap closed 53% (6 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: W1 fixed 0.249, oracle 0.130, mrs_classdiff_tail 0.362 -> gap closed -96% (6 runs), compute within the fixed budget -> does not meet
- scrub: W1 fixed 0.472, oracle 0.415, mrs_classdiff_tail 0.544 -> gap closed -125% (6 runs), compute within the fixed budget -> does not meet

