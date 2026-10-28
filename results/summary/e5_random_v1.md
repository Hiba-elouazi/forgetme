# E5 v1 (decision 0008 as pre-registered): stopping arms, proposal 7.5

Condition: e5_random, 500 forget examples, seeds [0, 1, 2]. Mean [min, max] over seeds. Gap closed: share of the fixed-budget-to-oracle W1 gap (decision 0008). The oracle arm is an upper bound, unavailable in practice.

## finetune

| Arm | W1 to retrain | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.200 [0.167, 0.231] | 0.993 [0.990, 0.996] | 0.994 [0.991, 0.998] | 5.8% [5.8%, 5.8%] | 450 [450, 450] | 0% [0%, 0%] |
| oracle | 0.190 [0.156, 0.225] | 0.987 [0.982, 0.994] | 0.987 [0.977, 0.995] | 6.9% [0.6%, 10.3%] | 533 [50, 800] | 100% [100%, 100%] |
| scrub_r | 0.192 [0.156, 0.231] | 0.986 [0.982, 0.992] | 0.988 [0.977, 0.998] | 12.1% [12.1%, 12.1%] | 433 [50, 800] | 67% [0%, 100%] |
| mrs_class_auc | 0.203 [0.156, 0.236] | 0.991 [0.982, 0.996] | 0.988 [0.977, 0.994] | 0.9% [0.9%, 0.9%] | 50 [50, 50] | -29% [-100%, 100%] |
| mrs_classdiff_auc | 0.203 [0.156, 0.236] | 0.991 [0.982, 0.996] | 0.988 [0.977, 0.994] | 0.9% [0.9%, 0.9%] | 50 [50, 50] | -29% [-100%, 100%] |
| mrs_class_tail | 0.203 [0.156, 0.236] | 0.991 [0.982, 0.996] | 0.988 [0.977, 0.994] | 0.9% [0.9%, 0.9%] | 50 [50, 50] | -29% [-100%, 100%] |
| mrs_classdiff_tail | 0.203 [0.156, 0.236] | 0.991 [0.982, 0.996] | 0.988 [0.977, 0.994] | 0.9% [0.9%, 0.9%] | 50 [50, 50] | -29% [-100%, 100%] |

MRS stop reasons: guard: reference drift x12

## neggrad_plus

| Arm | W1 to retrain | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.093 [0.075, 0.119] | 0.961 [0.958, 0.964] | 0.993 [0.990, 0.998] | 7.8% [7.8%, 7.8%] | 300 [300, 300] | 0% [0%, 0%] |
| oracle | 0.052 [0.021, 0.071] | 0.947 [0.944, 0.952] | 0.992 [0.990, 0.993] | 9.9% [9.1%, 10.3%] | 383 [350, 400] | 100% [100%, 100%] |
| scrub_r | 0.279 [0.166, 0.373] | 0.925 [0.918, 0.932] | 0.990 [0.990, 0.990] | 15.9% [15.9%, 15.9%] | 533 [500, 550] | -1772% [-4733%, -123%] |
| mrs_class_auc | 0.199 [0.154, 0.232] | 0.991 [0.984, 0.996] | 0.988 [0.979, 0.994] | 1.5% [1.5%, 1.5%] | 50 [50, 50] | -1072% [-2907%, -106%] |
| mrs_classdiff_auc | 0.199 [0.154, 0.232] | 0.991 [0.984, 0.996] | 0.988 [0.979, 0.994] | 1.5% [1.5%, 1.5%] | 50 [50, 50] | -1072% [-2907%, -106%] |
| mrs_class_tail | 0.199 [0.154, 0.232] | 0.991 [0.984, 0.996] | 0.988 [0.979, 0.994] | 1.5% [1.5%, 1.5%] | 50 [50, 50] | -1072% [-2907%, -106%] |
| mrs_classdiff_tail | 0.199 [0.154, 0.232] | 0.991 [0.984, 0.996] | 0.988 [0.979, 0.994] | 1.5% [1.5%, 1.5%] | 50 [50, 50] | -1072% [-2907%, -106%] |

MRS stop reasons: guard: reference drift x12

## scrub

| Arm | W1 to retrain | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.180 [0.152, 0.208] | 0.984 [0.982, 0.986] | 0.987 [0.984, 0.989] | 9.6% [9.6%, 9.6%] | 550 [550, 550] | 0% [0%, 0%] |
| oracle | 0.145 [0.087, 0.194] | 0.970 [0.962, 0.978] | 0.976 [0.972, 0.984] | 16.7% [14.7%, 18.2%] | 967 [850, 1050] | 100% [100%, 100%] |
| scrub_r | 0.162 [0.120, 0.198] | 0.966 [0.958, 0.972] | 0.979 [0.968, 0.986] | 19.6% [19.6%, 19.6%] | 733 [400, 1050] | 53% [39%, 70%] |
| mrs_class_auc | 0.187 [0.144, 0.213] | 0.987 [0.980, 0.992] | 0.980 [0.976, 0.985] | 1.1% [1.1%, 1.1%] | 50 [50, 50] | -45% [-107%, 12%] |
| mrs_classdiff_auc | 0.187 [0.144, 0.213] | 0.987 [0.980, 0.992] | 0.980 [0.976, 0.985] | 1.1% [1.1%, 1.1%] | 50 [50, 50] | -45% [-107%, 12%] |
| mrs_class_tail | 0.187 [0.144, 0.213] | 0.987 [0.980, 0.992] | 0.980 [0.976, 0.985] | 1.1% [1.1%, 1.1%] | 50 [50, 50] | -45% [-107%, 12%] |
| mrs_classdiff_tail | 0.187 [0.144, 0.213] | 0.987 [0.980, 0.992] | 0.980 [0.976, 0.985] | 1.1% [1.1%, 1.1%] | 50 [50, 50] | -45% [-107%, 12%] |

MRS stop reasons: guard: reference drift x12

## Pre-registered success criterion (7.5)

**mrs_classdiff_auc: NOT MET**

- finetune: mean gap closed -29% over 3 seeds, compute within the fixed budget -> does not meet
- neggrad_plus: mean gap closed -1072% over 3 seeds, compute within the fixed budget -> does not meet
- scrub: mean gap closed -45% over 3 seeds, compute within the fixed budget -> does not meet

**mrs_classdiff_tail: NOT MET**

- finetune: mean gap closed -29% over 3 seeds, compute within the fixed budget -> does not meet
- neggrad_plus: mean gap closed -1072% over 3 seeds, compute within the fixed budget -> does not meet
- scrub: mean gap closed -45% over 3 seeds, compute within the fixed budget -> does not meet

