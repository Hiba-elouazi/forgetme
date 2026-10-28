# E5 v2 (decisions 0008 + 0009): stopping arms on random 1%, proposal 7.5

Condition: e5_random, 500 forget examples, seeds [0, 1, 2]. Mean [min, max] over seeds. Gap closed: share of the fixed-budget-to-oracle W1 gap (decision 0008). The oracle arm is an upper bound, unavailable in practice.

## finetune

| Arm | W1 to retrain | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.200 [0.167, 0.231] | 0.993 [0.990, 0.996] | 0.994 [0.991, 0.998] | 5.8% [5.8%, 5.8%] | 450 [450, 450] | 0% [0%, 0%] |
| oracle | 0.190 [0.156, 0.225] | 0.987 [0.982, 0.994] | 0.987 [0.977, 0.995] | 6.9% [0.6%, 10.3%] | 533 [50, 800] | 100% [100%, 100%] |
| scrub_r | 0.192 [0.156, 0.231] | 0.986 [0.982, 0.992] | 0.988 [0.977, 0.998] | 12.1% [12.1%, 12.1%] | 433 [50, 800] | 67% [0%, 100%] |
| mrs_class_auc | 0.196 [0.156, 0.230] | 0.987 [0.982, 0.992] | 0.987 [0.977, 0.993] | 10.7% [0.9%, 15.6%] | 617 [50, 900] | 40% [8%, 100%] |
| mrs_classdiff_auc | 0.196 [0.156, 0.230] | 0.987 [0.982, 0.992] | 0.987 [0.977, 0.993] | 10.7% [0.9%, 15.6%] | 617 [50, 900] | 40% [8%, 100%] |
| mrs_class_tail | 0.196 [0.156, 0.230] | 0.987 [0.982, 0.992] | 0.987 [0.977, 0.993] | 10.7% [0.9%, 15.6%] | 617 [50, 900] | 40% [8%, 100%] |
| mrs_classdiff_tail | 0.201 [0.156, 0.237] | 0.991 [0.982, 0.996] | 0.988 [0.977, 0.994] | 1.4% [0.9%, 1.7%] | 83 [50, 100] | -18% [-101%, 100%] |

MRS stop reasons: budget x6, guard: utility x4, in band x2

## neggrad_plus

| Arm | W1 to retrain | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.093 [0.075, 0.119] | 0.961 [0.958, 0.964] | 0.993 [0.990, 0.998] | 7.8% [7.8%, 7.8%] | 300 [300, 300] | 0% [0%, 0%] |
| oracle | 0.052 [0.021, 0.071] | 0.947 [0.944, 0.952] | 0.992 [0.990, 0.993] | 9.9% [9.1%, 10.3%] | 383 [350, 400] | 100% [100%, 100%] |
| scrub_r | 0.279 [0.166, 0.373] | 0.925 [0.918, 0.932] | 0.990 [0.990, 0.990] | 15.9% [15.9%, 15.9%] | 533 [500, 550] | -1772% [-4733%, -123%] |
| mrs_class_auc | 0.123 [0.101, 0.154] | 0.963 [0.948, 0.984] | 0.988 [0.979, 0.995] | 8.1% [1.5%, 12.1%] | 267 [50, 400] | -291% [-802%, 34%] |
| mrs_classdiff_auc | 0.110 [0.075, 0.154] | 0.967 [0.958, 0.984] | 0.986 [0.979, 0.990] | 7.1% [1.5%, 10.6%] | 233 [50, 350] | -24% [-106%, 34%] |
| mrs_class_tail | 0.103 [0.071, 0.154] | 0.957 [0.936, 0.984] | 0.989 [0.979, 0.994] | 8.6% [1.5%, 13.6%] | 283 [50, 450] | 19% [-106%, 100%] |
| mrs_classdiff_tail | 0.189 [0.154, 0.218] | 0.985 [0.982, 0.988] | 0.988 [0.979, 0.993] | 2.5% [1.5%, 3.0%] | 83 [50, 100] | -940% [-2536%, -106%] |

MRS stop reasons: guard: utility x4, in band x8

## scrub

| Arm | W1 to retrain | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.180 [0.152, 0.208] | 0.984 [0.982, 0.986] | 0.987 [0.984, 0.989] | 9.6% [9.6%, 9.6%] | 550 [550, 550] | 0% [0%, 0%] |
| oracle | 0.145 [0.087, 0.194] | 0.970 [0.962, 0.978] | 0.976 [0.972, 0.984] | 16.7% [14.7%, 18.2%] | 967 [850, 1050] | 100% [100%, 100%] |
| scrub_r | 0.162 [0.120, 0.198] | 0.966 [0.958, 0.972] | 0.979 [0.968, 0.986] | 19.6% [19.6%, 19.6%] | 733 [400, 1050] | 53% [39%, 70%] |
| mrs_class_auc | 0.184 [0.144, 0.213] | 0.983 [0.980, 0.988] | 0.980 [0.976, 0.985] | 1.9% [1.1%, 3.3%] | 67 [50, 100] | -34% [-72%, 12%] |
| mrs_classdiff_auc | 0.184 [0.144, 0.213] | 0.983 [0.980, 0.988] | 0.980 [0.976, 0.985] | 1.9% [1.1%, 3.3%] | 67 [50, 100] | -34% [-72%, 12%] |
| mrs_class_tail | 0.184 [0.144, 0.213] | 0.983 [0.980, 0.988] | 0.980 [0.976, 0.983] | 1.9% [1.1%, 3.3%] | 83 [50, 150] | -31% [-66%, 12%] |
| mrs_classdiff_tail | 0.184 [0.144, 0.213] | 0.983 [0.980, 0.988] | 0.980 [0.976, 0.985] | 1.5% [1.1%, 2.2%] | 67 [50, 100] | -34% [-72%, 12%] |

MRS stop reasons: guard: utility x11, in band x1

## Pre-registered success criterion (7.5)

**mrs_classdiff_auc: NOT MET**

- finetune: W1 fixed 0.200, oracle 0.190, mrs_classdiff_auc 0.196 -> gap closed 44% (3 seeds), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: W1 fixed 0.093, oracle 0.052, mrs_classdiff_auc 0.110 -> gap closed -40% (3 seeds), compute ABOVE the fixed budget -> does not meet
- scrub: W1 fixed 0.180, oracle 0.145, mrs_classdiff_auc 0.184 -> gap closed -14% (3 seeds), compute within the fixed budget -> does not meet

**mrs_classdiff_tail: NOT MET**

- finetune: W1 fixed 0.200, oracle 0.190, mrs_classdiff_tail 0.201 -> gap closed -6% (3 seeds), compute within the fixed budget -> does not meet
- neggrad_plus: W1 fixed 0.093, oracle 0.052, mrs_classdiff_tail 0.189 -> gap closed -229% (3 seeds), compute within the fixed budget -> does not meet
- scrub: W1 fixed 0.180, oracle 0.145, mrs_classdiff_tail 0.184 -> gap closed -14% (3 seeds), compute within the fixed budget -> does not meet

## Reading (28 Oct)

- Criterion NOT MET on this condition for every MRS variant, as in v1 (`e5_random_v1.md`,
  where the 0008 drift guard fired at once). The criterion is "averaged over conditions":
  this is one of the E2 conditions, and the one where a fixed budget is expected to
  transfer best (the dev condition is also random 1%); RQ7 predicts the advantage "most of
  all on atypical forget sets". That is a prediction to test on E2, not an excuse here.
- The utility guard (1 point on a 1,000-example retained probe) fires in 19 of 36 MRS
  cases, 11 of 12 for SCRUB, and rewinds to an early checkpoint.
- No rule is changed in response to these numbers. A further change would need a
  dev-only justification and a decision record, as 0009.
