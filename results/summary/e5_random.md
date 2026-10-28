# E5: stopping arms (proposal 7.5)

Conditions: e5_random (500 forget examples); seeds [0, 1, 2]. Mean [min, max] over all runs (condition x seed). Gap closed: share of the fixed-budget-to-oracle W1 gap (decisions 0008, 0009). The oracle arm is an upper bound, unavailable in practice.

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

## scrub (max_epochs 1: no effective max-step, decision 0013)

| Arm | W1 to retrain | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.164 [0.118, 0.199] | 0.972 [0.966, 0.978] | 0.980 [0.974, 0.987] | 13.0% [13.0%, 13.0%] | 750 [750, 750] | 0% [0%, 0%] |
| oracle | 0.136 [0.090, 0.169] | 0.963 [0.960, 0.968] | 0.981 [0.970, 0.987] | 20.5% [17.3%, 22.5%] | 1183 [1000, 1300] | 100% [100%, 100%] |
| scrub_r | 0.148 [0.126, 0.169] | 0.963 [0.960, 0.968] | 0.981 [0.972, 0.987] | 27.4% [27.4%, 27.4%] | 983 [400, 1300] | 57% [-28%, 100%] |
| mrs_class_auc | 0.185 [0.144, 0.213] | 0.983 [0.978, 0.988] | 0.982 [0.976, 0.989] | 1.9% [1.1%, 3.3%] | 67 [50, 100] | -77% [-95%, -45%] |
| mrs_classdiff_auc | 0.185 [0.144, 0.213] | 0.983 [0.978, 0.988] | 0.982 [0.976, 0.989] | 1.9% [1.1%, 3.3%] | 67 [50, 100] | -77% [-95%, -45%] |
| mrs_class_tail | 0.183 [0.144, 0.213] | 0.982 [0.978, 0.988] | 0.980 [0.976, 0.984] | 1.9% [1.1%, 3.3%] | 83 [50, 150] | -70% [-95%, -45%] |
| mrs_classdiff_tail | 0.185 [0.144, 0.213] | 0.983 [0.978, 0.988] | 0.982 [0.976, 0.989] | 1.5% [1.1%, 2.2%] | 67 [50, 100] | -77% [-95%, -45%] |

MRS stop reasons: guard: utility x11, in band x1

## Pre-registered success criterion (7.5)

**mrs_classdiff_auc: NOT MET**

- finetune: W1 fixed 0.200, oracle 0.190, mrs_classdiff_auc 0.196 -> gap closed 44% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: W1 fixed 0.093, oracle 0.052, mrs_classdiff_auc 0.110 -> gap closed -40% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: W1 fixed 0.164, oracle 0.136, mrs_classdiff_auc 0.185 -> gap closed -76% (3 runs), compute within the fixed budget -> does not meet

**mrs_classdiff_tail: NOT MET**

- finetune: W1 fixed 0.200, oracle 0.190, mrs_classdiff_tail 0.201 -> gap closed -6% (3 runs), compute within the fixed budget -> does not meet
- neggrad_plus: W1 fixed 0.093, oracle 0.052, mrs_classdiff_tail 0.189 -> gap closed -229% (3 runs), compute within the fixed budget -> does not meet
- scrub: W1 fixed 0.164, oracle 0.136, mrs_classdiff_tail 0.185 -> gap closed -76% (3 runs), compute within the fixed budget -> does not meet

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
- **Rebuilt with SCRUB v2 (decision 0013)**: SCRUB's max pass fixed, budget 774 steps
  (the fixed arm ends at the last check before it, step 750, per 0008), delta_M
  re-measured 0.0445 (was 0.0476). Fine-tune and NegGrad+ arms are unchanged. SCRUB:
  fixed W1 0.164 (was 0.180), oracle 0.136 (0.145), MRS with difficulty matching 0.185
  (0.184): gap closed -76% (was -14%), because the fixed budget moved closer to the
  oracle while MRS still stops at the utility guard (11 of 12 again). Criterion still
  NOT MET.
