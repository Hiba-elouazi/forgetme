# E5: stopping arms (proposal 7.5)

Conditions: e5_random (500 forget examples); seeds [0, 1, 2]. Primary distance: w1_log1p (decisions 0006, 0010). Mean [min, max] over all runs (condition x seed). Gap closed: share of the fixed-budget-to-oracle gap in the primary distance (decisions 0008, 0009). The oracle arm is an upper bound, unavailable in practice.

## finetune

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.080 [0.067, 0.096] | 0.200 [0.167, 0.231] | 0.993 [0.990, 0.996] | 0.994 [0.991, 0.998] | 5.8% [5.8%, 5.8%] | 450 [450, 450] | 0% [0%, 0%] |
| oracle | 0.074 [0.060, 0.091] | 0.190 [0.156, 0.225] | 0.987 [0.982, 0.994] | 0.987 [0.977, 0.995] | 6.9% [0.6%, 10.3%] | 533 [50, 800] | 100% [100%, 100%] |
| oracle_w1 | 0.074 [0.060, 0.091] | 0.190 [0.156, 0.225] | 0.987 [0.982, 0.994] | 0.987 [0.977, 0.995] | 6.9% [0.6%, 10.3%] | 533 [50, 800] | 100% [100%, 100%] |
| scrub_r | 0.076 [0.060, 0.096] | 0.192 [0.156, 0.231] | 0.986 [0.982, 0.992] | 0.988 [0.977, 0.998] | 12.1% [12.1%, 12.1%] | 433 [50, 800] | 67% [0%, 100%] |
| mrs_classdiff_auc | 0.077 [0.060, 0.095] | 0.196 [0.156, 0.230] | 0.987 [0.982, 0.992] | 0.987 [0.977, 0.993] | 10.7% [0.9%, 15.6%] | 617 [50, 900] | 43% [6%, 100%] |
| mrs_classdiff_tail | 0.080 [0.060, 0.098] | 0.201 [0.156, 0.237] | 0.991 [0.982, 0.996] | 0.988 [0.977, 0.994] | 1.4% [0.9%, 1.7%] | 83 [50, 100] | -20% [-96%, 100%] |
| mrs_class_auc | 0.077 [0.060, 0.095] | 0.196 [0.156, 0.230] | 0.987 [0.982, 0.992] | 0.987 [0.977, 0.993] | 10.7% [0.9%, 15.6%] | 617 [50, 900] | 43% [6%, 100%] |
| mrs_class_tail | 0.077 [0.060, 0.095] | 0.196 [0.156, 0.230] | 0.987 [0.982, 0.992] | 0.987 [0.977, 0.993] | 10.7% [0.9%, 15.6%] | 617 [50, 900] | 43% [6%, 100%] |
| mrs_classdiff_auc_guard2 | 0.080 [0.069, 0.095] | 0.201 [0.170, 0.230] | 0.992 [0.988, 0.996] | 0.993 [0.990, 0.996] | 15.6% [15.6%, 15.6%] | 900 [900, 900] | 5% [-16%, 24%] |
| mrs_classdiff_tail_guard2 | 0.083 [0.069, 0.098] | 0.206 [0.170, 0.237] | 0.995 [0.994, 0.996] | 0.994 [0.992, 0.996] | 6.3% [1.7%, 15.6%] | 367 [100, 900] | -59% [-96%, -16%] |
| mrs_class_auc_guard2 | 0.080 [0.070, 0.095] | 0.201 [0.171, 0.230] | 0.991 [0.988, 0.992] | 0.992 [0.990, 0.993] | 11.0% [1.7%, 15.6%] | 633 [100, 900] | -3% [-39%, 24%] |
| mrs_class_tail_guard2 | 0.080 [0.069, 0.095] | 0.201 [0.170, 0.230] | 0.992 [0.988, 0.996] | 0.993 [0.990, 0.996] | 15.6% [15.6%, 15.6%] | 900 [900, 900] | 5% [-16%, 24%] |

MRS stop reasons: budget x6, guard: utility x4, in band x2

## neggrad_plus

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.037 [0.029, 0.050] | 0.093 [0.075, 0.119] | 0.961 [0.958, 0.964] | 0.993 [0.990, 0.998] | 7.8% [7.8%, 7.8%] | 300 [300, 300] | 0% [0%, 0%] |
| oracle | 0.020 [0.009, 0.026] | 0.059 [0.021, 0.085] | 0.944 [0.936, 0.952] | 0.992 [0.990, 0.994] | 10.3% [9.1%, 11.6%] | 400 [350, 450] | 100% [100%, 100%] |
| oracle_w1 | 0.020 [0.009, 0.026] | 0.052 [0.021, 0.071] | 0.947 [0.944, 0.952] | 0.992 [0.990, 0.993] | 9.9% [9.1%, 10.3%] | 383 [350, 400] | 100% [99%, 100%] |
| scrub_r | 0.053 [0.045, 0.067] | 0.279 [0.166, 0.373] | 0.925 [0.918, 0.932] | 0.990 [0.990, 0.990] | 15.9% [15.9%, 15.9%] | 533 [500, 550] | -161% [-331%, -70%] |
| mrs_classdiff_auc | 0.045 [0.032, 0.059] | 0.110 [0.075, 0.154] | 0.967 [0.958, 0.984] | 0.986 [0.979, 0.990] | 7.1% [1.5%, 10.6%] | 233 [50, 350] | -43% [-152%, 23%] |
| mrs_classdiff_tail | 0.073 [0.059, 0.088] | 0.189 [0.154, 0.218] | 0.985 [0.982, 0.988] | 0.988 [0.979, 0.993] | 2.5% [1.5%, 3.0%] | 83 [50, 100] | -362% [-777%, -152%] |
| mrs_class_auc | 0.044 [0.030, 0.059] | 0.123 [0.101, 0.154] | 0.963 [0.948, 0.984] | 0.988 [0.979, 0.995] | 8.1% [1.5%, 12.1%] | 267 [50, 400] | -30% [-152%, 39%] |
| mrs_class_tail | 0.037 [0.025, 0.059] | 0.103 [0.071, 0.154] | 0.957 [0.936, 0.984] | 0.989 [0.979, 0.994] | 8.6% [1.5%, 13.6%] | 283 [50, 450] | 16% [-152%, 100%] |
| mrs_classdiff_auc_guard2 | 0.038 [0.032, 0.044] | 0.096 [0.075, 0.112] | 0.962 [0.958, 0.970] | 0.991 [0.990, 0.992] | 9.1% [7.6%, 10.6%] | 300 [250, 350] | -9% [-52%, 23%] |
| mrs_classdiff_tail_guard2 | 0.074 [0.063, 0.088] | 0.191 [0.160, 0.218] | 0.986 [0.982, 0.988] | 0.992 [0.991, 0.993] | 3.0% [3.0%, 3.0%] | 100 [100, 100] | -369% [-777%, -157%] |
| mrs_class_auc_guard2 | 0.045 [0.030, 0.063] | 0.125 [0.101, 0.160] | 0.965 [0.948, 0.988] | 0.992 [0.990, 0.995] | 8.6% [3.0%, 12.1%] | 283 [100, 400] | -37% [-174%, 39%] |
| mrs_class_tail_guard2 | 0.020 [0.009, 0.026] | 0.059 [0.021, 0.085] | 0.944 [0.936, 0.952] | 0.992 [0.990, 0.994] | 12.1% [10.6%, 13.6%] | 400 [350, 450] | 100% [100%, 100%] |

MRS stop reasons: guard: utility x4, in band x8

## scrub (max_epochs 1: no effective max-step at 1%, decision 0013; diverges at 5% and 10%, issue #24)

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.057 [0.038, 0.073] | 0.164 [0.118, 0.199] | 0.972 [0.966, 0.978] | 0.980 [0.974, 0.987] | 13.0% [13.0%, 13.0%] | 750 [750, 750] | 0% [0%, 0%] |
| oracle | 0.045 [0.028, 0.061] | 0.136 [0.090, 0.169] | 0.963 [0.960, 0.968] | 0.981 [0.970, 0.987] | 20.5% [17.3%, 22.5%] | 1183 [1000, 1300] | 100% [100%, 100%] |
| oracle_w1 | 0.045 [0.028, 0.061] | 0.136 [0.090, 0.169] | 0.963 [0.960, 0.968] | 0.981 [0.970, 0.987] | 20.5% [17.3%, 22.5%] | 1183 [1000, 1300] | 100% [100%, 100%] |
| scrub_r | 0.050 [0.042, 0.061] | 0.148 [0.126, 0.169] | 0.963 [0.960, 0.968] | 0.981 [0.972, 0.987] | 27.4% [27.4%, 27.4%] | 983 [400, 1300] | 51% [-48%, 100%] |
| mrs_classdiff_auc | 0.069 [0.052, 0.083] | 0.185 [0.144, 0.213] | 0.983 [0.978, 0.988] | 0.982 [0.976, 0.989] | 2.9% [1.1%, 6.6%] | 67 [50, 100] | -107% [-155%, -83%] |
| mrs_classdiff_tail | 0.069 [0.052, 0.083] | 0.185 [0.144, 0.213] | 0.983 [0.978, 0.988] | 0.982 [0.976, 0.989] | 1.5% [1.1%, 2.2%] | 67 [50, 100] | -107% [-155%, -83%] |
| mrs_class_auc | 0.069 [0.052, 0.083] | 0.185 [0.144, 0.213] | 0.983 [0.978, 0.988] | 0.982 [0.976, 0.989] | 2.9% [1.1%, 6.6%] | 67 [50, 100] | -107% [-155%, -83%] |
| mrs_class_tail | 0.068 [0.052, 0.083] | 0.183 [0.144, 0.213] | 0.985 [0.978, 0.988] | 0.980 [0.976, 0.983] | 2.9% [1.1%, 6.6%] | 133 [50, 300] | -98% [-155%, -55%] |
| mrs_classdiff_auc_guard2 | 0.063 [0.046, 0.081] | 0.176 [0.134, 0.212] | 0.978 [0.972, 0.984] | 0.985 [0.983, 0.989] | 14.8% [8.7%, 22.8%] | 317 [250, 350] | -57% [-88%, -15%] |
| mrs_classdiff_tail_guard2 | 0.073 [0.058, 0.088] | 0.191 [0.156, 0.220] | 0.985 [0.982, 0.986] | 0.984 [0.981, 0.989] | 3.7% [2.2%, 5.5%] | 167 [100, 250] | -142% [-219%, -84%] |
| mrs_class_auc_guard2 | 0.069 [0.062, 0.081] | 0.185 [0.160, 0.212] | 0.985 [0.978, 0.992] | 0.987 [0.983, 0.989] | 12.7% [2.2%, 22.8%] | 233 [100, 350] | -114% [-259%, -15%] |
| mrs_class_tail_guard2 | 0.064 [0.051, 0.086] | 0.174 [0.149, 0.218] | 0.979 [0.970, 0.988] | 0.981 [0.967, 0.990] | 14.8% [8.7%, 22.8%] | 583 [200, 1050] | -75% [-191%, 75%] |

MRS stop reasons: guard: utility x11, in band x1

## Pre-registered success criterion (7.5)

Primary MRS variant (0007) under the primary distance (0010).

**mrs_classdiff_auc (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.080, oracle 0.074, mrs_classdiff_auc 0.077 -> gap closed 54.5% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.037, oracle 0.020, mrs_classdiff_auc 0.045 -> gap closed -49.2% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.057, oracle 0.045, mrs_classdiff_auc 0.069 -> gap closed -102.8% (3 runs), compute within the fixed budget -> does not meet

## Sensitivity (declared in 0012; never changes the verdict)

**mrs_classdiff_auc (w1): NOT MET**

- finetune: w1 fixed 0.200, oracle 0.190, mrs_classdiff_auc 0.196 -> gap closed 44.4% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1 fixed 0.093, oracle 0.052, mrs_classdiff_auc 0.110 -> gap closed -40.2% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1 fixed 0.164, oracle 0.136, mrs_classdiff_auc 0.185 -> gap closed -75.7% (3 runs), compute within the fixed budget -> does not meet

**mrs_classdiff_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.080, oracle 0.074, mrs_classdiff_tail 0.080 -> gap closed 3.0% (3 runs), compute within the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.037, oracle 0.020, mrs_classdiff_tail 0.073 -> gap closed -219.6% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.057, oracle 0.045, mrs_classdiff_tail 0.069 -> gap closed -102.8% (3 runs), compute within the fixed budget -> does not meet

**mrs_class_auc (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.080, oracle 0.074, mrs_class_auc 0.077 -> gap closed 54.5% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.037, oracle 0.020, mrs_class_auc 0.044 -> gap closed -45.1% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.057, oracle 0.045, mrs_class_auc 0.069 -> gap closed -102.8% (3 runs), compute within the fixed budget -> does not meet

**mrs_class_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.080, oracle 0.074, mrs_class_tail 0.077 -> gap closed 54.5% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.037, oracle 0.020, mrs_class_tail 0.037 -> gap closed -0.8% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.057, oracle 0.045, mrs_class_tail 0.068 -> gap closed -91.6% (3 runs), compute within the fixed budget -> does not meet

**mrs_classdiff_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.080, oracle 0.074, mrs_classdiff_auc_guard2 0.080 -> gap closed 0.6% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.037, oracle 0.020, mrs_classdiff_auc_guard2 0.038 -> gap closed -9.2% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.057, oracle 0.045, mrs_classdiff_auc_guard2 0.063 -> gap closed -52.6% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_classdiff_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.080, oracle 0.074, mrs_classdiff_tail_guard2 0.083 -> gap closed -51.0% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.037, oracle 0.020, mrs_classdiff_tail_guard2 0.074 -> gap closed -228.6% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.057, oracle 0.045, mrs_classdiff_tail_guard2 0.073 -> gap closed -133.8% (3 runs), compute within the fixed budget -> does not meet

**mrs_class_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.080, oracle 0.074, mrs_class_auc_guard2 0.080 -> gap closed -10.0% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.037, oracle 0.020, mrs_class_auc_guard2 0.045 -> gap closed -54.1% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.057, oracle 0.045, mrs_class_auc_guard2 0.069 -> gap closed -98.9% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_class_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.080, oracle 0.074, mrs_class_tail_guard2 0.080 -> gap closed 0.6% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.037, oracle 0.020, mrs_class_tail_guard2 0.020 -> gap closed 100.0% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.057, oracle 0.045, mrs_class_tail_guard2 0.064 -> gap closed -59.9% (3 runs), compute ABOVE the fixed budget -> does not meet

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
- **Re-scored at the freeze (28 Oct): primary distance W1 of log(1 + loss) (0010),
  primary variant mrs_classdiff_auc (0007), sensitivity analyses of 0012.** A replay of
  the stored trajectories; no rule changed. Verdict: NOT MET (fine-tune 54% of the gap
  closed but with more compute than the fixed budget, NegGrad+ -49%, SCRUB -103%). The
  raw-W1 numbers in the notes above are the raw-W1 sensitivity analysis, unchanged. With
  the 2-point guard the primary variant stops at the utility guard in 3 of 9 runs
  instead of 5, and still meets for no method.
- **Re-decided under decision 0020 (1 Nov):** the utility guard now fires on a drop of
  *more than* 1 point, as written (it fired on exactly 1 point through float rounding).
  Re-run from the stored trajectories, which are unchanged. Every number above stands; only
  SCRUB moves: seed 2's guard now decides at step 300 instead of 150 (same rewind
  target and distance; cost 3.3% -> 6.6%, still within the fixed budget), and seed 1's
  2-point-guard arms stop later (steps 100-350, two of them in band).
