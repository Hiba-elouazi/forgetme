# E5: stopping arms (proposal 7.5)

Conditions: x0016_atypical_05 (2500 forget examples); seeds [0, 1, 2]. Primary distance: w1_log1p (decisions 0006, 0010). Mean [min, max] over all runs (condition x seed). Gap closed: share of the fixed-budget-to-oracle gap in the primary distance (decisions 0008, 0009). The oracle arm is an upper bound, unavailable in practice.

## neggrad_plus

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.332 [0.319, 0.343] | 0.903 [0.890, 0.922] | 0.927 [0.924, 0.929] | 0.992 [0.990, 0.993] | 8.1% [8.1%, 8.1%] | 300 [300, 300] | 0% [0%, 0%] |
| oracle | 0.097 [0.084, 0.107] | 0.208 [0.195, 0.222] | 0.768 [0.764, 0.777] | 0.987 [0.983, 0.992] | 31.9% [31.0%, 32.3%] | 1183 [1150, 1200] | 100% [100%, 100%] |
| oracle_w1 | 0.097 [0.084, 0.107] | 0.208 [0.195, 0.222] | 0.768 [0.764, 0.777] | 0.987 [0.983, 0.992] | 31.9% [31.0%, 32.3%] | 1183 [1150, 1200] | 100% [100%, 100%] |
| scrub_r | 0.327 [0.318, 0.337] | 0.889 [0.877, 0.896] | 0.921 [0.920, 0.922] | 0.994 [0.990, 0.997] | 34.6% [34.6%, 34.6%] | 283 [250, 350] | 2% [0%, 3%] |
| mrs_classdiff_auc | 0.244 [0.209, 0.263] | 0.681 [0.570, 0.758] | 0.860 [0.834, 0.877] | 0.990 [0.985, 0.995] | 23.0% [19.7%, 29.6%] | 650 [500, 850] | 37% [24%, 55%] |
| mrs_classdiff_tail | 0.246 [0.206, 0.269] | 0.680 [0.547, 0.758] | 0.860 [0.826, 0.877] | 0.990 [0.988, 0.993] | 23.0% [19.7%, 29.6%] | 633 [500, 900] | 36% [24%, 57%] |
| mrs_class_auc | 0.374 [0.353, 0.393] | 0.979 [0.961, 1.009] | 0.963 [0.948, 0.973] | 0.995 [0.992, 0.998] | 1.6% [1.6%, 1.6%] | 50 [50, 50] | -18% [-20%, -14%] |
| mrs_class_tail | 0.374 [0.353, 0.393] | 0.979 [0.961, 1.009] | 0.963 [0.948, 0.973] | 0.995 [0.992, 0.998] | 1.6% [1.6%, 1.6%] | 50 [50, 50] | -18% [-20%, -14%] |
| mrs_classdiff_auc_guard2 | 0.180 [0.159, 0.209] | 0.479 [0.423, 0.570] | 0.818 [0.809, 0.834] | 0.993 [0.989, 0.995] | 29.1% [28.0%, 29.6%] | 867 [850, 900] | 65% [55%, 71%] |
| mrs_classdiff_tail_guard2 | 0.179 [0.159, 0.206] | 0.471 [0.423, 0.547] | 0.816 [0.809, 0.826] | 0.991 [0.988, 0.995] | 29.1% [28.0%, 29.6%] | 883 [850, 900] | 65% [57%, 71%] |
| mrs_class_auc_guard2 | 0.374 [0.353, 0.393] | 0.979 [0.961, 1.009] | 0.963 [0.948, 0.973] | 0.995 [0.992, 0.998] | 1.6% [1.6%, 1.6%] | 50 [50, 50] | -18% [-20%, -14%] |
| mrs_class_tail_guard2 | 0.374 [0.353, 0.393] | 0.979 [0.961, 1.009] | 0.963 [0.948, 0.973] | 0.995 [0.992, 0.998] | 1.6% [1.6%, 1.6%] | 50 [50, 50] | -18% [-20%, -14%] |

MRS stop reasons: guard: reference drift x2, guard: utility x4, overshoot x6

## Pre-registered success criterion (7.5)

Primary MRS variant (0007) under the primary distance (0010).

**mrs_classdiff_auc (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.332, oracle 0.097, mrs_classdiff_auc 0.244 -> gap closed 37% (3 runs), compute ABOVE the fixed budget -> does not meet

## Sensitivity (declared in 0012; never changes the verdict)

**mrs_classdiff_auc (w1): NOT MET**

- neggrad_plus: w1 fixed 0.903, oracle 0.208, mrs_classdiff_auc 0.681 -> gap closed 32% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_classdiff_tail (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.332, oracle 0.097, mrs_classdiff_tail 0.246 -> gap closed 37% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_class_auc (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.332, oracle 0.097, mrs_class_auc 0.374 -> gap closed -18% (3 runs), compute within the fixed budget -> does not meet

**mrs_class_tail (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.332, oracle 0.097, mrs_class_tail 0.374 -> gap closed -18% (3 runs), compute within the fixed budget -> does not meet

**mrs_classdiff_auc_guard2 (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.332, oracle 0.097, mrs_classdiff_auc_guard2 0.180 -> gap closed 65% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_classdiff_tail_guard2 (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.332, oracle 0.097, mrs_classdiff_tail_guard2 0.179 -> gap closed 65% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_class_auc_guard2 (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.332, oracle 0.097, mrs_class_auc_guard2 0.374 -> gap closed -18% (3 runs), compute within the fixed budget -> does not meet

**mrs_class_tail_guard2 (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.332, oracle 0.097, mrs_class_tail_guard2 0.374 -> gap closed -18% (3 runs), compute within the fixed budget -> does not meet

