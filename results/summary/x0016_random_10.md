# E5: stopping arms (proposal 7.5)

Conditions: x0016_random_10 (5000 forget examples); seeds [0, 1, 2]. Primary distance: w1_log1p (decisions 0006, 0010). Mean [min, max] over all runs (condition x seed). Gap closed: share of the fixed-budget-to-oracle gap in the primary distance (decisions 0008, 0009). The oracle arm is an upper bound, unavailable in practice.

## neggrad_plus

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.084 [0.078, 0.092] | 0.213 [0.191, 0.235] | 0.988 [0.986, 0.992] | 0.994 [0.991, 0.995] | 8.5% [8.5%, 8.5%] | 300 [300, 300] | 0% [0%, 0%] |
| oracle | 0.068 [0.057, 0.078] | 0.180 [0.150, 0.207] | 0.974 [0.968, 0.978] | 0.994 [0.991, 0.996] | 33.2% [32.7%, 34.1%] | 1167 [1150, 1200] | 100% [100%, 100%] |
| oracle_w1 | 0.068 [0.057, 0.078] | 0.180 [0.150, 0.207] | 0.974 [0.968, 0.978] | 0.994 [0.991, 0.996] | 33.2% [32.7%, 34.1%] | 1167 [1150, 1200] | 100% [100%, 100%] |
| scrub_r | 0.068 [0.057, 0.078] | 0.180 [0.150, 0.207] | 0.974 [0.968, 0.978] | 0.994 [0.991, 0.996] | 38.8% [38.8%, 38.8%] | 1167 [1150, 1200] | 100% [100%, 100%] |
| mrs_classdiff_auc | 0.076 [0.070, 0.080] | 0.197 [0.186, 0.212] | 0.981 [0.977, 0.986] | 0.992 [0.983, 0.999] | 30.5% [3.7%, 43.9%] | 833 [100, 1200] | 54% [-10%, 87%] |
| mrs_classdiff_tail | 0.076 [0.070, 0.080] | 0.197 [0.186, 0.212] | 0.981 [0.977, 0.986] | 0.992 [0.983, 0.999] | 30.5% [3.7%, 43.9%] | 833 [100, 1200] | 54% [-10%, 87%] |
| mrs_class_auc | 0.076 [0.070, 0.080] | 0.197 [0.186, 0.212] | 0.981 [0.977, 0.986] | 0.992 [0.983, 0.999] | 30.5% [3.7%, 43.9%] | 833 [100, 1200] | 54% [-10%, 87%] |
| mrs_class_tail | 0.076 [0.070, 0.080] | 0.197 [0.186, 0.212] | 0.981 [0.977, 0.986] | 0.992 [0.983, 0.999] | 30.5% [3.7%, 43.9%] | 833 [100, 1200] | 54% [-10%, 87%] |
| mrs_classdiff_auc_guard2 | 0.069 [0.057, 0.079] | 0.182 [0.150, 0.212] | 0.975 [0.968, 0.980] | 0.995 [0.991, 0.999] | 43.9% [43.9%, 43.9%] | 1200 [1200, 1200] | 91% [86%, 100%] |
| mrs_classdiff_tail_guard2 | 0.069 [0.057, 0.079] | 0.182 [0.150, 0.212] | 0.975 [0.968, 0.980] | 0.995 [0.991, 0.999] | 43.9% [43.9%, 43.9%] | 1200 [1200, 1200] | 91% [86%, 100%] |
| mrs_class_auc_guard2 | 0.069 [0.057, 0.079] | 0.182 [0.150, 0.212] | 0.975 [0.968, 0.980] | 0.995 [0.991, 0.999] | 43.9% [43.9%, 43.9%] | 1200 [1200, 1200] | 91% [86%, 100%] |
| mrs_class_tail_guard2 | 0.069 [0.057, 0.079] | 0.182 [0.150, 0.212] | 0.975 [0.968, 0.980] | 0.995 [0.991, 0.999] | 43.9% [43.9%, 43.9%] | 1200 [1200, 1200] | 91% [86%, 100%] |

MRS stop reasons: budget x8, guard: utility x4

## Pre-registered success criterion (7.5)

Primary MRS variant (0007) under the primary distance (0010).

**mrs_classdiff_auc (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.084, oracle 0.068, mrs_classdiff_auc 0.076 -> gap closed 46% (3 runs), compute ABOVE the fixed budget -> does not meet

## Sensitivity (declared in 0012; never changes the verdict)

**mrs_classdiff_auc (w1): NOT MET**

- neggrad_plus: w1 fixed 0.213, oracle 0.180, mrs_classdiff_auc 0.197 -> gap closed 49% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_classdiff_tail (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.084, oracle 0.068, mrs_classdiff_tail 0.076 -> gap closed 46% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_class_auc (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.084, oracle 0.068, mrs_class_auc 0.076 -> gap closed 46% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_class_tail (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.084, oracle 0.068, mrs_class_tail 0.076 -> gap closed 46% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_classdiff_auc_guard2 (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.084, oracle 0.068, mrs_classdiff_auc_guard2 0.069 -> gap closed 92% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_classdiff_tail_guard2 (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.084, oracle 0.068, mrs_classdiff_tail_guard2 0.069 -> gap closed 92% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_class_auc_guard2 (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.084, oracle 0.068, mrs_class_auc_guard2 0.069 -> gap closed 92% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_class_tail_guard2 (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.084, oracle 0.068, mrs_class_tail_guard2 0.069 -> gap closed 92% (3 runs), compute ABOVE the fixed budget -> does not meet

