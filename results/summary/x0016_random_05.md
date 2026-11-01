# E5: stopping arms (proposal 7.5)

Conditions: x0016_random_05 (2500 forget examples); seeds [0, 1, 2]. Primary distance: w1_log1p (decisions 0006, 0010). Mean [min, max] over all runs (condition x seed). Gap closed: share of the fixed-budget-to-oracle gap in the primary distance (decisions 0008, 0009). The oracle arm is an upper bound, unavailable in practice.

## neggrad_plus

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.083 [0.078, 0.087] | 0.208 [0.190, 0.216] | 0.988 [0.984, 0.992] | 0.993 [0.991, 0.995] | 8.1% [8.1%, 8.1%] | 300 [300, 300] | 0% [0%, 0%] |
| oracle | 0.046 [0.042, 0.051] | 0.113 [0.099, 0.120] | 0.959 [0.958, 0.960] | 0.994 [0.990, 0.997] | 32.3% [32.3%, 32.3%] | 1200 [1200, 1200] | 100% [100%, 100%] |
| oracle_w1 | 0.046 [0.042, 0.051] | 0.113 [0.099, 0.120] | 0.959 [0.958, 0.960] | 0.994 [0.990, 0.997] | 32.3% [32.3%, 32.3%] | 1200 [1200, 1200] | 100% [100%, 100%] |
| scrub_r | 0.046 [0.042, 0.051] | 0.113 [0.099, 0.120] | 0.959 [0.958, 0.960] | 0.994 [0.990, 0.997] | 34.6% [34.6%, 34.6%] | 1200 [1200, 1200] | 100% [100%, 100%] |
| mrs_classdiff_auc | 0.046 [0.042, 0.051] | 0.113 [0.099, 0.120] | 0.959 [0.958, 0.960] | 0.994 [0.990, 0.997] | 39.5% [39.5%, 39.5%] | 1200 [1200, 1200] | 100% [100%, 100%] |
| mrs_classdiff_tail | 0.057 [0.045, 0.073] | 0.144 [0.119, 0.189] | 0.967 [0.960, 0.977] | 0.996 [0.994, 0.998] | 32.4% [23.0%, 37.8%] | 983 [700, 1150] | 70% [37%, 91%] |
| mrs_class_auc | 0.046 [0.042, 0.051] | 0.113 [0.099, 0.120] | 0.959 [0.958, 0.960] | 0.994 [0.990, 0.997] | 39.5% [39.5%, 39.5%] | 1200 [1200, 1200] | 100% [100%, 100%] |
| mrs_class_tail | 0.046 [0.042, 0.051] | 0.113 [0.099, 0.120] | 0.959 [0.958, 0.960] | 0.994 [0.990, 0.997] | 39.5% [39.5%, 39.5%] | 1200 [1200, 1200] | 100% [100%, 100%] |
| mrs_classdiff_auc_guard2 | 0.046 [0.042, 0.051] | 0.113 [0.099, 0.120] | 0.959 [0.958, 0.960] | 0.994 [0.990, 0.997] | 39.5% [39.5%, 39.5%] | 1200 [1200, 1200] | 100% [100%, 100%] |
| mrs_classdiff_tail_guard2 | 0.057 [0.045, 0.073] | 0.144 [0.119, 0.189] | 0.967 [0.960, 0.977] | 0.996 [0.994, 0.998] | 32.4% [23.0%, 37.8%] | 983 [700, 1150] | 70% [37%, 91%] |
| mrs_class_auc_guard2 | 0.046 [0.042, 0.051] | 0.113 [0.099, 0.120] | 0.959 [0.958, 0.960] | 0.994 [0.990, 0.997] | 39.5% [39.5%, 39.5%] | 1200 [1200, 1200] | 100% [100%, 100%] |
| mrs_class_tail_guard2 | 0.046 [0.042, 0.051] | 0.113 [0.099, 0.120] | 0.959 [0.958, 0.960] | 0.994 [0.990, 0.997] | 39.5% [39.5%, 39.5%] | 1200 [1200, 1200] | 100% [100%, 100%] |

MRS stop reasons: budget x8, in band x4

## Pre-registered success criterion (7.5)

Primary MRS variant (0007) under the primary distance (0010).

**mrs_classdiff_auc (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.083, oracle 0.046, mrs_classdiff_auc 0.046 -> gap closed 100% (3 runs), compute ABOVE the fixed budget -> does not meet

## Sensitivity (declared in 0012; never changes the verdict)

**mrs_classdiff_auc (w1): NOT MET**

- neggrad_plus: w1 fixed 0.208, oracle 0.113, mrs_classdiff_auc 0.113 -> gap closed 100% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_classdiff_tail (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.083, oracle 0.046, mrs_classdiff_tail 0.057 -> gap closed 70% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_class_auc (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.083, oracle 0.046, mrs_class_auc 0.046 -> gap closed 100% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_class_tail (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.083, oracle 0.046, mrs_class_tail 0.046 -> gap closed 100% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_classdiff_auc_guard2 (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.083, oracle 0.046, mrs_classdiff_auc_guard2 0.046 -> gap closed 100% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_classdiff_tail_guard2 (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.083, oracle 0.046, mrs_classdiff_tail_guard2 0.057 -> gap closed 70% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_class_auc_guard2 (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.083, oracle 0.046, mrs_class_auc_guard2 0.046 -> gap closed 100% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_class_tail_guard2 (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.083, oracle 0.046, mrs_class_tail_guard2 0.046 -> gap closed 100% (3 runs), compute ABOVE the fixed budget -> does not meet

