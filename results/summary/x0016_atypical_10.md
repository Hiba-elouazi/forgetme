# E5: stopping arms (proposal 7.5)

Conditions: x0016_atypical_10 (5000 forget examples); seeds [0, 1, 2]. Primary distance: w1_log1p (decisions 0006, 0010). Mean [min, max] over all runs (condition x seed). Gap closed: share of the fixed-budget-to-oracle gap in the primary distance (decisions 0008, 0009). The oracle arm is an upper bound, unavailable in practice.

## neggrad_plus

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.361 [0.348, 0.373] | 1.002 [0.975, 1.051] | 0.931 [0.925, 0.941] | 0.993 [0.991, 0.995] | 8.5% [8.5%, 8.5%] | 300 [300, 300] | 0% [0%, 0%] |
| oracle | 0.169 [0.156, 0.186] | 0.457 [0.400, 0.516] | 0.796 [0.783, 0.810] | 0.985 [0.982, 0.992] | 33.7% [32.7%, 34.1%] | 1183 [1150, 1200] | 100% [100%, 100%] |
| oracle_w1 | 0.170 [0.156, 0.189] | 0.445 [0.400, 0.481] | 0.797 [0.783, 0.815] | 0.984 [0.982, 0.988] | 34.1% [34.1%, 34.1%] | 1200 [1200, 1200] | 99% [98%, 100%] |
| scrub_r | 0.353 [0.345, 0.363] | 0.981 [0.926, 1.034] | 0.922 [0.918, 0.927] | 0.994 [0.993, 0.996] | 38.8% [38.8%, 38.8%] | 400 [350, 450] | 4% [-1%, 10%] |
| mrs_classdiff_auc | 0.295 [0.282, 0.308] | 0.841 [0.822, 0.859] | 0.874 [0.853, 0.892] | 0.990 [0.985, 0.995] | 23.8% [16.5%, 31.1%] | 633 [450, 800] | 34% [27%, 43%] |
| mrs_classdiff_tail | 0.304 [0.276, 0.328] | 0.860 [0.810, 0.928] | 0.883 [0.850, 0.907] | 0.993 [0.990, 0.995] | 23.8% [16.5%, 31.1%] | 633 [400, 850] | 29% [10%, 46%] |
| mrs_class_auc | 0.398 [0.372, 0.422] | 1.063 [1.011, 1.144] | 0.962 [0.947, 0.971] | 0.996 [0.991, 0.999] | 1.8% [1.8%, 1.8%] | 50 [50, 50] | -19% [-24%, -12%] |
| mrs_class_tail | 0.398 [0.372, 0.422] | 1.063 [1.011, 1.144] | 0.962 [0.947, 0.971] | 0.996 [0.991, 0.999] | 1.8% [1.8%, 1.8%] | 50 [50, 50] | -19% [-24%, -12%] |
| mrs_classdiff_auc_guard2 | 0.258 [0.246, 0.282] | 0.742 [0.684, 0.822] | 0.847 [0.840, 0.853] | 0.989 [0.984, 0.995] | 31.7% [29.3%, 34.8%] | 850 [800, 950] | 54% [43%, 66%] |
| mrs_classdiff_tail_guard2 | 0.265 [0.246, 0.276] | 0.760 [0.684, 0.810] | 0.853 [0.848, 0.860] | 0.990 [0.987, 0.993] | 31.7% [29.3%, 34.8%] | 850 [750, 950] | 50% [39%, 66%] |
| mrs_class_auc_guard2 | 0.398 [0.372, 0.422] | 1.063 [1.011, 1.144] | 0.962 [0.947, 0.971] | 0.996 [0.991, 0.999] | 1.8% [1.8%, 1.8%] | 50 [50, 50] | -19% [-24%, -12%] |
| mrs_class_tail_guard2 | 0.398 [0.372, 0.422] | 1.063 [1.011, 1.144] | 0.962 [0.947, 0.971] | 0.996 [0.991, 0.999] | 1.8% [1.8%, 1.8%] | 50 [50, 50] | -19% [-24%, -12%] |

MRS stop reasons: guard: reference drift x2, guard: utility x4, overshoot x6

## Pre-registered success criterion (7.5)

Primary MRS variant (0007) under the primary distance (0010).

**mrs_classdiff_auc (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.361, oracle 0.169, mrs_classdiff_auc 0.295 -> gap closed 34% (3 runs), compute ABOVE the fixed budget -> does not meet

## Sensitivity (declared in 0012; never changes the verdict)

**mrs_classdiff_auc (w1): NOT MET**

- neggrad_plus: w1 fixed 1.002, oracle 0.445, mrs_classdiff_auc 0.841 -> gap closed 29% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_classdiff_tail (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.361, oracle 0.169, mrs_classdiff_tail 0.304 -> gap closed 30% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_class_auc (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.361, oracle 0.169, mrs_class_auc 0.398 -> gap closed -19% (3 runs), compute within the fixed budget -> does not meet

**mrs_class_tail (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.361, oracle 0.169, mrs_class_tail 0.398 -> gap closed -19% (3 runs), compute within the fixed budget -> does not meet

**mrs_classdiff_auc_guard2 (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.361, oracle 0.169, mrs_classdiff_auc_guard2 0.258 -> gap closed 54% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_classdiff_tail_guard2 (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.361, oracle 0.169, mrs_classdiff_tail_guard2 0.265 -> gap closed 50% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_class_auc_guard2 (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.361, oracle 0.169, mrs_class_auc_guard2 0.398 -> gap closed -19% (3 runs), compute within the fixed budget -> does not meet

**mrs_class_tail_guard2 (w1_log1p): NOT MET**

- neggrad_plus: w1_log1p fixed 0.361, oracle 0.169, mrs_class_tail_guard2 0.398 -> gap closed -19% (3 runs), compute within the fixed budget -> does not meet

