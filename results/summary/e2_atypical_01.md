# E5: stopping arms (proposal 7.5)

Conditions: e2_atypical_01 (500 forget examples); seeds [0, 1, 2]. Primary distance: w1_log1p (decisions 0006, 0010). Mean [min, max] over all runs (condition x seed). Gap closed: share of the fixed-budget-to-oracle gap in the primary distance (decisions 0008, 0009). The oracle arm is an upper bound, unavailable in practice.

## finetune

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.378 [0.365, 0.388] | 1.024 [0.978, 1.091] | 0.953 [0.950, 0.954] | 0.995 [0.990, 0.998] | 5.8% [5.8%, 5.8%] | 450 [450, 450] | 0% [0%, 0%] |
| oracle | 0.355 [0.340, 0.368] | 0.978 [0.912, 1.039] | 0.927 [0.920, 0.942] | 0.993 [0.988, 0.997] | 10.1% [9.1%, 11.6%] | 783 [700, 900] | 100% [100%, 100%] |
| oracle_w1 | 0.355 [0.340, 0.368] | 0.978 [0.912, 1.039] | 0.927 [0.920, 0.942] | 0.993 [0.988, 0.997] | 10.1% [9.1%, 11.6%] | 783 [700, 900] | 100% [100%, 100%] |
| scrub_r | 0.360 [0.341, 0.371] | 0.991 [0.926, 1.064] | 0.931 [0.922, 0.942] | 0.995 [0.993, 0.997] | 12.1% [12.1%, 12.1%] | 800 [700, 900] | 83% [50%, 100%] |
| mrs_classdiff_auc | 0.369 [0.354, 0.382] | 1.006 [0.950, 1.064] | 0.939 [0.930, 0.958] | 0.996 [0.992, 1.000] | 12.4% [6.1%, 15.6%] | 683 [250, 900] | 25% [-22%, 50%] |
| mrs_classdiff_tail | 0.369 [0.354, 0.382] | 1.006 [0.950, 1.064] | 0.939 [0.930, 0.958] | 0.996 [0.992, 1.000] | 12.4% [6.1%, 15.6%] | 683 [250, 900] | 25% [-22%, 50%] |
| mrs_class_auc | 0.394 [0.383, 0.402] | 1.055 [1.009, 1.117] | 0.962 [0.958, 0.970] | 0.994 [0.992, 0.997] | 0.9% [0.9%, 0.9%] | 50 [50, 50] | -97% [-191%, -29%] |
| mrs_class_tail | 0.394 [0.383, 0.402] | 1.055 [1.009, 1.117] | 0.962 [0.958, 0.970] | 0.994 [0.992, 0.997] | 0.9% [0.9%, 0.9%] | 50 [50, 50] | -97% [-191%, -29%] |
| mrs_classdiff_auc_guard2 | 0.365 [0.340, 0.382] | 0.994 [0.912, 1.064] | 0.936 [0.920, 0.958] | 0.994 [0.988, 1.000] | 15.6% [15.6%, 15.6%] | 900 [900, 900] | 43% [-22%, 100%] |
| mrs_classdiff_tail_guard2 | 0.365 [0.340, 0.382] | 0.994 [0.912, 1.064] | 0.936 [0.920, 0.958] | 0.994 [0.988, 1.000] | 15.6% [15.6%, 15.6%] | 900 [900, 900] | 43% [-22%, 100%] |
| mrs_class_auc_guard2 | 0.394 [0.383, 0.402] | 1.055 [1.009, 1.117] | 0.962 [0.958, 0.970] | 0.994 [0.992, 0.997] | 0.9% [0.9%, 0.9%] | 50 [50, 50] | -97% [-191%, -29%] |
| mrs_class_tail_guard2 | 0.394 [0.383, 0.402] | 1.055 [1.009, 1.117] | 0.962 [0.958, 0.970] | 0.994 [0.992, 0.997] | 0.9% [0.9%, 0.9%] | 50 [50, 50] | -97% [-191%, -29%] |

MRS stop reasons: budget x4, guard: utility x2, overshoot x6

## neggrad_plus

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.101 [0.089, 0.118] | 0.398 [0.323, 0.481] | 0.740 [0.730, 0.748] | 0.983 [0.979, 0.987] | 7.8% [7.8%, 7.8%] | 300 [300, 300] | – |
| oracle | 0.101 [0.089, 0.118] | 0.398 [0.323, 0.481] | 0.740 [0.730, 0.748] | 0.983 [0.979, 0.987] | 7.8% [7.8%, 7.8%] | 300 [300, 300] | – |
| oracle_w1 | 0.114 [0.090, 0.136] | 0.295 [0.227, 0.383] | 0.767 [0.754, 0.788] | 0.986 [0.978, 0.997] | 6.5% [6.5%, 6.5%] | 250 [250, 250] | – |
| scrub_r | 0.330 [0.315, 0.351] | 0.910 [0.871, 0.943] | 0.907 [0.892, 0.928] | 0.992 [0.991, 0.992] | 15.9% [15.9%, 15.9%] | 83 [50, 100] | – |
| mrs_classdiff_auc | 0.143 [0.090, 0.171] | 0.379 [0.227, 0.469] | 0.784 [0.754, 0.808] | 0.982 [0.978, 0.985] | 6.6% [6.0%, 7.6%] | 217 [200, 250] | – |
| mrs_classdiff_tail | 0.171 [0.090, 0.253] | 0.458 [0.227, 0.707] | 0.807 [0.754, 0.858] | 0.984 [0.978, 0.989] | 6.6% [6.0%, 7.6%] | 200 [150, 250] | – |
| mrs_class_auc | 0.363 [0.351, 0.378] | 0.993 [0.943, 1.048] | 0.936 [0.928, 0.942] | 0.993 [0.991, 0.996] | 1.5% [1.5%, 1.5%] | 50 [50, 50] | – |
| mrs_class_tail | 0.363 [0.351, 0.378] | 0.993 [0.943, 1.048] | 0.936 [0.928, 0.942] | 0.993 [0.991, 0.996] | 1.5% [1.5%, 1.5%] | 50 [50, 50] | – |
| mrs_classdiff_auc_guard2 | 0.104 [0.089, 0.118] | 0.488 [0.392, 0.593] | 0.723 [0.692, 0.748] | 0.978 [0.973, 0.982] | 9.6% [9.1%, 10.6%] | 317 [300, 350] | – |
| mrs_classdiff_tail_guard2 | 0.108 [0.090, 0.136] | 0.311 [0.227, 0.383] | 0.761 [0.742, 0.788] | 0.987 [0.978, 0.997] | 8.6% [7.6%, 9.1%] | 267 [250, 300] | – |
| mrs_class_auc_guard2 | 0.363 [0.351, 0.378] | 0.993 [0.943, 1.048] | 0.936 [0.928, 0.942] | 0.993 [0.991, 0.996] | 1.5% [1.5%, 1.5%] | 50 [50, 50] | – |
| mrs_class_tail_guard2 | 0.363 [0.351, 0.378] | 0.993 [0.943, 1.048] | 0.936 [0.928, 0.942] | 0.993 [0.991, 0.996] | 1.5% [1.5%, 1.5%] | 50 [50, 50] | – |

MRS stop reasons: guard: utility x6, overshoot x6

## scrub (max_epochs 1: no effective max-step at 1%, decision 0013; diverges at 5% and 10%, issue #24)

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.306 [0.302, 0.312] | 0.893 [0.862, 0.950] | 0.897 [0.890, 0.904] | 0.987 [0.985, 0.991] | 13.0% [13.0%, 13.0%] | 750 [750, 750] | 0% [0%, 0%] |
| oracle | 0.258 [0.246, 0.269] | 0.787 [0.736, 0.846] | 0.849 [0.840, 0.862] | 0.988 [0.987, 0.990] | 25.9% [24.2%, 26.8%] | 1499 [1400, 1548] | 100% [100%, 100%] |
| oracle_w1 | 0.258 [0.246, 0.269] | 0.787 [0.736, 0.846] | 0.849 [0.840, 0.862] | 0.988 [0.987, 0.990] | 25.9% [24.2%, 26.8%] | 1499 [1400, 1548] | 100% [100%, 100%] |
| scrub_r | 0.347 [0.337, 0.355] | 0.977 [0.934, 1.041] | 0.924 [0.922, 0.926] | 0.990 [0.986, 0.995] | 27.4% [27.4%, 27.4%] | 150 [100, 200] | -91% [-127%, -63%] |
| mrs_classdiff_auc | 0.352 [0.333, 0.367] | 0.977 [0.916, 1.041] | 0.927 [0.914, 0.938] | 0.981 [0.974, 0.989] | 1.5% [1.1%, 2.2%] | 67 [50, 100] | -106% [-175%, -55%] |
| mrs_classdiff_tail | 0.352 [0.333, 0.367] | 0.977 [0.916, 1.041] | 0.927 [0.914, 0.938] | 0.981 [0.974, 0.989] | 1.5% [1.1%, 2.2%] | 67 [50, 100] | -106% [-175%, -55%] |
| mrs_class_auc | 0.358 [0.333, 0.373] | 0.988 [0.916, 1.075] | 0.931 [0.914, 0.942] | 0.984 [0.974, 0.989] | 1.1% [1.1%, 1.1%] | 50 [50, 50] | -117% [-175%, -55%] |
| mrs_class_tail | 0.358 [0.333, 0.373] | 0.988 [0.916, 1.075] | 0.931 [0.914, 0.942] | 0.984 [0.974, 0.989] | 1.1% [1.1%, 1.1%] | 50 [50, 50] | -117% [-175%, -55%] |
| mrs_classdiff_auc_guard2 | 0.345 [0.333, 0.362] | 0.959 [0.916, 0.996] | 0.921 [0.912, 0.938] | 0.983 [0.974, 0.989] | 5.1% [1.1%, 9.8%] | 200 [50, 400] | -90% [-161%, -54%] |
| mrs_classdiff_tail_guard2 | 0.324 [0.310, 0.333] | 0.927 [0.915, 0.950] | 0.901 [0.886, 0.914] | 0.975 [0.974, 0.978] | 5.1% [1.1%, 9.8%] | 233 [50, 450] | -40% [-67%, 2%] |
| mrs_class_auc_guard2 | 0.358 [0.333, 0.373] | 0.988 [0.916, 1.075] | 0.931 [0.914, 0.942] | 0.984 [0.974, 0.989] | 1.1% [1.1%, 1.1%] | 50 [50, 50] | -117% [-175%, -55%] |
| mrs_class_tail_guard2 | 0.358 [0.333, 0.373] | 0.988 [0.916, 1.075] | 0.931 [0.914, 0.942] | 0.984 [0.974, 0.989] | 1.1% [1.1%, 1.1%] | 50 [50, 50] | -117% [-175%, -55%] |

MRS stop reasons: guard: utility x10, overshoot x2

## Pre-registered success criterion (7.5)

Primary MRS variant (0007) under the primary distance (0010).

**mrs_classdiff_auc (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.378, oracle 0.355, mrs_classdiff_auc 0.369 -> gap closed 36.5% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.101, oracle 0.101, mrs_classdiff_auc 0.143 -> gap closed nan% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.306, oracle 0.258, mrs_classdiff_auc 0.352 -> gap closed -96.2% (3 runs), compute within the fixed budget -> does not meet

## Sensitivity (declared in 0012; never changes the verdict)

**mrs_classdiff_auc (w1): NOT MET**

- finetune: w1 fixed 1.024, oracle 0.978, mrs_classdiff_auc 1.006 -> gap closed 39.0% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1 fixed 0.398, oracle 0.295, mrs_classdiff_auc 0.379 -> gap closed 18.9% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1 fixed 0.893, oracle 0.787, mrs_classdiff_auc 0.977 -> gap closed -78.4% (3 runs), compute within the fixed budget -> does not meet

**mrs_classdiff_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.378, oracle 0.355, mrs_classdiff_tail 0.369 -> gap closed 36.5% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.101, oracle 0.101, mrs_classdiff_tail 0.171 -> gap closed nan% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.306, oracle 0.258, mrs_classdiff_tail 0.352 -> gap closed -96.2% (3 runs), compute within the fixed budget -> does not meet

**mrs_class_auc (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.378, oracle 0.355, mrs_class_auc 0.394 -> gap closed -72.2% (3 runs), compute within the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.101, oracle 0.101, mrs_class_auc 0.363 -> gap closed nan% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.306, oracle 0.258, mrs_class_auc 0.358 -> gap closed -108.2% (3 runs), compute within the fixed budget -> does not meet

**mrs_class_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.378, oracle 0.355, mrs_class_tail 0.394 -> gap closed -72.2% (3 runs), compute within the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.101, oracle 0.101, mrs_class_tail 0.363 -> gap closed nan% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.306, oracle 0.258, mrs_class_tail 0.358 -> gap closed -108.2% (3 runs), compute within the fixed budget -> does not meet

**mrs_classdiff_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.378, oracle 0.355, mrs_classdiff_auc_guard2 0.365 -> gap closed 56.1% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.101, oracle 0.101, mrs_classdiff_auc_guard2 0.104 -> gap closed nan% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.306, oracle 0.258, mrs_classdiff_auc_guard2 0.345 -> gap closed -81.2% (3 runs), compute within the fixed budget -> does not meet

**mrs_classdiff_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.378, oracle 0.355, mrs_classdiff_tail_guard2 0.365 -> gap closed 56.1% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.101, oracle 0.101, mrs_classdiff_tail_guard2 0.108 -> gap closed nan% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.306, oracle 0.258, mrs_classdiff_tail_guard2 0.324 -> gap closed -37.6% (3 runs), compute within the fixed budget -> does not meet

**mrs_class_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.378, oracle 0.355, mrs_class_auc_guard2 0.394 -> gap closed -72.2% (3 runs), compute within the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.101, oracle 0.101, mrs_class_auc_guard2 0.363 -> gap closed nan% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.306, oracle 0.258, mrs_class_auc_guard2 0.358 -> gap closed -108.2% (3 runs), compute within the fixed budget -> does not meet

**mrs_class_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.378, oracle 0.355, mrs_class_tail_guard2 0.394 -> gap closed -72.2% (3 runs), compute within the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.101, oracle 0.101, mrs_class_tail_guard2 0.363 -> gap closed nan% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.306, oracle 0.258, mrs_class_tail_guard2 0.358 -> gap closed -108.2% (3 runs), compute within the fixed budget -> does not meet

