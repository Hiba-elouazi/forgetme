# E5: stopping arms (proposal 7.5)

Conditions: e2_atypical_01 (500 forget examples), e2_atypical_05 (2500 forget examples), e2_atypical_10 (5000 forget examples), e2_random_05 (2500 forget examples), e2_random_10 (5000 forget examples); seeds [0, 1, 2]. Primary distance: w1_log1p (decisions 0006, 0010). Mean [min, max] over all runs (condition x seed). Gap closed: share of the fixed-budget-to-oracle gap in the primary distance (decisions 0008, 0009). The oracle arm is an upper bound, unavailable in practice.

## finetune

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.259 [0.082, 0.398] | 0.691 [0.196, 1.099] | 0.967 [0.943, 0.993] | 0.996 [0.990, 0.999] | 6.1% [5.8%, 6.4%] | 450 [450, 450] | 0% [0%, 0%] |
| oracle | 0.247 [0.075, 0.397] | 0.669 [0.179, 1.102] | 0.955 [0.920, 0.989] | 0.994 [0.983, 0.999] | 9.6% [5.0%, 12.1%] | 700 [350, 900] | 100% [100%, 100%] |
| oracle_w1 | 0.247 [0.075, 0.399] | 0.669 [0.179, 1.099] | 0.956 [0.920, 0.989] | 0.994 [0.983, 1.000] | 9.6% [5.0%, 12.1%] | 700 [350, 900] | 82% [-164%, 100%] |
| scrub_r | 0.249 [0.075, 0.398] | 0.672 [0.179, 1.099] | 0.956 [0.922, 0.988] | 0.993 [0.983, 0.999] | 14.5% [12.1%, 16.3%] | 700 [400, 900] | 80% [0%, 100%] |
| mrs_classdiff_auc | 0.254 [0.078, 0.402] | 0.682 [0.191, 1.109] | 0.962 [0.930, 0.992] | 0.995 [0.984, 1.000] | 15.3% [1.9%, 20.1%] | 750 [100, 900] | -4% [-613%, 91%] |
| mrs_classdiff_tail | 0.255 [0.079, 0.402] | 0.684 [0.191, 1.109] | 0.963 [0.930, 0.994] | 0.995 [0.984, 1.000] | 15.3% [1.9%, 20.1%] | 747 [50, 900] | -12% [-613%, 91%] |
| mrs_class_auc | 0.270 [0.078, 0.429] | 0.711 [0.191, 1.155] | 0.976 [0.958, 0.992] | 0.995 [0.984, 1.000] | 5.9% [0.9%, 20.1%] | 283 [50, 900] | -361% [-4588%, 76%] |
| mrs_class_tail | 0.271 [0.079, 0.429] | 0.712 [0.191, 1.155] | 0.977 [0.958, 0.994] | 0.995 [0.984, 1.000] | 5.9% [0.9%, 20.1%] | 280 [50, 900] | -369% [-4588%, 76%] |
| mrs_classdiff_auc_guard2 | 0.254 [0.079, 0.402] | 0.680 [0.191, 1.109] | 0.962 [0.920, 0.992] | 0.996 [0.988, 1.000] | 18.2% [15.6%, 20.1%] | 900 [900, 900] | -2% [-613%, 100%] |
| mrs_classdiff_tail_guard2 | 0.254 [0.079, 0.402] | 0.680 [0.191, 1.109] | 0.962 [0.920, 0.992] | 0.996 [0.988, 1.000] | 18.2% [15.6%, 20.1%] | 900 [900, 900] | -2% [-613%, 100%] |
| mrs_class_auc_guard2 | 0.271 [0.079, 0.429] | 0.711 [0.191, 1.155] | 0.977 [0.958, 0.992] | 0.996 [0.992, 1.000] | 8.1% [0.9%, 20.1%] | 390 [50, 900] | -363% [-4588%, 76%] |
| mrs_class_tail_guard2 | 0.271 [0.079, 0.429] | 0.711 [0.191, 1.155] | 0.977 [0.958, 0.992] | 0.996 [0.992, 1.000] | 8.1% [0.9%, 20.1%] | 390 [50, 900] | -363% [-4588%, 76%] |

MRS stop reasons: budget x32, guard: utility x10, overshoot x18

## neggrad_plus

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.192 [0.078, 0.373] | 0.545 [0.190, 1.051] | 0.915 [0.730, 0.992] | 0.991 [0.979, 0.995] | 8.2% [7.8%, 8.5%] | 300 [300, 300] | 0% [0%, 0%] |
| oracle | 0.165 [0.068, 0.332] | 0.481 [0.165, 0.961] | 0.892 [0.730, 0.989] | 0.990 [0.979, 0.997] | 14.2% [7.8%, 17.1%] | 517 [300, 600] | 100% [100%, 100%] |
| oracle_w1 | 0.168 [0.068, 0.335] | 0.459 [0.165, 0.946] | 0.897 [0.754, 0.989] | 0.990 [0.978, 0.997] | 13.7% [6.5%, 17.1%] | 500 [250, 600] | 99% [94%, 100%] |
| scrub_r | 0.235 [0.068, 0.373] | 0.640 [0.165, 1.051] | 0.945 [0.892, 0.987] | 0.994 [0.990, 0.997] | 17.9% [15.9%, 19.5%] | 367 [50, 600] | 47% [-4%, 100%] |
| mrs_classdiff_auc | 0.177 [0.072, 0.332] | 0.487 [0.175, 0.961] | 0.903 [0.754, 0.989] | 0.990 [0.978, 0.997] | 16.4% [3.7%, 22.0%] | 473 [100, 600] | 78% [-47%, 100%] |
| mrs_classdiff_tail | 0.186 [0.072, 0.332] | 0.508 [0.175, 0.961] | 0.910 [0.754, 0.989] | 0.992 [0.978, 0.997] | 16.4% [3.7%, 22.0%] | 460 [100, 600] | 73% [-47%, 100%] |
| mrs_class_auc | 0.258 [0.072, 0.422] | 0.687 [0.175, 1.144] | 0.966 [0.928, 0.989] | 0.994 [0.983, 0.999] | 8.1% [1.5%, 22.0%] | 237 [50, 600] | -4% [-122%, 100%] |
| mrs_class_tail | 0.258 [0.072, 0.422] | 0.687 [0.175, 1.144] | 0.966 [0.928, 0.989] | 0.994 [0.983, 0.999] | 8.1% [1.5%, 22.0%] | 237 [50, 600] | -4% [-122%, 100%] |
| mrs_classdiff_auc_guard2 | 0.168 [0.072, 0.332] | 0.504 [0.175, 0.961] | 0.889 [0.692, 0.989] | 0.990 [0.973, 0.997] | 18.6% [9.1%, 22.0%] | 543 [300, 600] | 91% [60%, 100%] |
| mrs_classdiff_tail_guard2 | 0.168 [0.072, 0.332] | 0.469 [0.175, 0.961] | 0.897 [0.742, 0.989] | 0.992 [0.978, 0.997] | 18.4% [7.6%, 22.0%] | 533 [250, 600] | 91% [60%, 100%] |
| mrs_class_auc_guard2 | 0.258 [0.072, 0.422] | 0.687 [0.175, 1.144] | 0.966 [0.928, 0.989] | 0.995 [0.991, 0.999] | 9.3% [1.5%, 22.0%] | 270 [50, 600] | 7% [-122%, 100%] |
| mrs_class_tail_guard2 | 0.258 [0.072, 0.422] | 0.687 [0.175, 1.144] | 0.966 [0.928, 0.989] | 0.995 [0.991, 0.999] | 9.3% [1.5%, 22.0%] | 270 [50, 600] | 7% [-122%, 100%] |

MRS stop reasons: budget x26, guard: utility x16, overshoot x18

## scrub (max_epochs 1: no effective max-step at 1%, decision 0013; diverges at 5% and 10%, issue #24)

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.306 [0.302, 0.312] (12 of 15 diverged) | 0.893 [0.862, 0.950] (12 of 15 diverged) | 0.897 [0.890, 0.904] (12 of 15 diverged) | 0.987 [0.985, 0.991] (12 of 15 diverged) | 13.0% [13.0%, 13.0%] (12 of 15 diverged) | 750 [750, 750] (12 of 15 diverged) | 0% [0%, 0%] (12 of 15 diverged) |
| oracle | 0.258 [0.246, 0.269] (12 of 15 diverged) | 0.787 [0.736, 0.846] (12 of 15 diverged) | 0.849 [0.840, 0.862] (12 of 15 diverged) | 0.988 [0.987, 0.990] (12 of 15 diverged) | 25.9% [24.2%, 26.8%] (12 of 15 diverged) | 1499 [1400, 1548] (12 of 15 diverged) | 100% [100%, 100%] (12 of 15 diverged) |
| oracle_w1 | 0.258 [0.246, 0.269] (12 of 15 diverged) | 0.787 [0.736, 0.846] (12 of 15 diverged) | 0.849 [0.840, 0.862] (12 of 15 diverged) | 0.988 [0.987, 0.990] (12 of 15 diverged) | 25.9% [24.2%, 26.8%] (12 of 15 diverged) | 1499 [1400, 1548] (12 of 15 diverged) | 100% [100%, 100%] (12 of 15 diverged) |
| scrub_r | 0.347 [0.337, 0.355] (12 of 15 diverged) | 0.977 [0.934, 1.041] (12 of 15 diverged) | 0.924 [0.922, 0.926] (12 of 15 diverged) | 0.990 [0.986, 0.995] (12 of 15 diverged) | 27.4% [27.4%, 27.4%] (12 of 15 diverged) | 150 [100, 200] (12 of 15 diverged) | -91% [-127%, -63%] (12 of 15 diverged) |
| mrs_classdiff_auc | 0.352 [0.333, 0.367] (12 of 15 diverged) | 0.977 [0.916, 1.041] (12 of 15 diverged) | 0.927 [0.914, 0.938] (12 of 15 diverged) | 0.981 [0.974, 0.989] (12 of 15 diverged) | 1.5% [1.1%, 2.2%] (12 of 15 diverged) | 67 [50, 100] (12 of 15 diverged) | -106% [-175%, -55%] (12 of 15 diverged) |
| mrs_classdiff_tail | 0.352 [0.333, 0.367] (12 of 15 diverged) | 0.977 [0.916, 1.041] (12 of 15 diverged) | 0.927 [0.914, 0.938] (12 of 15 diverged) | 0.981 [0.974, 0.989] (12 of 15 diverged) | 1.5% [1.1%, 2.2%] (12 of 15 diverged) | 67 [50, 100] (12 of 15 diverged) | -106% [-175%, -55%] (12 of 15 diverged) |
| mrs_class_auc | 0.358 [0.333, 0.373] (12 of 15 diverged) | 0.988 [0.916, 1.075] (12 of 15 diverged) | 0.931 [0.914, 0.942] (12 of 15 diverged) | 0.984 [0.974, 0.989] (12 of 15 diverged) | 1.1% [1.1%, 1.1%] (12 of 15 diverged) | 50 [50, 50] (12 of 15 diverged) | -117% [-175%, -55%] (12 of 15 diverged) |
| mrs_class_tail | 0.358 [0.333, 0.373] (12 of 15 diverged) | 0.988 [0.916, 1.075] (12 of 15 diverged) | 0.931 [0.914, 0.942] (12 of 15 diverged) | 0.984 [0.974, 0.989] (12 of 15 diverged) | 1.1% [1.1%, 1.1%] (12 of 15 diverged) | 50 [50, 50] (12 of 15 diverged) | -117% [-175%, -55%] (12 of 15 diverged) |
| mrs_classdiff_auc_guard2 | 0.345 [0.333, 0.362] (12 of 15 diverged) | 0.959 [0.916, 0.996] (12 of 15 diverged) | 0.921 [0.912, 0.938] (12 of 15 diverged) | 0.983 [0.974, 0.989] (12 of 15 diverged) | 5.1% [1.1%, 9.8%] (12 of 15 diverged) | 200 [50, 400] (12 of 15 diverged) | -90% [-161%, -54%] (12 of 15 diverged) |
| mrs_classdiff_tail_guard2 | 0.324 [0.310, 0.333] (12 of 15 diverged) | 0.927 [0.915, 0.950] (12 of 15 diverged) | 0.901 [0.886, 0.914] (12 of 15 diverged) | 0.975 [0.974, 0.978] (12 of 15 diverged) | 5.1% [1.1%, 9.8%] (12 of 15 diverged) | 233 [50, 450] (12 of 15 diverged) | -40% [-67%, 2%] (12 of 15 diverged) |
| mrs_class_auc_guard2 | 0.358 [0.333, 0.373] (12 of 15 diverged) | 0.988 [0.916, 1.075] (12 of 15 diverged) | 0.931 [0.914, 0.942] (12 of 15 diverged) | 0.984 [0.974, 0.989] (12 of 15 diverged) | 1.1% [1.1%, 1.1%] (12 of 15 diverged) | 50 [50, 50] (12 of 15 diverged) | -117% [-175%, -55%] (12 of 15 diverged) |
| mrs_class_tail_guard2 | 0.358 [0.333, 0.373] (12 of 15 diverged) | 0.988 [0.916, 1.075] (12 of 15 diverged) | 0.931 [0.914, 0.942] (12 of 15 diverged) | 0.984 [0.974, 0.989] (12 of 15 diverged) | 1.1% [1.1%, 1.1%] (12 of 15 diverged) | 50 [50, 50] (12 of 15 diverged) | -117% [-175%, -55%] (12 of 15 diverged) |

MRS stop reasons: guard: utility x58, overshoot x2

## Pre-registered success criterion (7.5)

Primary MRS variant (0007) under the primary distance (0010).

**mrs_classdiff_auc (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.259, oracle 0.247, mrs_classdiff_auc 0.254 -> gap closed 39.9% (15 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.192, oracle 0.165, mrs_classdiff_auc 0.177 -> gap closed 55.8% (15 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.306, oracle 0.258, mrs_classdiff_auc 0.352 -> gap closed -96.2% (15 runs; 12 of 15 runs diverged, means over the others), compute within the fixed budget -> does not meet

## Sensitivity (declared in 0012; never changes the verdict)

**mrs_classdiff_auc (w1): NOT MET**

- finetune: w1 fixed 0.691, oracle 0.669, mrs_classdiff_auc 0.682 -> gap closed 39.1% (15 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1 fixed 0.545, oracle 0.459, mrs_classdiff_auc 0.487 -> gap closed 68.0% (15 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1 fixed 0.893, oracle 0.787, mrs_classdiff_auc 0.977 -> gap closed -78.4% (15 runs; 12 of 15 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_classdiff_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.259, oracle 0.247, mrs_classdiff_tail 0.255 -> gap closed 34.0% (15 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.192, oracle 0.165, mrs_classdiff_tail 0.186 -> gap closed 24.2% (15 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.306, oracle 0.258, mrs_classdiff_tail 0.352 -> gap closed -96.2% (15 runs; 12 of 15 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_auc (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.259, oracle 0.247, mrs_class_auc 0.270 -> gap closed -95.5% (15 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.192, oracle 0.165, mrs_class_auc 0.258 -> gap closed -246.1% (15 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.306, oracle 0.258, mrs_class_auc 0.358 -> gap closed -108.2% (15 runs; 12 of 15 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.259, oracle 0.247, mrs_class_tail 0.271 -> gap closed -101.4% (15 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.192, oracle 0.165, mrs_class_tail 0.258 -> gap closed -246.1% (15 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.306, oracle 0.258, mrs_class_tail 0.358 -> gap closed -108.2% (15 runs; 12 of 15 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_classdiff_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.259, oracle 0.247, mrs_classdiff_auc_guard2 0.254 -> gap closed 46.0% (15 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.192, oracle 0.165, mrs_classdiff_auc_guard2 0.168 -> gap closed 91.7% (15 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.306, oracle 0.258, mrs_classdiff_auc_guard2 0.345 -> gap closed -81.2% (15 runs; 12 of 15 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_classdiff_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.259, oracle 0.247, mrs_classdiff_tail_guard2 0.254 -> gap closed 46.0% (15 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.192, oracle 0.165, mrs_classdiff_tail_guard2 0.168 -> gap closed 89.1% (15 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.306, oracle 0.258, mrs_classdiff_tail_guard2 0.324 -> gap closed -37.6% (15 runs; 12 of 15 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.259, oracle 0.247, mrs_class_auc_guard2 0.271 -> gap closed -97.0% (15 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.192, oracle 0.165, mrs_class_auc_guard2 0.258 -> gap closed -244.9% (15 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.306, oracle 0.258, mrs_class_auc_guard2 0.358 -> gap closed -108.2% (15 runs; 12 of 15 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.259, oracle 0.247, mrs_class_tail_guard2 0.271 -> gap closed -97.0% (15 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.192, oracle 0.165, mrs_class_tail_guard2 0.258 -> gap closed -244.9% (15 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.306, oracle 0.258, mrs_class_tail_guard2 0.358 -> gap closed -108.2% (15 runs; 12 of 15 runs diverged, means over the others), compute within the fixed budget -> does not meet

