# E5: stopping arms (proposal 7.5)

Conditions: e5_atypical (500 forget examples); seeds [0, 1, 2]. Mean [min, max] over all runs (condition x seed). Gap closed: share of the fixed-budget-to-oracle W1 gap (decisions 0008, 0009). The oracle arm is an upper bound, unavailable in practice.

## finetune

| Arm | W1 to retrain | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.945 [0.901, 1.018] | 0.954 [0.940, 0.962] | 0.996 [0.995, 0.997] | 5.8% [5.8%, 5.8%] | 450 [450, 450] | 0% [0%, 0%] |
| oracle | 0.917 [0.873, 1.003] | 0.945 [0.938, 0.960] | 0.992 [0.990, 0.995] | 8.8% [7.8%, 10.3%] | 683 [600, 800] | 100% [100%, 100%] |
| scrub_r | 0.931 [0.882, 1.018] | 0.942 [0.930, 0.960] | 0.993 [0.991, 0.996] | 12.1% [12.1%, 12.1%] | 633 [450, 900] | 39% [0%, 79%] |
| mrs_class_auc | 0.969 [0.923, 1.041] | 0.969 [0.956, 0.978] | 0.994 [0.990, 0.997] | 0.9% [0.9%, 0.9%] | 50 [50, 50] | -101% [-146%, -64%] |
| mrs_classdiff_auc | 0.924 [0.877, 1.014] | 0.947 [0.936, 0.962] | 0.994 [0.991, 0.997] | 15.6% [15.6%, 15.6%] | 900 [900, 900] | 69% [31%, 97%] |
| mrs_class_tail | 0.969 [0.923, 1.041] | 0.969 [0.956, 0.978] | 0.994 [0.990, 0.997] | 0.9% [0.9%, 0.9%] | 50 [50, 50] | -101% [-146%, -64%] |
| mrs_classdiff_tail | 0.924 [0.877, 1.014] | 0.947 [0.936, 0.962] | 0.994 [0.991, 0.997] | 15.6% [15.6%, 15.6%] | 900 [900, 900] | 69% [31%, 97%] |

MRS stop reasons: budget x6, overshoot x6

## neggrad_plus

| Arm | W1 to retrain | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.404 [0.288, 0.506] | 0.739 [0.728, 0.750] | 0.984 [0.970, 0.992] | 7.8% [7.8%, 7.8%] | 300 [300, 300] | 0% [0%, 0%] |
| oracle | 0.208 [0.110, 0.281] | 0.772 [0.750, 0.784] | 0.985 [0.978, 0.989] | 6.5% [6.5%, 6.5%] | 250 [250, 250] | 100% [100%, 100%] |
| scrub_r | 0.840 [0.782, 0.957] | 0.908 [0.894, 0.928] | 0.993 [0.985, 0.998] | 15.9% [15.9%, 15.9%] | 100 [100, 100] | -498% [-1253%, -117%] |
| mrs_class_auc | 0.914 [0.863, 0.987] | 0.939 [0.918, 0.950] | 0.994 [0.992, 0.996] | 1.5% [1.5%, 1.5%] | 50 [50, 50] | -541% [-1309%, -144%] |
| mrs_classdiff_auc | 0.536 [0.235, 0.782] | 0.841 [0.784, 0.894] | 0.987 [0.985, 0.988] | 5.0% [3.0%, 7.6%] | 167 [100, 250] | -19% [-117%, 100%] |
| mrs_class_tail | 0.914 [0.863, 0.987] | 0.939 [0.918, 0.950] | 0.994 [0.992, 0.996] | 1.5% [1.5%, 1.5%] | 50 [50, 50] | -541% [-1309%, -144%] |
| mrs_classdiff_tail | 0.536 [0.235, 0.782] | 0.841 [0.784, 0.894] | 0.987 [0.985, 0.988] | 5.0% [3.0%, 7.6%] | 167 [100, 250] | -19% [-117%, 100%] |

MRS stop reasons: guard: utility x6, overshoot x6

## scrub (max_epochs 1: no effective max-step, decision 0013)

| Arm | W1 to retrain | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.781 [0.713, 0.876] | 0.883 [0.862, 0.898] | 0.986 [0.980, 0.991] | 13.0% [13.0%, 13.0%] | 750 [750, 750] | 0% [0%, 0%] |
| oracle | 0.694 [0.672, 0.722] | 0.857 [0.850, 0.862] | 0.974 [0.954, 0.984] | 15.6% [9.5%, 23.3%] | 900 [550, 1350] | 100% [100%, 100%] |
| scrub_r | 0.872 [0.848, 0.902] | 0.926 [0.922, 0.928] | 0.985 [0.983, 0.988] | 27.4% [27.4%, 27.4%] | 200 [100, 350] | -178% [-373%, -17%] |
| mrs_class_auc | 0.934 [0.874, 1.029] | 0.953 [0.942, 0.974] | 0.987 [0.980, 0.993] | 1.1% [1.1%, 1.1%] | 50 [50, 50] | -247% [-458%, -100%] |
| mrs_classdiff_auc | 0.902 [0.874, 0.935] | 0.935 [0.920, 0.944] | 0.985 [0.980, 0.988] | 2.9% [1.1%, 6.6%] | 133 [50, 300] | -227% [-458%, -38%] |
| mrs_class_tail | 0.934 [0.874, 1.029] | 0.953 [0.942, 0.974] | 0.987 [0.980, 0.993] | 1.1% [1.1%, 1.1%] | 50 [50, 50] | -247% [-458%, -100%] |
| mrs_classdiff_tail | 0.902 [0.874, 0.935] | 0.935 [0.920, 0.944] | 0.985 [0.980, 0.988] | 2.9% [1.1%, 6.6%] | 133 [50, 300] | -227% [-458%, -38%] |

MRS stop reasons: guard: utility x10, overshoot x2

## Pre-registered success criterion (7.5)

**mrs_classdiff_auc: NOT MET**

- finetune: W1 fixed 0.945, oracle 0.917, mrs_classdiff_auc 0.924 -> gap closed 75% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: W1 fixed 0.404, oracle 0.208, mrs_classdiff_auc 0.536 -> gap closed -67% (3 runs), compute within the fixed budget -> does not meet
- scrub: W1 fixed 0.781, oracle 0.694, mrs_classdiff_auc 0.902 -> gap closed -141% (3 runs), compute within the fixed budget -> does not meet

**mrs_classdiff_tail: NOT MET**

- finetune: W1 fixed 0.945, oracle 0.917, mrs_classdiff_tail 0.924 -> gap closed 75% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: W1 fixed 0.404, oracle 0.208, mrs_classdiff_tail 0.536 -> gap closed -67% (3 runs), compute within the fixed budget -> does not meet
- scrub: W1 fixed 0.781, oracle 0.694, mrs_classdiff_tail 0.902 -> gap closed -141% (3 runs), compute within the fixed budget -> does not meet

## Reading (28 Oct)

- **Criterion (7.5): NOT MET** on atypical 1%, for every MRS variant, as on random 1%
  (`e5_random.md`). Rules were frozen before this run (0008 + 0009, unchanged).
- **H7d (why difficulty matters): supported.** Class-only matching stops at the first
  check in 9/9 runs (overshoot: atypical forget examples look worse than class-matched,
  mostly easy never-seen references at once) and is the worst arm for every method.
  Class x difficulty matching is closer to retraining than class-only on 7/9 runs and
  ties on the other 2 (SCRUB seeds) (NegGrad+: 0.536 vs 0.914; fine-tune 0.924 vs 0.969).
  (Corrected 28 Oct: the first version said "8/9 runs and ties on 2/3", which cannot both
  hold; the counts were 7 + 2 before and after decision 0013.)
- **The utility guard binds where the fixed budget damages utility**: it stops all six
  NegGrad+ and SCRUB difficulty-matched runs. The fixed NegGrad+ budget itself lowers the
  retained probe by up to 2.5 points (0.970 on one seed), which MRS's 1-point guard does
  not allow, so W1 comparisons against "fixed" should be read with the probe column.
- AUC and tail statistics give identical stops here, so decision 0007 does not change
  this result.
- Fine-tune with difficulty matching never reaches the band and runs to the cap: 75% of
  the gap closed, at 2.7x the fixed budget's compute.
- **Rebuilt with SCRUB v2 (decision 0013)**: SCRUB's max pass fixed, budget 774 steps
  (the fixed arm ends at the last check before it, step 750, per 0008), delta_M
  re-measured 0.0445 (was 0.0476). Fine-tune and NegGrad+ arms are unchanged. SCRUB:
  fixed W1 0.781 (was 0.792), oracle 0.694 (0.727), MRS with difficulty matching 0.902
  (0.895): gap closed -141% (was -157%); stop reasons unchanged. Every conclusion above
  holds.
