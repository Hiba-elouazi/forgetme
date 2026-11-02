# E5: stopping arms (proposal 7.5)

Conditions: e5_atypical (500 forget examples); seeds [0, 1, 2]. Primary distance: w1_log1p (decisions 0006, 0010). Mean [min, max] over all runs (condition x seed). Gap closed: share of the fixed-budget-to-oracle gap in the primary distance (decisions 0008, 0009). The oracle arm is an upper bound, unavailable in practice.

## finetune

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.355 [0.327, 0.369] | 0.945 [0.901, 1.018] | 0.954 [0.940, 0.962] | 0.996 [0.995, 0.997] | 5.8% [5.8%, 5.8%] | 450 [450, 450] | 0% [0%, 0%] |
| oracle | 0.341 [0.320, 0.358] | 0.919 [0.873, 1.003] | 0.946 [0.938, 0.960] | 0.992 [0.990, 0.995] | 9.3% [7.8%, 10.3%] | 717 [600, 800] | 100% [100%, 100%] |
| oracle_w1 | 0.342 [0.324, 0.358] | 0.917 [0.873, 1.003] | 0.945 [0.938, 0.960] | 0.992 [0.990, 0.995] | 8.8% [7.8%, 10.3%] | 683 [600, 800] | 80% [41%, 100%] |
| scrub_r | 0.347 [0.322, 0.369] | 0.931 [0.882, 1.018] | 0.942 [0.930, 0.960] | 0.993 [0.991, 0.996] | 12.1% [12.1%, 12.1%] | 633 [450, 900] | 48% [0%, 74%] |
| mrs_classdiff_auc | 0.346 [0.321, 0.367] | 0.924 [0.877, 1.014] | 0.947 [0.936, 0.962] | 0.994 [0.991, 0.997] | 15.6% [15.6%, 15.6%] | 900 [900, 900] | 57% [18%, 81%] |
| mrs_classdiff_tail | 0.346 [0.321, 0.367] | 0.924 [0.877, 1.014] | 0.947 [0.936, 0.962] | 0.994 [0.991, 0.997] | 15.6% [15.6%, 15.6%] | 900 [900, 900] | 57% [18%, 81%] |
| mrs_class_auc | 0.370 [0.342, 0.386] | 0.969 [0.923, 1.041] | 0.969 [0.956, 0.978] | 0.994 [0.990, 0.997] | 0.9% [0.9%, 0.9%] | 50 [50, 50] | -128% [-203%, -75%] |
| mrs_class_tail | 0.370 [0.342, 0.386] | 0.969 [0.923, 1.041] | 0.969 [0.956, 0.978] | 0.994 [0.990, 0.997] | 0.9% [0.9%, 0.9%] | 50 [50, 50] | -128% [-203%, -75%] |
| mrs_classdiff_auc_guard2 | 0.346 [0.321, 0.367] | 0.924 [0.877, 1.014] | 0.947 [0.936, 0.962] | 0.994 [0.991, 0.997] | 15.6% [15.6%, 15.6%] | 900 [900, 900] | 57% [18%, 81%] |
| mrs_classdiff_tail_guard2 | 0.346 [0.321, 0.367] | 0.924 [0.877, 1.014] | 0.947 [0.936, 0.962] | 0.994 [0.991, 0.997] | 15.6% [15.6%, 15.6%] | 900 [900, 900] | 57% [18%, 81%] |
| mrs_class_auc_guard2 | 0.370 [0.342, 0.386] | 0.969 [0.923, 1.041] | 0.969 [0.956, 0.978] | 0.994 [0.990, 0.997] | 0.9% [0.9%, 0.9%] | 50 [50, 50] | -128% [-203%, -75%] |
| mrs_class_tail_guard2 | 0.370 [0.342, 0.386] | 0.969 [0.923, 1.041] | 0.969 [0.956, 0.978] | 0.994 [0.990, 0.997] | 0.9% [0.9%, 0.9%] | 50 [50, 50] | -128% [-203%, -75%] |

MRS stop reasons: budget x6, overshoot x6

## neggrad_plus

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.098 [0.078, 0.126] | 0.404 [0.288, 0.506] | 0.739 [0.728, 0.750] | 0.984 [0.970, 0.992] | 7.8% [7.8%, 7.8%] | 300 [300, 300] | 0% [0%, 0%] |
| oracle | 0.084 [0.051, 0.124] | 0.226 [0.110, 0.288] | 0.757 [0.738, 0.782] | 0.986 [0.978, 0.992] | 6.9% [6.5%, 7.8%] | 267 [250, 300] | 100% [100%, 100%] |
| oracle_w1 | 0.091 [0.051, 0.124] | 0.208 [0.110, 0.281] | 0.772 [0.750, 0.784] | 0.985 [0.978, 0.989] | 6.5% [6.5%, 6.5%] | 250 [250, 250] | 100% [100%, 100%] |
| scrub_r | 0.307 [0.276, 0.337] | 0.840 [0.782, 0.957] | 0.908 [0.894, 0.928] | 0.993 [0.985, 0.998] | 15.9% [15.9%, 15.9%] | 100 [100, 100] | -5481% [-10509%, -453%] |
| mrs_classdiff_auc | 0.180 [0.097, 0.238] | 0.480 [0.235, 0.613] | 0.823 [0.784, 0.844] | 0.986 [0.983, 0.988] | 5.5% [4.5%, 7.6%] | 183 [150, 250] | -3380% [-6477%, -284%] |
| mrs_classdiff_tail | 0.180 [0.097, 0.238] | 0.480 [0.235, 0.613] | 0.823 [0.784, 0.844] | 0.986 [0.983, 0.988] | 5.5% [4.5%, 7.6%] | 183 [150, 250] | -3380% [-6477%, -284%] |
| mrs_class_auc | 0.341 [0.312, 0.360] | 0.914 [0.863, 0.987] | 0.939 [0.918, 0.950] | 0.994 [0.992, 0.996] | 1.5% [1.5%, 1.5%] | 50 [50, 50] | -7045% [-13548%, -542%] |
| mrs_class_tail | 0.341 [0.312, 0.360] | 0.914 [0.863, 0.987] | 0.939 [0.918, 0.950] | 0.994 [0.992, 0.996] | 1.5% [1.5%, 1.5%] | 50 [50, 50] | -7045% [-13548%, -542%] |
| mrs_classdiff_auc_guard2 | 0.118 [0.091, 0.135] | 0.540 [0.419, 0.695] | 0.729 [0.708, 0.750] | 0.980 [0.970, 0.990] | 9.6% [9.1%, 10.6%] | 317 [300, 350] | 0% [0%, 0%] |
| mrs_classdiff_tail_guard2 | 0.098 [0.078, 0.126] | 0.404 [0.288, 0.506] | 0.739 [0.728, 0.750] | 0.984 [0.970, 0.992] | 9.1% [9.1%, 9.1%] | 300 [300, 300] | 0% [0%, 0%] |
| mrs_class_auc_guard2 | 0.341 [0.312, 0.360] | 0.914 [0.863, 0.987] | 0.939 [0.918, 0.950] | 0.994 [0.992, 0.996] | 1.5% [1.5%, 1.5%] | 50 [50, 50] | -7045% [-13548%, -542%] |
| mrs_class_tail_guard2 | 0.341 [0.312, 0.360] | 0.914 [0.863, 0.987] | 0.939 [0.918, 0.950] | 0.994 [0.992, 0.996] | 1.5% [1.5%, 1.5%] | 50 [50, 50] | -7045% [-13548%, -542%] |

MRS stop reasons: guard: utility x6, overshoot x6

## scrub (max_epochs 1: no effective max-step at 1%, decision 0013; diverges at 5% and 10%, issue #24)

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.270 [0.236, 0.288] | 0.781 [0.713, 0.876] | 0.883 [0.862, 0.898] | 0.986 [0.980, 0.991] | 13.0% [13.0%, 13.0%] | 750 [750, 750] | 0% [0%, 0%] |
| oracle | 0.240 [0.224, 0.261] | 0.704 [0.692, 0.722] | 0.863 [0.850, 0.878] | 0.975 [0.954, 0.989] | 19.3% [9.5%, 25.1%] | 1117 [550, 1450] | 100% [100%, 100%] |
| oracle_w1 | 0.240 [0.225, 0.261] | 0.694 [0.672, 0.722] | 0.857 [0.850, 0.862] | 0.974 [0.954, 0.984] | 15.6% [9.5%, 23.3%] | 900 [550, 1350] | 97% [91%, 100%] |
| scrub_r | 0.315 [0.306, 0.332] | 0.872 [0.848, 0.902] | 0.926 [0.922, 0.928] | 0.985 [0.983, 0.988] | 27.4% [27.4%, 27.4%] | 200 [100, 350] | -255% [-558%, -42%] |
| mrs_classdiff_auc | 0.332 [0.323, 0.348] | 0.902 [0.874, 0.935] | 0.935 [0.920, 0.944] | 0.985 [0.980, 0.988] | 2.9% [1.1%, 6.6%] | 133 [50, 300] | -339% [-721%, -74%] |
| mrs_classdiff_tail | 0.332 [0.323, 0.348] | 0.902 [0.874, 0.935] | 0.935 [0.920, 0.944] | 0.985 [0.980, 0.988] | 2.9% [1.1%, 6.6%] | 133 [50, 300] | -339% [-721%, -74%] |
| mrs_class_auc | 0.349 [0.326, 0.374] | 0.934 [0.874, 1.029] | 0.953 [0.942, 0.974] | 0.987 [0.980, 0.993] | 1.1% [1.1%, 1.1%] | 50 [50, 50] | -374% [-721%, -177%] |
| mrs_class_tail | 0.349 [0.326, 0.374] | 0.934 [0.874, 1.029] | 0.953 [0.942, 0.974] | 0.987 [0.980, 0.993] | 1.1% [1.1%, 1.1%] | 50 [50, 50] | -374% [-721%, -177%] |
| mrs_classdiff_auc_guard2 | 0.254 [0.236, 0.278] | 0.729 [0.722, 0.742] | 0.875 [0.850, 0.894] | 0.974 [0.954, 0.991] | 21.7% [12.0%, 33.5%] | 999 [550, 1548] | 11% [-101%, 100%] |
| mrs_classdiff_tail_guard2 | 0.263 [0.236, 0.304] | 0.753 [0.722, 0.796] | 0.881 [0.850, 0.914] | 0.978 [0.954, 0.991] | 21.7% [12.0%, 33.5%] | 899 [550, 1548] | -20% [-101%, 100%] |
| mrs_class_auc_guard2 | 0.349 [0.326, 0.374] | 0.934 [0.874, 1.029] | 0.953 [0.942, 0.974] | 0.987 [0.980, 0.993] | 1.1% [1.1%, 1.1%] | 50 [50, 50] | -374% [-721%, -177%] |
| mrs_class_tail_guard2 | 0.349 [0.326, 0.374] | 0.934 [0.874, 1.029] | 0.953 [0.942, 0.974] | 0.987 [0.980, 0.993] | 1.1% [1.1%, 1.1%] | 50 [50, 50] | -374% [-721%, -177%] |

MRS stop reasons: guard: utility x10, overshoot x2

## Pre-registered success criterion (7.5)

Primary MRS variant (0007) under the primary distance (0010).

**mrs_classdiff_auc (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.355, oracle 0.341, mrs_classdiff_auc 0.346 -> gap closed 60.1% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.098, oracle 0.084, mrs_classdiff_auc 0.180 -> gap closed -579.7% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.270, oracle 0.240, mrs_classdiff_auc 0.332 -> gap closed -208.8% (3 runs), compute within the fixed budget -> does not meet

## Sensitivity (declared in 0012; never changes the verdict)

**mrs_classdiff_auc (w1): NOT MET**

- finetune: w1 fixed 0.945, oracle 0.917, mrs_classdiff_auc 0.924 -> gap closed 75.1% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1 fixed 0.404, oracle 0.208, mrs_classdiff_auc 0.480 -> gap closed -38.6% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1 fixed 0.781, oracle 0.694, mrs_classdiff_auc 0.902 -> gap closed -140.6% (3 runs), compute within the fixed budget -> does not meet

**mrs_classdiff_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.355, oracle 0.341, mrs_classdiff_tail 0.346 -> gap closed 60.1% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.098, oracle 0.084, mrs_classdiff_tail 0.180 -> gap closed -579.7% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.270, oracle 0.240, mrs_classdiff_tail 0.332 -> gap closed -208.8% (3 runs), compute within the fixed budget -> does not meet

**mrs_class_auc (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.355, oracle 0.341, mrs_class_auc 0.370 -> gap closed -105.5% (3 runs), compute within the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.098, oracle 0.084, mrs_class_auc 0.341 -> gap closed -1711.1% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.270, oracle 0.240, mrs_class_auc 0.349 -> gap closed -266.4% (3 runs), compute within the fixed budget -> does not meet

**mrs_class_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.355, oracle 0.341, mrs_class_tail 0.370 -> gap closed -105.5% (3 runs), compute within the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.098, oracle 0.084, mrs_class_tail 0.341 -> gap closed -1711.1% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.270, oracle 0.240, mrs_class_tail 0.349 -> gap closed -266.4% (3 runs), compute within the fixed budget -> does not meet

**mrs_classdiff_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.355, oracle 0.341, mrs_classdiff_auc_guard2 0.346 -> gap closed 60.1% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.098, oracle 0.084, mrs_classdiff_auc_guard2 0.118 -> gap closed -135.4% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.270, oracle 0.240, mrs_classdiff_auc_guard2 0.254 -> gap closed 52.2% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_classdiff_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.355, oracle 0.341, mrs_classdiff_tail_guard2 0.346 -> gap closed 60.1% (3 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.098, oracle 0.084, mrs_classdiff_tail_guard2 0.098 -> gap closed 0.0% (3 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.270, oracle 0.240, mrs_classdiff_tail_guard2 0.263 -> gap closed 23.9% (3 runs), compute ABOVE the fixed budget -> does not meet

**mrs_class_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.355, oracle 0.341, mrs_class_auc_guard2 0.370 -> gap closed -105.5% (3 runs), compute within the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.098, oracle 0.084, mrs_class_auc_guard2 0.341 -> gap closed -1711.1% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.270, oracle 0.240, mrs_class_auc_guard2 0.349 -> gap closed -266.4% (3 runs), compute within the fixed budget -> does not meet

**mrs_class_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.355, oracle 0.341, mrs_class_tail_guard2 0.370 -> gap closed -105.5% (3 runs), compute within the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.098, oracle 0.084, mrs_class_tail_guard2 0.341 -> gap closed -1711.1% (3 runs), compute within the fixed budget -> does not meet
- scrub: w1_log1p fixed 0.270, oracle 0.240, mrs_class_tail_guard2 0.349 -> gap closed -266.4% (3 runs), compute within the fixed budget -> does not meet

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
- **Re-scored at the freeze (28 Oct): primary distance W1 of log(1 + loss) (0010),
  primary variant mrs_classdiff_auc (0007), sensitivity analyses of 0012.** A replay of
  the stored trajectories; no rule changed. Verdict: NOT MET (fine-tune 60% with more
  compute, NegGrad+ -742%, SCRUB -209%; log1p shrinks the gap between fixed and oracle,
  so early stops weigh more). H7d holds under log1p W1 too: class-only is the worst arm
  for every method. With the 2-point guard, SCRUB with difficulty matching closes 52% of
  the gap but needs more compute than the fixed budget, and the drift guard fires in 2 of
  9 runs: loosening the utility guard moves the binding constraint, it does not remove
  it.
- **Re-decided under decision 0020 (1 Nov):** the utility guard now fires on a drop of
  *more than* 1 point, as written (it fired on exactly 1 point through float rounding).
  Re-run from the stored trajectories, which are unchanged: only NegGrad+ seed 1 moves
  (step 100 -> 150, still the utility guard, W1 log1p 0.276 -> 0.207, cost 3.0% -> 4.5%).
  NegGrad+ with difficulty matching: -742% -> -580% of the gap (raw W1 0.536 -> 0.480 in
  the H7d comparison above, still closer than class-only's 0.914). The verdict, the H7d
  counts and the guard counts above are unchanged.
