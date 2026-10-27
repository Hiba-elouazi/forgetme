# E5 on atypical 1% (decisions 0008 + 0009, rules frozen): stopping arms, proposal 7.5

Condition: e5_atypical, 500 forget examples, seeds [0, 1, 2]. Mean [min, max] over seeds. Gap closed: share of the fixed-budget-to-oracle W1 gap (decision 0008). The oracle arm is an upper bound, unavailable in practice.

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

## scrub

| Arm | W1 to retrain | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.792 [0.782, 0.808] | 0.896 [0.874, 0.912] | 0.982 [0.972, 0.988] | 9.6% [9.6%, 9.6%] | 550 [550, 550] | 0% [0%, 0%] |
| oracle | 0.727 [0.697, 0.786] | 0.868 [0.852, 0.878] | 0.979 [0.972, 0.986] | 12.1% [9.6%, 13.9%] | 700 [550, 800] | 100% [100%, 100%] |
| scrub_r | 0.864 [0.829, 0.921] | 0.921 [0.918, 0.924] | 0.988 [0.986, 0.990] | 19.6% [19.6%, 19.6%] | 367 [300, 450] | -42% [-54%, -30%] |
| mrs_class_auc | 0.934 [0.874, 1.029] | 0.952 [0.942, 0.972] | 0.987 [0.980, 0.993] | 1.1% [1.1%, 1.1%] | 50 [50, 50] | -95% [-107%, -83%] |
| mrs_classdiff_auc | 0.895 [0.874, 0.911] | 0.935 [0.922, 0.942] | 0.985 [0.980, 0.988] | 3.3% [1.1%, 7.6%] | 150 [50, 350] | -95% [-107%, -83%] |
| mrs_class_tail | 0.934 [0.874, 1.029] | 0.952 [0.942, 0.972] | 0.987 [0.980, 0.993] | 1.1% [1.1%, 1.1%] | 50 [50, 50] | -95% [-107%, -83%] |
| mrs_classdiff_tail | 0.895 [0.874, 0.911] | 0.935 [0.922, 0.942] | 0.985 [0.980, 0.988] | 3.3% [1.1%, 7.6%] | 150 [50, 350] | -95% [-107%, -83%] |

MRS stop reasons: guard: utility x10, overshoot x2

## Pre-registered success criterion (7.5)

**mrs_classdiff_auc: NOT MET**

- finetune: W1 fixed 0.945, oracle 0.917, mrs_classdiff_auc 0.924 -> gap closed 75% (3 seeds), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: W1 fixed 0.404, oracle 0.208, mrs_classdiff_auc 0.536 -> gap closed -67% (3 seeds), compute within the fixed budget -> does not meet
- scrub: W1 fixed 0.792, oracle 0.727, mrs_classdiff_auc 0.895 -> gap closed -157% (3 seeds), compute within the fixed budget -> does not meet

**mrs_classdiff_tail: NOT MET**

- finetune: W1 fixed 0.945, oracle 0.917, mrs_classdiff_tail 0.924 -> gap closed 75% (3 seeds), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: W1 fixed 0.404, oracle 0.208, mrs_classdiff_tail 0.536 -> gap closed -67% (3 seeds), compute within the fixed budget -> does not meet
- scrub: W1 fixed 0.792, oracle 0.727, mrs_classdiff_tail 0.895 -> gap closed -157% (3 seeds), compute within the fixed budget -> does not meet

## Reading (28 Oct)

- **Criterion (7.5): NOT MET** on atypical 1%, for every MRS variant, as on random 1%
  (`e5_random.md`). Rules were frozen before this run (0008 + 0009, unchanged).
- **H7d (why difficulty matters): supported.** Class-only matching stops at the first
  check in 9/9 runs (overshoot: atypical forget examples look worse than class-matched,
  mostly easy never-seen references at once) and is the worst arm for every method.
  Class x difficulty matching is closer to retraining than class-only on 8/9 runs and
  ties on 2/3 SCRUB seeds (NegGrad+: 0.536 vs 0.914; fine-tune 0.924 vs 0.969).
- **The utility guard binds where the fixed budget damages utility**: it stops all six
  NegGrad+ and SCRUB difficulty-matched runs. The fixed NegGrad+ budget itself lowers the
  retained probe by up to 2.5 points (0.970 on one seed), which MRS's 1-point guard does
  not allow, so W1 comparisons against "fixed" should be read with the probe column.
- AUC and tail statistics give identical stops here, so decision 0007 does not change
  this result.
- Fine-tune with difficulty matching never reaches the band and runs to the cap: 75% of
  the gap closed, at 2.7x the fixed budget's compute.
