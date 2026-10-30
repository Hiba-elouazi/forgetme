# E2: methods vs retraining across forget sets (RQ1-RQ3, RQ5, RQ6)

Mean [min, max] over seeds, each method paired by seed with the retrained model of the same forget set. The noise floor is the distance between two retrained models of the same cell and seed; the cell's mean floor is shown. The retrained model's AUC, not 0.5, is the target for membership. Cells: random 1% (3 seeds), random 5% (3 seeds), random 10% (3 seeds), atypical 1% (3 seeds), atypical 5% (3 seeds), atypical 10% (3 seeds).

## Distance to retraining, in noise floors (primary metric: W1 of log(1 + loss) on the forget set)

| Method | random 1% | random 5% | random 10% | atypical 1% | atypical 5% | atypical 10% |
| --- | --- | --- | --- | --- | --- | --- |
| Noise floor (W1 log1p) | 0.015 | 0.006 | 0.005 | 0.024 | 0.014 | 0.018 |
| Original | 6.0 [3.7, 7.5] | 16.4 [14.4, 17.4] | 20.1 [12.1, 27.6] | 19.8 [10.8, 29.1] | 31.8 [18.0, 46.5] | 25.4 [18.0, 36.7] |
| Fine-tune | 5.4 [3.1, 6.8] | 15.1 [13.0, 16.2] | 18.3 [11.0, 25.3] | 18.4 [10.0, 27.1] | 29.1 [16.5, 42.8] | 23.1 [16.6, 33.3] |
| NegGrad+ | 1.6 [0.8, 2.2] | 14.3 [12.0, 15.5] | 17.7 [10.5, 23.8] | 4.7 [3.1, 6.2] | 26.8 [15.1, 39.4] | 21.8 [15.6, 31.2] |
| SCRUB (max_epochs 1) | 3.8 [1.6, 5.3] | diverged (3 of 3) | diverged (3 of 3) | 14.9 [8.5, 22.5] | diverged (3 of 3) | diverged (3 of 3) |

## random 1%

Noise floor: W1 log1p 0.015, test agreement 0.9476.

| Method | Forget acc | Retrain's | Test acc - retrain's | Loss AUC | Retrain's | TPR @ 1% FPR | W1 log1p to retrain | x floor | Test agreement | Cost / retrain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 0.999 [0.998, 1.000] | 0.935 [0.924, 0.944] | -0.000 [-0.003, +0.003] | 0.529 [0.517, 0.545] | 0.512 [0.501, 0.530] | 0.012 [0.008, 0.014] | 0.084 [0.073, 0.092] | 6.0 [3.7, 7.5] | 0.9476 [0.9452, 0.9489] | – |
| Fine-tune | 0.989 [0.986, 0.994] | 0.935 [0.924, 0.944] | -0.002 [-0.007, +0.002] | 0.528 [0.517, 0.544] | 0.512 [0.501, 0.530] | 0.010 [0.008, 0.012] | 0.075 [0.061, 0.084] | 5.4 [3.1, 6.8] | 0.9450 [0.9439, 0.9467] | 5.8% [5.8%, 5.8%] |
| NegGrad+ | 0.951 [0.950, 0.952] | 0.935 [0.924, 0.944] | -0.004 [-0.006, -0.003] | 0.521 [0.509, 0.535] | 0.512 [0.501, 0.530] | 0.009 [0.008, 0.012] | 0.021 [0.016, 0.026] | 1.6 [0.8, 2.2] | 0.9444 [0.9433, 0.9454] | 7.8% [7.8%, 7.8%] |
| SCRUB (max_epochs 1) | 0.973 [0.964, 0.980] | 0.935 [0.924, 0.944] | -0.011 [-0.018, -0.006] | 0.527 [0.514, 0.541] | 0.512 [0.501, 0.530] | 0.013 [0.012, 0.014] | 0.051 [0.031, 0.062] | 3.8 [1.6, 5.3] | 0.9321 [0.9272, 0.9399] | 13.4% [13.4%, 13.4%] |

## random 5%

Noise floor: W1 log1p 0.006, test agreement 0.9480.

| Method | Forget acc | Retrain's | Test acc - retrain's | Loss AUC | Retrain's | TPR @ 1% FPR | W1 log1p to retrain | x floor | Test agreement | Cost / retrain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 0.997 [0.996, 0.998] | 0.928 [0.926, 0.931] | -0.000 [-0.002, +0.003] | 0.520 [0.512, 0.528] | 0.504 [0.494, 0.511] | 0.011 [0.010, 0.011] | 0.095 [0.093, 0.099] | 16.4 [14.4, 17.4] | 0.9489 [0.9478, 0.9503] | – |
| Fine-tune | 0.991 [0.991, 0.993] | 0.928 [0.926, 0.931] | -0.000 [-0.001, +0.001] | 0.519 [0.511, 0.526] | 0.504 [0.494, 0.511] | 0.011 [0.011, 0.012] | 0.087 [0.084, 0.091] | 15.1 [13.0, 16.2] | 0.9473 [0.9468, 0.9482] | 6.1% [6.1%, 6.1%] |
| NegGrad+ | 0.988 [0.984, 0.992] | 0.928 [0.926, 0.931] | -0.001 [-0.002, +0.003] | 0.518 [0.510, 0.526] | 0.504 [0.494, 0.511] | 0.011 [0.011, 0.012] | 0.083 [0.078, 0.087] | 14.3 [12.0, 15.5] | 0.9467 [0.9446, 0.9478] | 8.1% [8.1%, 8.1%] |
| SCRUB (max_epochs 1) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) |

## random 10%

Noise floor: W1 log1p 0.005, test agreement 0.9490.

| Method | Forget acc | Retrain's | Test acc - retrain's | Loss AUC | Retrain's | TPR @ 1% FPR | W1 log1p to retrain | x floor | Test agreement | Cost / retrain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 0.997 [0.997, 0.997] | 0.927 [0.926, 0.928] | -0.000 [-0.002, +0.002] | 0.519 [0.517, 0.522] | 0.503 [0.501, 0.505] | 0.009 [0.009, 0.010] | 0.095 [0.090, 0.100] | 20.1 [12.1, 27.6] | 0.9491 [0.9473, 0.9511] | – |
| Fine-tune | 0.990 [0.989, 0.992] | 0.927 [0.926, 0.928] | -0.003 [-0.006, -0.001] | 0.517 [0.515, 0.519] | 0.503 [0.501, 0.505] | 0.009 [0.009, 0.010] | 0.087 [0.082, 0.091] | 18.3 [11.0, 25.3] | 0.9459 [0.9440, 0.9475] | 6.4% [6.4%, 6.4%] |
| NegGrad+ | 0.988 [0.986, 0.992] | 0.927 [0.926, 0.928] | -0.002 [-0.005, -0.001] | 0.517 [0.515, 0.520] | 0.503 [0.501, 0.505] | 0.010 [0.009, 0.010] | 0.084 [0.078, 0.092] | 17.7 [10.5, 23.8] | 0.9456 [0.9446, 0.9476] | 8.5% [8.5%, 8.5%] |
| SCRUB (max_epochs 1) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) |

## atypical 1%

Noise floor: W1 log1p 0.024, test agreement 0.9478.

| Method | Forget acc | Retrain's | Test acc - retrain's | Loss AUC | Retrain's | TPR @ 1% FPR | W1 log1p to retrain | x floor | Test agreement | Cost / retrain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 0.974 [0.970, 0.978] | 0.692 [0.686, 0.696] | +0.001 [-0.001, +0.003] | 0.269 [0.262, 0.274] | 0.215 [0.207, 0.226] | 0.000 [0.000, 0.000] | 0.409 [0.399, 0.415] | 19.8 [10.8, 29.1] | 0.9483 [0.9458, 0.9512] | – |
| Fine-tune | 0.953 [0.950, 0.954] | 0.692 [0.686, 0.696] | +0.001 [-0.001, +0.001] | 0.260 [0.255, 0.263] | 0.215 [0.207, 0.226] | 0.000 [0.000, 0.000] | 0.378 [0.365, 0.388] | 18.4 [10.0, 27.1] | 0.9460 [0.9434, 0.9493] | 5.8% [5.8%, 5.8%] |
| NegGrad+ | 0.740 [0.730, 0.748] | 0.692 [0.686, 0.696] | -0.005 [-0.007, -0.005] | 0.228 [0.213, 0.236] | 0.215 [0.207, 0.226] | 0.000 [0.000, 0.000] | 0.101 [0.089, 0.118] | 4.7 [3.1, 6.2] | 0.9405 [0.9367, 0.9448] | 7.8% [7.8%, 7.8%] |
| SCRUB (max_epochs 1) | 0.882 [0.850, 0.906] | 0.692 [0.686, 0.696] | -0.003 [-0.006, -0.001] | 0.255 [0.247, 0.262] | 0.215 [0.207, 0.226] | 0.000 [0.000, 0.000] | 0.308 [0.277, 0.325] | 14.9 [8.5, 22.5] | 0.9418 [0.9413, 0.9424] | 13.4% [13.4%, 13.4%] |

## atypical 5%

Noise floor: W1 log1p 0.014, test agreement 0.9509.

| Method | Forget acc | Retrain's | Test acc - retrain's | Loss AUC | Retrain's | TPR @ 1% FPR | W1 log1p to retrain | x floor | Test agreement | Cost / retrain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 0.982 [0.975, 0.987] | 0.697 [0.688, 0.702] | +0.002 [-0.001, +0.005] | 0.272 [0.267, 0.277] | 0.210 [0.208, 0.211] | 0.000 [0.000, 0.000] | 0.394 [0.379, 0.406] | 31.8 [18.0, 46.5] | 0.9486 [0.9479, 0.9492] | – |
| Fine-tune | 0.953 [0.947, 0.959] | 0.697 [0.688, 0.702] | +0.000 [-0.002, +0.002] | 0.265 [0.260, 0.272] | 0.210 [0.208, 0.211] | 0.000 [0.000, 0.000] | 0.361 [0.343, 0.374] | 29.1 [16.5, 42.8] | 0.9458 [0.9449, 0.9472] | 6.1% [6.1%, 6.1%] |
| NegGrad+ | 0.927 [0.924, 0.929] | 0.697 [0.688, 0.702] | -0.000 [-0.002, +0.001] | 0.263 [0.259, 0.269] | 0.210 [0.208, 0.211] | 0.000 [0.000, 0.000] | 0.332 [0.319, 0.343] | 26.8 [15.1, 39.4] | 0.9458 [0.9421, 0.9481] | 8.1% [8.1%, 8.1%] |
| SCRUB (max_epochs 1) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) |

## atypical 10%

Noise floor: W1 log1p 0.018, test agreement 0.9528.

| Method | Forget acc | Retrain's | Test acc - retrain's | Loss AUC | Retrain's | TPR @ 1% FPR | W1 log1p to retrain | x floor | Test agreement | Cost / retrain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 0.984 [0.978, 0.988] | 0.689 [0.684, 0.693] | +0.006 [+0.003, +0.010] | 0.273 [0.270, 0.276] | 0.201 [0.199, 0.205] | 0.000 [0.000, 0.000] | 0.420 [0.404, 0.439] | 25.4 [18.0, 36.7] | 0.9459 [0.9445, 0.9486] | – |
| Fine-tune | 0.949 [0.943, 0.955] | 0.689 [0.684, 0.693] | +0.005 [+0.003, +0.007] | 0.261 [0.254, 0.265] | 0.201 [0.199, 0.205] | 0.000 [0.000, 0.000] | 0.384 [0.368, 0.398] | 23.1 [16.6, 33.3] | 0.9452 [0.9437, 0.9467] | 6.4% [6.4%, 6.4%] |
| NegGrad+ | 0.931 [0.925, 0.941] | 0.689 [0.684, 0.693] | +0.002 [+0.001, +0.003] | 0.257 [0.257, 0.258] | 0.201 [0.199, 0.205] | 0.000 [0.000, 0.000] | 0.361 [0.348, 0.373] | 21.8 [15.6, 31.2] | 0.9438 [0.9411, 0.9461] | 8.5% [8.5%, 8.5%] |
| SCRUB (max_epochs 1) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) |

## Reading (30 Oct, timing laptop)

Nourhane, prepared with Claude Code. All rows are from the timing laptop (decision 0002), on
main after decisions 0013-0015. The atypical 1% cell was seen before the freeze through E5 at
1% and is not confirmatory; the other four E2 cells are.

1. **Beyond 1%, no method gets close to retraining at its transferred budget.** At random 5%,
   NegGrad+ leaves forget accuracy at 0.988 (original 0.997, retrained 0.928) and the primary
   distance at 0.083 (original 0.095), and random 10% looks the same. The multiples of the
   floor grow partly because the floor shrinks with |F| (0.015 at 1%, 0.006 and 0.005 at 5% and
   10%): read the absolute distances next to them. The budgets were tuned at 1% (0006) and are
   fixed numbers of steps, so NegGrad+ sees each forget example about 75 times at 1% and 15 and
   7.5 times at 5% and 10%. The E5 arms confirm the budget is too short there
   (`e5_unseen_conditions.md`: the oracle checkpoint is at or near the 2x cap).
2. **NegGrad+ is the only method that approaches retraining, and only at 1%:** 1.6x the floor
   at random 1% (paired excess within the floor on all three seeds, `mvp.md`) and 4.7x at
   atypical 1%. Fine-tuning stays within 10% of the original everywhere.
3. **Atypical deletions are harder (RQ6).** The original's distance to retraining is 4-5x
   larger on atypical sets than on random ones of the same size. In the confirmatory cells it
   is 4.2x at 5% (0.394 against 0.095) and 4.4x at 10% (0.420 against 0.095); at 1%, seen
   before the freeze, 4.9x (0.409 against 0.084). NegGrad+ at its 1% budget closes 75% of it
   (0.409 to 0.101), against 75% of a much smaller distance at random 1% (0.084 to 0.021).
   Membership AUCs are below 0.5 on atypical sets because their examples have higher losses
   than typical never-seen ones; the retrained model's AUC is the target, as the table says.
4. **SCRUB (max_epochs 1) diverged in every run at 5% and 10%** (12 of 12; decision 0015),
   and is left out of every column there. At 1% it costs 1.1 points of test accuracy, more
   than any other method (RQ3); fine-tuning and NegGrad+ stay within 0.5 point everywhere.
5. **Membership (RQ1):** the loss attack barely separates the original from retraining at any
   size (random: 0.519-0.529 against 0.503-0.512), and TPR at 1% FPR stays at chance. A
   population attack cannot tell these methods apart here; the per-example ensemble test of
   E4 can (`e4_ensembles.md`).
6. **Cost (RQ5)** in passes matches the expectations written before E2 (`docs/report/cost.md`):
   6.1/8.1% at 5% and 6.4/8.5% at 10% for fine-tuning/NegGrad+. At these budgets, the
   advantage over retraining is cheap but buys almost no forgetting beyond 1%.
