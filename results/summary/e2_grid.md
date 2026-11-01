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
| SSD (stretch, 0018) | 3.2 [1.3, 4.5] | 13.4 [12.1, 15.5] | 25.4 [10.6, 54.7] | 40.9 [22.2, 59.8] | 71.6 [40.2, 101.5] | 53.8 [38.4, 75.2] |

## random 1%

Noise floor: W1 log1p 0.015, test agreement 0.9476.

| Method | Forget acc | Retrain's | Test acc - retrain's | Loss AUC | Retrain's | TPR @ 1% FPR | W1 log1p to retrain | x floor | Test agreement | Cost / retrain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 0.999 [0.998, 1.000] | 0.935 [0.924, 0.944] | -0.000 [-0.003, +0.003] | 0.529 [0.517, 0.545] | 0.512 [0.501, 0.530] | 0.012 [0.008, 0.014] | 0.084 [0.073, 0.092] | 6.0 [3.7, 7.5] | 0.9476 [0.9452, 0.9489] | – |
| Fine-tune | 0.989 [0.986, 0.994] | 0.935 [0.924, 0.944] | -0.002 [-0.007, +0.002] | 0.528 [0.517, 0.544] | 0.512 [0.501, 0.530] | 0.010 [0.008, 0.012] | 0.075 [0.061, 0.084] | 5.4 [3.1, 6.8] | 0.9450 [0.9439, 0.9467] | 5.8% [5.8%, 5.8%] |
| NegGrad+ | 0.951 [0.950, 0.952] | 0.935 [0.924, 0.944] | -0.004 [-0.006, -0.003] | 0.521 [0.509, 0.535] | 0.512 [0.501, 0.530] | 0.009 [0.008, 0.012] | 0.021 [0.016, 0.026] | 1.6 [0.8, 2.2] | 0.9444 [0.9433, 0.9454] | 7.8% [7.8%, 7.8%] |
| SCRUB (max_epochs 1) | 0.973 [0.964, 0.980] | 0.935 [0.924, 0.944] | -0.011 [-0.018, -0.006] | 0.527 [0.514, 0.541] | 0.512 [0.501, 0.530] | 0.013 [0.012, 0.014] | 0.051 [0.031, 0.062] | 3.8 [1.6, 5.3] | 0.9321 [0.9272, 0.9399] | 13.4% [13.4%, 13.4%] |
| SSD (stretch, 0018) | 0.946 [0.924, 0.976] | 0.935 [0.924, 0.944] | -0.029 [-0.049, -0.006] | 0.523 [0.514, 0.531] | 0.512 [0.501, 0.530] | 0.005 [0.004, 0.006] | 0.044 [0.026, 0.062] | 3.2 [1.3, 4.5] | 0.9145 [0.8918, 0.9416] | 5.1% [5.1%, 5.1%] |

## random 5%

Noise floor: W1 log1p 0.006, test agreement 0.9480.

| Method | Forget acc | Retrain's | Test acc - retrain's | Loss AUC | Retrain's | TPR @ 1% FPR | W1 log1p to retrain | x floor | Test agreement | Cost / retrain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 0.997 [0.996, 0.998] | 0.928 [0.926, 0.931] | -0.000 [-0.002, +0.003] | 0.520 [0.512, 0.528] | 0.504 [0.494, 0.511] | 0.011 [0.010, 0.011] | 0.095 [0.093, 0.099] | 16.4 [14.4, 17.4] | 0.9489 [0.9478, 0.9503] | – |
| Fine-tune | 0.991 [0.991, 0.993] | 0.928 [0.926, 0.931] | -0.000 [-0.001, +0.001] | 0.519 [0.511, 0.526] | 0.504 [0.494, 0.511] | 0.011 [0.011, 0.012] | 0.087 [0.084, 0.091] | 15.1 [13.0, 16.2] | 0.9473 [0.9468, 0.9482] | 6.1% [6.1%, 6.1%] |
| NegGrad+ | 0.988 [0.984, 0.992] | 0.928 [0.926, 0.931] | -0.001 [-0.002, +0.003] | 0.518 [0.510, 0.526] | 0.504 [0.494, 0.511] | 0.011 [0.011, 0.012] | 0.083 [0.078, 0.087] | 14.3 [12.0, 15.5] | 0.9467 [0.9446, 0.9478] | 8.1% [8.1%, 8.1%] |
| SCRUB (max_epochs 1) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) |
| SSD (stretch, 0018) | 0.986 [0.980, 0.990] | 0.928 [0.926, 0.931] | -0.006 [-0.009, -0.002] | 0.520 [0.512, 0.528] | 0.504 [0.494, 0.511] | 0.012 [0.010, 0.014] | 0.078 [0.067, 0.088] | 13.4 [12.1, 15.5] | 0.9436 [0.9410, 0.9481] | 5.5% [5.5%, 5.5%] |

## random 10%

Noise floor: W1 log1p 0.005, test agreement 0.9490.

| Method | Forget acc | Retrain's | Test acc - retrain's | Loss AUC | Retrain's | TPR @ 1% FPR | W1 log1p to retrain | x floor | Test agreement | Cost / retrain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 0.997 [0.997, 0.997] | 0.927 [0.926, 0.928] | -0.000 [-0.002, +0.002] | 0.519 [0.517, 0.522] | 0.503 [0.501, 0.505] | 0.009 [0.009, 0.010] | 0.095 [0.090, 0.100] | 20.1 [12.1, 27.6] | 0.9491 [0.9473, 0.9511] | – |
| Fine-tune | 0.990 [0.989, 0.992] | 0.927 [0.926, 0.928] | -0.003 [-0.006, -0.001] | 0.517 [0.515, 0.519] | 0.503 [0.501, 0.505] | 0.009 [0.009, 0.010] | 0.087 [0.082, 0.091] | 18.3 [11.0, 25.3] | 0.9459 [0.9440, 0.9475] | 6.4% [6.4%, 6.4%] |
| NegGrad+ | 0.988 [0.986, 0.992] | 0.927 [0.926, 0.928] | -0.002 [-0.005, -0.001] | 0.517 [0.515, 0.520] | 0.503 [0.501, 0.505] | 0.010 [0.009, 0.010] | 0.084 [0.078, 0.092] | 17.7 [10.5, 23.8] | 0.9456 [0.9446, 0.9476] | 8.5% [8.5%, 8.5%] |
| SCRUB (max_epochs 1) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) |
| SSD (stretch, 0018) | 0.908 [0.793, 0.991] | 0.927 [0.926, 0.928] | -0.070 [-0.157, -0.003] | 0.519 [0.508, 0.528] | 0.503 [0.501, 0.505] | 0.011 [0.010, 0.013] | 0.108 [0.052, 0.190] | 25.4 [10.6, 54.7] | 0.8722 [0.7765, 0.9443] | 6.1% [6.1%, 6.1%] |

## atypical 1%

Noise floor: W1 log1p 0.024, test agreement 0.9478.

| Method | Forget acc | Retrain's | Test acc - retrain's | Loss AUC | Retrain's | TPR @ 1% FPR | W1 log1p to retrain | x floor | Test agreement | Cost / retrain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 0.974 [0.970, 0.978] | 0.692 [0.686, 0.696] | +0.001 [-0.001, +0.003] | 0.269 [0.262, 0.274] | 0.215 [0.207, 0.226] | 0.000 [0.000, 0.000] | 0.409 [0.399, 0.415] | 19.8 [10.8, 29.1] | 0.9483 [0.9458, 0.9512] | – |
| Fine-tune | 0.953 [0.950, 0.954] | 0.692 [0.686, 0.696] | +0.001 [-0.001, +0.001] | 0.260 [0.255, 0.263] | 0.215 [0.207, 0.226] | 0.000 [0.000, 0.000] | 0.378 [0.365, 0.388] | 18.4 [10.0, 27.1] | 0.9460 [0.9434, 0.9493] | 5.8% [5.8%, 5.8%] |
| NegGrad+ | 0.740 [0.730, 0.748] | 0.692 [0.686, 0.696] | -0.005 [-0.007, -0.005] | 0.228 [0.213, 0.236] | 0.215 [0.207, 0.226] | 0.000 [0.000, 0.000] | 0.101 [0.089, 0.118] | 4.7 [3.1, 6.2] | 0.9405 [0.9367, 0.9448] | 7.8% [7.8%, 7.8%] |
| SCRUB (max_epochs 1) | 0.882 [0.850, 0.906] | 0.692 [0.686, 0.696] | -0.003 [-0.006, -0.001] | 0.255 [0.247, 0.262] | 0.215 [0.207, 0.226] | 0.000 [0.000, 0.000] | 0.308 [0.277, 0.325] | 14.9 [8.5, 22.5] | 0.9418 [0.9413, 0.9424] | 13.4% [13.4%, 13.4%] |
| SSD (stretch, 0018) | 0.233 [0.222, 0.242] | 0.692 [0.686, 0.696] | -0.613 [-0.650, -0.582] | 0.429 [0.403, 0.462] | 0.215 [0.207, 0.226] | 0.005 [0.000, 0.014] | 0.843 [0.829, 0.854] | 40.9 [22.2, 59.8] | 0.3110 [0.2731, 0.3401] | 5.1% [5.1%, 5.1%] |

## atypical 5%

Noise floor: W1 log1p 0.014, test agreement 0.9509.

| Method | Forget acc | Retrain's | Test acc - retrain's | Loss AUC | Retrain's | TPR @ 1% FPR | W1 log1p to retrain | x floor | Test agreement | Cost / retrain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 0.982 [0.975, 0.987] | 0.697 [0.688, 0.702] | +0.002 [-0.001, +0.005] | 0.272 [0.267, 0.277] | 0.210 [0.208, 0.211] | 0.000 [0.000, 0.000] | 0.394 [0.379, 0.406] | 31.8 [18.0, 46.5] | 0.9486 [0.9479, 0.9492] | – |
| Fine-tune | 0.953 [0.947, 0.959] | 0.697 [0.688, 0.702] | +0.000 [-0.002, +0.002] | 0.265 [0.260, 0.272] | 0.210 [0.208, 0.211] | 0.000 [0.000, 0.000] | 0.361 [0.343, 0.374] | 29.1 [16.5, 42.8] | 0.9458 [0.9449, 0.9472] | 6.1% [6.1%, 6.1%] |
| NegGrad+ | 0.927 [0.924, 0.929] | 0.697 [0.688, 0.702] | -0.000 [-0.002, +0.001] | 0.263 [0.259, 0.269] | 0.210 [0.208, 0.211] | 0.000 [0.000, 0.000] | 0.332 [0.319, 0.343] | 26.8 [15.1, 39.4] | 0.9458 [0.9421, 0.9481] | 8.1% [8.1%, 8.1%] |
| SCRUB (max_epochs 1) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) |
| SSD (stretch, 0018) | 0.181 [0.139, 0.221] | 0.697 [0.688, 0.702] | -0.690 [-0.718, -0.652] | 0.408 [0.375, 0.447] | 0.210 [0.208, 0.211] | 0.001 [0.000, 0.002] | 0.890 [0.886, 0.896] | 71.6 [40.2, 101.5] | 0.2303 [0.2000, 0.2704] | 5.5% [5.5%, 5.5%] |

## atypical 10%

Noise floor: W1 log1p 0.018, test agreement 0.9528.

| Method | Forget acc | Retrain's | Test acc - retrain's | Loss AUC | Retrain's | TPR @ 1% FPR | W1 log1p to retrain | x floor | Test agreement | Cost / retrain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 0.984 [0.978, 0.988] | 0.689 [0.684, 0.693] | +0.006 [+0.003, +0.010] | 0.273 [0.270, 0.276] | 0.201 [0.199, 0.205] | 0.000 [0.000, 0.000] | 0.420 [0.404, 0.439] | 25.4 [18.0, 36.7] | 0.9459 [0.9445, 0.9486] | – |
| Fine-tune | 0.949 [0.943, 0.955] | 0.689 [0.684, 0.693] | +0.005 [+0.003, +0.007] | 0.261 [0.254, 0.265] | 0.201 [0.199, 0.205] | 0.000 [0.000, 0.000] | 0.384 [0.368, 0.398] | 23.1 [16.6, 33.3] | 0.9452 [0.9437, 0.9467] | 6.4% [6.4%, 6.4%] |
| NegGrad+ | 0.931 [0.925, 0.941] | 0.689 [0.684, 0.693] | +0.002 [+0.001, +0.003] | 0.257 [0.257, 0.258] | 0.201 [0.199, 0.205] | 0.000 [0.000, 0.000] | 0.361 [0.348, 0.373] | 21.8 [15.6, 31.2] | 0.9438 [0.9411, 0.9461] | 8.5% [8.5%, 8.5%] |
| SCRUB (max_epochs 1) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) | diverged (3 of 3) |
| SSD (stretch, 0018) | 0.156 [0.103, 0.205] | 0.689 [0.684, 0.693] | -0.716 [-0.810, -0.618] | 0.430 [0.419, 0.436] | 0.201 [0.199, 0.205] | 0.003 [0.001, 0.004] | 0.896 [0.891, 0.900] | 53.8 [38.4, 75.2] | 0.2032 [0.1075, 0.3017] | 6.1% [6.1%, 6.1%] |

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

## Reading: SSD (stretch, decision 0018; 1 Nov, timing laptop)

Nourhane, prepared with Claude Code; revised after Hiba's review of #48.
**Stretch and exploratory, not confirmatory.** SSD was added after G3 under the proposal's
clause, after the core results had been seen (0018). Its setting, alpha 2 and lam 1 (off the
authors' random-forgetting setting of 10 and 1), was fixed on the dev condition before any
of these runs. All six cells, seeds 0-2, ran on the timing laptop against the same cached
originals and retrained models as the core rows, and no model was trained (the log has no
`train` line). SSD has no stopping decision and stays out of E5, H7 and criterion 7.5 (0018,
point 4). The rows record commit `3a2dc2a-dirty`: the only uncommitted change was a
regenerated figure (`results/summary/e5_curves_1pct.png`), and the config hashes match the
committed `configs/stretch/` files.

1. **Cost: as predicted.** One request costs 50,500, 52,500 and 55,000 passes at 1%, 5% and
   10%: 5.1%, 5.5% and 6.1% of the same seed's retrain. 0018 predicted 5.10%, 5.53% and
   6.11% before any run. With the full-data importances precomputed once
   per model, a request would cost |F| passes: 0.05%, 0.26% and 0.56%. That figure is
   computed from the pass counts, not measured.
2. **Utility: more than 1 point lost in 15 of 18 runs.** 0018's limit is the drop below the
   *original's* accuracy on the retained probe. Runner rows do not record the probe, so this
   uses accuracy on the full retained set R as a stand-in, with the original as the
   reference (points lost):

   | Cell | Seed 0 | Seed 1 | Seed 2 | More than 1 point |
   | --- | --- | --- | --- | --- |
   | random 1% | 1.02 | 4.73 | 7.83 | 3 of 3 |
   | random 5% | 0.35 | 0.70 | 1.47 | 1 of 3 |
   | random 10% | 5.95 | 0.29 | 20.81 | 2 of 3 |
   | atypical 1%, 5%, 10% | 65-89 | 65-89 | 65-89 | 9 of 9 |

   No drop sits at exactly 1 point, so 0020's rounding issue does not arise here. The dev
   selection kept 0.987 on its probe, 0.95 point below the original's 0.9964: at the edge
   of the limit, which the evaluation draws then cross.
3. **Random 1%: closer on the forget-set metric, not resolved, and partly through damage.**
   - Paired by seed, SSD is closer to retraining than fine-tuning in 3 of 3 seeds: 4.55
     against 6.18, 1.33 against 3.06, and 3.76 against 6.84 floors.
   - But the per-seed excess intervals overlap fine-tuning's on every seed: seed 0 [0.017,
     0.068] against [0.037, 0.094]; seed 1 [-0.011, 0.023] against [0.011, 0.066]; seed 2
     [0.013, 0.047] against [0.037, 0.090].
   - On seeds 1 and 2, forget accuracy (0.938, 0.924) matches the retrained model's (0.944,
     0.938), while retained accuracy is 4.9 and 7.6 points below it. Part of the closeness
     is model-wide damage.
   - On test agreement, SSD is the furthest of all methods from the floor: 0.9145 [0.8918,
     0.9416] against 0.9476 (fine-tuning 0.9450).
4. **Random 5% and 10%: little forgetting, and damage that depends on the seed.**
   - At 5%, forget accuracy stays at 0.980-0.990 (original 0.997, retrained 0.926-0.931).
     The distance is 15.5, 12.1 and 12.6 floors against the original's 17.4, 14.4 and 17.4,
     and one seed loses more than 1 point (1.47).
   - At 10%, per seed: seed 0 is at 10.6 floors (original 20.5) but loses 5.1 points of test
     accuracy; seed 1 at 11.0 (original 12.1) and loses 0.3; seed 2 at 54.7 (original 27.6)
     and loses 15.7, with one class at 10.7%. The cell mean, 25.4, is driven by seed 2.
5. **Atypical sets: the model collapses in 9 of 9 runs (RQ6, all three sizes).**
   - Test accuracy falls to 0.11-0.34, against 0.91-0.92 for the retrained model. The worst
     class is at 0.0-4.3%, and 8 of 9 runs have a class at 0.1% or below.
   - Forget accuracy (0.10-0.24) is far below the retrained model's (0.68-0.70): this is
     overshoot, not forgetting.
   - W1 of log(1 + loss) is 0.83-0.90 in all nine runs, near saturation (cell means 0.843,
     0.890 and 0.896), and 2.05-2.37 times the original's own distance on each seed. The
     uneven multiples of the floor (41x, 72x and 54x on average) come from the per-seed
     floors, not from the distances.
6. **Mechanism: measured after the result was seen (Hiba, on #48).** On the cloud container's
   cached originals, seed 0, with inference and importance passes only and no training. The
   absolute values differ from the laptop's because the models differ.

   | Forget set | Median imp_F / imp_D per layer | Selected at alpha 2 | Test accuracy after SSD | At alpha 10 |
   | --- | --- | --- | --- | --- |
   | random 5% | 0.41-0.95 | 6.0% of 421,642 weights, almost all in the dense layer | 0.917 | 0.5%, test 0.923 |
   | atypical 1% | 1.05-3.00 | 38% | 0.627 | 5.7%, test 0.908 |
   | atypical 5% | 2.79-4.90 | 62%, including 287 of 288 first-layer conv weights | 0.417 | 2.9%, test 0.922 |

   - SSD shrinks every weight whose forget-set importance exceeds alpha times its full-data
     importance.
   - Hard examples have large losses, so their importances are well above the full-data
     average, and at alpha 2 much of the network qualifies.
   - At alpha 10 the model stays intact, but on dev it then barely forgets (0018: 0.091
     against the original's 0.093).
7. **What this says, and what it does not.**
   - The alpha selected on one random dev draw does not transfer to atypical deletions,
     because the threshold applies to an importance ratio that is itself much larger there.
   - It is a transfer failure of the tuned setting, of the same kind as SCRUB at 5% and 10%
     (0015). It is not an implementation defect: `tests/test_ssd.py` matches the authors'
     code. Nor is it evidence about SSD at other settings.
   - 0018 expected SSD to stay close to the original on random examples (point 6). That
     holds at 5% only. At 1% it moves closer to retraining at a utility cost, and at 10% it
     depends on the seed. The collapse on atypical sets was not expected.
   - The diagnosis changes no run and no setting: 0018's rule against re-tuning on
     evaluation conditions stands.
