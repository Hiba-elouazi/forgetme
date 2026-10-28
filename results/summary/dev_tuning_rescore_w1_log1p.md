# Dev tuning re-scored: w1 vs w1_log1p

336 checkpoints from a full re-run of `python -m forgetme.tune configs/dev.yaml` (SCRUB as v2, decision 0013; rows not tracked; decision 0010); machine: Nourhane's Claude Code container, x86_64 Linux 6.18.44-fc-v180, 2 threads. Selection: smallest distance with retained-probe accuracy at least 0.9868 (original 0.9968 minus 1%).

Scale, forget-set distance to the retrained dev model:

| Model | w1 | w1_log1p |
| --- | --- | --- |
| original (untouched) | 0.2727 | 0.1072 |
| second retrain (noise floor) | 0.0695 | 0.0209 |

Gaps are paired 95% bootstrap intervals over the forget examples. An interval containing 0 means the metric cannot tell the two checkpoints apart.

| Method | Feasible settings | Winner by w1 | Winner by w1_log1p | Same setting | Rank of the w1 winner's setting under w1_log1p | w1_log1p: w1 winner minus w1_log1p winner | w1: w1_log1p winner minus w1 winner |
| --- | --- | --- | --- | --- | --- | --- | --- |
| finetune | 2 | {"lr": 0.01} @ 450: w1 0.2551, w1_log1p 0.0959, forget acc 0.990, probe 0.9922 | {"lr": 0.01} @ 774: w1 0.2551, w1_log1p 0.0948, forget acc 0.984, probe 0.9952 | yes | 1 | +0.0011 [-0.0074, +0.0093] | +0.0000 [-0.0132, +0.0149] |
| neggrad_plus | 6 | {"lr": 0.01, "beta": 0.95} @ 300: w1 0.0836, w1_log1p 0.0356, forget acc 0.946, probe 0.9940 | {"lr": 0.01, "beta": 0.9} @ 150: w1 0.0998, w1_log1p 0.0329, forget acc 0.944, probe 0.9910 | no | 2 | +0.0027 [-0.0063, +0.0130] | +0.0162 [-0.0237, +0.0493] |
| scrub | 8 | {"lr": 0.02, "max_epochs": 1} @ 774: w1 0.2305, w1_log1p 0.0813, forget acc 0.978, probe 0.9888 | {"lr": 0.02, "max_epochs": 1} @ 774: w1 0.2305, w1_log1p 0.0813, forget acc 0.978, probe 0.9888 | yes | 1 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |

Frozen settings and budgets (experiment `e1_mvp`):

| Method | Frozen point | Feasible here | w1_log1p: frozen minus w1_log1p winner | w1: frozen minus w1 winner |
| --- | --- | --- | --- | --- |
| finetune | {"lr": 0.01} @ 450: w1 0.2551, w1_log1p 0.0959, forget acc 0.990, probe 0.9922 | yes | +0.0011 [-0.0074, +0.0093] | +0.0000 [+0.0000, +0.0000] |
| neggrad_plus | {"lr": 0.01, "beta": 0.95} @ 300: w1 0.0836, w1_log1p 0.0356, forget acc 0.946, probe 0.9940 | yes | +0.0027 [-0.0063, +0.0130] | +0.0000 [+0.0000, +0.0000] |
| scrub | {"lr": 0.02, "max_epochs": 1} @ 774: w1 0.2305, w1_log1p 0.0813, forget acc 0.978, probe 0.9888 | yes | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
