# MRS trajectories: mrs_dev

Each method runs to its cap (twice the dev-tuned budget), checkpointing every 50 steps. Oracle metrics compare the forget set under the checkpoint with the retrained model: W1 of the losses (primary, decision 0006), W1 of log(1 + loss) (bounded: a few exploding losses cannot dominate it) and the absolute forget-accuracy gap. On the dev condition the fixed budget was tuned on these very runs, so it is close to the oracle pick by construction; the arms are compared for real on E1/E2.

Band epsilon per variant (7.3 rule 2): auc_class_diff 0.0258, auc_class 0.0257, tail_class 0.0260. Gap g of the original: auc_class_diff +0.0689, auc_class +0.0389, tail_class +0.0640; of the retrained model: auc_class_diff +0.0070, auc_class +0.0096, tail_class +0.0080.

## H7b: does |g| track the distance to retraining (Spearman with W1)?

| Method | Checks | auc_class_diff | auc_class | tail_class |
| --- | --- | --- | --- | --- |
| finetune | 18 | +0.33 | +0.04 | +0.26 |
| neggrad_plus | 12 | -0.45 | -0.43 | -0.34 |
| scrub | 22 | +0.53 | +0.41 | +0.70 |

## Where each arm stops (step: W1 / W1 log1p / accuracy gap)

| Method | Rules | Fixed budget | Oracle pick by W1, by W1 log1p, by acc gap | MRS auc_class_diff | MRS auc_class | MRS tail_class |
| --- | --- | --- | --- | --- | --- | --- |
| finetune | as written | 450: 0.255 / 0.096 / 0.064 | 450, 450, 600 | 900: 0.257 / 0.098 / 0.064 (budget) | 900: 0.257 / 0.098 / 0.064 (budget) | 900: 0.257 / 0.098 / 0.064 (budget) |
| finetune | band only | 450: 0.255 / 0.096 / 0.064 | 450, 450, 600 | 900: 0.257 / 0.098 / 0.064 (budget) | 900: 0.257 / 0.098 / 0.064 (budget) | 900: 0.257 / 0.098 / 0.064 (budget) |
| neggrad_plus | as written | 300: 0.084 / 0.036 / 0.020 | 300, 350, 450 | 450: 0.304 / 0.052 / 0.002 (guard: utility) | 400: 0.183 / 0.040 / 0.012 (in band) | 350: 0.112 / 0.035 / 0.020 (in band) |
| neggrad_plus | band only | 300: 0.084 / 0.036 / 0.020 | 300, 350, 450 | 500: 0.488 / 0.071 / 0.016 (in band) | 400: 0.183 / 0.040 / 0.012 (in band) | 350: 0.112 / 0.035 / 0.020 (in band) |
| scrub | as written | 550: 0.229 / 0.082 / 0.054 | 1000, 1000, 1000 | 150: 0.259 / 0.097 / 0.062 (guard: utility) | 150: 0.259 / 0.097 / 0.062 (guard: utility) | 150: 0.259 / 0.097 / 0.062 (guard: utility) |
| scrub | band only | 550: 0.229 / 0.082 / 0.054 | 1000, 1000, 1000 | 1100: 0.226 / 0.079 / 0.048 (budget) | 1100: 0.226 / 0.079 / 0.048 (budget) | 1100: 0.226 / 0.079 / 0.048 (budget) |

## Guards (to set delta_M and check the utility guard)

| Method | Largest reference drift up to the fixed budget | ... up to the cap | Largest probe-accuracy drop |
| --- | --- | --- | --- |
| finetune | +0.0273 | +0.0273 | +0.0050 |
| neggrad_plus | +0.0225 | +0.0459 | +0.0140 |
| scrub | +0.0237 | +0.0356 | +0.0180 |
