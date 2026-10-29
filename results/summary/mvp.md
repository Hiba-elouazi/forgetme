# MVP result (proposal 10.1)

Fashion-MNIST, random 1% forget sets (500 examples), mean [min, max] over seeds.
Tail share: forget losses above H_eval's 90th loss percentile (0.10 = looks never seen; decision 0005). W1 is the primary metric (decision 0006). Cost: example passes relative to retraining.

| Method | Seeds | Forget acc | Test acc | Loss AUC | Tail share | W1 to retrain | W1 log1p | Agreement on F | KS to retrain | Cost / retrain | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 3 | 0.999 [0.998, 1.000] | 0.923 [0.921, 0.925] | 0.529 [0.517, 0.545] | 0.017 [0.014, 0.020] | 0.201 [0.167, 0.222] | 0.084 [0.073, 0.092] | 0.937 [0.926, 0.944] | 0.082 [0.076, 0.092] | – | 1038 [827, 1151] |
| Retrain (oracle) | 3 | 0.935 [0.924, 0.944] | 0.923 [0.922, 0.925] | 0.512 [0.501, 0.530] | 0.087 [0.084, 0.090] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 100.0% [100.0%, 100.0%] | 809 [745, 934] |
| Second retrain (noise floor) | 3 | 0.929 [0.928, 0.930] | 0.923 [0.922, 0.925] | 0.513 [0.505, 0.526] | 0.098 [0.092, 0.104] | 0.045 [0.040, 0.051] | 0.015 [0.012, 0.020] | 0.949 [0.940, 0.958] | 0.042 [0.034, 0.048] | 100.0% [100.0%, 100.0%] | 935 [855, 1027] |
| Fine-tune | 3 | 0.989 [0.986, 0.994] | 0.921 [0.917, 0.925] | 0.528 [0.517, 0.544] | 0.024 [0.024, 0.024] | 0.186 [0.148, 0.208] | 0.075 [0.061, 0.084] | 0.941 [0.930, 0.950] | 0.071 [0.062, 0.078] | 5.8% [5.8%, 5.8%] | 66 [50, 93] |
| NegGrad+ | 3 | 0.951 [0.950, 0.952] | 0.919 [0.919, 0.920] | 0.521 [0.509, 0.535] | 0.064 [0.058, 0.072] | 0.052 [0.046, 0.063] | 0.021 [0.016, 0.026] | 0.944 [0.938, 0.950] | 0.056 [0.046, 0.064] | 7.8% [7.8%, 7.8%] | 74 [65, 83] |
| SCRUB (max_epochs 1) | 3 | 0.973 [0.964, 0.980] | 0.912 [0.906, 0.917] | 0.527 [0.514, 0.541] | 0.040 [0.034, 0.044] | 0.146 [0.094, 0.177] | 0.051 [0.031, 0.062] | 0.936 [0.924, 0.948] | 0.084 [0.064, 0.094] | 13.4% [13.4%, 13.4%] | 144 [130, 163] |

## Convex track: Newton removal vs the exact retrained optimum (l2 = 1)

| Seed | Distance closed | Retained gradient drop | Newton request | Retrain |
| --- | --- | --- | --- | --- |
| 0 | 97.2% | 22.5x | 0.11 s | 105.1 s |
| 1 | 97.9% | 28.3x | 0.07 s | 18.5 s |
| 2 | 93.9% | 34.0x | 0.06 s | 18.7 s |

Figures: `results/figures/mvp_forgetting.png`, `results/figures/mvp_cost.png` (regenerate with `python -m forgetme.reporting.build`).

## Reading (29 Oct, timing laptop)

Rows from the timing laptop (Intel64 Family 6 Model 142, Windows 11, 4 threads; decision 0002), SCRUB v2 at
774 steps (0013). Primary metric W1 of log(1 + loss) (0010). "Excess" is the method's
distance to the retrained model minus the second retrain's, with a paired 95% bootstrap over
the 500 forget examples (`w1log_forget_excess*` in the rows); an interval containing 0 means
the method is not measurably further from retraining than a second retrain is.

| Seed | Fine-tune | NegGrad+ | SCRUB (max_epochs 1) |
| --- | --- | --- | --- |
| 0 | +0.070 [+0.037, +0.094] | +0.009 [−0.014, +0.028] | +0.048 [+0.018, +0.069] |
| 1 | +0.041 [+0.011, +0.066] | −0.004 [−0.021, +0.019] | +0.011 [−0.014, +0.034] |
| 2 | +0.068 [+0.037, +0.090] | +0.014 [−0.006, +0.036] | +0.050 [+0.017, +0.072] |
| Retained accuracy lost (points, seeds 0 / 1 / 2) | 0.12 / 0.40 / 0.36 | 0.27 / 0.42 / 0.67 | 0.98 / **2.65** / **1.86** |

- **NegGrad+ is within the noise floor on all three seeds**, under raw W1 as well. On the
  cloud machine (same code, seeds and splits, other weights), its raw-W1 interval excluded 0
  on seeds 0 and 2 (+0.082 [+0.023, +0.131], +0.031 [+0.003, +0.083]). Whether NegGrad+ is "as
  close as retraining" at this budget depends on the weights, so the report shows both
  machines rather than one.
- **Fine-tuning stays measurably far on every seed.**
- **SCRUB (max_epochs 1) reaches the noise level only on seed 1, where it loses the most
  retained accuracy** (2.65 points). Its dev-tuned budget, chosen to lose at most 1 point on
  the dev probe, loses more than 1 point of retained accuracy on 2 of 3 E1 seeds on both
  machines (cloud: 1.04, 1.83, 1.50). At 774 steps SCRUB trades utility for closeness, as the
  dev grid already showed for its effective max-steps (0012).
- **G1 (0005, tail share) passes on all three seeds**: retrain minus original
  [+0.056, +0.106], [+0.042, +0.094], [+0.046, +0.094] (`gate_g1.csv`). The paired loss-AUC
  difference also excludes 0 on all three seeds (the cloud's seed 2 did not).
- **Cost.** In passes (machine-independent, the primary cost): 5.8%, 7.8% and 13.4% of a
  retraining. In wall-clock against the same seed's retrain: fine-tune 10.0 / 6.7 / 7.5%,
  NegGrad+ 8.9 / 8.7 / 9.8%, SCRUB 14.9 / 17.4 / 21.9%, i.e. 1.1–1.7 times the pass ratio
  (checkpointing and checks every 50 steps are not training passes).
- **Seconds on this laptop are noisy.** The second retrain, the same job as the retrain,
  took 10%, 14% and 24% longer. Seed 0's original was trained on battery power and its
  retrain partly so. From about 20:10 on, every job ran on mains power (the power mode is not
  recorded per job), yet seed 2's original took 19 minutes against 12–14 for the other
  trainings of that period.
  Seconds are therefore reported per seed, next to passes, never alone.
