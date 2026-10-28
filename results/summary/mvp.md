# MVP result (proposal 10.1)

Fashion-MNIST, random 1% forget sets (500 examples), mean [min, max] over seeds.
Tail share: forget losses above H_eval's 90th loss percentile (0.10 = looks never seen; decision 0005). W1 is the primary metric (decision 0006). Cost: example passes relative to retraining.

| Method | Seeds | Forget acc | Test acc | Loss AUC | Tail share | W1 to retrain | Agreement on F | KS to retrain | Cost / retrain | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 3 | 0.998 [0.998, 0.998] | 0.924 [0.923, 0.924] | 0.526 [0.512, 0.537] | 0.013 [0.012, 0.016] | 0.214 [0.181, 0.242] | – | 0.091 [0.084, 0.106] | – | 189 [184, 197] |
| Retrain (oracle) | 3 | 0.939 [0.930, 0.948] | 0.924 [0.922, 0.926] | 0.512 [0.500, 0.531] | 0.093 [0.084, 0.102] | 0.000 [0.000, 0.000] | – | 0.000 [0.000, 0.000] | 100.0% [100.0%, 100.0%] | 192 [185, 199] |
| Second retrain (noise floor) | 3 | 0.935 [0.932, 0.942] | 0.923 [0.921, 0.924] | 0.510 [0.499, 0.528] | 0.095 [0.074, 0.112] | 0.044 [0.037, 0.049] | – | 0.048 [0.046, 0.052] | 100.0% [100.0%, 100.0%] | 131 [129, 133] |
| Fine-tune | 3 | 0.993 [0.990, 0.996] | 0.922 [0.921, 0.924] | 0.526 [0.514, 0.536] | 0.025 [0.022, 0.030] | 0.200 [0.167, 0.231] | – | 0.078 [0.066, 0.100] | 5.8% [5.8%, 5.8%] | 8 [8, 8] |
| NegGrad+ | 3 | 0.961 [0.958, 0.964] | 0.921 [0.920, 0.922] | 0.518 [0.505, 0.532] | 0.058 [0.052, 0.064] | 0.093 [0.075, 0.119] | – | 0.054 [0.050, 0.056] | 7.8% [7.8%, 7.8%] | 10 [10, 11] |
| SCRUB | 3 | 0.984 [0.982, 0.986] | 0.918 [0.917, 0.920] | 0.522 [0.509, 0.533] | 0.039 [0.038, 0.040] | 0.180 [0.152, 0.208] | – | 0.079 [0.072, 0.088] | 9.6% [9.6%, 9.6%] | 15 [14, 15] |

## Convex track: Newton removal vs the exact retrained optimum (l2 = 1)

| Seed | Distance closed | Retained gradient drop | Newton request | Retrain |
| --- | --- | --- | --- | --- |
| 0 | 97.2% | 22.5x | 0.11 s | 105.1 s |
| 1 | 97.9% | 28.3x | 0.07 s | 18.5 s |
| 2 | 93.9% | 34.0x | 0.06 s | 18.7 s |

Figures: `results/figures/mvp_forgetting.png`, `results/figures/mvp_cost.png` (regenerate with `python -m forgetme.reporting.build`).
