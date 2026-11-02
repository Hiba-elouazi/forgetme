# MVP result (proposal 10.1)

Fashion-MNIST, random 1% forget sets (500 examples), mean [min, max] over seeds.
Tail share: forget losses above H_eval's 90th loss percentile (0.10 = looks never seen; decision 0005). W1 is the primary metric (decision 0006). Cost: example passes relative to retraining.

| Method | Seeds | Forget acc | Test acc | Loss AUC | Tail share | W1 to retrain | KS to retrain | Cost / retrain | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original | 3 | 0.999 [0.998, 1.000] | 0.924 [0.923, 0.924] | 0.527 [0.517, 0.540] | 0.015 [0.012, 0.018] | 0.203 [0.157, 0.228] | 0.087 [0.076, 0.104] | – | 696 [672, 725] |
| Retrain (oracle) | 3 | 0.937 [0.934, 0.944] | 0.923 [0.923, 0.924] | 0.512 [0.502, 0.531] | 0.086 [0.078, 0.096] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 100.0% [100.0%, 100.0%] | 700 [680, 714] |
| Second retrain (noise floor) | 3 | 0.942 [0.940, 0.944] | 0.923 [0.920, 0.926] | 0.514 [0.505, 0.529] | 0.093 [0.084, 0.108] | 0.045 [0.040, 0.050] | 0.044 [0.040, 0.046] | 100.0% [100.0%, 100.0%] | 773 [672, 972] |
| Fine-tune | 3 | 0.992 [0.988, 0.998] | 0.922 [0.920, 0.922] | 0.528 [0.518, 0.542] | 0.021 [0.020, 0.022] | 0.188 [0.137, 0.217] | 0.073 [0.054, 0.100] | 5.8% [5.8%, 5.8%] | 47 [39, 62] |
| NegGrad+ | 3 | 0.955 [0.948, 0.960] | 0.921 [0.920, 0.923] | 0.520 [0.511, 0.533] | 0.067 [0.066, 0.068] | 0.065 [0.028, 0.086] | 0.055 [0.048, 0.060] | 7.8% [7.8%, 7.8%] | 58 [52, 69] |
| SCRUB | 3 | 0.984 [0.984, 0.984] | 0.919 [0.918, 0.921] | 0.523 [0.510, 0.538] | 0.039 [0.032, 0.044] | 0.168 [0.122, 0.194] | 0.073 [0.052, 0.096] | 9.6% [9.6%, 9.6%] | 88 [70, 124] |

## Convex track: Newton removal vs the exact retrained optimum (l2 = 1)

| Seed | Distance closed | Retained gradient drop | Newton request | Retrain |
| --- | --- | --- | --- | --- |
| 0 | 97.2% | 22.5x | 0.38 s | 44.7 s |
| 1 | 97.9% | 28.3x | 0.40 s | 73.2 s |
| 2 | 93.9% | 34.0x | 0.32 s | 70.7 s |

Figures: `results/figures/mvp_forgetting.png`, `results/figures/mvp_cost.png` (regenerate with `python -m forgetme.reporting.mvp`).
