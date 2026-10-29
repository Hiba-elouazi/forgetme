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
