# E4 ensemble tests (16 models per side, pool P = 20000)

Every comparison is 8 vs 8 models, cross-fitted over the two halves of the retrained ensemble. LRT accuracy: 0.5 = the ensemble cannot be told apart from retraining (ideal). `retrain_split` compares retrained models with retrained models: the chance level and the KLoM-lite noise floor (N7 acceptance). `original` is no unlearning at all. KLoM is heavy-tailed, so its median is shown.

| Forget set | Ensemble | Points | KLoM median | KLoM p90 | LRT acc | share LRT > 0.75 | Test acc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random | original | forget | 0.374 | 2.367 | 0.584 | 0.155 | 0.909 |
| random | original | retain | 0.243 | 0.803 | 0.494 | 0.010 | 0.909 |
| random | original | h_eval | 0.230 | 0.696 | 0.495 | 0.000 | 0.909 |
| random | retrain_split | forget | 0.280 | 0.817 | 0.510 | 0.005 | 0.908 |
| random | retrain_split | retain | 0.259 | 0.786 | 0.504 | 0.000 | 0.908 |
| random | retrain_split | h_eval | 0.281 | 0.859 | 0.514 | 0.005 | 0.908 |
| random | finetune | forget | 0.450 | 2.578 | 0.580 | 0.125 | 0.906 |
| random | finetune | retain | 0.291 | 1.300 | 0.515 | 0.010 | 0.906 |
| random | finetune | h_eval | 0.268 | 0.873 | 0.503 | 0.005 | 0.906 |
| random | neggrad_plus | forget | 0.394 | 1.706 | 0.556 | 0.075 | 0.906 |
| random | neggrad_plus | retain | 0.322 | 1.279 | 0.516 | 0.005 | 0.906 |
| random | neggrad_plus | h_eval | 0.284 | 1.089 | 0.515 | 0.005 | 0.906 |
| random | scrub | forget | 0.628 | 2.445 | 0.595 | 0.110 | 0.902 |
| random | scrub | retain | 0.565 | 2.807 | 0.578 | 0.030 | 0.902 |
| random | scrub | h_eval | 0.482 | 1.825 | 0.564 | 0.020 | 0.902 |
| atypical | original | forget | 1.130 | 7.250 | 0.735 | 0.465 | 0.909 |
| atypical | original | retain | 0.295 | 0.825 | 0.518 | 0.010 | 0.909 |
| atypical | original | h_eval | 0.240 | 0.918 | 0.497 | 0.005 | 0.909 |
| atypical | retrain_split | forget | 0.259 | 0.801 | 0.503 | 0.000 | 0.910 |
| atypical | retrain_split | retain | 0.250 | 0.853 | 0.497 | 0.000 | 0.910 |
| atypical | retrain_split | h_eval | 0.241 | 0.790 | 0.504 | 0.000 | 0.910 |
| atypical | finetune | forget | 1.031 | 7.243 | 0.710 | 0.430 | 0.907 |
| atypical | finetune | retain | 0.337 | 1.088 | 0.523 | 0.020 | 0.907 |
| atypical | finetune | h_eval | 0.272 | 0.975 | 0.500 | 0.005 | 0.907 |
| atypical | neggrad_plus | forget | 0.923 | 3.856 | 0.636 | 0.180 | 0.905 |
| atypical | neggrad_plus | retain | 0.471 | 1.935 | 0.546 | 0.030 | 0.905 |
| atypical | neggrad_plus | h_eval | 0.363 | 1.489 | 0.520 | 0.000 | 0.905 |
| atypical | scrub | forget | 1.086 | 5.739 | 0.677 | 0.315 | 0.903 |
| atypical | scrub | retain | 0.651 | 2.785 | 0.566 | 0.050 | 0.903 |
| atypical | scrub | h_eval | 0.405 | 1.581 | 0.538 | 0.035 | 0.903 |
