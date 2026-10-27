# E4 ensemble tests (6 models per side, pool P = 20000)

Every comparison is 3 vs 3 models, cross-fitted over the two halves of the retrained ensemble. LRT accuracy: 0.5 = the ensemble cannot be told apart from retraining (ideal). `retrain_split` compares retrained models with retrained models: the chance level and the KLoM-lite noise floor (N7 acceptance). `original` is no unlearning at all. KLoM is heavy-tailed, so its median is shown.

| Forget set | Ensemble | Points | KLoM median | KLoM p90 | LRT acc | share LRT > 0.75 | Test acc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random | original | forget | 1.315 | 10.699 | 0.551 | 0.095 | 0.909 |
| random | original | retain | 1.008 | 6.588 | 0.512 | 0.020 | 0.909 |
| random | original | h_eval | 0.991 | 5.571 | 0.498 | 0.015 | 0.909 |
| random | retrain_split | forget | 1.222 | 8.183 | 0.509 | 0.040 | 0.908 |
| random | retrain_split | retain | 1.108 | 10.373 | 0.508 | 0.025 | 0.908 |
| random | retrain_split | h_eval | 0.971 | 6.299 | 0.487 | 0.005 | 0.908 |
| random | finetune | forget | 1.475 | 11.376 | 0.546 | 0.090 | 0.907 |
| random | finetune | retain | 1.397 | 8.730 | 0.515 | 0.055 | 0.907 |
| random | finetune | h_eval | 1.126 | 6.376 | 0.503 | 0.035 | 0.907 |
| random | neggrad_plus | forget | 1.257 | 8.366 | 0.532 | 0.020 | 0.906 |
| random | neggrad_plus | retain | 1.274 | 8.711 | 0.520 | 0.040 | 0.906 |
| random | neggrad_plus | h_eval | 1.154 | 6.458 | 0.508 | 0.030 | 0.906 |
| random | scrub | forget | 1.736 | 12.575 | 0.540 | 0.070 | 0.902 |
| random | scrub | retain | 1.799 | 13.205 | 0.521 | 0.030 | 0.902 |
| random | scrub | h_eval | 1.321 | 7.817 | 0.505 | 0.025 | 0.902 |
| atypical | original | forget | 2.747 | 22.193 | 0.662 | 0.300 | 0.909 |
| atypical | original | retain | 1.106 | 9.992 | 0.516 | 0.035 | 0.909 |
| atypical | original | h_eval | 1.061 | 6.309 | 0.500 | 0.020 | 0.909 |
| atypical | retrain_split | forget | 0.880 | 7.255 | 0.491 | 0.010 | 0.912 |
| atypical | retrain_split | retain | 0.985 | 5.356 | 0.502 | 0.025 | 0.912 |
| atypical | retrain_split | h_eval | 0.954 | 7.280 | 0.495 | 0.025 | 0.912 |
| atypical | finetune | forget | 2.434 | 22.781 | 0.652 | 0.260 | 0.905 |
| atypical | finetune | retain | 1.382 | 14.296 | 0.523 | 0.050 | 0.905 |
| atypical | finetune | h_eval | 1.253 | 7.518 | 0.501 | 0.025 | 0.905 |
| atypical | neggrad_plus | forget | 2.260 | 21.448 | 0.577 | 0.105 | 0.903 |
| atypical | neggrad_plus | retain | 1.811 | 17.157 | 0.514 | 0.025 | 0.903 |
| atypical | neggrad_plus | h_eval | 1.343 | 8.108 | 0.503 | 0.010 | 0.903 |
| atypical | scrub | forget | 2.642 | 19.258 | 0.607 | 0.200 | 0.903 |
| atypical | scrub | retain | 1.613 | 13.310 | 0.528 | 0.030 | 0.903 |
| atypical | scrub | h_eval | 1.342 | 10.249 | 0.522 | 0.035 | 0.903 |
