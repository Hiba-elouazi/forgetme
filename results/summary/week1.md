# Week 1 results (24 Oct, reference container; regenerate on the timing laptop)

## E1: original vs retrained CNN, random 1%, 20 epochs

| Seed | Model | Train acc | Forget acc | H_eval acc | Test acc | Loss AUC forget vs H_eval |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | original | 0.9975 | 0.998 | 0.935 | 0.923 | 0.512 |
| 0 | retrain |  | 0.930 | 0.927 | 0.922 | 0.500 |
| 1 | original | 0.9955 | 0.998 | 0.927 | 0.924 | 0.527 |
| 1 | retrain |  | 0.948 | 0.932 | 0.924 | 0.504 |
| 2 | original | 0.9972 | 0.998 | 0.931 | 0.924 | 0.537 |
| 2 | retrain |  | 0.938 | 0.928 | 0.926 | 0.531 |

Every original passes 99.5% training accuracy (decision 0004 holds). Gate G1: see
`gate_g1.csv` and decision 0005.

## E3: logistic regression, l2 = 1, random 1%

| Seed | Newton: distance left / original's | Retained gradient: original -> Newton | Newton request | Retrain | Hessian (once) |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.028 | 120.5 -> 5.35 (22.5x) | 0.11 s, 4.7 GFLOP | about 19 s, 211 GFLOP | 3.2 s |
| 1 | 0.021 | 111.2 -> 3.92 (28.3x) | 0.07 s | 18.5 s | 3.3 s |
| 2 | 0.061 | 134.1 -> 3.94 (34.0x) | 0.06 s | 18.7 s | 3.3 s |

All three pass the decision-0004 criterion. Newton matches the retrained model's test
accuracy, forget accuracy and membership AUC to three decimals. The logistic model
(83% test accuracy) carries almost no membership signal (AUC 0.50-0.54 for original
and retrain alike), so the convex track checks parameter-level exactness, not privacy.
