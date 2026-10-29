# E3: Newton removal for logistic regression across forget-set sizes

Random forget sets, L2 = 1.0, mean [min, max] over seeds (decision 0014). Distance closed: share of the original-to-retrain parameter distance closed by one Newton step; gradient drop: retained-data gradient norm, original over Newton. FLOPs are hardware-independent; seconds are from the machine that produced the rows.

| Forget set | Seeds | Distance closed | Gradient drop | Request GFLOP | Hessian GFLOP | Retrain GFLOP | Request / retrain | Request + Hessian / retrain | Request s | Retrain s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random 1% (500) | 3 | 96.4% [93.9%, 97.9%] | 28.3x [22.5x, 34.0x] | 4.7 [4.7, 4.7] | 213 [213, 213] | 211 [211, 211] | 2.2% [2.2%, 2.2%] | 103% [103%, 103%] | 0.08 [0.06, 0.11] | 47.4 [18.5, 105.1] |
