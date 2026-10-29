# E3: Newton removal for logistic regression across forget-set sizes

Random forget sets, L2 = 1.0, mean [min, max] over seeds (decision 0014). Distance closed: share of the original-to-retrain parameter distance closed by one Newton step; gradient drop: retained-data gradient norm, original over Newton. FLOPs are hardware-independent; seconds are from the machine that produced the rows.

| Forget set | Seeds | Distance closed | Gradient drop | Request GFLOP | Hessian GFLOP | Retrain GFLOP | Request / retrain | Request + Hessian / retrain | Request s | Retrain s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random 1% (500) | 3 | 96.4% [93.9%, 97.9%] | 28.3x [22.5x, 34.0x] | 4.7 [4.7, 4.7] | 213 [213, 213] | 211 [211, 211] | 2.2% [2.2%, 2.2%] | 103% [103%, 103%] | 0.08 [0.06, 0.11] | 47.4 [18.5, 105.1] |
| random 5% (2500) | 3 | 93.0% [91.3%, 94.7%] | 10.4x [9.6x, 11.5x] | 13.2 [13.2, 13.2] | 213 [213, 213] | 203 [203, 203] | 6.5% [6.5%, 6.5%] | 112% [112%, 112%] | 0.31 [0.23, 0.35] | 34.7 [33.9, 36.1] |
| random 10% (5000) | 3 | 88.6% [83.5%, 91.6%] | 6.7x [5.0x, 7.7x] | 23.9 [23.9, 23.9] | 213 [213, 213] | 192 [192, 192] | 12.5% [12.5%, 12.5%] | 124% [124%, 124%] | 0.66 [0.62, 0.70] | 33.0 [32.4, 33.5] |

Request FLOPs from 500 to 5000 forget examples: x5.11 for x10 examples.

## Reading

Hiba, prepared with Claude Code, 29 Oct. The 5% and 10% cells ran in the cloud on the commit
that registered decision 0014 (022eb9c, both signatures), about 2.5 min per cell. Seconds
here are the cloud's; the report's seconds come from the timing laptop (0002).

Against the predictions written in 0014 before the runs:

1. **Cost: as predicted.** A request costs 4.7, 13.2 and 23.9 GFLOP at 1%, 5% and 10%,
   the three predicted values. As a share of a retrain it is 2.2%, 6.5% and 12.5%; 0014
   wrote 2.2%, 6.3% and 11.3% against a fixed 211-GFLOP retrain and said the share would
   be "slightly more", since a retrain on fewer examples costs less (203 and 192 GFLOP).
   At 10% that difference is 1.2 points, more than "slightly". Request FLOPs grow x5.1
   for x10 examples, because the fixed 2.55-GFLOP solve is a large part of a 1% request.
   With the 213-GFLOP Hessian precompute counted, one request costs 103%, 112% and 124%
   of a retrain: Newton removal pays off only when the precompute is shared across
   requests, as RQ5 says.
2. **Closeness: falls with |F|, as predicted.** Distance closed goes from 96.4% to 93.0%
   to 88.6% (lowest seed 83.5%), and the gradient drop from 28.3x to 10.4x to 6.7x (lowest
   seed 5.0x). H3's thresholds (90%, 10x; decision 0004) are the 1% criterion and are not
   applied here; for scale only, the 10% cell would be below both.

Lower bound on retrain cost (Nourhane, review of #16): "Retrain GFLOP" counts one Newton
polish step on the retained set and not the L-BFGS warm start, so it is a lower bound on a
retrain's FLOPs, and every share above is an upper bound on the request's true share. The
seconds measure both whole: the request takes 0.08 to 0.66 s and the cloud's retrain
33 to 47 s.
