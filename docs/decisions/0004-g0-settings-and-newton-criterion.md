# 0004: G0 settings, logistic-regression l2 and the Newton acceptance criterion

Status: accepted (24 Oct, week 1). Signed off by: Hiba ☑ Nourhane ☑ (both asked for the
recommended option; recorded at Hiba's request)

## 1. Epoch count: 20

- 20 is the smallest count above 99.5% training accuracy (99.75% on seed 0); 25 gives
  99.95%. Held-out (H_cal) accuracy is the same at 15, 20, 25 and 30 epochs (92.7-93.0%),
  so extra epochs buy memorization only. See decision 0002.
- Hiba's laptop runs 54.6 s per epoch: the plan costs about 30 CPU-hours at 20 epochs
  against 38 at 25, i.e. roughly one night saved per laptop.
- **Check in E1:** every original model must pass 99.5% training accuracy. If seed 1
  or 2 does not, switch to 25 before E2 and record it here.

## 2. Logistic-regression l2: 1.0

The loss is summed over 50,000 examples, so l2 = 1 is still a very weak penalty
(2e-5 per example). Measured on D_train:

| l2 | Train accuracy | Fit (reference container) | Newton at random 1%: distance left / original's |
| --- | --- | --- | --- |
| 1e-3 | 0.8569 | 64 s | 0.096 |
| 1e-2 | 0.8566 | 61 s | 0.068 |
| **1** | **0.8557** | **20 s** | **0.028** |

l2 = 1 costs 0.1 point of accuracy, is three times faster to fit (better conditioned),
and puts Newton removal closest to the exact retrained model, which is the point of
the convex track: a ground-truth check that the evaluation pipeline recognises
near-exact unlearning. A larger penalty also keeps Guo et al.'s certified variant
(stretch goal) meaningful, since its noise scale grows as l2 shrinks.

## 3. Newton acceptance criterion (H3)

The proposal's "at least 100x drop in retained-data gradient norm" was marked
"threshold to confirm". Measured: 17-23x at random 1% for every l2, while one removed
example gives 280-520x. The step behaves as a second-order method should; 500
deletions simply move the optimum too far for one step to be near machine precision.

**New criterion**, at the chosen l2 = 1, random 1%, all three seeds:

- the Newton model closes at least 90% of the parameter distance from the original to
  the exact retrained optimum (measured: 97.2% on seed 0), and
- the retained-data gradient norm falls by at least 10x (measured: 23x).

**Disclosure:** this criterion was set after the first measurement, before the protocol
freeze. The report states the original 100x threshold, the measured values and this
change.
