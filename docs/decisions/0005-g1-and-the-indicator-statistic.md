# 0005: Gate G1 fails as written; the signal is in the tail

Status: accepted (26 Oct). Signed off by: Hiba ☑ Nourhane ☑ (Hiba accepted the
recommendation on 26 Oct under both owners' standing request to follow it; Nourhane
confirms in the review of PR #1). It touches the contribution (N8): the indicator
choice itself is still made on the dev condition and frozen at G2.

## What E1 shows (`python -m forgetme.reporting.gate_g1`, results/summary/gate_g1.csv)

Random 1% (500 examples) vs H_eval (5,000), 20 epochs, three seeds:

| Seed | AUC original [95%] | AUC retrain [95%] | G1 as written | Paired AUC diff [95%] | Tail share original / retrain | Paired tail diff [95%] |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.512 [0.487, 0.538] | 0.500 [0.473, 0.527] | fail | +0.012 [+0.002, +0.023] | 0.012 / 0.102 | [+0.066, +0.118] |
| 1 | 0.527 [0.501, 0.551] | 0.504 [0.476, 0.529] | fail | +0.023 [+0.012, +0.034] | 0.012 / 0.094 | [+0.050, +0.106] |
| 2 | 0.537 [0.515, 0.563] | 0.531 [0.506, 0.558] | fail | +0.006 [−0.005, +0.016] | 0.016 / 0.084 | [+0.040, +0.090] |

Tail share = fraction of forget examples whose loss exceeds the 90th percentile of
H_eval losses; it is 0.10 when forget and never-seen examples look alike.

**Memorization is present and large:** forget accuracy 99.8% vs 93-95% for the
retrained model, and only 1.2-1.6% of forget examples fall in H_eval's worst decile
against 8-10% for retraining. **The rank AUC hides it:** the signal sits in the ~7% of
never-seen examples the model gets wrong, while among correctly classified examples
members are no more confident than non-members. The proposal's G1 fallback (train
longer, drop weight decay) targets missing memorization, which is not the problem.

## Consequence for MRS

The indicator's g = stratified AUC − 1/2 inherits the weakness: for the ORIGINAL model
g ≈ 0.006-0.037, at or below its own tolerance tau ≈ 0.027 (500 forget vs 5,000
references). On random 1% it would accept the original model, so H7a ("rejects the
original model") is at risk before any unlearning runs.

## Proposal

1. **G1:** keep the result "fails as written" in the report. Re-state G1 as the paired
   tail test above (pass: interval excludes 0 on every seed; it does), and disclose
   that the restatement followed the first measurement.
2. **Indicator (Nourhane, N8):** evaluate a tail-sensitive gap next to the AUC gap, for
   example g_tail = (1 − q) − share of forget losses above the stratum's q-quantile of
   reference losses. It keeps the MRS sign convention (positive while forget examples
   still look like members, negative on overshoot) and has a binomial null. Decide
   between them on the dev condition only, and freeze the choice at G2.
3. Keep the AUC everywhere as a reported secondary metric; RQ4 (population vs
   per-example attacks) already predicts that population AUCs understate the signal.
