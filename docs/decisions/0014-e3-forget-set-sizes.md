# 0014: E3 at random 5% and 10% (Newton removal's cost and closeness vs |F|)

Status: **proposed** (28 Oct) by Hiba, prepared with Claude Code, added to the protocol
before its freeze (PR #16). Signed: Hiba ☑ Nourhane ☑ (29 Oct, review of #16). Written before any E3 run
at 5% or 10%; nothing is tuned.

## Question

RQ5 predicts that for logistic regression "building the Hessian costs about as much as an
L-BFGS retrain, so Newton removal pays off only with a precomputed full-data Hessian, and
then its cost grows with forget-set size". The protocol ran E3 at random 1% only, and E2's
grid covers the CNN alone, so the second half of that prediction had no measurement.
H3's closeness to the exact retrained optimum was also measured at 1% only.

## Decision

Add two E3 cells, `configs/e3/random_05.yaml` and `configs/e3/random_10.yaml`: random 5%
(2,500) and 10% (5,000) of D_train, seeds 0-2, the same model block as E3 (L2 = 1.0), so
the original logistic regressions are reused. Methods: original, exact retrain, Newton
removal with the precomputed full-data Hessian. `python -m forgetme.reporting.build`
writes `results/summary/e3_sizes.md` (1%, 5%, 10%).

## Predictions, written before the runs

1. **Cost.** A removal request costs the forget set's Hessian (4.27 MFLOP per example)
   plus one Cholesky solve (2.55 GFLOP), from the FLOP counter (`hessian_flops`):
   about **4.7, 13.2 and 23.9 GFLOP** at 1%, 5% and 10%, i.e. about **2.2%, 6.3% and
   11.3%** of a retrain's 211 GFLOP (slightly more as a share, since a retrain on a
   smaller retained set costs a little less). With the 213-GFLOP precompute counted, a
   single request costs about as much as a retrain at every size, as RQ5 says. The cell
   checks the counter against these numbers and measures the seconds.
2. **Closeness.** One Newton step from the original optimum is a second-order
   approximation whose error grows with the size of the removal, so the share of the
   original-to-retrain distance it closes and the retained-gradient drop should both
   fall as |F| grows. No threshold is set: H3's thresholds (0004) were set at 1% and stay
   the 1% criterion; 5% and 10% are reported descriptively, with every seed.

## Consequences

- Protocol: E3 lists 1%, 5% and 10%; E3 at 5% and 10% is confirmatory (not seen at the
  freeze). The protocol is re-signed after this record, so it freezes with it.
- Compute: about 20 min in the cloud (logistic regression only); seconds for the report
  come from the timing laptop with the other timings (0002).
