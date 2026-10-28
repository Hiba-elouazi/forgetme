# 0009: Recalibrate the drift guard (amends 0008), and how "averaged" is computed

Status: accepted by Hiba (28 Oct) under the standing request to follow the recommended
option; Nourhane confirms in review of PR #10. Signed off by: Hiba ☑ Nourhane ☑ (28 Oct, with the 2-point utility guard as a declared
sensitivity analysis, 0012).
**Made after the first E5 run, disclosed as such.** Written before the second run.

## What went wrong in E5 v1 (`results/summary/e5_random_v1.md`)

0008's provisional drift guard was delta_M = 2 x |mean H_cal loss of the retrained dev
model minus the original's| = **0.0021**. Ordinary unlearning moves the mean reference
loss 5-20x more than that at the first check (0.009 to 0.043 on all nine runs, fine-tuning
included), partly as a one-check transient when the optimizer restarts. The guard fired at
the first check in 36 of 36 MRS cases and rewound to step 50, so every MRS variant became
"stop at the first checkpoint" and the criterion was NOT MET. 0008 itself named this case
("to revisit if the guard never or always fires"). The v1 result stays on record.

## Decision

Chosen by principle and calibrated on the dev condition only; no E5 arm outcome other
than "the guard fires at once" was used.

1. **delta_M = the largest reference drift that legitimate unlearning reaches on the dev
   condition**: over the three methods' dev runs (tuned settings, to the cap), the
   maximum drift up to each run's checkpoint closest to the retrained dev model (smallest
   W1). The oracle is allowed on the dev condition (6.4). Drift beyond what reaching the
   best dev point required is treated as damage.
2. **The drift guard needs `patience` consecutive checks** (2, as for the band), so a
   one-check transient does not fire it. The utility guard is unchanged.
3. **"Averaged over conditions" is a ratio of means**: gap closed =
   (W1_fixed − W1_MRS) / (W1_fixed − W1_oracle), each W1 averaged over seeds first. In v1,
   per-seed ratios reached −1072% because on one seed the fixed budget and the oracle
   nearly tie (0.075 vs 0.071). Decided before the v2 numbers.

Everything else in 0008 is unchanged (arms, band, charging, success criterion).

## Addendum (28 Oct, after E5 on random and atypical 1%)

The utility guard (1 point on the 1,000-example retained probe) decides most NegGrad+ and
SCRUB MRS outcomes on both conditions. Hiba decided to **keep it unchanged**: loosening it
would let MRS accept more damage than each method's own dev tuning allows, and changing
it now would tune the rule on evaluation results. The E2 grid runs with the rules above.
