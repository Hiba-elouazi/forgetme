# 0012: Sensitivity analyses declared at the freeze

Status: **proposed** (28 Oct) by Nourhane, prepared with Claude Code. Needs both: Nourhane ☑
Hiba ☐. Declared before the freeze, so that reporting them later cannot be read as searching
for a favourable variant. None of them changes a primary rule or the verdict of the success
criterion (7.5), which is computed with the primary settings only.

## The primary analysis (for reference)

Primary metric W1 of log(1 + loss) (0010); MRS indicator: stratified AUC with class x
difficulty matching (0007); rules of 0008 + 0009, including the 1-point utility guard on the
1,000-example retained probe, which Hiba kept after E5 at 1% (0009 addendum).

## Declared sensitivity analyses

1. **Utility guard at 2 points** instead of 1, with everything else unchanged. It was proposed
   on dev evidence only, before any E5 number existed: decision draft at commit `ca9c3cf`
   (27 Oct, 13:14 UTC) and the review of #10 (13:57 UTC); the first E5 run was at 16:30 UTC.
   The dev evidence: probe accuracy moves 0.5–1.5 points between consecutive checks, the dev
   settings sit at the 1-point limit by construction, and a retrained model is itself about
   0.5 point below the original on retained data. On E5 at 1% the 1-point guard decides 19 of
   36 MRS outcomes on random sets and all six difficulty-matched NegGrad+ and SCRUB outcomes on
   atypical ones. This analysis separates **what the indicator does from what the guard does**.
   It is not a candidate for the primary rule. Hiba's reason for keeping 1 point (MRS must not
   accept more damage than each method's own dev tuning allows) stands.
2. **Raw W1** next to W1 of log(1 + loss), for the oracle arm and the criterion (0006 → 0010).
3. **The three other MRS variants**: tail x class x difficulty, AUC x class, tail x class (0007).
4. **Atypical sets from the global hardest quintile**, as one labelled exploratory cell if
   compute allows (0007, N6 inspection).

## How they are reported

In a separate table after the primary results, labelled "sensitivity (declared in 0012)".
A conclusion that holds under the primary settings but flips under one of these is
reported as fragile, with both numbers.
