# 0012: Sensitivity analyses declared at the freeze

Status: **proposed** (28 Oct) by Nourhane, prepared with Claude Code. Accepted at the freeze (28 Oct).
Signed: Nourhane ☑ Hiba ☑. Declared before the freeze, so that reporting them later cannot be read as searching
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

## Considered and not added (28 Oct): SCRUB with effective max-steps

After 0013 showed that SCRUB with `max_epochs` 1 takes no effective max-step, a SCRUB arm
whose max-steps do act was considered (review of #14). Dev check on the SCRUB v2 grid
(Nourhane's container, the 0010 re-run): with `max_epochs` 2, the best admissible W1 is
0.238 (lr 0.02, step 250) at a 2-point utility rule and 0.247 (lr 0.005, step 400) at 1 point,
against 0.225 and 0.231 for `max_epochs` 1. Effective max-steps get closer to retraining only
by losing about 9 points of retained-probe accuracy (W1 0.150, probe 0.908, lr 0.02 at the
cap; Hiba's grid in 0013 shows the same, 0.142 at 11 points). Under either utility rule,
the arm would therefore be a dominated setting, not a different mechanism to study. It is not
added. The report states the trade-off in one line next to "SCRUB (max_epochs 1)".
