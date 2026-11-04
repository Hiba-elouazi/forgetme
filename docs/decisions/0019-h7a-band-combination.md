# 0019: H7a's band: how a condition's method-run bands combine, and a diverged run has none

Status: **accepted** (2 Nov); proposed (1 Nov) by Nourhane, prepared with Claude Code, from
Hiba's review of #31. Signed: Nourhane ☑ (1 Nov) Hiba ☑ (2 Nov, review of #31). Written **after** H7a's
re-run on the timing laptop had been seen: both rules below are post-data and are disclosed
as such, and the result is reported under both versions of the second rule. Nothing in MRS,
E5, criterion 7.5 or H7b changes.

## Question

H7a asks whether "the indicator accepts the retrained model in at least 90% of draws and
rejects the original model". 0008 defines the band of one MRS run: epsilon = max(tau at
the run's first check, |g| of the retrained dev model). H7a scores a model that belongs to
no run, and each condition and seed has one run, and so one band, per method (fine-tuning,
NegGrad+, SCRUB). Neither the protocol nor 0008 says:

1. how those bands combine into one verdict;
2. what the band of a diverged run is. SCRUB diverged in all 12 runs at 5% and 10% (0015).
   Its tau then comes from the permutation null of a model with NaN weights. For the AUC
   variants, its tau is 0 to 1.1e-16 and its epsilon is the dev term alone (0.0109 for the
   primary variant, 0.0132 for class-only AUC); for the tail variants, tau, g and epsilon
   are all 0.1. The indicator itself cannot see the divergence: on those models its AUC g
   is 0 to ±1.1e-16, and its tail g equals the band.

## Decision

1. **Combination: the strictest reading.** A draw is *accepted* if |g| <= the band of every
   method run of its condition and seed. It is *rejected* if g is above every band, and
   *overshoot* if g is below minus every band. Anything else is *mixed*: reported, and
   counted as not accepted. A favourable method's band can therefore never make a draw
   look calibrated. It is post-data too: it was written into #31's code (07f675a, 31 Oct)
   after the 30 Oct run (c031fbc, 34 of 36 with the scored model's own tau in each band)
   and Hiba's first review (30 Oct) had been seen, and before the re-run (8416354).
2. **A diverged run has no band.** A run whose distances are not finite (0015) is left out
   of the combination. "Diverged" is read from the run's `w1_log1p` series (`h7a.diverged`),
   not from the indicator. This was decided **after** the first table of the re-run (commit
   8416354) had been seen with those bands included.
   - **Direction.** Rule 1 can only make acceptance harder. Rule 2 works the other way: for
     the AUC variants it removes the strictest band (0.0109), and that is what moves the
     primary result from 28 of 36 (not met) to 34 of 36 (met as a point estimate). For the
     tail variants it removes the widest band (0.1), which moves originals rejected from 5
     to 17 of 18 (class x difficulty) and from 3 to 9 (class only).
   - **Relation to 0015.** This amends 0015 point 2 for H7a only: H7a scores no diverged
     model, the 12 SCRUB runs stay counted as diverged in E2, E5 and 7.5, and only their
     bands are unused.
3. **Both versions are reported** (`h7a_calibration.md`, reading):

   | Variant | Retrained accepted, diverged bands left out | Included (8416354) | Originals rejected, left out | Included |
   | --- | --- | --- | --- | --- |
   | class x difficulty, AUC (primary) | **34 of 36** | 28 of 36 | 18 of 18 | 18 of 18 |
   | class x difficulty, tail | 35 of 36 | 35 of 36 | 17 of 18 | 5 of 18 |
   | class only, AUC | 18 of 36 | 18 of 36 | 8 of 18 | 8 of 18 |
   | class only, tail | 17 of 36 | 17 of 36 | 9 of 18 | 3 of 18 |

   With diverged bands left out, no verdict is "mixed": every draw gets the same verdict
   under each remaining method's band.
4. **E1's band comes from E5 at random 1%** (`e5_random`, the cloud run). It has the same
   forget sets and strata as E1. The dev model's g and the tau in that band come from cloud
   models, while E1's scores come from the timing laptop's models. For the AUC, tau depends
   almost only on stratum sizes, so this is very likely harmless, but it is a mix of
   machines.

## Consequences

- `docs/protocol.md`, H7a: a pointer to this record.
- 0015 point 2 ("counted, never dropped"): amended for H7a's bands only (point 2 above).
- `forgetme.calibrate.h7a`: `verdict` (point 1) and `bands` (point 2). The report reads
  the bands again from the stored curves.
- The H7a verdict for the primary variant, "met as a point estimate, not with confidence"
  (34 of 36; 95% CI 81-99%), holds only under point 2. Under the included version it is 28
  of 36 (78%) and not met.
