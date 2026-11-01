# 0019: H7a's band: how a condition's method-run bands combine, and a diverged run has none

Status: **proposed** (1 Nov) by Nourhane, prepared with Claude Code, from Hiba's review of
#31. Signed: Nourhane ☑ (1 Nov) Hiba ☐. Written **after** H7a's re-run on the timing
laptop had been seen: both rules below are post-data and are disclosed as such, and the
result is reported under both versions of the second rule. Nothing in MRS, E5, criterion
7.5 or H7b changes.

## Question

H7a asks whether "the indicator accepts the retrained model in at least 90% of draws and
rejects the original model". 0008 defines the band of one MRS run: epsilon = max(tau at
the run's first check, |g| of the retrained dev model). H7a scores a model that belongs to
no run, and each condition and seed has one run, and so one band, per method (fine-tuning,
NegGrad+, SCRUB). Neither the protocol nor 0008 says:

1. how those bands combine into one verdict;
2. what the band of a diverged run is. SCRUB diverged in all 12 runs at 5% and 10% (0015).
   Its tau then comes from the permutation null of a model with NaN weights, about 1e-16,
   so its epsilon is the dev term alone (0.0109 for the primary variant).

## Decision

1. **Combination: the strictest reading.** A draw is *accepted* if |g| <= the band of every
   method run of its condition and seed. It is *rejected* if g is above every band, and
   *overshoot* if g is below minus every band. Anything else is *mixed*: reported, and
   counted as not accepted. A favourable method's band can therefore never make a draw
   look calibrated. This rule was written into #31's code before the laptop re-run;
   recording it here is post-data only in that the protocol had not defined it.
2. **A diverged run has no band.** A run whose distances are not finite (0015) is left out
   of the combination. This was decided **after** the first table of the re-run (commit
   8416354) had been seen with those bands included.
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
- `forgetme.calibrate.h7a`: `verdict` (point 1) and `bands` (point 2). The report reads
  the bands again from the stored curves.
- The H7a verdict for the primary variant, "met as a point estimate, not with confidence"
  (34 of 36; 95% CI 81-99%), holds only under point 2. Under the included version it is 28
  of 36 (78%) and not met.
