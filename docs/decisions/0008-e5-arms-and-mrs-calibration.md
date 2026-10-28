# 0008: E5 stopping arms and the calibration of the MRS rules

Status: accepted by Hiba (28 Oct), BEFORE the first E5 run; Nourhane confirms in the review
of PR #10. Signed off by: Hiba ☑ Nourhane ☑ (28 Oct; utility guard: see 0012). Prepared with Claude Code. Fixes what section
7.3 leaves open, before any E5 number is read. **Drift guard and the averaging
rule amended by 0009** after the first run.

## Arms (`forgetme.stopping`, section 7.5)

All arms are read off ONE run per (seed, method) to the hard cap, twice the dev-tuned
budget, with a checkpoint every K = 50 steps. Per-example losses on F, H_cal and a fixed
1,000-example retained probe are stored at every checkpoint, so arms are replayed
without re-running unlearning.

| Arm | Checkpoint chosen | Charged compute |
| --- | --- | --- |
| fixed | last check at or before the dev-tuned budget (RQ7 baseline) | passes up to it |
| oracle | smallest W1 to the retrained model (upper bound, unavailable in practice) | passes up to it |
| scrub_r | after the full run, the check whose forget error is closest to the final model's class-matched H_cal error | full run + its forward passes |
| mrs_{class, classdiff}_{auc, tail} | `controller.replay_detail` on the indicator's gap | passes up to the DECISION check + monitor passes (F + H_cal + probe, 1/3 each, per check) |

A rewind ends at an earlier checkpoint but is charged up to the check that triggered it.
All four MRS variants are recorded because decision 0007 (which statistic) is open; the
report uses the one 0007 settles on and lists the others as sensitivity analysis.

## Calibration (section 7.3, rules 2 and 5), on the dev condition only

- **Band:** epsilon = max(tau of the run's first check, |g| of the retrained dev model
  for that variant). tau comes from the permutation test of each condition, so it shrinks
  with the forget-set size as section 7.3 intends.
- **Drift guard (provisional):** delta_M = 2 x |mean H_cal loss of the retrained dev model
  minus the original's|, i.e. twice the reference drift that seed noise alone produces.
  Section 7.3 only says "set on the dev condition"; this is the simplest rule that uses no
  oracle at evaluation time. To revisit if the guard never or always fires on E2.
- Patience 2 checks; utility guard at 1 point of retained-probe accuracy; hard cap at the
  end of the run.

## Success criterion (unchanged, proposal 7.5)

For at least two of the three methods, MRS with difficulty matching closes at least half
of the W1 gap between the fixed budget and the oracle arm, averaged over conditions,
without more compute than the fixed budget.
