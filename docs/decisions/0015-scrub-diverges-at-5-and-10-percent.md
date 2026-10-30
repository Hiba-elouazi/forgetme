# 0015: SCRUB's tuned max pass diverges at 5% and 10%; diverged runs are counted, never dropped

Status: **proposed** (29 Oct) by Hiba, prepared with Claude Code, from Nourhane's issue
#24. Signed: Hiba ☑ (29 Oct) Nourhane ☑ (30 Oct, review of #26). Written **after** one E2 row had been seen (atypical 5%,
seed 0, timing laptop) and before the rest of E2: the reporting rule below is therefore a
rule set after seeing data, and is disclosed as such. Nothing in the frozen protocol's
methods, settings or criterion changes.

## What happened

E2 on the timing laptop, cell atypical 5%, seed 0: the fixed-budget SCRUB model came out
at test accuracy 0.100 and forget accuracy 0.101 (chance); NegGrad+ on the same seed
reached 0.921 (issue #24).

**Mechanism** (Nourhane, reproduced independently in the cloud on main 9fd0d66, cached
seed-0 original, frozen setting: lr 0.02, `max_epochs` 1, batch 128). The first max pass
runs before any min-step, while the student equals the teacher (0013, point 2). KL(teacher
|| student) starts at float noise, but each max step multiplies it by about 6, so the pass
stays inert only while it is short:

| Forget set | Max batches | KL before each max step | After the pass |
| --- | --- | --- | --- |
| 1% (500) | 4 | 5e-8 to 1.6e-6 | finite; test accuracy 0.923 (cloud) |
| 5% (2,500) | 20 | 1e-5, 0.7, 130, 2e4, 3e10, ... NaN at batch 18 (cloud; 18 in #24) | NaN weights |
| 10% (5,000) | 40 | the same growth, NaN at batch 16 (cloud; 20 in #24, other draw) | NaN weights |

So 0013's statement that "max_epochs 1 takes no effective max-step" holds at 1% only. The
dev condition (1%) could not reveal it, and SCRUB v1 had the same number of max batches.
Fine-tuning and NegGrad+ are unaffected. E4 is unaffected: its forget sets are 200
examples (2 max batches; E4's SCRUB models reach test accuracy 0.902-0.903, #25).

## Decision

1. **E2 continues unchanged.** This is the confirmatory outcome under the frozen
   protocol: the dev-tuned SCRUB setting does not transfer to deletions of 5% and above.
   It is reported as a negative result with the mechanism above, and SCRUB at 5% and 10%
   is not re-tuned or re-run under another setting in the confirmatory analysis.
2. **Diverged runs are counted, never dropped** (reporting, H7). A run is *diverged* when
   a distance or score it reports is not finite (NaN weights give NaN losses).
   - Summaries show the mean [min, max] of the finite runs followed by "(k of n
     diverged)", or "diverged (n of n)"; a diverged run is never averaged or omitted.
   - **Success criterion (7.5):** a method with a diverged run in any condition does not
     meet the criterion; the verdict line names the diverged runs and gives the means over
     the others for information only. This is the conservative reading of "averaged over
     conditions": a run with no finite distance cannot close the gap.
   - MRS arms on a diverged trajectory are reported where they stopped, with the run
     counted as diverged. Checked on a synthetic all-NaN trajectory
     (`tests/test_stopping.py`): `forgetme.stopping` finishes and writes every arm, the
     fixed arm ends at its budget with a NaN distance, and every MRS variant stops at the
     first check on the utility guard.
3. **Description of our SCRUB** (amends 0013, point 2): "with the tuned single max epoch,
   the max pass is inert at 1% (500 forget examples) and diverges at 5% and 10%". The
   report's methods and limitations sections are corrected accordingly.
4. **Exploratory, decided after E2** (not part of the confirmatory analysis): SCRUB with
   `max_epochs` 0 at 5% and 10%, i.e. the distillation-regularized fine-tuning SCRUB was
   at 1%, would show whether the min-steps alone transfer once the unstable pass is
   removed. Labelled post hoc if run.

## Also found

`runner.refs()` trains a noise-floor retrain for **every** seed (for the paired-excess
intervals), not only seed 0, so E2 trains 15 + 15 retrains. At the timing laptop's pace
(19-20 min per retrain) E2 takes about 14-17 h; `docs/runbook-e2.md` is corrected (#21).

## Consequences

- `reporting/mvp.py` (`summarize`) and `reporting/e5.py` (`_fmt`, `criterion`) count
  diverged runs; tests in `tests/test_reporting.py`. `reporting/e2.py` (#23) uses the same
  `summarize`.
- E5 and E2 summaries name SCRUB's max pass as inert at 1% and diverging at 5% and 10%.
- Limitations and methods text: point 3 above, after #22 merges.
