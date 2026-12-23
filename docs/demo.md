# Demo runbook (proposal 12.1, milestone M5)

About 10 minutes, offline, from cached models. It passes if it runs twice in rehearsal
without network access or errors (12.1); the rehearsal log is at the end.

## Before the day (on the demo laptop)

1. The cache must hold, for seeds 0-2, every model of `configs/e1_mvp.yaml` (random 1%)
   and `configs/e2/atypical_01.yaml` (atypical 1%), plus E5's curves and difficulty
   scores for both conditions. On the timing laptop, E1 (#18) and E2 (`docs/runbook-e2.md`)
   leave all of this in place. Check it, offline:

       python -m forgetme.demo configs/e1_mvp.yaml,configs/e5_random.yaml configs/e2/atypical_01.yaml,configs/e5_atypical.yaml

   It prints `ready` or one line per missing piece, and trains nothing. A missing model is
   filled by re-running that runner config (it loads everything already cached).
2. Measure step 3 on the demo laptop and write the time below. In the cloud (4 threads),
   NegGrad+ with MRS on E1 seed 0 stopped in band at step 350 in 62 s; SCRUB stopped at
   step 50 on the utility guard in 7.6 s (#20).
3. Switch the network off and start the page: `streamlit run app/streamlit_app.py`.

## Run of show

| Step (12.1) | On the page | What to say, with the numbers to expect |
| --- | --- | --- |
| 1. A cached original and its retrained reference, random 1% | Sidebar: `configs/e1_mvp.yaml`, seed 0 | The retrained model is the reference: same data minus the 500 examples, a fresh seed. |
| 2. Predefined deletion sets | Seed 0, 1 or 2 | Each seed is one predefined request with its own cached retrain. A custom set can be unlearned live, but its comparison with retraining needs an overnight retrain. |
| 3. A method stopped live by MRS; the others from cache | "Live run": NegGrad+ (the default), MRS, `configs/e5_random.yaml`, "Run MRS live" (the chart draws each check as MRS takes it) | Measured time: ___ s on this laptop. The plot shows the gap g per check falling into the band ±ε (0.027): on seed 0 it stops in band at step 350, where E5's replay of the same rule stopped, at 10.6% of a retrain's passes. Then SCRUB as the second example: the utility guard stops it at step 50. 12.1 names SCRUB here; NegGrad+ leads because our SCRUB takes no effective max-step at 1% (0013) and diverges at 5-10% (0015), so it shows MRS doing less. |
| 4. Side by side | "Side by side" cards (the live model's card is outlined in orange) and the "Losses" histograms | Forget and test accuracy, membership AUC (the retrained model's value is the target, not 0.5), cost in passes against retraining, and forgotten vs never-seen loss histograms. Say the noise floor: two retrains differ by W1 0.045 (E1). |
| 5. An atypical forget set | Sidebar: `configs/e2/atypical_01.yaml`; MRS with `configs/e5_atypical.yaml` | Where the methods fall short of retraining on hard examples (RQ6), from the E2 summary. |
| 6. History, config, one figure regenerated | "Provenance", then a terminal | Each row's config hash and git commit; then `python -m forgetme.reporting.build` rebuilds every summary and figure from `results/results.parquet`. |

Keep the claims as the report states them: MRS did not meet its pre-registered criterion
(E5) at 1%, on the four conditions not seen at the freeze (5% and 10%, #28), or pooled
over all six, in both versions of 0020 (#47), and nothing shown is a formal guarantee of
forgetting. Step 3 shows one run where the rule stops in band; it is an illustration of
the mechanism, not evidence for the criterion.

## If something goes wrong

- A red "not in the model cache" warning: the page still shows what is cached. Switch
  to another seed that the preflight reported ready.
- The live run refuses (missing curves, other condition): use the fixed-budget option,
  which needs only the cached original.
- The page does not start: show `results/summary/mvp.md` and the figures in
  `results/figures/`, which need no model.

## Rehearsal log (two clean runs needed)

| Date | Machine | Network off | Step 3 time | Errors | By |
| --- | --- | --- | --- | --- | --- |
| | | | | | |
| | | | | | |
