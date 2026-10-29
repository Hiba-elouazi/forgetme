# 0010: Primary metric W1 of log(1 + loss), amending 0006

Status: **proposed** (27 Oct, 13:37 UTC) by Nourhane, prepared with Claude Code, as her review
of decision 0006; **point 4 settled on 28 Oct** (budgets stay frozen, 19:32 UTC), then
checked on the full re-scored grid (28 Oct, 20:10 UTC; it stands). Accepted at the
freeze (28 Oct). Signed: Nourhane ☑ Hiba ☑. Proposed on dev data only, **before the first E5 run** (27 Oct, 16:30 UTC).

## Review of 0006

**Confirmed: KS has to go.** With five independent retrains on the dev condition, the
original model's KS distance to a retrain (smallest 0.088, median 0.096) lies *inside* the
retrain-vs-retrain spread (0.024–0.096): separation 0.92, below 1.

**Not confirmed: the size of W1's advantage.** 0006 reports signal/noise 9.5x from one
second retrain (noise floor W1 0.025). Over ten retrain pairs the noise floor ranges
0.030–0.077, median 0.051, and the ratio is 5.1x (Hiba's E1 noise floors were 0.037–0.049).
**One second retrain is a noisy reference.**

**New: raw W1 is carried by a handful of examples.** The 10 largest of 500 quantile gaps
carry 57% of W1, retrain vs retrain as well as original vs retrain. Cross-entropy is unbounded,
so one example at loss 15 outweighs hundreds near 0. On the dev trajectories (review of #10),
NegGrad+ pushes about 30 forget examples to losses of up to 42, where the retrained model never
exceeds 14. Raw W1 then triples while the other metrics barely move, which shifts the
oracle-chosen checkpoint and every comparison made with it.

## Measured (`python -m forgetme.evaluation.noise_floor configs/dev.yaml --extra 3`)

5 retrained models, 10 retrain-vs-retrain pairs (noise), original vs each retrain (signal);
`results/summary/dev_tuning_noise_floor.md`.

| Metric | Noise median [range] | Original median | Separation (min signal / max noise) | Median ratio |
| --- | --- | --- | --- | --- |
| W1, raw losses (0006) | 0.051 [0.030, 0.077] | 0.259 | 3.3 | 5.1x |
| **W1, log(1 + loss)** | **0.014 [0.006, 0.021]** | **0.097** | **4.6** | **6.8x** |
| W1, losses clipped at 5 | 0.032 [0.010, 0.043] | 0.204 | 4.7 | 6.3x |
| KS | 0.056 [0.024, 0.096] | 0.096 | 0.92 | 1.7x |

## Decision

1. **Primary metric: W1 between the distributions of log(1 + loss)** on the forget set,
   unlearned vs retrained. It separates the original from retraining better than raw W1
   (4.6 vs 3.3) and keeps W1's main property, sensitivity to *how far* losses move, but
   bounds the influence of exploding losses smoothly. Clipping at 5 separates about as well
   but needs an arbitrary threshold, so it is not chosen.
2. Raw W1 and KS stay as reported secondary metrics (KS for comparability with the proposal).
3. **"As close as retraining" is judged against a spread, not one draw.** The E2 noise-floor
   retrain stays one per cell (6.6), but the report also shows the dev spread above, and the
   paired-excess intervals of `evaluation/suite.py` include the noise floor's own
   example-level uncertainty.
4. **The dev-tuned settings and budgets stay frozen** (answer to Hiba's question at the
   freeze, 28 Oct; her recommendation). The metric changes how distances are *measured*
   (the oracle arm, the success criterion, the tables), not the methods. Three reasons:
   - re-selecting now would be a post hoc change: E1 and E5 at 1% have run with these
     settings and their results are known;
   - on dev it would barely move anything: on the tuned runs, the best checkpoint moves
     from step 300 to 350 for NegGrad+ (one check), and not at all for fine-tuning and SCRUB
     (*corrected by the full grid below: the winning setting changes for NegGrad+ and SCRUB,
     but by less than either metric can resolve*);
   - E5 stores per-example losses at every checkpoint, so measuring under the new metric
     replays the arms without training anything.

   To make the second point complete, the full tuning grid was re-scored under
   log(1 + loss) from the stored per-example forget losses; the changes of winner are
   disclosed in the next section. The settings are not changed.

## Full grid re-scored (28 Oct)

The 0006 tuning rows were produced in Hiba's Claude Code session and are not in the
repository, so the whole grid was re-run on a third machine (Nourhane's Claude Code
container: Linux, CPU, 2 threads; 21 settings, 336 checkpoints, 27 min with the dev
original and retrained models cached; SCRUB re-run as v2 after 0013) and re-scored
with `python -m forgetme.evaluation.rescore_tuning configs/dev.yaml --frozen
configs/e1_mvp.yaml` (`results/summary/dev_tuning_rescore_w1_log1p.md`). Other hardware gives
other weights (original model at raw W1 0.273 here, 0.236 in 0006), so this run is also a
replication of 0006.

1. **0006 replicates under raw W1.** The same three settings win (fine-tuning lr 0.01;
   NegGrad+ lr 0.01, beta 0.95; SCRUB lr 0.02, 1 max epoch), with the same budgets for
   fine-tuning (450) and NegGrad+ (300). For SCRUB, the grid was run again with the fixed
   SCRUB v2 of decision 0013 (#14's code, 8 settings, 128 checkpoints). It lands on 0013's
   setting and budget (lr 0.02, 1 max epoch, 774 steps: W1 0.231, retained probe 0.9888),
   which replicates 0013 on other weights. With SCRUB v1, 550 already broke the 1-point rule
   here (probe 0.9852 against a floor of 0.9868) and the admissible best was also 774.
2. **Under log(1 + loss), the winner changes for one method of three.** NegGrad+: beta
   0.95 at step 300 becomes beta 0.9 at step 150. SCRUB v2 keeps its setting and step (774).
   Fine-tuning keeps its setting; its best step moves from 450 to 774 on a flat curve (0.0959
   against 0.0948). The frozen NegGrad+ setting is the second best of 6 admissible settings
   under the new metric. With SCRUB v1, SCRUB's winner had changed too (to lr 0.005 with
   2 max epochs at step 400, a log1p gap of +0.0004 [−0.0123, +0.0114]); 0013 superseded it.
3. **Neither metric can tell the two winners apart.** Paired 95% bootstrap over the 500
   forget examples:

   | Method | log1p W1: raw-W1 winner minus log1p winner | raw W1: log1p winner minus raw-W1 winner |
   | --- | --- | --- |
   | Fine-tune | +0.0011 [−0.0074, +0.0093] | +0.0000 [−0.0132, +0.0149] |
   | NegGrad+ | +0.0027 [−0.0063, +0.0130] | +0.0162 [−0.0237, +0.0493] |
   | SCRUB v2 | 0 (same checkpoint) | 0 (same checkpoint) |

   Every interval contains 0. Every log1p gap (at most 0.003) is below the smallest of the
   ten retrain-vs-retrain distances on dev (0.006; median 0.014, table above), against 0.107
   for the untouched original. The frozen points themselves are all admissible here and give
   the same picture.

Point 4 stands: re-selecting would replace NegGrad+'s setting by one that no metric
distinguishes from it on dev, after E1 and E5 at 1% are known. What changes is how the
evidence is described: the winner changes for one method of three (two with SCRUB v1),
within noise; it is not "barely moves". Caveats: one dev set, one seed, one machine; the
intervals cover example sampling, not training randomness, whose scale is the
retrain-vs-retrain spread. SCRUB's budget sits at the cap of the grid and near the utility
limit on every machine that tuned it, so its retained accuracy in E1 and E2 (`acc_retain`)
is reported next to the 1-point rule.

The decision to keep the budgets (19:32 UTC) was taken before any number of this re-run
existed (rows from 19:33, summary at 19:59 UTC).

## Disclosure

Like 0006, this changes the pre-registered primary metric after seeing dev data, before the
freeze. It was proposed before any E5 number existed. E5 at 1% (seen at the freeze) is
re-scored under it and labelled non-confirmatory with the rest of E5 at 1%. The report states the original KS criterion, the 0006 change, this amendment and
the numbers that motivated each step.
