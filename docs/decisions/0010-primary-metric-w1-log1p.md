# 0010: Primary metric W1 of log(1 + loss), amending 0006

Status: **proposed** (27 Oct) by Nourhane, prepared with Claude Code, as her review of
decision 0006. Needs both: Nourhane ☐ Hiba ☐. Before the protocol freeze; dev condition only.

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
so one example at loss 15 outweighs hundreds near 0. On the dev trajectories (decision 0009),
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
4. **Re-select the dev-tuned settings under the new metric** before the freeze. Tuning rows
   keep per-example forget losses, so `forgetme.tune` can re-apply the metric offline. On the
   winners' trajectories the best checkpoint moves little: NegGrad+ from step 300 to 350;
   fine-tuning and SCRUB do not change.

## Disclosure

Like 0006, this changes the pre-registered primary metric after seeing dev data, before the
freeze. The report states the original KS criterion, the 0006 change, this amendment and
the numbers that motivated each step.
