# 0006: Primary metric W1 instead of KS; dev-tuned settings

Status: accepted (27 Oct), before the protocol freeze. Signed off by: Hiba ☑ Nourhane ☐
(Hiba asked for the recommended options; Nourhane confirms in review). Changes the
pre-registered primary metric of proposal section 6.4, so the report states it.

## Why KS had to go

Dev condition (random 1% = 500 examples, seed-0 original), measured 26-27 Oct:

| Metric (forget-set losses vs the retrained dev model) | Original | Second retrain (noise floor) | Noise 95th pct (bootstrap) | Signal / noise |
| --- | --- | --- | --- | --- |
| KS | 0.088 | 0.064 | 0.090 | 1.4x |
| **W1** | **0.236** | **0.025** | 0.075 | **9.5x** |
| Forget-error gap | 0.058 | 0.006 | 0.022 | 9.7x |
| Tail-share gap (H_cal 90th pct) | 0.076 | 0.012 | 0.032 | 6.3x |

KS could not tell the untouched original from a second retrain (0.088 inside the noise
band), so it would have called every method "as close as retraining". The first tuning
grid, selected by KS (`results/summary/dev_tuning_ks.csv`), shows the consequence: its
winners had KS at or below the noise floor (0.048-0.070) while their forget accuracy
was still 97.4-98.6% against 93.8% for retraining.

Same cause as decision 0005: the signal is in the high-loss tail, which a max-CDF-gap
statistic dilutes and a distance that weighs *how far* losses differ keeps.

## Decision

- **Primary metric: W1**, the 1-Wasserstein distance between the forget-set loss
  distributions of the unlearned and the retrained model (`evaluation/similarity.py`).
  Used for dev tuning, the oracle-chosen stopping point and the MRS success criterion.
- KS stays as a reported secondary metric next to W1, forget-error and tail-share gaps.
- Tuning rows keep per-example forget losses, so a metric can be re-applied offline.

## Dev-tuned settings (frozen; later arms vary only the stopping point)

FILLED IN FROM results/summary/dev_tuning.csv
