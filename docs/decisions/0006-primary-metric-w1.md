# 0006: Primary metric W1 instead of KS; dev-tuned settings

Status: accepted (27 Oct), before the protocol freeze. Signed off by: Hiba ☑ Nourhane ☑ (28 Oct; amended by 0010)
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

Grid: 21 settings, each run to 2 epochs over the retained set, every 50-step checkpoint
scored (`configs/dev.yaml`, `results/summary/dev_tuning.csv`). Selection: smallest W1,
retained-probe accuracy at most 1 point below the original's (0.9964 -> floor 0.9864).

| Method | Setting | Budget (steps) | W1 | KS | Forget acc | Retain probe |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tune | lr 0.01 | 450 | 0.219 | 0.074 | 0.988 | 0.9924 |
| NegGrad+ | lr 0.01, beta 0.95 | 300 | 0.041 | 0.076 | 0.940 | 0.9920 |
| SCRUB | lr 0.02, max_epochs 1 | 550 | 0.189 | 0.062 | 0.976 | 0.9868 |
| *Original* | | | 0.236 | 0.088 | 0.996 | 0.9964 |
| *Second retrain (noise floor)* | | | 0.025 | 0.064 | 0.932 | |
| *Retrain (target)* | | | 0 | 0 | 0.938 | 0.9910 |

- These budgets are the **transferred fixed budget** of RQ7; E5 runs go to twice them
  (600, 900, 1,100 steps) with a checkpoint every 50 steps.
- SCRUB's winner sits at the retain-accuracy limit and fine-tuning barely moves: at this
  scale both stay far from retraining within 1 point of utility. NegGrad+ reaches the
  retrained forget accuracy; its W1 (0.041) is still above the noise floor (0.025).
- SCRUB at the authors' learning rate (5e-4) did not move at all (W1 0.23); the H5
  check against the authors' code on this condition is still to do.
