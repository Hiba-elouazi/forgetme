# 0009: MRS calibration on the dev condition (K, epsilon, delta_M, utility guard)

Status: **proposed** (27 Oct) by Nourhane, prepared with Claude Code. Needs both: Nourhane ☐
(indicator) Hiba ☐ (controller). It fills the MRS line of `docs/protocol.md` before the
freeze, using the dev condition only, as section 7.3 prescribes.

## What was run

`python -m forgetme.calibrate.trajectory configs/mrs_dev.yaml`: fine-tuning, NegGrad+ and SCRUB
with their dev-tuned settings (decision 0006), each run to its cap of twice the tuned budget,
with a checkpoint every 50 steps (52 checkpoints in all). At every checkpoint: the three
indicator variants of decision 0007 (g, tau), the reference drift, the accuracy on a fixed
1,000-example retained probe, and three oracle distances to the retrained dev model (W1 of
the losses, W1 of log(1 + loss), forget-accuracy gap). Full tables:
`results/summary/mrs_dev.md`; per-checkpoint rows: `results/mrs_dev_trajectories.jsonl`
(local).

## What the trajectories show

- **Only NegGrad+ moves the forget set toward retraining.** Fine-tuning and SCRUB, at their
  dev-tuned settings, keep forget accuracy at 97–99% (retrained: 93%) and W1 within 10% of
  the original's for the whole run, up to twice the budget. MRS never declares them done,
  which is correct. Hiba's E1 table shows the same (forget accuracy 99.3% and 98.4% vs 93.9%).
- **NegGrad+ overshoots.** The checkpoint closest to retraining is step 300 by raw W1, 350 by
  W1 of log(1 + loss), and 450 by forget accuracy. After step 400, about 30 forget
  examples reach losses up to 42, where the retrained model never exceeds 14. Raw W1 is
  dominated by them and triples, while the bounded metrics rise only mildly.
- **The pre-registered indicator (stratified AUC, class x difficulty) falls monotonically
  through the optimum** (0.068 to 0.014) and never goes negative, so the overshoot rule
  cannot fire. A rank statistic is dominated by the bulk of F; the overshoot happens in a
  tail of a few dozen examples. With the band alone it stops at step 500 (W1 0.49 / log1p
  0.071), after the optimum.
- **The tail gap (decision 0005) stops at step 350** (W1 0.112 / log1p 0.035 / accuracy gap
  0.020), close to the optimum under all three metrics. The class-only AUC stops at 400.
- **H7b on dev** (Spearman of |g| with W1 across checkpoints): fine-tuning +0.33, SCRUB
  +0.53 and NegGrad+ −0.45 for the AUC class x difficulty; +0.26, +0.70 and −0.34 for the
  tail gap. NegGrad+ is negative because |g| is monotone while W1 is U-shaped.

## Proposed settings (fill the MRS line of the protocol)

| Setting | Value | Reason |
| --- | --- | --- |
| K (steps between checks) | 50, **to confirm against its cost** | As placed in 7.3 (0.13 epoch on D_train). A check scores about 6,500 examples (F, the references in the strata F occupies, which with 50 class x difficulty strata is nearly all 5,000 of H_cal, and the probe): about 2,170 pass-equivalents. Fifty steps cost 6,400 passes for fine-tuning and about 12,800 for NegGrad+, so monitoring adds **about 34% and 17%** (SCRUB in between). H7c compares at equal compute, so this overhead counts against MRS. K = 100 halves it, at the cost of coarser stops; subsampling the references to 2,000 cuts it by about 45% but widens tau |
| epsilon | max(tau of the condition, 0.007) | 7.3 rule 2: tau by permutation at each condition's forget-set size (0.026 at n = 500; it shrinks with n), and 0.007 = \|g\| of the dev retrained model under the AUC class x difficulty |
| delta_M (reference drift guard) | 0.03 | Just above the largest drift seen up to the dev-tuned budget on any method (0.027); NegGrad+ crosses it at step 450, past its optimum |
| Utility guard (rule 6) | **2 points** on the 1,000-example probe (proposal: 1 point) | At 1 point the guard fires spuriously: it stops SCRUB at step 150 and fine-tuning would sit at the edge. The probe accuracy moves by 0.5–1.5 points from one check to the next, and the dev-tuned settings were themselves selected at a 1-point retained-accuracy loss (on 5,000 examples), so a 1-point guard sits inside that noise |
| Hard cap | 2 x the dev-tuned budget | Unchanged (rule 7) |

Replayed on the dev trajectories with these settings: fine-tuning runs to the cap (never in
band); NegGrad+ stops at 450 under the AUC class x difficulty (drift guard), at 400 under the
class-only AUC and at 350 under the tail gap; SCRUB stops at 450 under both AUC variants (drift
guard, rewinding to its smallest |g|; W1 0.234 against 0.219 at the best checkpoint, after
450 of 1,100 steps) and at 900 under the tail gap.

## What this does NOT change

- The pre-registered MRS arms stay as in 7.5 (AUC with class matching; AUC with class and
  difficulty matching). The tail gap is added as a third arm, declared now, before E5.
  One method moving on one dev forget set is too little to swap the primary indicator.
- The observation that a rank-based indicator cannot see tail overshoot becomes a stated
  expectation for E5: "on methods that overshoot, the tail-gap arm stops closer to the oracle
  pick than the AUC arms". It was formed on dev and is labelled so.
- The primary metric question (raw W1 is dominated by a few exploding losses) is handled
  separately, with the retrain-vs-retrain study of `evaluation/noise_floor.py`.

## Note for Hiba (H2, H5)

At the dev-tuned settings, fine-tuning and SCRUB barely forget, even at twice the budget.
That matches the E1 table, and it may be the honest result at "at most 1 point of
retained-accuracy loss". Before the freeze, check whether the tuning grid gave them a fair
chance (for example SCRUB with more max-epochs). Otherwise the comparison mostly concerns
NegGrad+.
