# H7b: does the indicator's |g| track the distance to retraining?

Spearman correlation, across the checks of one trajectory, between |g_t| and the oracle distance (w1_log1p of forget-set losses to the retrained model, decision 0010): median [min, max] over seeds, and how many are positive. H7b expects a positive correlation: the farther from retraining, the larger |g|. A diverged run (decision 0015) has no coefficient and is counted as undefined.

| Condition | Method | mrs_classdiff_auc | mrs_classdiff_tail | mrs_class_auc | mrs_class_tail |
| --- | --- | --- | --- | --- | --- |
| e2_atypical_01 | finetune | +0.80 [+0.76, +0.92] (3 of 3 > 0) | +0.14 [+0.03, +0.77] (3 of 3 > 0) | -0.70 [-0.72, -0.58] (0 of 3 > 0) | -0.70 [-0.71, -0.13] (0 of 3 > 0) |
| e2_atypical_01 | neggrad_plus | +0.52 [+0.21, +0.71] (3 of 3 > 0) | +0.97 [+0.96, +0.97] (3 of 3 > 0) | +0.38 [+0.38, +0.39] (3 of 3 > 0) | +0.38 [+0.38, +0.42] (3 of 3 > 0) |
| e2_atypical_01 | scrub | +0.92 [+0.82, +0.96] (3 of 3 > 0) | +0.85 [+0.77, +0.86] (3 of 3 > 0) | -0.85 [-0.88, -0.78] (0 of 3 > 0) | -0.65 [-0.80, -0.57] (0 of 3 > 0) |
| e2_atypical_05 | finetune | +0.78 [+0.66, +0.93] (3 of 3 > 0) | +0.60 [+0.29, +0.66] (3 of 3 > 0) | -0.52 [-0.69, -0.47] (0 of 3 > 0) | -0.70 [-0.77, -0.65] (0 of 3 > 0) |
| e2_atypical_05 | neggrad_plus | +0.98 [+0.94, +0.99] (3 of 3 > 0) | +0.92 [+0.80, +0.97] (3 of 3 > 0) | -0.91 [-0.95, -0.90] (0 of 3 > 0) | -0.96 [-0.97, -0.90] (0 of 3 > 0) |
| e2_atypical_05 | scrub | undefined (3 of 3) | undefined (3 of 3) | undefined (3 of 3) | undefined (3 of 3) |
| e2_atypical_10 | finetune | +0.87 [+0.87, +0.90] (3 of 3 > 0) | +0.77 [+0.55, +0.87] (3 of 3 > 0) | -0.77 [-0.79, -0.75] (0 of 3 > 0) | -0.70 [-0.95, -0.54] (0 of 3 > 0) |
| e2_atypical_10 | neggrad_plus | +0.95 [+0.82, +0.97] (3 of 3 > 0) | +0.90 [+0.81, +0.92] (3 of 3 > 0) | -0.85 [-0.90, -0.70] (0 of 3 > 0) | -0.92 [-0.95, -0.87] (0 of 3 > 0) |
| e2_atypical_10 | scrub | undefined (3 of 3) | undefined (3 of 3) | undefined (3 of 3) | undefined (3 of 3) |
| e2_random_05 | finetune | +0.64 [+0.62, +0.79] (3 of 3 > 0) | +0.24 [-0.20, +0.32] (2 of 3 > 0) | +0.39 [+0.27, +0.50] (3 of 3 > 0) | +0.32 [+0.12, +0.56] (3 of 3 > 0) |
| e2_random_05 | neggrad_plus | +0.82 [+0.76, +0.91] (3 of 3 > 0) | +0.47 [+0.28, +0.87] (3 of 3 > 0) | +0.75 [+0.71, +0.83] (3 of 3 > 0) | +0.64 [+0.63, +0.78] (3 of 3 > 0) |
| e2_random_05 | scrub | undefined (3 of 3) | undefined (3 of 3) | undefined (3 of 3) | undefined (3 of 3) |
| e2_random_10 | finetune | +0.70 [+0.16, +0.79] (3 of 3 > 0) | +0.44 [-0.25, +0.45] (2 of 3 > 0) | +0.68 [+0.10, +0.72] (3 of 3 > 0) | +0.43 [+0.25, +0.49] (3 of 3 > 0) |
| e2_random_10 | neggrad_plus | +0.80 [+0.63, +0.85] (3 of 3 > 0) | +0.34 [+0.17, +0.52] (3 of 3 > 0) | +0.64 [+0.58, +0.82] (3 of 3 > 0) | +0.62 [+0.53, +0.75] (3 of 3 > 0) |
| e2_random_10 | scrub | undefined (3 of 3) | undefined (3 of 3) | undefined (3 of 3) | undefined (3 of 3) |
| e5_atypical | finetune | +0.87 [+0.83, +0.92] (3 of 3 > 0) | +0.25 [+0.03, +0.33] (3 of 3 > 0) | -0.66 [-0.72, -0.37] (0 of 3 > 0) | -0.65 [-0.66, -0.57] (0 of 3 > 0) |
| e5_atypical | neggrad_plus | +0.08 [-0.07, +0.41] (2 of 3 > 0) | +0.98 [+0.89, +0.99] (3 of 3 > 0) | +0.38 [+0.34, +0.51] (3 of 3 > 0) | +0.40 [+0.34, +0.59] (3 of 3 > 0) |
| e5_atypical | scrub | +0.89 [+0.83, +0.90] (3 of 3 > 0) | +0.77 [+0.76, +0.84] (3 of 3 > 0) | -0.65 [-0.78, -0.55] (0 of 3 > 0) | -0.81 [-0.81, -0.57] (0 of 3 > 0) |
| e5_random | finetune | +0.31 [-0.11, +0.62] (2 of 3 > 0) | +0.31 [-0.20, +0.36] (2 of 3 > 0) | -0.01 [-0.10, +0.41] (1 of 3 > 0) | +0.01 [-0.24, +0.38] (2 of 3 > 0) |
| e5_random | neggrad_plus | +0.46 [+0.20, +0.54] (3 of 3 > 0) | +0.85 [+0.84, +0.90] (3 of 3 > 0) | +0.41 [+0.20, +0.52] (3 of 3 > 0) | +0.52 [+0.50, +0.57] (3 of 3 > 0) |
| e5_random | scrub | +0.68 [+0.44, +0.71] (3 of 3 > 0) | +0.53 [+0.35, +0.54] (3 of 3 > 0) | +0.63 [+0.23, +0.65] (3 of 3 > 0) | +0.50 [+0.49, +0.61] (3 of 3 > 0) |

Pooled over every trajectory:

| Variant | Spearman |
| --- | --- |
| mrs_classdiff_auc | +0.79 [-0.11, +0.99] (49 of 51 > 0); 12 undefined |
| mrs_classdiff_tail | +0.66 [-0.25, +0.99] (48 of 51 > 0); 12 undefined |
| mrs_class_auc | -0.01 [-0.95, +0.83] (25 of 51 > 0); 12 undefined |
| mrs_class_tail | +0.01 [-0.97, +0.78] (26 of 51 > 0); 12 undefined |

## Reading (30 Oct)

Nourhane, prepared with Claude Code. Computed from the stored trajectories of E5 at 1% and of
the five E2 cells (#28), so the four unseen conditions are included; nothing was tuned on it.

1. **H7b holds for the primary variant (class x difficulty, AUC).** Its |g_t| rank-correlates
   positively with the distance to retraining in **49 of 51** trajectories (median +0.79).
   On the unseen conditions it is +0.80 to +0.98 for NegGrad+ and +0.64 to +0.87 for
   fine-tuning: the farther a checkpoint is from retraining, the larger the gap the
   indicator reports.
2. **Class-only matching tracks the wrong thing on atypical sets.** On random sets its
   correlation is positive (+0.39 to +0.75). On atypical sets at 5% and 10% it is strongly
   negative for every method (-0.52 to -0.96): its |g| grows as the model gets *closer* to
   retraining. Typical never-seen examples of the same class have lower losses than a
   retrained model gives atypical ones, so the class-only gap measures difficulty, not
   membership. This is H7d's mechanism, measured check by check; it explains why class-only
   MRS stops at the first check on all 12 atypical runs (`e5_unseen_conditions.md`).
3. **The weak spot is NegGrad+ at 1%** (+0.46 random, +0.08 atypical in E5; +0.52 in E2
   atypical 1%). There NegGrad+ reaches its best checkpoint early (around step 250) and
   overshoots, and the AUC gap orders the late checkpoints poorly. The tail statistic
   tracks those trajectories well (+0.85 to +0.98), as the dev trajectories already showed
   (0007, amendment). It is reported, not acted on: the primary variant is frozen.
4. **SCRUB at 5% and 10% has no coefficient** (12 diverged runs, decision 0015).

H7b says |g| orders checkpoints the way the oracle does; it does not say that the band
epsilon sits at the right place on that scale. That is H7a (calibration: the indicator must
accept independently retrained models), which needs the cached retrained models of each
condition and is measured separately. H7b's E4 half (KLoM-lite per checkpoint) is not
measured: E4 scores final models only.
