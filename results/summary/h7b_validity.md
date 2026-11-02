# H7b: does the indicator's |g| track the distance to retraining?

63 trajectories: 51 with a coefficient, 12 diverged. Descriptive (decision 0017): the reading "positive" was fixed after the curves were available.

Spearman correlation, across the checks of one trajectory, between |g_t| and the oracle distance (w1_log1p of forget-set losses to the retrained model, decision 0010): median [min, max] over seeds, and how many are positive. A positive correlation means the farther from retraining, the larger |g|. `clock` is the same coefficient for -step ("later checkpoints are closer"): |g| adds information only where it beats the clock, mostly where the distance overshoots. A trajectory without a coefficient is counted with its reason: `diverged` (decision 0015), `non-finite gap` (a finite distance but a non-finite |g|), `constant`, or `no w1_log1p` (recorded before it existed; no other metric is substituted).

| Condition | Method | mrs_classdiff_auc | mrs_classdiff_tail | mrs_class_auc | mrs_class_tail | clock |
| --- | --- | --- | --- | --- | --- | --- |
| e2_atypical_01 | finetune | +0.80 [+0.76, +0.92] (3 of 3 > 0) | +0.14 [+0.03, +0.77] (3 of 3 > 0) | -0.70 [-0.72, -0.58] (0 of 3 > 0) | -0.70 [-0.71, -0.13] (0 of 3 > 0) | +0.86 [+0.82, +0.91] (3 of 3 > 0) |
| e2_atypical_01 | neggrad_plus | +0.52 [+0.21, +0.71] (3 of 3 > 0) | +0.97 [+0.96, +0.97] (3 of 3 > 0) | +0.38 [+0.38, +0.39] (3 of 3 > 0) | +0.38 [+0.38, +0.42] (3 of 3 > 0) | -0.40 [-0.42, -0.38] (0 of 3 > 0) |
| e2_atypical_01 | scrub | +0.92 [+0.82, +0.96] (3 of 3 > 0) | +0.85 [+0.77, +0.86] (3 of 3 > 0) | -0.85 [-0.88, -0.78] (0 of 3 > 0) | -0.65 [-0.80, -0.57] (0 of 3 > 0) | +0.91 [+0.90, +0.92] (3 of 3 > 0) |
| e2_atypical_05 | finetune | +0.78 [+0.66, +0.93] (3 of 3 > 0) | +0.60 [+0.29, +0.66] (3 of 3 > 0) | -0.52 [-0.69, -0.47] (0 of 3 > 0) | -0.70 [-0.77, -0.65] (0 of 3 > 0) | +0.78 [+0.69, +0.91] (3 of 3 > 0) |
| e2_atypical_05 | neggrad_plus | +0.98 [+0.94, +0.99] (3 of 3 > 0) | +0.92 [+0.80, +0.97] (3 of 3 > 0) | -0.91 [-0.95, -0.90] (0 of 3 > 0) | -0.96 [-0.97, -0.90] (0 of 3 > 0) | +0.99 [+0.97, +0.99] (3 of 3 > 0) |
| e2_atypical_05 | scrub | none (3 diverged) | none (3 diverged) | none (3 diverged) | none (3 diverged) | none (3 diverged) |
| e2_atypical_10 | finetune | +0.87 [+0.87, +0.90] (3 of 3 > 0) | +0.77 [+0.55, +0.87] (3 of 3 > 0) | -0.77 [-0.79, -0.75] (0 of 3 > 0) | -0.70 [-0.95, -0.54] (0 of 3 > 0) | +0.86 [+0.85, +0.92] (3 of 3 > 0) |
| e2_atypical_10 | neggrad_plus | +0.95 [+0.82, +0.97] (3 of 3 > 0) | +0.90 [+0.81, +0.92] (3 of 3 > 0) | -0.85 [-0.90, -0.70] (0 of 3 > 0) | -0.92 [-0.95, -0.87] (0 of 3 > 0) | +0.97 [+0.94, +0.97] (3 of 3 > 0) |
| e2_atypical_10 | scrub | none (3 diverged) | none (3 diverged) | none (3 diverged) | none (3 diverged) | none (3 diverged) |
| e2_random_05 | finetune | +0.64 [+0.62, +0.79] (3 of 3 > 0) | +0.24 [-0.20, +0.32] (2 of 3 > 0) | +0.39 [+0.27, +0.50] (3 of 3 > 0) | +0.32 [+0.12, +0.56] (3 of 3 > 0) | +0.56 [+0.40, +0.68] (3 of 3 > 0) |
| e2_random_05 | neggrad_plus | +0.82 [+0.76, +0.91] (3 of 3 > 0) | +0.47 [+0.28, +0.87] (3 of 3 > 0) | +0.75 [+0.71, +0.83] (3 of 3 > 0) | +0.64 [+0.63, +0.78] (3 of 3 > 0) | +0.93 [+0.92, +0.99] (3 of 3 > 0) |
| e2_random_05 | scrub | none (3 diverged) | none (3 diverged) | none (3 diverged) | none (3 diverged) | none (3 diverged) |
| e2_random_10 | finetune | +0.70 [+0.16, +0.79] (3 of 3 > 0) | +0.44 [-0.25, +0.45] (2 of 3 > 0) | +0.68 [+0.10, +0.72] (3 of 3 > 0) | +0.43 [+0.25, +0.49] (3 of 3 > 0) | +0.82 [+0.31, +0.87] (3 of 3 > 0) |
| e2_random_10 | neggrad_plus | +0.80 [+0.63, +0.85] (3 of 3 > 0) | +0.34 [+0.17, +0.52] (3 of 3 > 0) | +0.64 [+0.58, +0.82] (3 of 3 > 0) | +0.62 [+0.53, +0.75] (3 of 3 > 0) | +0.91 [+0.85, +0.99] (3 of 3 > 0) |
| e2_random_10 | scrub | none (3 diverged) | none (3 diverged) | none (3 diverged) | none (3 diverged) | none (3 diverged) |
| e5_atypical | finetune | +0.87 [+0.83, +0.92] (3 of 3 > 0) | +0.25 [+0.03, +0.33] (3 of 3 > 0) | -0.66 [-0.72, -0.37] (0 of 3 > 0) | -0.65 [-0.66, -0.57] (0 of 3 > 0) | +0.86 [+0.81, +0.88] (3 of 3 > 0) |
| e5_atypical | neggrad_plus | +0.08 [-0.07, +0.41] (2 of 3 > 0) | +0.98 [+0.89, +0.99] (3 of 3 > 0) | +0.38 [+0.34, +0.51] (3 of 3 > 0) | +0.40 [+0.34, +0.59] (3 of 3 > 0) | -0.40 [-0.59, -0.34] (0 of 3 > 0) |
| e5_atypical | scrub | +0.89 [+0.83, +0.90] (3 of 3 > 0) | +0.77 [+0.76, +0.84] (3 of 3 > 0) | -0.65 [-0.78, -0.55] (0 of 3 > 0) | -0.81 [-0.81, -0.57] (0 of 3 > 0) | +0.83 [+0.82, +0.85] (3 of 3 > 0) |
| e5_random | finetune | +0.31 [-0.11, +0.62] (2 of 3 > 0) | +0.31 [-0.20, +0.36] (2 of 3 > 0) | -0.01 [-0.10, +0.41] (1 of 3 > 0) | +0.01 [-0.24, +0.38] (2 of 3 > 0) | +0.51 [+0.25, +0.77] (3 of 3 > 0) |
| e5_random | neggrad_plus | +0.46 [+0.20, +0.54] (3 of 3 > 0) | +0.85 [+0.84, +0.90] (3 of 3 > 0) | +0.41 [+0.20, +0.52] (3 of 3 > 0) | +0.52 [+0.50, +0.57] (3 of 3 > 0) | +0.48 [+0.08, +0.56] (3 of 3 > 0) |
| e5_random | scrub | +0.68 [+0.44, +0.71] (3 of 3 > 0) | +0.53 [+0.35, +0.54] (3 of 3 > 0) | +0.63 [+0.23, +0.65] (3 of 3 > 0) | +0.50 [+0.49, +0.61] (3 of 3 > 0) | +0.73 [+0.53, +0.76] (3 of 3 > 0) |

Pooled over every trajectory:

| Variant | Spearman, median [min, max] | beats the clock | beats the clock where the clock is below 0.5 |
| --- | --- | --- | --- |
| mrs_classdiff_auc | +0.79 [-0.11, +0.99] (49 of 51 > 0); 12 diverged | 21 of 51 | 8 of 11 |
| mrs_classdiff_tail | +0.66 [-0.25, +0.99] (48 of 51 > 0); 12 diverged | 11 of 51 | 9 of 11 |
| mrs_class_auc | -0.01 [-0.95, +0.83] (25 of 51 > 0); 12 diverged | 9 of 51 | 8 of 11 |
| mrs_class_tail | +0.01 [-0.97, +0.78] (26 of 51 > 0); 12 diverged | 10 of 51 | 8 of 11 |
| clock | +0.83 [-0.59, +0.99] (45 of 51 > 0); 12 diverged | – | – |

Unseen conditions only (E2 at 5% and 10%, not seen at the freeze):

| Variant | Spearman, median [min, max] | beats the clock | beats the clock where the clock is below 0.5 |
| --- | --- | --- | --- |
| mrs_classdiff_auc | +0.82 [+0.16, +0.99] (24 of 24 > 0); 12 diverged | 5 of 24 | 1 of 2 |
| mrs_classdiff_tail | +0.54 [-0.25, +0.97] (22 of 24 > 0); 12 diverged | 1 of 24 | 0 of 2 |
| mrs_class_auc | -0.19 [-0.95, +0.83] (12 of 24 > 0); 12 diverged | 1 of 24 | 1 of 2 |
| mrs_class_tail | -0.21 [-0.97, +0.78] (12 of 24 > 0); 12 diverged | 1 of 24 | 0 of 2 |
| clock | +0.91 [+0.31, +0.99] (24 of 24 > 0); 12 diverged | – | – |

## Reading (30 Oct, revised 31 Oct after Hiba's review)

Nourhane, prepared with Claude Code. Computed from the stored trajectories of E5 at 1% and
of the five E2 cells (#28); nothing was tuned on it. **Descriptive** (decision 0017): the
reading "positive" and the clock comparison were fixed after the curves were available.

1. **The primary variant (class x difficulty, AUC) is positive in 49 of 51 trajectories with
   a coefficient** (63 in all, 12 diverged), median +0.79. The two exceptions are
   e5_atypical NegGrad+ seed 2 (-0.07) and e5_random fine-tune seed 1 (-0.11). On the four
   unseen conditions it is positive in **24 of 24** (median +0.82); the lowest is
   e2_random_10 fine-tune seed 1 (+0.16). The per-condition ranges in the table are ranges
   over seeds; every seed is in `*_curves`.
2. **But a step counter does almost as well.** The clock (-step) is positive in 45 of 51
   trajectories (median +0.83) and in 24 of 24 unseen ones (median +0.91). Most trajectories
   approach retraining steadily, so any quantity that shrinks with time correlates. |g|
   beats the clock in only 21 of 51 trajectories (3 more are exact ties), and in 5 of the 24
   unseen ones. It adds ordering information where time orders the distance poorly (clock
   below 0.5; 11 trajectories, mostly NegGrad+ at 1%, which overshoots): there |g| beats the
   clock in 8 of 11. Example: E2 atypical 1% NegGrad+, |g| +0.71 / +0.52 / +0.21 against the
   clock's -0.40 / -0.38 / -0.42. Every variant beats a weak clock there (8 or 9 of 11; 6 of
   these 11 clocks are negative, 5 positive up to +0.48), so that comparison shows that |g|
   is not just time, not that one variant is better. A clock cannot stop a run (it has no
   level and no band); whether |g| sits at the right level is H7a.
3. **Class-only matching tracks the wrong thing on atypical sets.** On random sets at 5% and
   10% its medians are positive (AUC +0.39 to +0.75; tail down to +0.32, e2_random_05
   fine-tune; at random 1%, fine-tune's is -0.01 with AUC and +0.01 with the tail). On
   atypical sets at 5% and 10% they are negative for fine-tuning and NegGrad+ on every seed
   (SCRUB diverged; medians -0.52 to -0.96): its |g| grows as the model gets *closer* to
   retraining. Typical never-seen examples of the same class have lower losses than a
   retrained model gives atypical ones, so the class-only gap measures difficulty, not
   membership. This is H7d's mechanism, check by check; it explains why class-only MRS stops
   at the first check on all 12 atypical runs (`e5_unseen_conditions.md`).
4. **The weak spot is NegGrad+ at 1%** (medians +0.46 random and +0.08 atypical in E5; +0.52
   in E2 atypical 1%). There NegGrad+ overshoots: its closest checkpoint is at step 250-300
   at atypical 1% and 350-450 at random 1%, against 550-600 (at or near the cap) at 5% and
   10%, with one run at 450 (e2_random_10 seed 1). The AUC gap orders the late checkpoints
   poorly, while the tail statistic tracks them well (medians +0.85 to +0.98), as the dev
   trajectories already showed (0007, amendment). It is reported, not acted on: the primary
   variant is frozen.
5. **On the 12 diverged SCRUB runs, the indicator reads "matched".** Their losses are NaN
   and their probe accuracy is 0.07-0.12. With the AUC, |g| is at most 1.1e-16 at every
   check, inside the band (epsilon 0.011 for the primary variant, 0.013 for class-only AUC).
   With the tail statistic, |g| = epsilon = 0.1 exactly, which also counts as inside because
   the controller tests |g| <= epsilon. Without the utility guard, MRS would accept a broken
   model; with it, every MRS arm stops at the first check on "guard: utility" (96 of 96:
   four variants, two guards, 12 runs). A non-finite-loss check belongs before the
   indicator; it is a limitation of the frozen rule, not a change to it.

The E4 half (KLoM-lite per checkpoint) is specified in 0017 before any E4 checkpoint was
scored, and is measured from the cached E4 checkpoints (`e4_ensembles_h7b.md`, #35).
