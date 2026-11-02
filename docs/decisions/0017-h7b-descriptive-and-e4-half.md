# 0017: H7b is reported descriptively, next to a clock baseline; its E4 half is specified before it is measured

Status: **proposed** (31 Oct) by Nourhane, prepared with Claude Code, from Hiba's review of
#30. Signed: Nourhane ☑ (31 Oct) Hiba ☑ (1 Nov, review of #30). Points 1 and 2 are written **after** the E5 and E2
curves had been seen and after #30's first reading: they are rules set after seeing data,
and are disclosed as such. Point 3 is written **before** any E4 checkpoint has been scored
by the indicator: it is a specification, not a reading. **Disclosure (31 Oct):** Hiba ran
`--h7b` on the cached E4 checkpoints while reviewing #35 (inference only), so the E4 half
has been seen; point 3 has not changed since, and any later change to it is post-data.

## Question

The protocol (section 7) states H7b as "across checkpoints, |g_t| rank-correlates with
oracle distance: loss-distribution distance to the retrained model in E2, KLoM-lite in E4",
but never says what "holds" means. #30 counted trajectories with a positive Spearman
coefficient and called that "H7b holds", a rule chosen after the curves were available.
Hiba's review showed why that rule is weak: a plain step counter (-step, "later checkpoints
are closer") is positive in 45 of 51 trajectories, and |g| beats it in only 21 of 51. The
E4 half was not measured: #30 said E4 scores final models only, but E4 keeps every
unlearning checkpoint (`artifacts/checkpoints/e4`).

## Decision

1. **E2/E5 half: descriptive.** Per trajectory and MRS variant, the Spearman coefficient
   between |g_t| and the primary distance (W1 of log(1 + loss), 0010), with the median,
   range, number positive, and every exception named. A trajectory without a coefficient
   is counted with its reason (`diverged`, `non-finite gap`, `constant`, `no <metric>`;
   `non-finite gap` listed after both signatures, review of #30: a status the code already
   reported, no rule change), never dropped, and no other metric is substituted for a
   missing one. No pass or fail threshold: the text says
   "positive in k of n", not "holds".
2. **A clock baseline is reported next to it:** the same coefficient for -step, and how
   often each variant's coefficient exceeds the clock's. The comparison where the clock is
   below 0.5, i.e. where time orders the distance poorly, mostly when NegGrad+ overshoots,
   is a cut chosen after seeing the curves (Hiba, #30) and is descriptive. The four unseen
   conditions (E2 at 5% and 10%) are reported separately.
3. **E4 half, specified now.** For each forget set (random, atypical) and method
   (fine-tune, NegGrad+, SCRUB), at step 0 (the 16 originals) and at every stored check of
   the 16 unlearned runs (every 50 steps and at the budget: 4, 3 and 7 checks for
   fine-tune, NegGrad+ and SCRUB at E4's budgets of 180, 120 and 310 steps):
   - **KLoM_t:** the median over the 200 forget points of KLoM-lite between the 16 models
     at that check and the 16 retrained models, cross-fitted 8 vs 8 exactly as in E4
     (`cross_halves`);
   - **G_t:** the mean over the 16 models of |g_t| for the primary variant (class x
     difficulty, AUC; 0007), computed as in E5: float64 forget and H_cal losses, strata
     from seed 0's difficulty scores (the scores that define E4's atypical set);
   - **reported:** one Spearman coefficient of G_t with KLoM_t per (forget set, method),
     the same for the clock (-step), and the coefficient pooled over all (forget set,
     method, check) points, step 0 counted once per forget set. The prediction is
     positive. With 4 to 8 points per trajectory
     (step 0 included) a single coefficient is coarse, so no threshold is set and every
     point is listed.
   - Nothing is trained: a missing checkpoint or model stops the tool before it writes.
     It runs where the E4 artifacts are cached: `python -m forgetme.e4
     configs/e4_ensembles.yaml --h7b`.
4. **G4's "H7b measured"** means points 1 and 3 are reported.

## Consequences

- `docs/protocol.md`, H7b: a pointer to this record.
- `results/summary/h7b_validity.md` (E2/E5) and `results/summary/e4_ensembles_h7b.md` (E4, #35).
- H7a, H7c, H7d and criterion 7.5 are unchanged.
