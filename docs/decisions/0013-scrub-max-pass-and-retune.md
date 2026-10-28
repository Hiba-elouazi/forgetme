# 0013: SCRUB's max pass covers the whole forget set (v2); SCRUB re-tuned on dev

Status: **proposed** (28 Oct) by Hiba, prepared with Claude Code; Hiba chose "fix and
re-tune". Signed: Hiba ☑ Nourhane ☑ (28 Oct, review of #14). Found by the H5 check against the authors' code,
**after** E1 and E5 at 1% had been computed with the bug (cloud), **before** any E2 or E4
run and before the protocol freeze. The re-tune used the dev condition only, with the
unchanged grid and selection rule (0006).

Numbered 0013: 0010-0012 are Nourhane's (log1p W1, E4 budgets, declared sensitivity
analyses, on #11). First drafted as 0011 in PR #14.

## What the H5 check found

The authors' code (github.com/meghdadk/SCRUB, commit 98ffb11: `train_distill`,
`DistillKL`, large_scale_unlearning.ipynb) was compared with `unlearning/scrub.py` line by
line. Losses, the T^2 scaling, alpha/gamma, the order (max pass over F, then a min pass
over the retained set, max passes in the first `msteps` epochs), the optimizer (SGD,
momentum 0.9, weight decay 5e-4) and the constant learning rate within 3 epochs all
match. A test now replays the batches our loop draws through a transcription of their
loop and gets the same weights to 1e-6.

1. **Bug: the max pass did not cover F.** It drew batches from the endless stream, which
   drops a pass's last partial batch and reshuffles. At 500 forget examples one max pass
   reached 82.7% of F on average (80.0% at worst over 200 draws); 97.4% at 2,500; 99.8%
   at 5,000. The authors' DataLoader visits every example once. **Fix (SCRUB v2):** the
   max pass is one full pass over F, last batch partial.
2. **Not a bug, but it changes how our SCRUB should be described: the first max pass is
   inert.** In epoch 1 it runs before any min-step, when the student equals the teacher;
   KL(teacher || student) is then at its minimum and its gradient is zero (measured:
   1e-6 of a cross-entropy gradient, float32 rounding; test added). This holds in the
   authors' order too. **With max_epochs 1, SCRUB never takes an effective max-step**: it
   is then distillation-regularized fine-tuning (gamma CE + alpha KL to the original).
   Max-steps act only from the second max epoch on. The report says so wherever SCRUB's
   results are discussed, and labels it "SCRUB (max_epochs 1)" in tables and figures.
3. **Batch sizes differ.** Their loaders use a forget batch of 512 and a retained batch of
   256; ours use 128 for every method, so that methods are compared at equal batch size.
   `forget_batch_size` and `batch_size` reproduce theirs.

## The authors' configuration on our dev condition

`configs/dev_scrub_authors.yaml` (lr 5e-4, 3 epochs, max-steps in the first 2, batches
512 / 256): W1 to the retrained dev model **0.2352**, against 0.2355 for the original and
a noise floor of 0.0247; forget accuracy 0.996, unchanged. At this scale and learning rate
SCRUB does not move, which is why 0006 had to go to lr 0.02.

## Re-tune (dev condition only; `results/summary/dev_tuning.csv`)

Same grid (lr 5e-4 to 2e-2, max_epochs 1 or 2, two epochs to the cap, a check every 50
steps), same rule (smallest W1 subject to at most 1 point of retained-probe accuracy lost).
Rows of v1 are kept in `results/dev_tuning.jsonl` but no longer selectable.

| | Setting | Budget | W1 | Retained probe |
| --- | --- | --- | --- | --- |
| v1 (0006) | lr 0.02, max_epochs 1 | 550 steps | 0.189 | 0.987 |
| **v2 (this record)** | **lr 0.02, max_epochs 1** | **774 steps** | **0.192** | **0.987** |

- Settings with max_epochs 1 give the same W1 under v1 and v2 within 0.003, as point 2
  predicts; the remaining differences come from the batch order.
- **Selected under raw W1 (0006), as every frozen setting was.** Decision 0010 (primary
  metric W1 of log(1 + loss), on #11) keeps the budgets tuned under raw W1 and does not
  re-select them under the new metric (its point 4); this re-tune applies the same 0006
  rule to the fixed method, so SCRUB's budget is set exactly as the others were.
  Nourhane's independent re-run of the dev grid (#11, SCRUB v1, raw W1) also lands on
  774 steps, because 550 breaks the 1-point rule on her weights.
- The rule's choice moved from 550 to 774 steps on a noisy curve: at step 550, v2 has
  the smaller W1 (0.184) but loses 1.24 points of probe accuracy, just past the limit.
  The W1 values involved differ by 0.003-0.008, a fraction of the noise floor (0.025):
  **the budget is a near-tie, and is reported as one.** The rule was applied as written
  rather than overridden after seeing its result.
- The grid's cap is 774 steps (2 epochs), so the selected budget sits at the cap; the
  RQ7 hard cap (2x, 1,548 steps) lets MRS go further.
- Max_epochs 2 (where max-steps do act) at lr 0.02 reaches W1 0.142 but loses 11 points
  of probe accuracy; at lr 0.005 its best admissible W1 is 0.224. **On our dev
  condition, effective max-steps do not help within the 1-point utility constraint.**

## Consequences

- Configs: SCRUB's transferred budget is 774 steps (E1, E2), dev_budget 774 and cap
  1,548 (E5). Fine-tuning and NegGrad+ are unchanged (their dev rows are untouched).
- SCRUB's cached models, E5 trajectories and result rows carry `method_version: 2`, so
  they are recomputed; trained models and other methods stay cached. Recomputed: E1
  SCRUB rows (seeds 0-2) and E5 at random and atypical 1%. The v1 numbers stay in git
  history; summaries are rebuilt from the v2 rows.
- E5's drift guard delta_M is re-measured by 0009's unchanged rule from the dev
  trajectories, which now include SCRUB v2 to its new best checkpoint: **0.0445** (was
  0.0476). Fine-tuning reaches 0.0232 and NegGrad+ 0.0197 before their best dev
  checkpoints, so SCRUB sets it, as before.
- E5's fixed arm is "the last check at or before the dev-tuned budget" (0008), so for
  SCRUB it ends at step 750 of 774 (13.0% of a retraining instead of 13.4%); E1's row is
  at exactly 774. Fine-tuning (450) and NegGrad+ (300) sit on checks.
- **E4 (Nourhane, #11):** `e4.py` builds its own unlearned-model spec (`e4-unlearn-*`),
  which does not get `method_version`. SCRUB models from the E4 pilot are v1 and would be
  reused: add `**method_version(method.name)` to that spec, or clear them, before E4 runs.
## Results after the recompute (cloud, 28 Oct)

E1, SCRUB at 774 steps vs 550 (W1 to the retrained model; noise floor per seed 0.037,
0.049, 0.044): seed 0 0.205 (was 0.208), seed 1 0.126 (0.152), seed 2 0.168 (0.179);
forget accuracy 0.972-0.982 (0.982-0.986); test accuracy down by up to 0.8 points; cost
13.4% of a retraining (9.6%). Still 3-4x the noise floor.

E5 at 1%: fine-tuning and NegGrad+ arms identical to before (the lower delta_M never
binds). SCRUB, MRS with difficulty matching: random 1% gap closed -76% (was -14%; the
fixed budget moved closer to the oracle, MRS still stops at the utility guard in 11 of 12
cases); atypical 1% -141% (was -157%). **Criterion NOT MET on both, as before; H7d as
before** (class-only stops at the first check 9/9; class x difficulty closer 7/9, ties
2/9).

**Where SCRUB's oracle stops (review of #14).** The selected budget sits at the dev grid's
cap (774 steps = 2 epochs), so the selection is censored by the grid. In E5, which runs
SCRUB to 1,548 steps, the oracle arm stops after 774 in 5 of 6 runs (random 1%: 1,250,
1,000, 1,300; atypical 1%: 1,350, 800; one at 550): on these conditions more SCRUB steps
would have come closer to retraining. This is oracle information, unavailable to the
fixed budget by design, and is not used to change it; it is reported as a limit of the
tuning grid.

## Consequences for the protocol

- Protocol: SCRUB row and the list of deviations updated; the 0013 changes are labelled
  post hoc for E1 and the 1% E5 conditions, and pre-registered for E2 and E4.
