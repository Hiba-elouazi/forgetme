# 0011: E4 budgets transfer as epochs over the retained set

Status: **proposed** (27 Oct) by Nourhane, prepared with Claude Code. Accepted at the freeze (28 Oct).
Signed: Nourhane ☑ Hiba ☑. Decided before any E4 result was seen, so it is not tuned on E4.

## Question

The dev-tuned budgets of decision 0006 are in optimizer steps on D_train: fine-tuning 450,
NegGrad+ 300, SCRUB 550 steps of 128 retained examples, i.e. 1.16, 0.78 and 1.42 epochs over
the 49,500 retained examples. E4 trains on the pool P (20,000; 19,800 retained). Section 6.4
says to freeze the dev setting and apply it to every condition, but a step count and an
epoch count are no longer the same budget on P.

| Transfer | Fine-tune | NegGrad+ | SCRUB | Cost relative to retraining on P |
| --- | --- | --- | --- | --- |
| Same steps (450 / 300 / 550) | 2.9 epochs | 1.9 epochs | 3.5 epochs | 2.5x E1's |
| **Same epochs over the retained set** | **180 steps** | **120 steps** | **220 steps** | **same as E1** |

## Decision

Transfer budgets as **epochs over the retained set** (`epochs:` in `configs/e4_ensembles.yaml`):
1.1628, 0.7752 and 1.4212, i.e. E1's step counts divided by ceil(49,500 / 128) = 387.

Why: the budget is then the same fraction of a retraining in E1 and E4 (cost / retrain in
passes is unchanged), so E4 tests the same methods at the same relative cost as the MVP. Same
steps would give every method 2.5 times more relative compute on P, which would flatter
them and break the E1-E4 comparison that H7b relies on.

Not changed: learning rates, NegGrad+'s beta, SCRUB's max_epochs (1: the first epoch starts
with one max-pass over F), check_every (50 steps), and the 20 training epochs of every
original and retrained model.

## Consequences

- The forget batches per step change too, since F has 200 examples on P against 500 on D_train.
  NegGrad+ and SCRUB see F about as many times per retained epoch as in E1 (one forget batch
  per step for NegGrad+, one max-pass per epoch for SCRUB). That is part of "same relative
  budget", and the report states it.
- E2 is unaffected: it runs on D_train with E1's step counts.

## Addendum (27 Oct, after the E4 pilot): how ensembles are compared

A pilot with 6 models per side (`results/summary/e4_ensembles_n6.md`) showed that two halves
of the same retrained ensemble gave an LRT accuracy of 0.42 instead of 0.5, and a KLoM-lite
larger than the original's. Both statistics depend on ensemble size, and the leave-one-out
fit on the held-out model's own side had one model fewer than the other side's. Two fixes,
decided on the pilot's reference comparisons only (no method result was used):

1. **The LRT is size-matched**: when a model is held out from one side, one model is also left
   out of the other side's fit. Tested unbiased at 3 and 8 models per side.
2. **Every E4 comparison is n/2 vs n/2, cross-fitted**: models[:h] vs retrained[h:] and
   models[h:] vs retrained[:h], averaged per example. The chance reference compares retrained
   with retrained over two splits. All comparisons then share the same null behaviour, and no
   model is wasted (16 per side give 8 vs 8, as the N7 acceptance criterion states).

With these fixes, the pilot's reference sits at 0.49–0.51 on every point set.

## Addendum (28 Oct): SCRUB's budget follows decision 0013

Decision 0013 fixed SCRUB's max pass (v2) and re-tuned its dev budget to 774 steps, i.e.
**2.0 epochs** over the retained set (774 / 387), so E4 runs SCRUB v2 for 2.0 epochs (310
steps on P) instead of 1.4212. The rule of this record is unchanged; only its input moved.
SCRUB's E4 models carry `method_version` in their cache key, so the pilot's v1 models are
not reused. The pilot's SCRUB numbers (`e4_ensembles_n6.md`) are v1 and superseded; no
decision used them. As in E1, SCRUB with `max_epochs` 1 takes no effective max-step
(0013, point 2), and the report calls it "SCRUB (max_epochs 1)".
