# 0020: The utility guard fires on more than 1 point, as written; float rounding made it fire on exactly 1

Status: **accepted** (1 Nov); proposed (1 Nov) by Hiba, prepared with Claude Code. Signed: Hiba ☑ (1 Nov)
Nourhane ☑ (1 Nov, review of #47). Found while reviewing #42, **after** every E2 and E5 result had been seen.
This corrects the code to the rule written before the study. It is not a new choice, but
it changes confirmatory numbers after they were seen, so it is disclosed as such, and
every changed number is reported in both versions below.

## What happened

The rule (proposal 7.3, rule 6; protocol, "MRS"): the run stops if accuracy on the fixed
1,000-example retained probe **falls more than 1 point** below the original's (2 points
in the declared sensitivity arms, 0012).

The code (`calibrate/controller.py`, `decide`) compared floats:
`original_probe_acc - probe_acc > 0.01`. Probe accuracies are multiples of 1/1,000, and a
drop of exactly 10 examples does not come out as 0.01 in floating point:
0.995 - 0.985 = 0.010000000000000009 > 0.01, and 0.995 - 0.975 =
0.020000000000000018 > 0.02. So the guard fired on a drop of exactly 1 (or 2) points,
which the rule does not include. `tune.select` has the same comparison the other way
round ("at most 1 point lost").

## Decision

1. **Fix** (`controller.drop_exceeds`): fire when the drop exceeds the limit by more than
   1e-9, far below one probe example (1e-3). `decide` and `tune.select` both use it. The
   demo's live MRS uses the same controller.
2. **Re-decide the stored arms from their curves.** Every MRS decision is a pure function
   of the per-check series a `*_curves` row stores, so
   `python -m forgetme.reporting.arms_replay` re-decides all of them without the
   trajectories.
   - **Checked:** with the old comparison, the replay reproduces all 504 stored MRS arms
     exactly (decision check, end checkpoint, reason, distances, passes, cost, gap
     closed).
3. **The official rows are re-run where the trajectories are**, with
   `python -m forgetme.stopping <config>` for the seven sources below. The arms are
   rewritten on every run, the trajectories are cached, and nothing is trained. This
   also refreshes KS and forget accuracy at the new stops, which the curves do not hold.
   Afterwards `arms_replay` must list no differences.
   - E2 cells (timing laptop): Nourhane.
   - E5 at 1% (`e5_random`, `e5_atypical`): on the machine that ran them.
4. **Both versions are reported.** From the re-run on, the corrected numbers are the
   reported ones. The pre-0020 numbers are kept in this record, and the report names the
   change wherever it cites a number that moved.

## Effect (replay from the stored curves, 1 Nov)

17 of 504 MRS arms decide differently. Every one now decides at the same check or later,
at the same or higher cost. Five are primary-variant (`mrs_classdiff_auc`) arms. Steps
read "decided at / model from":

| Source | Method | Seed | Arm | Pre-0020 | 0020 | Distance (W1 log1p) | Cost / retrain |
| --- | --- | --- | --- | --- | --- | --- | --- |
| e2_atypical_01 | finetune | 1 | **classdiff_auc** | 350 / 250 (utility) | 900 / 900 (budget) | 0.3539 -> 0.3404 | 6.1% -> 15.6% |
| e2_atypical_01 | finetune | 1 | classdiff_tail | 350 / 250 (utility) | 900 / 900 (budget) | 0.3539 -> 0.3404 | 6.1% -> 15.6% |
| e2_atypical_10 | neggrad_plus | 1 | **classdiff_auc** | 450 / 450 (utility) | 550 / 550 (utility) | 0.2961 -> 0.2863 | 16.5% -> 20.1% |
| e2_atypical_10 | neggrad_plus | 1 | classdiff_tail | 450 / 400 (utility) | 550 / 550 (utility) | 0.3284 -> 0.2863 | 16.5% -> 20.1% |
| e2_random_05 | finetune | 1 | class_auc | 100 / 100 (utility) | 750 / 600 (utility) | 0.0784 -> 0.0835 | 1.9% -> 14.6% |
| e2_random_05 | finetune | 1 | class_tail | 100 / 50 (utility) | 750 / 750 (utility) | 0.0888 -> 0.0753 | 1.9% -> 14.6% |
| e2_random_05 | finetune | 1 | **classdiff_auc** | 100 / 100 (utility) | 750 / 750 (utility) | 0.0784 -> 0.0753 | 1.9% -> 14.6% |
| e2_random_05 | finetune | 1 | classdiff_tail | 100 / 50 (utility) | 750 / 50 (utility) | 0.0888 -> 0.0888 | 1.9% -> 14.6% |
| e5_atypical | neggrad_plus | 1 | **classdiff_auc** | 100 / 100 (utility) | 150 / 150 (utility) | 0.2759 -> 0.2069 | 3.0% -> 4.5% |
| e5_atypical | neggrad_plus | 1 | classdiff_tail | 100 / 100 (utility) | 150 / 150 (utility) | 0.2759 -> 0.2069 | 3.0% -> 4.5% |
| e5_random | scrub | 1 | class_auc_guard2 | 50 / 50 (utility) | 100 / 100 (in band) | 0.0523 -> 0.0623 | 1.1% -> 2.2% |
| e5_random | scrub | 1 | class_tail_guard2 | 50 / 50 (utility) | 400 / 200 (utility) | 0.0523 -> 0.0557 | 1.1% -> 8.7% |
| e5_random | scrub | 1 | classdiff_auc_guard2 | 50 / 50 (utility) | 400 / 350 (utility) | 0.0523 -> 0.0459 | 1.1% -> 8.7% |
| e5_random | scrub | 1 | classdiff_tail_guard2 | 50 / 50 (utility) | 250 / 250 (in band) | 0.0523 -> 0.0585 | 1.1% -> 5.5% |
| e5_random | scrub | 2 | class_auc | 150 / 100 (utility) | 300 / 100 (utility) | 0.0725 -> 0.0725 | 3.3% -> 6.6% |
| e5_random | scrub | 2 | class_tail | 150 / 150 (utility) | 300 / 300 (utility) | 0.0684 -> 0.0685 | 3.3% -> 6.6% |
| e5_random | scrub | 2 | **classdiff_auc** | 150 / 100 (utility) | 300 / 100 (utility) | 0.0725 -> 0.0725 | 3.3% -> 6.6% |

**Criterion 7.5 (primary variant): NOT MET in both versions, on every set of conditions.**

| Conditions | Method | Gap closed, pre-0020 | Gap closed, 0020 | Compute vs fixed budget |
| --- | --- | --- | --- | --- |
| Unseen (the verdict) | fine-tuning | 42% | 45% | above, both versions |
| Unseen (the verdict) | NegGrad+ | 87% | 89% | above, both versions |
| All six | fine-tuning | 41.2% | **49.7%** | above (15 -> 16 of 18 runs) |
| All six | NegGrad+ | 44.4% | 46.5% | above (13 of 18 runs) |
| 1% | NegGrad+ | -370% | -295% | above, both versions |
| 1% | fine-tuning, SCRUB | 59%, -179% | unchanged | above, within |

SCRUB at 5% and 10% stays "all runs diverged" (0015). Fine-tuning on all six conditions
comes to 49.7%, just under the 50% bar, and the criterion fails on compute either way. The
E5 summaries round gap closed to whole percents, so this prints as "50%". The report gives
49.7% and says that it is below the bar.

## Not affected

- **Tuning selections.** No dev row sits at exactly 1 point: 464 core tuning rows and 18
  SSD rows (0018), on the dev models whose original probe accuracy is 0.9964. So every
  frozen setting and SSD's alpha 2, lam 1 stand.
- **H7a and H7b.** Both read bands and trajectories, not stops.
- **Cached models and runner rows.** No cached model or runner result row contains a
  stopping decision, so `CODE_VERSION` stays, and no cache key changes.

## Consequences

- Code: `calibrate/controller.py` (`drop_exceeds`), `tune.py` (`select`) and
  `reporting/arms_replay.py` (Hiba); tests in `tests/test_utility_guard.py`.
- `evaluation/rescore_tuning.py` (Nourhane) has the same comparison twice, at lines 72
  and 87. No row flips there either; it can use `drop_exceeds` when she next edits it.
- Re-run the seven `stopping` sources (point 3). `build` then updates the E2 and E5
  summaries; `arms_replay` must list none.
- **0016 (#42):** the exploratory 4x-cap runs use the same guard. Per its review, a10 s0
  (650 -> 800) and a10 s1 (450 -> 550) move; they are re-run under this rule before #42
  merges.
- Report text that cites a moved number names this record:
  - the introduction's "-370%" (NegGrad+ at 1%);
  - "42%" and "87%" in #33 and #38;
  - the cost draft's MRS costs on the unseen conditions.
