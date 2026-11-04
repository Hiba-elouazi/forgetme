# Failed, interrupted and superseded runs (G4: "every failed run documented")

Kept by both; started by Nourhane on 1 Nov, prepared with Claude Code; revised after Hiba's
review of #44. Every run that failed, stopped, or was replaced by a later run, with where its
rows are and what replaced it. Nothing listed here was dropped silently: superseded rows stay
in the store under their own source (`HISTORICAL` in `reporting/build.py`), in another file,
or in git, and diverged runs are counted in every table (0015). The protocol's table of what
was seen before the freeze is the complement of this list (`docs/protocol.md`). An entry
marked "(on #NN, not merged)" points to rows or text that exist only on that open PR.

## Runs that failed

| Run | What happened | Where it is | Counted or dropped | What followed |
| --- | --- | --- | --- | --- |
| SCRUB (max_epochs 1) at 5% and 10%, E2 (12 runs, timing laptop) | The single max pass amplifies a float-level KL about six-fold per batch; the weights reach NaN by batch 16-20 (test accuracy 0.10) | `e2_{random,atypical}_{05,10}` runner rows and arms; issue #24 | Counted as diverged in every column, never averaged or dropped | The rule was set after one E2 row (0015, disclosed). Not re-tuned in the confirmatory analysis |
| The same 12 runs, inside MRS (96 MRS arms) | On the NaN models the AUC variant's g is -5.6e-17 and the tail variant's g equals its band (0.1); all 96 arms stop on the utility guard at check 0 (0020 moves none of them) | the g values: `e2_*_05/10_curves`; the arms: `e2_*_05/10_arms` | Counted | In H7a, diverged runs have no band (0019, signed by both, post-data; #31, merged 2 Nov). H7b counts them as `diverged` (#30, merged 2 Nov). `limitations.md` discusses MRS on diverged runs (#38, merged 2 Nov) |
| SSD (stretch, 0018) on every atypical E2 set (9 of 18 SSD runs, timing laptop) | The model collapses: test accuracy 0.11-0.34, forget accuracy 0.10-0.24 against the retrained model's 0.68-0.70. Beyond the collapses, 15 of 18 SSD runs lose more than 1 point of retained accuracy against the original (full R standing in for the probe), including all 3 at random 1%; at random 10%, seed 2 sits at 54.7 noise floors against the original's 27.6 and loses 15.7 points of test accuracy, with one class at 10.7% (#48, merged 2 Nov) | `e2ssd_atypical_*` (#48, merged 2 Nov) | Counted: the runs are finite, so not diverged under 0015 | Diagnosed after the result (Hiba, cloud originals, seed 0, no training): alpha 2 selects 38-62% of the weights on atypical sets against 6% at random 5%. The numbers are in #48's comment and its reading (#48, merged 2 Nov) |

## Runs that were interrupted

| Run | What happened | Where it is | What followed |
| --- | --- | --- | --- |
| E1 on the timing laptop (28 Oct) | The run stopped mid-way after seeds 0 and 1, with no Python process left; the cause was not recorded (the laptop's sleep settings were being changed at the time). Its 12 rows are config 53b169cf at commit c2a23a2 (after #12, before #14), with SCRUB v1 at 550 steps | `e1_mvp`: the 12 rows are kept, and `mvp.dedupe` excludes them by keeping the latest `config_hash` per run | Restarted after #14 (config fd4d6206 at d7c6424). The cached originals, retrains, fine-tune and NegGrad+ runs were reused (identical `cost_seconds`), but SCRUB was re-run as v2 at 774 steps, so it was not the same config and SCRUB's seeds 0-1 ran twice. #18 does not mention the interruption; this entry is its only record |

## Runs that were replaced (superseded), and why

| Run | Replaced by | Why | Where the old rows are |
| --- | --- | --- | --- |
| Hiba's first E0 timing (24 Oct, 54.6 s per epoch) | Her re-run on 26 Oct (40.9 s) | Background load during the first run (0002) | Only in 0002 and `docs/gates.md`. `e0_timing` holds 4 cloud rows instead (the 10.7 s reference, a 2,500-example run and two logreg rows) |
| Cloud E1 run (SCRUB v1, then v2) | The timing laptop's E1 (#18) | The store keeps one machine per source, and the timing laptop is the reference for seconds (0002) | The cloud's 18 v2 rows: `results/replications/cloud/e1_mvp.jsonl`; all 36 cloud rows, v1 and v2: git at be6d8cb |
| E1 week-1 rows | E1 with the noise floor and the attacks | Rows recorded before those columns existed | `e1_mvp_week1` (historical) |
| Dev tuning under KS | The same grid under W1, then re-scored under W1 of log(1 + loss) | Primary metric KS -> W1 (0006), then W1 -> W1 log1p (0010) | `dev_tuning_ks_run` (historical) |
| The 0010 dev re-run (Nourhane's container, 2 threads) | Its SCRUB part, redone as v2 (8 settings, 128 checkpoints) | SCRUB v1's max-pass bug (0013) | Rows not tracked; the re-scored table and its machine are in the header of `dev_tuning_rescore_w1_log1p.md` |
| E5 at random 1%, v1 | E5 v2 | 0008's provisional drift guard (0.0021) fired at the first check in 36 of 36 MRS cases; recalibrated on dev, with the averaging rule (0009, after the first E5 run, disclosed) | `e5_random_v1` (historical; its NOT MET stays on record) |
| E5 at 1%, as first scored | E5 re-scored at the freeze (#15, 40de95c) | Primary metric W1 of log(1 + loss) (0010) and primary variant (0007) fixed at the freeze | Git, before 40de95c |
| SCRUB v1 everywhere | SCRUB v2 | A bug in its max pass (0013, after E1 and E5 at 1%). E5's drift guard delta_M was re-measured with v2: 0.0476 -> 0.0445 (0013) | Cloud E1 and E5 at 1%: git only. Dev v1 runs: kept in `dev_tuning`, not selectable. Timing laptop seeds 0-1: `e1_mvp` (the interrupted run above). #9 and the 0010 dev re-run also used v1 (both listed here) |
| E4 pilot, 3 vs 3 models | The full E4 campaign, 8 vs 8 cross-fitted | Two halves of the same retrained ensemble scored 0.42 instead of 0.5: the comparison design was fixed on the pilot's reference rows only (0011 addendum) | `e4_ensembles_n6.md` |
| E3 at 1%, 5% and 10%, cloud | The timing laptop's rows (#28) | The store keeps one machine per source; closeness and FLOPs are identical, only seconds differ | `e3_convex` (1%): cloud rows from 724199c, in git; `e3_random_05/10`: git at 5e3971f |
| H7a, first run (30 Oct, timing laptop) | The re-run of 31 Oct under the frozen rule | float32 losses, each scored model's own tau, and unsigned rejection (Hiba, review of #31) | Rows replaced in `h7a` (#31, merged 2 Nov); the first reading kept in git history |
| H7a re-run, first table (commit 8416354) | The same rows, read with the bands of diverged runs left out | The 12 diverged SCRUB runs had bands computed on NaN weights (0019, signed by both, after the data, disclosed: 28/36 with them, 34/36 without) | Same `h7a` rows (#31, merged 2 Nov); both numbers in 0019 |
| 17 of 504 MRS arms, under the old utility guard | The same arms re-decided under 0020 (the guard fires on *more than* 1 point, as written) | Float rounding made the guard fire on exactly 1 point; found after E2 and E5 had been seen (0020, signed by both) | The 9 E5 arms: `e5_{random,atypical}_{arms,curves}` replaced by the cloud re-run (#49), pre-0020 rows in git at 4f9e554, both versions in 0020's table. The 8 E2 arms (`e2_atypical_01`, `e2_atypical_10`, `e2_random_05`): the timing laptop's re-run rewrote all five E2 `_arms` and `_curves` sources (#53, merged 2 Nov; only `stops` changed in the curves), pre-0020 rows in git at 6d1fa86 (main just before #53); `arms_replay.md` now lists no arm. Criterion numbers that moved: -370% -> -295% (NegGrad+, 1%), 42% -> 45% and 87% -> 89% (unseen), 41.2% -> 49.7% (fine-tuning, all six) and 44.4% -> 46.5% (NegGrad+, all six) |

## Kept alongside, not replaced

| Run | What it is | Where it is |
| --- | --- | --- |
| E1 on Hiba's laptop (#9) | A replication: SCRUB v1 at 550 steps, W1 (0006) as the primary metric. Three machines agree on the ranking of methods; per-seed verdicts differ | `results/replications/hiba-laptop/` (#9, merged 2 Nov) |
| SSD dev grid (1 Nov, cloud) | 0018's 18 settings, run before Nourhane's signature; disclosed in 0018, grid committed before the run | `dev_tuning_ssd.csv` only, not in the store |

## Not failures, recorded for completeness

- **0016 (exploratory):** all 12 runs reproduced #28's first 600 steps bit for bit. Under
  0020, two of them move: atypical 10% seed 0 (650 -> 800) and seed 1 (450 -> 550), both
  still on the utility guard; they were re-run on the timing laptop on 2 Nov (6ce2daf). The 8
  `x0016_*` sources are on main (#42, merged 2 Nov).
- **CI, 31 Oct:** GitHub Actions did not start jobs for about two hours (no runner
  assigned). Failed checks in that window were re-run once jobs started again (#39, #40).
- **CI, from about 21:00 UTC on 2 Nov:** GitHub Actions does not start jobs because of the
  account's billing or spending limit (annotations on #59 and #60), so checks read red
  without running. Every PR merged in that window passed `ruff` and the full `pytest` suite
  locally; the checks need a re-run once jobs start again.
