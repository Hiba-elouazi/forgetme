# Failed, interrupted and superseded runs (G4: "every failed run documented")

Kept by both; started by Nourhane on 1 Nov, prepared with Claude Code. Every run that
failed, stopped, or was replaced by a later run, with where its rows went and what replaced
it. Nothing listed here was dropped silently: superseded rows stay in the store under their
own source (`HISTORICAL` in `reporting/build.py`) or in git, and diverged runs are counted
in every table (0015). The protocol's table of what was seen before the freeze is the
complement of this list (`docs/protocol.md`).

## Runs that failed

| Run | What happened | Where it is | What followed |
| --- | --- | --- | --- |
| SCRUB (max_epochs 1) at 5% and 10%, E2 (12 runs, timing laptop) | The single max pass amplifies a float-level KL about six-fold per batch, and the weights reach NaN by batch 16-20 (test accuracy 0.10) | `e2_*_05/10` rows and arms; issue #24 | Counted as diverged in every column, never averaged or dropped; the rule was set after one E2 row (0015, disclosed). Not re-tuned in the confirmatory analysis |
| The same 12 runs, inside MRS | The indicator reads |g| = 0 (AUC) or exactly the band (tail) on the NaN models; all 96 MRS arms stop on the utility guard | `e2_*_arms`, `h7b_validity.md` | Reported as a limitation of the frozen rule (H7b reading; `limitations.md`) |

## Runs that were interrupted

| Run | What happened | What followed |
| --- | --- | --- |
| E1 on the timing laptop (28 Oct) | The run stopped mid-way, with no Python process left; the cause was not recorded (the laptop's sleep settings were being changed at the time) | Restarted with the same command after #14; cached models and recorded rows were reused, so nothing ran twice (#18). Rows identical to an uninterrupted run, since every step is cached and seeded |

## Runs that were replaced (superseded), and why

| Run | Replaced by | Why | Rows |
| --- | --- | --- | --- |
| Hiba's first E0 timing (24 Oct, 54.6 s per epoch) | Her re-run on 26 Oct (40.9 s) | Background load during the first run (0002) | Both in `e0_timing` |
| E1 week-1 rows | E1 with the noise floor and the attacks | Rows recorded before those columns existed | `e1_mvp_week1` (historical) |
| Dev tuning under KS | The same grid under W1, then re-scored under W1 of log(1 + loss) | Primary metric KS -> W1 (0006), then W1 -> W1 log1p (0010) | `dev_tuning_ks_run` (historical); `dev_tuning_rescore_w1_log1p.md` |
| E5 at random 1%, v1 | E5 v2 | 0008's provisional drift guard (0.0021) fired at the first check in 36 of 36 MRS cases; recalibrated on dev, with the averaging rule (0009, after the first E5 run, disclosed) | `e5_random_v1` (historical; its NOT MET stays on record) |
| SCRUB v1 everywhere (E1, E5 at 1%, the E4 pilot, dev tuning) | SCRUB v2 | A bug in its max pass (0013, after E1 and E5 at 1%) | v2 rows recomputed; v1 tuning rows filtered by run id; the pilot marked superseded (0011) |
| E4 pilot, 3 vs 3 models | The full E4 campaign, 8 vs 8 cross-fitted | Two halves of the same retrained ensemble scored 0.42 instead of 0.5: the comparison design was fixed on the pilot's reference rows only (0011 addendum) | `e4_ensembles_n6.md` |
| E1 on Hiba's laptop (#9) | Not replaced: a replication with an earlier code version | Three machines agree on the ranking of methods; per-seed verdicts differ | `replication_e1_mvp.md` |
| E3 at 5% and 10%, cloud (29 Oct) | The timing laptop's rows (#28) | The store keeps one machine per source; closeness and FLOPs are identical, only seconds differ | Cloud rows in git at main 5e3971f (`e3_random_05/10`) |
| H7a, first run (30 Oct, timing laptop) | The re-run of 31 Oct under the frozen rule | float32 losses, each scored model's own tau, and unsigned rejection (Hiba, review of #31) | Rows replaced in `h7a`; the first reading kept in git history |
| H7a re-run, first table (commit 8416354) | The same rows, read with the bands of diverged runs left out | The 12 diverged SCRUB runs had bands computed on NaN weights (0019, after the data, disclosed: 28/36 with them, 34/36 without) | Same `h7a` rows; both numbers in 0019 |
| SSD dev grid (1 Nov, cloud) | Not replaced | Run before Nourhane's signature of 0018; disclosed in 0018, grid committed before the run | `dev_tuning_ssd.csv` |

## Not failures, recorded for completeness

- **0016 (exploratory):** all 12 runs reproduced #28's first 600 steps bit for bit (#42).
- **CI, 31 Oct:** GitHub Actions did not start jobs for about two hours (no runner
  assigned). Failed checks in that window were re-run once jobs started again (#39, #40).
