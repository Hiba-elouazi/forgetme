# 0016 (exploratory, post hoc): NegGrad+ at 5% and 10% with a 4x cap

Decision 0016, timing laptop. The same originals, retrained models, forget sets, settings, band and drift guard (delta_M 0.05145) as the E2 runs of #28; the cap is 1,200 steps instead of 600. MRS is the primary variant (class x difficulty, AUC) with the 1-point utility guard, which fires on a drop of *more than* 1 point (0020). **Exploratory and outside the pre-registered verdict:** criterion 7.5 on the unseen conditions stays NOT MET, and nothing here enters it, H7a-H7d or any confirmatory table. No threshold and no verdict. Distances are point values: these runs store no per-example losses, so no example-bootstrap interval is possible from the store.

**Reproduction check.** The first checks reproduce #28's runs bit for bit in 12 of 12 runs: at each of the first 12 checks, W1, W1 of log(1 + loss), reference drift and probe accuracy, and g, tau and epsilon of all four indicator variants.

## Where MRS stops, and why

| Cell | Seed | MRS model (step) | Decided at | Why | Utility guard first fires | Drift guard first fires | Oracle step, 2x -> 4x cap | g / epsilon at the 4x oracle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| atypical_05 | 0 | 850 | 900 | guard: reference drift | – | 900 | 600 -> 1200 | +2.3 |
| atypical_05 | 1 | 500 | 600 | guard: utility | 600 | 850 | 600 -> 1200 | +3.3 |
| atypical_05 | 2 | 600 | 600 | guard: utility | 600 | 900 | 600 -> 1150 | +3.3 |
| atypical_10 | 0 | 800 | 800 | guard: utility | 800 | 950 | 600 -> 1150 | +4.2 |
| atypical_10 | 1 | 550 | 550 | guard: utility | 550 | 800 | 550 -> 1200 | +4.6 |
| atypical_10 | 2 | 800 | 850 | guard: reference drift | 1150 | 850 | 600 -> 1200 | +3.8 |
| random_05 | 0 | 1200 | 1200 | budget | – | – | 600 -> 1200 | +1.8 |
| random_05 | 1 | 1200 | 1200 | budget | – | – | 550 -> 1200 | +2.7 |
| random_05 | 2 | 1200 | 1200 | budget | – | – | 550 -> 1200 | +2.0 |
| random_10 | 0 | 1200 | 1200 | budget | – | – | 600 -> 1150 | +3.7 |
| random_10 | 1 | 100 | 100 | guard: utility | 100 | – | 450 -> 1200 | +3.6 |
| random_10 | 2 | 1200 | 1200 | budget | – | – | 550 -> 1150 | +2.9 |

## Retained-probe accuracy along the run

Accuracy on the fixed 1,000-example retained probe; the utility guard fires below the original's minus 0.010.

| Cell | Seed | Original | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 | 1100 | 1200 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| atypical_05 | 0 | 0.998 | 0.998 | 0.999 | 0.992 | 0.995 | 0.993 | 0.997 | 0.992 | 0.994 | 0.988 | 0.992 | 0.993 | 0.992 |
| atypical_05 | 1 | 0.994 | 0.988 | 0.992 | 0.990 | 0.990 | 0.989 | 0.983 | 0.988 | 0.990 | 0.989 | 0.986 | 0.988 | 0.983 |
| atypical_05 | 2 | 0.997 | 0.993 | 0.991 | 0.993 | 0.993 | 0.993 | 0.985 | 0.987 | 0.993 | 0.995 | 0.989 | 0.990 | 0.985 |
| atypical_10 | 0 | 1.000 | 0.998 | 0.999 | 0.995 | 0.997 | 0.996 | 0.995 | 0.996 | 0.985 | 0.989 | 0.991 | 0.989 | 0.988 |
| atypical_10 | 1 | 0.995 | 0.987 | 0.992 | 0.991 | 0.995 | 0.993 | 0.990 | 0.990 | 0.984 | 0.991 | 0.989 | 0.991 | 0.982 |
| atypical_10 | 2 | 0.998 | 0.995 | 0.994 | 0.994 | 0.996 | 0.993 | 0.997 | 0.996 | 0.995 | 0.996 | 0.996 | 0.991 | 0.982 |
| random_05 | 0 | 0.997 | 0.994 | 0.996 | 0.994 | 0.999 | 0.997 | 0.997 | 0.998 | 0.991 | 0.995 | 0.994 | 0.995 | 0.997 |
| random_05 | 1 | 0.995 | 0.986 | 0.986 | 0.991 | 0.993 | 0.992 | 0.996 | 0.991 | 0.989 | 0.992 | 0.993 | 0.993 | 0.990 |
| random_05 | 2 | 0.998 | 0.996 | 0.996 | 0.995 | 0.994 | 0.996 | 0.996 | 0.997 | 0.998 | 0.995 | 0.997 | 0.995 | 0.996 |
| random_10 | 0 | 0.994 | 0.996 | 0.991 | 0.995 | 0.995 | 0.995 | 0.993 | 0.998 | 0.994 | 0.995 | 0.993 | 0.995 | 0.995 |
| random_10 | 1 | 0.995 | 0.983 | 0.989 | 0.991 | 0.989 | 0.991 | 0.997 | 0.985 | 0.994 | 0.993 | 0.996 | 1.000 | 0.991 |
| random_10 | 2 | 0.998 | 0.996 | 0.997 | 0.995 | 0.996 | 0.998 | 0.996 | 0.996 | 0.997 | 0.998 | 0.993 | 0.996 | 0.999 |

## Distance to retraining and compute

W1 of log(1 + loss) on the forget set to the retrained model (decision 0010), and in units of the seed's noise floor (one retrain pair per seed, so the multiples are noisy); compute in passes as a share of a retrain.

| Cell | Seed | Floor | Fixed (300) | Oracle, 2x cap | Oracle, 4x cap | MRS | Cost: fixed / 4x oracle / MRS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| atypical_05 | 0 | 0.0087 | 0.343 (39.4) | 0.279 (32.0) | 0.100 (11.5) | 0.209 (24.0) | 8.1% / 32.3% / 29.6% |
| atypical_05 | 1 | 0.0123 | 0.319 (26.0) | 0.233 (19.0) | 0.084 (6.9) | 0.263 (21.5) | 8.1% / 32.3% / 19.7% |
| atypical_05 | 2 | 0.0221 | 0.334 (15.1) | 0.260 (11.8) | 0.107 (4.8) | 0.260 (11.8) | 8.1% / 31.0% / 19.7% |
| atypical_10 | 0 | 0.0232 | 0.362 (15.6) | 0.327 (14.1) | 0.186 (8.0) | 0.268 (11.6) | 8.5% / 32.7% / 29.3% |
| atypical_10 | 1 | 0.0189 | 0.348 (18.5) | 0.286 (15.2) | 0.156 (8.3) | 0.286 (15.2) | 8.5% / 34.1% / 20.1% |
| atypical_10 | 2 | 0.0120 | 0.373 (31.2) | 0.332 (27.8) | 0.164 (13.7) | 0.282 (23.6) | 8.5% / 34.1% / 31.1% |
| random_05 | 0 | 0.0057 | 0.087 (15.3) | 0.078 (13.7) | 0.051 (8.9) | 0.051 (8.9) | 8.1% / 32.3% / 39.5% |
| random_05 | 1 | 0.0065 | 0.078 (12.0) | 0.070 (10.8) | 0.042 (6.5) | 0.042 (6.5) | 8.1% / 32.3% / 39.5% |
| random_05 | 2 | 0.0053 | 0.083 (15.5) | 0.068 (12.8) | 0.045 (8.4) | 0.045 (8.4) | 8.1% / 32.3% / 39.5% |
| random_10 | 0 | 0.0049 | 0.092 (18.7) | 0.087 (17.7) | 0.078 (15.8) | 0.079 (16.2) | 8.5% / 32.7% / 43.9% |
| random_10 | 1 | 0.0074 | 0.078 (10.5) | 0.074 (9.9) | 0.057 (7.7) | 0.080 (10.7) | 8.5% / 34.1% / 3.7% |
| random_10 | 2 | 0.0035 | 0.083 (23.8) | 0.082 (23.7) | 0.068 (19.7) | 0.070 (20.3) | 8.5% / 32.7% / 43.9% |

## Over the 12 runs

- MRS stop reasons: budget x5, guard: reference drift x2, guard: utility x5
- Oracle checkpoint past 600 steps in 12 of 12 runs: at the 4x cap in 8, one check before it in 4.
- Means: fixed 0.215, 2x oracle 0.181, 4x oracle 0.095, MRS 0.161; compute: fixed 8.3%, 4x oracle 32.8% [31.0%, 34.1%], MRS 30.0% of a retrain.
- The primary variant's |g| is within the band at 0 of 288 checks, g > 0 throughout in 12 of 12 runs; lowest g / epsilon +1.76.
- The declared tail variant (class x difficulty, 0012) is within its band at 24 checks and stops in band in 3 runs: random_05 seed 0 at 700 (12.9 floors); random_05 seed 1 at 1150 (7.0 floors); random_05 seed 2 at 1100 (9.7 floors).
- Utility guard (1 point): first fires in 6 of 12 runs; drift guard (delta_M, 2 checks): in 6.

## Reading (1 Nov, timing laptop; revised 2 Nov after Hiba's review and the 0020 re-run)

Nourhane, prepared with Claude Code. **Exploratory and post hoc** (0016): this run was
decided after the confirmatory E2 and E5 results had been seen. It answers one question:
where MRS stops when the 2x cap no longer binds. It does not change criterion 7.5 (NOT MET
on the unseen conditions, #28, in both versions of 0020), and it gives no verdict of its
own.

**0020.** The stops above use the corrected utility guard (a drop of more than 1 point).
Two atypical 10% runs were re-decided on the timing laptop on 2 Nov (6ce2daf): seed 0 from
step 650 to 800 and seed 1 from 450 to 550, both still on the utility guard. Only the
`stops` field of their curves and their MRS arms changed; `arms_replay.md` lists no arm
that decides differently.

1. **The run reproduced #28 exactly.** At the first 12 checks of all 12 runs, every stored
   series (W1, W1 of log(1 + loss), reference drift, probe accuracy, and g, tau and
   epsilon of all four variants) matches #28 bit for bit, so everything past 600 steps
   extends the same trajectories.
2. **NegGrad+ is still improving at 4x.** In all 12 runs the oracle checkpoint moved past
   600 steps: it is at the 1,200-step cap in 8 runs and one check before it in 4. The mean
   distance falls from 0.181 (2x oracle) to 0.095 (4x oracle), still 4.8-19.7 noise floors
   from retraining, at about a third of a retrain's compute (32.8% on average). The oracle
   is censored at the cap, so no run shows where NegGrad+ would stop improving.
3. **The primary variant never enters its band** (0 of 288 checks; lowest g / epsilon
   +1.76). At the 4x oracle it is still +1.8 to +4.6 band widths on the member side. These
   runs therefore cannot test where the indicator would stop: MRS is ended by the cap on
   random sets and by the guards on atypical sets. The declared tail variant (0012) does
   stop "in band" on the three random 5% runs, at 7.0-12.9 floors from retraining.
4. **On random sets, MRS runs to the cap in 5 of 6 runs** and ends at or next to the 4x
   oracle (0.042-0.079), at 39.5-43.9% of a retrain, more than the oracle's 32-34% because
   the monitor's forward passes are charged. In the sixth (random 10%, seed 1) the utility
   guard fires at step 100 on a transient dip of the retained probe (0.983, against 0.995;
   it is back at 0.991 by the end). The drift guard never fires on a random run (largest
   reference drift 0.034, against delta_M 0.05145).
5. **On atypical sets, the guards end MRS.** The utility guard ends 4 runs and the drift
   guard 2, decided at 550-900 steps (returning the checkpoints of steps 500-850).
   - Three of the four utility stops are #28's own stops before 600 steps, unchanged by the
     longer cap (atypical 5% seeds 1 and 2; atypical 10% seed 1, at 550 under 0020). The
     longer cap adds atypical 5% seed 0 (drift, 900), atypical 10% seed 0 (utility, 800)
     and atypical 10% seed 2 (drift, 850).
   - Had nothing else stopped it, the drift guard would have ended every atypical run by
     step 950 (first firing at 800-950).
   - The retained probe falls 1-2 points along the extended runs (lowest 0.980-0.988). MRS
     ends at 0.21-0.29, against 0.08-0.19 for the 4x oracle and 0.32-0.37 for the fixed
     budget: closer to retraining than the fixed budget, far from the best checkpoint the
     run reaches.

What this adds to #28: at 5% and 10%, the budget transferred from 1% is far too short, and
even four times that budget does not reach retraining. On random sets MRS runs until the
cap; on atypical sets the guards end it while NegGrad+ is still getting closer. For RQ5,
reaching NegGrad+'s best checkpoint at 5-10% costs **at least** 31-34% of a retrain (a
censored lower bound, since the oracle sits at or one check before the cap), against the
8.3% transferred budget.

**Provenance.** The rows record neither seconds nor a machine ID, so 0016's "laptop
seconds" are not in the store. The run's provenance is the commits that collected it
(2448ec1, and 6ce2daf for the 0020 re-run) and the laptop's log (`x0016.log`, not
tracked), whose timestamps place the 1 Nov stopping runs between 02:03 and 02:44. Costs are
reported in passes only.
