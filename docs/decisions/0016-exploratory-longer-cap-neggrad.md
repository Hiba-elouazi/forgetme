# 0016: Exploratory, post hoc: NegGrad+ at 5% and 10% with a 4x cap

Status: **proposed** (30 Oct) by Hiba, prepared with Claude Code, after Nourhane's question
on #28. Signed: Hiba ☑ (30 Oct) Nourhane ☑ (31 Oct, review of #32). Written **after** the confirmatory E2 and E5 results had
been seen (#28): everything here is exploratory and labelled post hoc. **The pre-registered
verdict of 7.5 on the unseen conditions (NOT MET) does not change**, and nothing here enters
it, H7a-H7d or any confirmatory table.

## Question

At 5% and 10%, NegGrad+'s transferred budget (300 steps) is too short: in #28 the oracle
checkpoint is at the 2x cap (600 steps) in 7 of 12 runs and within 100 steps of it in 11, and
MRS runs to the cap in 8 of 12 runs (utility guard in the other 4). So the confirmatory runs
cannot show where MRS stops when the cap does not bind. This run asks only that.

## Design (fixed before the run)

- **Conditions:** the four unseen E2 cells (random and atypical, 5% and 10%), seeds 0-2: the
  same originals, retrained models, forget sets and difficulty scores as #28, on the timing
  laptop (`configs/exploratory/0016_neggrad_cap4_*.yaml`).
- **Method:** NegGrad+ only, with its frozen setting (lr 0.01, beta 0.95), the same fixed
  budget (300 steps) and a cap of **4x** (1,200 steps) instead of 2x, checked every 50 steps.
- **Not included:**
  - fine-tuning, because its cap never binds (its oracle is at the cap in 0 of 12 runs, and
    its fixed-to-oracle gap is mostly below the noise floor);
  - SCRUB, because it diverges at 5% and 10% (0015); 0015's option of `max_epochs` 0 is left
    as future work.
- **MRS unchanged:**
  - the primary variant (class x difficulty, AUC; 0007), with patience 2 and the 1-point
    utility guard;
  - the band epsilon as computed per run (identical first check, so identical epsilon);
  - the drift guard **fixed at E2's delta_M = 0.05145** (`--delta-m`; see below) rather than
    recalibrated from a different set of dev runs.
- **Same run up to 600 steps:** no unlearning method uses a learning-rate schedule, so each
  run passes through exactly the checkpoints of #28's run before continuing
  (`tests/test_stopping.py`, bit-identical on synthetic data). The first 12 checks are
  compared with #28's curves as a check that the run reproduced; a mismatch is reported,
  not corrected.

## What is reported (and nothing else)

Per run and summarized over the 12 runs, every run shown:

1. where MRS stops under the 4x cap, and why (in band, overshoot, drift guard, utility guard,
   or still the cap), with the step at which the **utility guard** fires on each run and the
   retained-probe accuracy along the extended run: past 600 steps it is the most likely to stop
   MRS (Nourhane, review of #32);
2. where the oracle checkpoint lies under the 4x cap, and in how many runs it moved past 600;
3. the primary distance (W1 of log(1 + loss), 0010) of MRS's model, next to the fixed budget,
   #28's 2x-cap oracle and the 4x-cap oracle, each against the noise floor;
4. compute in passes relative to a retrain, for MRS, the fixed budget and the oracle.

There is no threshold and no verdict. The summaries are `results/summary/x0016_*.md`, built by
`python -m forgetme.reporting.build`, with a Reading that calls them exploratory.

## Interface

`forgetme.stopping` gains `--delta-m` (`run(cfg, delta_m=...)`): a given drift guard is used
as is, and the dev runs that would recalibrate it are skipped. Every curves row already
records the delta_M it used.

No shared config field is added, because `config_hash` covers every field and a new one
would change the hash of every existing config. No cached model or result row changes, so
`CODE_VERSION` stays.

## Cost

Twelve NegGrad+ trajectories to 1,200 steps, each scored at 24 checks, on the timing laptop:
about 1.5-2 h at E2's pace (Nourhane's estimate, review of #32). Originals, retrained models
and difficulty scores are reused from E2, and nothing is trained; the laptop's seconds are
recorded.

Command per cell:

    python -m forgetme.stopping configs/exploratory/0016_neggrad_cap4_<cell>.yaml --delta-m 0.05145
