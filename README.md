# ForgetMe

Machine unlearning and the right to be forgotten: an oracle-audited study of how well
approximate unlearning removes the influence of deleted training data from small
models, run entirely on laptop CPUs.

Team: **Hiba El Ouazi** and **Nourhane Elhouari**. The full plan is in the
[project proposal](https://claude.ai/artifact/VYqgu47NAWdcNrihNUw4ou) (PDF copy in
`docs/proposal.pdf`); section numbers below refer to it. Instructions for Claude Code
are in `CLAUDE.md`, with the `/deliverable` and `/review-pr` skills in `.claude/skills/`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest                                                      # about 1 min, synthetic data
python -m forgetme.runner configs/smoke.yaml                # end to end, about 15 seconds
```

### If `python -m forgetme...` says `No module named 'forgetme'`

The package is not installed in the Python you are running. Activate the environment
(`source .venv/bin/activate`; the prompt then starts with `(.venv)`) and run
`pip install -e ".[dev]"` inside it. Do this once per clone; after that, every new
terminal only needs the `source` line. If `python -m venv` fails on Ubuntu, run
`sudo apt install python3-venv` first; if `pip install` says
`externally-managed-environment`, you are outside the environment.

## Week 1 (gate G0)

```bash
# 1. Download Fashion-MNIST (about 30 MB, cached in data/) and time two epochs.
#    Run on BOTH laptops with the thread count you will use for experiments.
python -m forgetme.timing --epochs 2 --threads 4

# 2. Convex track: the logistic-regression fit must reach a gradient norm below 1e-8.
python -m forgetme.timing --logreg --threads 4

# 3. Record the printed lines in docs/decisions/0002-compute-budget.md and apply the rule.
# 4. Start E1 (epochs fixed at 20 in decision 0004):
python -m forgetme.runner configs/e1_mvp.yaml
```

The frozen splits are already in `splits/v1.json` (sha256 `f238f46e…`). Never edit
it; regenerate with `python -m forgetme.data.splits` only to check it, and create
`v2` for any change.

## Layout and ownership

| Path | What | Owner |
| --- | --- | --- |
| `src/forgetme/config.py`, `seeding.py` | Config schema and hash; seeding rules | Shared |
| `src/forgetme/data/` | Dataset loading, frozen splits, forget sets, difficulty scores | Nourhane |
| `src/forgetme/models/` | CNN, logistic regression (exact Hessian), training loop, model cache | Hiba |
| `src/forgetme/unlearning/` | Unlearning interface and methods | Hiba |
| `src/forgetme/calibrate/controller.py` | MRS controller (stopping rules) | Hiba |
| `src/forgetme/calibrate/indicator.py` | MRS indicator (signed AUC, τ, drift) | Nourhane |
| `src/forgetme/evaluation/cost.py` | Cost accounting | Hiba |
| `src/forgetme/evaluation/` (rest) | Utility, similarity, membership attacks, ensemble tests | Nourhane |
| `src/forgetme/runner.py` | Runs configs × seeds × methods, resumable, writes results | Nourhane |
| `src/forgetme/timing.py` | E0 timing and the G0 rule | Hiba |
| `configs/` | `smoke.yaml` (CI), `e1_mvp.yaml`; more per block | Shared |
| `docs/` | Protocol, decision records, literature notes | Shared |

## Commands

To reproduce the MVP on the timing laptop, follow `docs/runbook-week2.md`; for the E2
main grid with its E5 stopping arms, `docs/runbook-e2.md`.

| Command | What it does | Time on a laptop |
| --- | --- | --- |
| `pytest` | All tests, synthetic data only | about 1 min |
| `python -m forgetme.runner configs/smoke.yaml` | End-to-end smoke run (CI runs it) | under 1 min |
| `python -m forgetme.timing --epochs 2 --threads 4` | E0 timing and the G0 rule | about 2 min |
| `python -m forgetme.timing --logreg --threads 4` | Convex-track fit check (gradient norm < 1e-8) | 1–4 min |
| `python -m forgetme.tune configs/dev.yaml` | Dev tuning: grid × every checkpoint, KS to retrain, noise floor | about 1 h (container) |
| `python -m forgetme.evaluation.rescore_tuning configs/dev.yaml --frozen configs/e1_mvp.yaml` | Re-scores the tuning grid under W1 of log(1 + loss): winners under both metrics, paired bootstrap gaps, frozen budgets (decision 0010) | seconds, models cached |
| `python -m forgetme.runner configs/e1_mvp.yaml` | E1: original, retrain and unlearners, seeds 0–2 | hours: models are cached |
| `python -m forgetme.runner configs/e3_convex.yaml` | E3: Newton removal vs exact retrain | about 10 min |
| `python -m forgetme.reporting.gate_g1` | Gate G1 from the cached E1 models | about 2 min |
| `python -m forgetme.reporting.build --collect` | Folds `results/*.jsonl` into the tracked `results/results.parquet`, then rebuilds every summary and figure from it (MVP, E5 per condition and pooled, curves); without `--collect`, a fresh clone rebuilds them from the store alone | seconds |
| `python -m forgetme.reporting.replication cloud=results/replications/cloud/e1_mvp.jsonl laptop=results/results.parquet:e1_mvp` | E1 on several machines side by side, each against its own noise floor; same method ranking or not (`results/summary/replication_e1_mvp.md`) | seconds |
| `python -m forgetme.reporting.mvp` | MVP table (`results/summary/mvp.md`) and two figures, from the JSONL | seconds |
| `python -m forgetme.calibrate.indicator_study configs/dev.yaml` | Indicator variants on the dev condition (decision 0007) | about 2 min, models cached |
| `python -m forgetme.data.inspect_atypical configs/e1_mvp.yaml` | 50 atypical forget examples as a picture (N6) | seconds, scores cached |
| `python -m forgetme.e4 configs/e4_ensembles.yaml` | E4: 16 models per side on P, KLoM-lite and LRT (N7) | 3–4 h |
| `python -m forgetme.stopping configs/e2/<cell>.yaml` | E5 arms: one run to 2x budget, every arm replayed | 15-25 min per cell |
| `python -m forgetme.reporting.e5 results/<x>_arms.jsonl` | E5 table and the pre-registered criterion (7.5) | seconds |
| `python -m forgetme.stopping configs/exploratory/0016_neggrad_cap4_<cell>.yaml --delta-m 0.05145` | Decision 0016 (exploratory): NegGrad+ to a 4x cap with the E2 drift guard | 25-30 min per cell |
| `python -m forgetme.runner configs/stretch/e2ssd_<cell>.yaml` | SSD on an E2 cell (stretch, 0018), from cached models | about 20 min per cell (timing laptop) |
| `python -m forgetme.reporting.store --only <source> ...` | Folds only the named `results/<source>.jsonl` into the store, for a machine whose other local rows must not replace the store's (#35, not merged) | seconds |

## Results so far (2 Nov; numbers from `results/summary/` on main, or from the open PR named in the row)

The pre-registered success criterion of MRS (protocol, section 7.5) is **NOT MET**: not at
1%, not on all six conditions, and not on the four conditions not seen at the freeze
(`e5_unseen_conditions.md`). The study reports it as the negative result it is, with the
reasons measured.

Decision 0020 (1 Nov, after the results were seen) makes the utility guard fire on a drop of
*more than* 1 point, as written; it had also fired on exactly 1 point through float
rounding. 17 of 504 MRS arms now decide later, and 7.5 stays NOT MET everywhere. On the
unseen conditions fine-tuning closes 42% -> 45% of the gap and NegGrad+ 87% -> 89%, both with
more compute than the fixed budget; on all six conditions fine-tuning goes from 41.2% to
49.7%, below the 50% bar and over the compute limit too; at 1%, NegGrad+ goes from -370% to
-295%. Both re-runs are on main: E5 at 1% in the cloud (#49) and the five E2 cells on the
timing laptop (#53). `arms_replay.md` lists no arm that decides differently, and every
summary shows the post-0020 numbers; 0020 gives both versions.

| Question | Finding | Where |
| --- | --- | --- |
| Do the methods reach retraining? (E1, E2) | Closest: NegGrad+ at random 1%, W1 log1p 0.021 against a floor of 0.015 (1.6x); its paired excess contains 0 on 3 of 3 timing-laptop seeds but excluded 0 on 2 of 3 cloud seeds (raw W1). SCRUB's contains 0 on one seed, where it loses 2.65 points of retained accuracy. Beyond 1%, NegGrad+ is 14-27x the floor; SCRUB diverges in 12 of 12 runs at 5% and 10% (0015) | `mvp.md`, `e2_grid.md` |
| Close on average = forgotten? (E4, RQ4) | By the LRT, NegGrad+ removes 38% (random) and 42% (atypical) of the original's excess; fine-tuning and SCRUB remove nothing measurable at random. By KLoM no method is measurably closer than the original, and every method also moves retained or never-seen points. E4 is not paired with E1 | `e4_intervals.md` |
| Does MRS stop well? (E5, H7c) | NOT MET. Beyond 1% the transferred budget is too short, so improving on it costs compute; at 1% the utility guard binds first for NegGrad+ and SCRUB; SCRUB diverges at 5% and 10% | `e5_unseen_conditions.md`, `arms_replay.md` |
| Is the indicator calibrated and valid? (H7a, H7b) | H7a merged (#31); H7b on main (#30). H7a: the primary variant accepts 34 of 36 retrains (95% CP 81-99%) and rejects 18 of 18 originals when diverged runs' bands are left out (0019, signed by both, post-data); with them kept it accepts 28 of 36 (not met). Met as a point estimate, not with confidence. H7b, descriptive (0017): \|g\| is positively correlated with the distance in 49 of 51 trajectories, a step counter in 45 of 51; \|g\| beats the step counter in only 21 of 51, and the counter's median correlation (+0.83) is above \|g\|'s (+0.79) | `h7a_calibration.md`, `h7b_validity.md` |
| Does difficulty matching matter? (H7d) | Yes, on atypical sets: without it MRS stops every atypical run at its first check; with it, NegGrad+'s MRS closes 92% of the gap on atypical 5% and 10% (89% before 0020; the 30 Oct reading in that summary still gives 89%) | `e5_unseen_conditions.md` |
| Atypical deletions (RQ6) | The original is 4-5x farther from retraining on atypical than on random sets of the same size | `e2_grid.md` |
| Positive control (E3, convex) | One Newton step closes 89-96% of the distance to the exact optimum; its cost grows with the request | `e3_sizes.md` |
| Longer budget (0016, exploratory) | Merged (#42, figure #57): with a 4x cap NegGrad+ still improves up to the cap (the oracle is censored), and the primary variant's \|g\| never enters its band; the 4x oracle is still 4.8-19.7 noise floors from retraining, at 32.8% of a retrain. MRS is ended by the cap on random sets and by the guards on atypical sets (the two atypical 10% runs re-decided under 0020 on 2 Nov) | `x0016_exploratory.md` (#42) |
| Stretch method SSD (0018) | Merged (#48): cost 5.1-6.1% of a retrain, as predicted. At random 1%, 3.2x the floor (fine-tuning 5.4x), but its retained accuracy drops more than 1 point below the original's on 3 of 3 seeds (15 of 18 runs overall). On every atypical set it collapses the model (test accuracy 0.11-0.34, 9 of 9 runs). Diagnosed after the result: alpha 2, tuned on random dev, selects 38-62% of the weights on atypical sets against 6% at random 5%, a transfer failure of the tuned setting, not an implementation bug | `e2_grid.md` (#48) |

Failed, interrupted and superseded runs are listed in `docs/runs-log.md` (#44, in review); every
rule changed after seeing data is a decision record marked as such (`docs/decisions/`).
No result here is a formal guarantee of forgetting for a neural network.

## What remains (milestone M5, 3 Jan)

| Item | Owner | State |
| --- | --- | --- |
| Report: introduction, methods, cost, evaluation, privacy, MRS validation, related work, limitations, conclusion | both (proposal 9.5) | every draft merged in `docs/report/` (#33, #34, #38, #59, #60); the abstract and the assembly order are in #55 |
| G4 first (20 Dec): merge #44; #30, #31 (0019 signed by both), #42, #48 and #57 are merged and the 0020 re-runs are done (#49, #53) | both | in progress |
| Final figures (`reporting/figures.py`) | Nourhane | done: E2 floors and E4 intervals merged (#43), H7a merged with #31, 0016 with #57 |
| Same-model population attacks and H7b's E4 half (cloud, cached E4 models) | Nourhane, run by Hiba | done; merged (#35) |
| SSD as the stretch method on the E2 cells (0018) | Hiba (code), Nourhane (laptop run) | done; merged (#48) |
| Reproduction from a fresh clone (proposal 10, 12.2) | both | tables met: a fresh clone of 93a9a29 on 2 Nov rebuilt all 39 summaries byte-identical in 17 s (Linux, Python 3.13, torch 2.14.1, numpy 2.5.3, pandas 3.0.5, matplotlib 3.11.2), the MVP figures too; only `e2_curves.png` and `e5_curves_1pct.png` differ (fonts). #43's figures are merged; the environment record is #54 |
| Claims checklist (proposal 12.2, `docs/report/README.md`) | both | 9 of 10 ticked; the runs log (#44) closes the last one |
| Demo rehearsed twice, offline (`docs/demo.md`) | Nourhane (timing laptop) | to do |
| Slides (proposal 9.5: each presents her half and rehearses questions on the other's) | both | draft deck ready, with the post-0020 numbers (2 Nov); cover (supervisor, date) to fill |

## Rules that the tests enforce

- `models/`, `unlearning/` and `calibrate/` never reference H_eval or the test set.
- Splits load only if their content matches the recorded sha256.
- The same seed gives bit-identical weights; retrained models use a fresh derived seed.
- The logistic-regression L2 penalty covers biases (otherwise the Hessian is singular).

## Git workflow (section 8.5)

- `main` is protected. Branch as `hiba/<topic>` or `nourhane/<topic>`.
- Every pull request is reviewed by the other person within 24 hours and must pass CI.
- One issue per deliverable (H1–H7, N1–N8), labelled with owner and week.
- Friday: merge, then run `configs/smoke.yaml` on both laptops.
- Interface or protocol changes need a decision record in `docs/decisions/`.
