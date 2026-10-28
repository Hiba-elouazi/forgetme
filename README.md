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
pytest                                                      # about 10 seconds, synthetic data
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

## What exists today and what comes next

| Ready now | Coming (owner) |
| --- | --- |
| Frozen splits v1; H_cal-only normalization; random, dev, whole-class, atypical forget sets | E1 on the timing laptop, then the MVP (G2) (Nourhane runs, both review) |
| Cross-fitted difficulty proxy (N6) | Peak memory per run (issue #7, Hiba) |
| CNN and logistic regression; seeded, bit-reproducible training; model cache | Protocol freeze, end of week 4 (both) |
| Fine-tuning, NegGrad+, SCRUB on one checkpointed loop; Newton removal | E2 grid with a noise floor per cell (both) |
| MRS controller (7.3), offline replay, E5 arms incl. SCRUB+R | E4 campaign after the freeze (Nourhane) |
| MRS indicator (N8): stratified AUC and tail gaps, permutation τ, drift; dev study (0007) | E5 arms on E1, E2 and E4 checkpoints (both) |
| Similarity with noise floor (N4); loss, confidence and entropy attacks (N5) | Thin Streamlit demo, weeks 9–10 (both) |
| Ensemble tests KLoM-lite and LRT (N7); dev tuning, gate G1, MVP table | |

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
