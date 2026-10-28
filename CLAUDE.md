# ForgetMe — instructions for Claude Code

Oracle-audited study of machine unlearning on Fashion-MNIST (small CNN + L2 logistic
regression), CPU only. Contribution: matched-reference stopping (MRS), a retrain-free
stopping rule validated against retraining oracles. Team: Hiba El Ouazi, Nourhane Elhouari.

Read before any non-trivial task:
- docs/proposal.pdf: the plan; section numbers in code and docs refer to it
- docs/protocol.md: the experimental protocol (frozen at the end of week 4)
- docs/decisions/: accepted and proposed decision records; they override the proposal

## Commands
- Setup: `pip install -e ".[dev]"` inside `.venv` (CPU torch from download.pytorch.org/whl/cpu)
- Tests: `pytest` (synthetic data only, about a minute)
- Lint: `ruff check src tests` (line length 100)
- End to end: `python -m forgetme.runner configs/smoke.yaml`
- Summaries and figures: `python -m forgetme.reporting.build` (from the tracked
  `results/results.parquet`; add `--collect` after a run to fold in `results/*.jsonl`)
- Any Fashion-MNIST training takes minutes to hours: never start one without asking,
  and give a time estimate first.

## Hard rules
- `models/`, `unlearning/`, `calibrate/` never read H_eval or the test set
  (tests/test_access_rules.py). Only `evaluation/`, the runner and reporting may.
- Tuning, thresholds and stopping decisions use the dev condition and H_cal only.
- `splits/v1.json` is frozen; any change is a new version (v2).
- Normalization constants come from H_cal only.
- Seed through `forgetme.seeding`; the same seed gives bit-identical results.
- A change that alters what a cached model or a result row would contain bumps
  `CODE_VERSION` in runner.py.
- Unlearners never modify the input model; every pass is counted in a `CostRecord`
  (forward-only counts 1/3).
- Interface (section 8.1) or protocol changes need a record in docs/decisions/ signed by
  both. A criterion changed after seeing data is disclosed as such.
- Code must run on Linux and Windows (CI runs both): no Unix-only modules at import
  time, and pass `encoding="utf-8"` to every text read or write.

## Research standards
- Every similarity number is shown next to the retrain-vs-retrain noise floor.
- Report example-bootstrap intervals and every seed; no significance tests on 3 seeds.
- Negative and null results are kept and reported with the same weight.
- Never write "guaranteed", "certified" or "compliant" about a neural network.
- Parameter distance is a diagnostic for the CNN, never evidence of forgetting.

## Ownership
Each module docstring names its owner, e.g. "Owner: Nourhane (N8)"; that line is
authoritative. Do not edit the other person's modules in a feature branch: flag the
needed change in the PR description instead, or keep it to a minimal, explained fix.

## Conventions
- Python 3.10+, type hints, `from __future__ import annotations`.
- Code, comments and docstrings in English.
- Tests first for new behaviour, on tiny synthetic data, deterministic.

## Git
- Never commit to main. Branch `hiba/<topic>` or `nourhane/<topic>`.
- `ruff check src tests` and `pytest` pass before any commit.
- PR description follows .github/pull_request_template.md, with one number or plot as evidence.
