# ForgetMe

Machine unlearning and the right to be forgotten: an oracle-audited study of how well
approximate unlearning removes the influence of deleted training data from small
models, run entirely on laptop CPUs.

Team: **Hiba El Ouazi** and **Nourhane Elhouari**. The full plan is in the
[project proposal](https://claude.ai/artifact/VYqgu47NAWdcNrihNUw4ou); section numbers
below refer to it.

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
python -m forgetme.timing --logreg --l2 1e-3 --threads 4

# 3. Record the printed lines in docs/decisions/0002-compute-budget.md and apply the rule.
# 4. Set model.epochs in configs/e1_mvp.yaml to the value fixed at G0, then start E1:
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

## What exists today and what comes next

| Ready now | Coming |
| --- | --- |
| Frozen splits v1; H_cal-only normalization | Weeks 2–3: similarity metrics (KS, agreement, JS) with noise floor; more attacks |
| Random, dev and whole-class forget sets | Weeks 3–4: dev tuning (needs the KS metric), E1 with unlearners |
| Fine-tuning, NegGrad+, SCRUB (shared checkpointed loop); Newton removal with convex metrics | Weeks 6–7: MRS indicator (N8), then E5 |
| MRS controller (section 7.3 rules), offline replay, E5 arms incl. SCRUB+R | |
| CNN (421,642 parameters), seeded and bit-reproducible training | Week 5: SCRUB, SCRUB+R, difficulty proxy, atypical sets |
| Logistic regression with exact Hessian and an L-BFGS + damped Newton fit | Weeks 5–6: ensemble tests (E4) |
| Original and retrained-oracle runs with caching | Weeks 6–7: MRS indicator and controller |
| Loss-threshold membership AUC with bootstrap interval | Weeks 9–10: thin Streamlit demo |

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
