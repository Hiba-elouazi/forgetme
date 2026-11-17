# ForgetMe: complete handoff

Written on 17 November 2026 for Hiba El Ouazi, so that a new Claude session (or anyone
joining) can pick the project up exactly where it stands. It records what the project
is, every result with its numbers, every decision, the code, the state of every
deliverable, what is left, and how Hiba likes to work. Read it together with `CLAUDE.md`
(the project's rules, which always win), `docs/protocol.md` (the frozen protocol) and
`docs/decisions/` (the decision records).

State of the repository when this was written: `main` at `1860199` (merge of #61, 4 Nov),
no open pull request, no commit since 4 Nov.

---

## 0. For a new Claude: read this first

**Who you work for.** Hiba El Ouazi (GitHub `Hiba-elouazi`, owner of the repository
`Hiba-elouazi/forgetme`). Her teammate is Nourhane Elhouari (GitHub `NOURHANE-EHOUARI`).
Hiba writes to you in English; she often pastes Nourhane's messages, which are in
French. Answer Hiba in English. When she asks for a message to Nourhane, write it in
French, signed "Hiba".

**How Hiba works with you** (learned over the whole project; follow it):

1. **Drafts first, posting only on request.** Write reviews, comments and messages as
   drafts and show them. Post a GitHub review, comment, decision signature or merge only
   when she explicitly asks ("post", "merge", "tick my box"). Approval to post one thing
   does not extend to the next.
2. **"okay continue"** means: do the next step you recommended at the end of your last
   message. End each message with a clear recommended next step or a yes/no question.
3. **Recompute, never trust.** Every number in a PR, a report draft, the deck or a Word
   file is checked against `results/results.parquet` or `results/summary/` on `main`
   before you approve it. Say what you checked and how.
4. **Research honesty is the point of the project.** Pre-registration, post-hoc choices
   disclosed as post hoc with both numbers, negative and null results reported with the
   same weight, every similarity next to the noise floor, no significance tests on 3
   seeds, never "guaranteed", "certified" or "compliant" about a neural network.
5. **Never start a Fashion-MNIST training run without asking**, and give a time estimate
   first (CLAUDE.md). Rebuilding summaries from the store trains nothing and is fine.
6. **Nourhane's modules are hers.** In a review, ask; in a fix, keep it minimal and
   explained in the PR description. Module ownership is the `Owner:` line in each
   docstring (section 3).
7. **Merges**: merge commits only (never squash or rebase), with `expectedHeadSha` set to
   the full 40-character head SHA, after checking CI and mergeability. Never rewrite
   anyone's history; resolve conflicts by merging `main` into the branch (section 11).

**Tools in this cloud setup.** GitHub through the GitHub MCP tools (`mcp__github__*`: PR
reads, reviews, comments, merges); there is no `gh` CLI. The public GitHub REST API also
answers through `curl` for reads (check runs, annotations, workflow runs). Artifacts
(the deck, the project guide) are read with the Artifact tool.

---

## 1. The project in one page

**Question.** When someone asks for their data to be deleted from a trained model, the
exact answer is to retrain without it, which costs a full training run per request.
Approximate unlearning methods (fine-tuning on the retained data, NegGrad+, SCRUB) start
from the trained model and take a few gradient steps. They are cheap, but nothing says
when to stop: too few steps and the model still remembers; too many and it
over-forgets (the deleted examples look stranger than never-seen data, and retained
accuracy drops). The only reliable judge is a retrained model, which is what the methods
try to avoid computing.

**Contribution.** MRS (matched-reference stopping): a stopping rule that needs no
retrained model at deployment. It compares the forget set's losses with never-seen
examples matched on class and difficulty, and stops when they are indistinguishable.
The project's real claim is the **audit**: MRS and every method are judged against
retraining oracles, on a testbed small enough to retrain for every condition, with every
similarity shown next to the distance between two retrains (the noise floor).

**Novelty claim, scoped.** To the team's knowledge, after screening the papers that cite
SCRUB, Hayes et al. and Zhao et al. (`docs/literature/novelty-check.md`), MRS is the first
rule to combine four properties: one rule for several iterative methods; an online
decision without a retrained model at deployment; never-seen references matched on class
and difficulty; every stop audited against retraining oracles. A retrain-free stopping
rule is not new by itself; the combination is the claim.

**Headline results** (all on `main`, post-decision 0020):

| What | Result |
| --- | --- |
| Pre-registered criterion 7.5 (MRS closes ≥ 50% of the fixed-to-oracle gap for ≥ 2 of 3 methods at no more compute) | **NOT MET** at 1%, over all six conditions, and over the four unseen at the freeze; same verdict before and after 0020 |
| Best method | NegGrad+ at random 1%: 1.6 noise floors from retraining (0.8-2.2 over seeds); the untouched original is at 6.0 |
| At 5% and 10% | every method 14-29 floors away on average vs 16-32 for the original: the 1% budget does not transfer |
| SCRUB (as tuned) | diverges to NaN in 12 of 12 runs at 5% and 10% (decision 0015) |
| Privacy (E4, 16-model ensembles) | a per-example LRT still separates every method from retraining (NegGrad+ +0.046 [+0.024, +0.071]) |
| H7a (indicator calibration) | met as a point estimate only: 34 of 36 retrains accepted (95% CI 81-99%), 18 of 18 originals rejected, under a band rule set after the data (0019); 28 of 36 otherwise |
| H7b (indicator validity) | descriptive (0017): |g| tracks the distance in 49 of 51 trajectories, but a step counter does in 45 |
| H7d (difficulty matching) | supported, predicted before data: without it MRS stops 12 of 12 unseen atypical runs at the first check |
| Newton removal (logistic regression) | closes 96.4% / 93.0% / 88.6% of the distance at 1/5/10%; pays only with a precomputed Hessian |
| SSD (stretch method) | cheap (5.1-6.1% of a retrain) but collapses the model on 9 of 9 atypical runs |

---

## 2. Timeline and gates

Week 1 started Monday 26 Oct 2026. The repository started on 24 Oct.

| Date | What happened |
| --- | --- |
| 24 Oct | Repository: interfaces (0001), frozen splits, models, runner |
| 26-28 Oct | E0 timing (0002), dev tuning, E1 MVP, E5 at random and atypical 1% (cloud); decisions 0002-0013 |
| 28 Oct | Protocol signed by both |
| 29 Oct | Protocol frozen (#16, with 0014); G2 met; E1 on the timing laptop (#18) |
| 30 Oct | E2 + E3 on the timing laptop (#28); SCRUB diverges (issue #24, 0015); E4 trained in the cloud (#25); G3 met |
| 31 Oct-1 Nov | H7a re-run, H7b, 0016 run (4x cap), SSD (0018) runs, all on the timing laptop; the utility-guard rounding bug found and fixed (0020, #47) |
| 1-2 Nov | 0020 re-runs: E5 1% in the cloud (#49), E2 arms on the timing laptop (#53) |
| 2-4 Nov | Same-model population attacks (#35), H7a merged with 0019 signed (#31), figures (#43, #57), report drafts (#33, #34, #38, #55, #59, #60), runs log (#44); G4 met (#61, 4 Nov) |
| 2 Nov ~21:00 UTC | GitHub Actions stops starting jobs (account billing / spending limit) |
| 3 Jan 2027 | M5 delivery deadline |
| Defence | The deck cover says 1 January 2027; the Word report on `nourhane/report-word` says "to be confirmed". Not settled |

**Gates (proposal 10.2, `docs/gates.md`)**

| Gate | Due | Status |
| --- | --- | --- |
| G0 Compute calibrated | 1 Nov | met: Hiba's laptop 40.9 s/epoch, Nourhane's 28.3 s/epoch (0002) |
| G1 Memorization signal | 8 Nov | failed as written (loss AUC 0.51-0.54, intervals overlap), disclosed; met as restated in 0005 (tail-share difference excludes 0 on every seed, three machines) |
| G2 MVP | 22 Nov | met 29 Oct (one-command rebuild, Newton check, protocol frozen, novelty re-check, both reviewed) |
| G3 Main grid | 6 Dec | met 30 Oct (E2 complete, E4 trained, indicator tested against a mock) |
| G4 Results frozen | 20 Dec | met 4 Nov (E5 complete, H7a/H7b measured, final figures, every failed run documented) |
| M5 Delivered | 3 Jan | left: two offline demo rehearsals (section 13) |

---

## 3. Team, ownership and work packages

The proposal splits the work into deliverables H1-H7 (Hiba) and N1-N8 (Nourhane). The
`Owner:` line in each module's docstring is authoritative.

| Package | Content | Modules |
| --- | --- | --- |
| H1 | models and training, model cache | `models/cnn.py`, `models/logreg.py`, `models/train.py`, `models/cache.py` |
| H2 | fine-tune, NegGrad+, the iterative loop, dev tuning | `unlearning/finetune.py`, `neggrad.py`, `iterative.py`, `tune.py` |
| H3 | Newton removal and the convex check | `unlearning/newton_lr.py`, `evaluation/convex.py` |
| H4 | cost accounting (passes, FLOPs, seconds, memory) | `evaluation/cost.py` |
| H5 | SCRUB, tuning | `unlearning/scrub.py`, `tune.py` |
| H6 | MRS controller, E5 arms, stopping | `calibrate/controller.py`, `calibrate/arms.py`, `stopping.py` |
| H7 | results store and reporting | `reporting/store.py`, `build.py`, `e2.py`, `e3.py`, `e5.py`, `e5_figure.py`, `mvp.py`, `gate_g1.py`, `replication.py`, `arms_replay.py` |
| Hiba, other | retrain, base interface ("changes need both"), timing, SSD (stretch) | `unlearning/retrain.py`, `unlearning/base.py`, `timing.py`, `unlearning/ssd.py` |
| N1 | datasets, splits | `data/datasets.py`, `data/splits.py` |
| N2 | forget sets | `data/forget_sets.py` |
| N3 | runner | `runner.py` |
| N4 | similarity, noise floor, utility, rescoring | `evaluation/similarity.py`, `noise_floor.py`, `utility.py`, `rescore_tuning.py` |
| N5 | membership attacks | `evaluation/mia.py` |
| N6 | difficulty proxy | `data/difficulty.py` |
| N7 | E4 ensembles and tests | `e4.py`, `evaluation/ensemble.py`, `reporting/e4.py` |
| N8 | MRS indicator, H7a, H7b, figures, 0016 report | `calibrate/indicator.py`, `indicator_study.py`, `h7a.py`, `evaluation/validity.py`, `reporting/figures.py`, `reporting/x0016.py` |
| Nourhane, other | evaluation suite, atypical inspection, environment record (12.2) | `evaluation/suite.py`, `data/inspect_atypical.py`, `reporting/environments.py` |
| Both | demo | `demo.py`, `app/streamlit_app.py` (first draft Hiba) |

Shared and signed by both: the protocol, interfaces (section 8.1) and every decision
record. Report sections each name their owner (section 13).

**Slide split for the defence**: Hiba presents slides 1-6, 10-12 (SSD, the criterion,
0016), 16 (Newton) and 19 (conclusion); Nourhane presents 7-9, 13-15, 17-18 and 20 (demo).

---

## 4. Repository map

```
CLAUDE.md                     rules for Claude Code (read first; they override this file)
README.md                     project README: setup, results so far, status table (Nourhane keeps it current)
pyproject.toml                package forgetme; extras [dev] (pytest, ruff), [app] (streamlit); ruff line length 100
.github/workflows/ci.yml      CI: ubuntu + windows, Python 3.11, CPU torch, ruff, pytest, smoke run
.github/pull_request_template.md   What changed / Why / Tests / Evidence / Checklist
.claude/skills/review-pr/     /review-pr: review a PR against the rules (draft only, never posts)
.claude/skills/deliverable/   /deliverable: implement one H/N deliverable, tests first
configs/                      smoke, dev (+ dev_ssd, dev_scrub_authors), e1_mvp, e2/*, e3/*, e3_convex,
                              e4_ensembles, e5_random, e5_atypical, exploratory/0016_*, stretch/e2ssd_*
splits/v1.json                frozen splits (sha256 f238f46e...); any change is a new version v2
src/forgetme/
  data/        datasets, splits, forget_sets, difficulty, inspect_atypical      (Nourhane)
  models/      cnn, logreg, train, cache                                      (Hiba)
  unlearning/  base, iterative, finetune, neggrad, scrub, retrain, newton_lr, ssd   (Hiba)
  calibrate/   indicator, indicator_study, h7a (Nourhane); controller, arms (Hiba)
  evaluation/  similarity, noise_floor, utility, mia, ensemble, validity, suite, rescore_tuning
               (Nourhane); cost, convex (Hiba)
  reporting/   store, build, e2, e3, e5, e5_figure, mvp, gate_g1, replication, arms_replay (Hiba);
               e4, figures, environments, x0016 (Nourhane)
  runner.py    runs a config: trains or loads models, unlearns, evaluates, appends rows
  tune.py      dev tuning (oracle allowed only here)
  stopping.py  E5: every stopping arm read off one stored trajectory
  e4.py        E4 ensembles, --population, --h7b
  demo.py      offline demo preflight; app/streamlit_app.py is the demo page
  seeding.py   all seeds go through here; same seed => bit-identical results
  timing.py    E0 timing
tests/         26 files, synthetic data only, about a minute; test_access_rules.py,
               test_report_language.py and test_utility_guard.py encode project rules
results/
  results.parquet   THE tracked results store (every row of every run; section 10)
  summary/          generated summaries (41 .md/.csv) and figures; rebuilt by one command
  environment/      timing-laptop.txt (pip freeze of the timing laptop, 2 Nov)
  replications/     E1 on Hiba's laptop (#9) and in the cloud
  figures/          MVP figures
  *.jsonl           local, git-ignored run outputs (in this cloud container they are CLOUD
                    copies: never fold them into the store; section 10)
docs/
  proposal.pdf      the plan; section numbers everywhere refer to it
  protocol.md       the frozen protocol (amended only through decision records)
  decisions/        0001-0020 (section 9)
  gates.md          gate status and evidence
  runs-log.md       every failed, interrupted and superseded run (G4)
  demo.md           demo runbook and the (empty) rehearsal log
  runbook-e2.md, runbook-week2.md   how E2 and week 2 were run on the laptop
  literature/       novelty-check.md (the screening behind the novelty claim)
  report/           the report drafts, one file per section, plus README (assembly order, checklist)
```

---

## 5. Setup, commands, CI

```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
ruff check src tests                                       # must pass before any commit
pytest                                                     # synthetic data, about a minute
python -m forgetme.runner configs/smoke.yaml               # end to end, ~15 s
python -m forgetme.reporting.build                         # rebuild every summary + figure from results.parquet
python -m forgetme.reporting.arms_replay                   # re-decide every MRS arm from stored curves
python -m forgetme.reporting.replication                   # E1 across machines
python -m forgetme.demo <configs...>                       # demo preflight (offline, trains nothing)
streamlit run app/streamlit_app.py                         # demo page (pip install -e ".[app]")
```

In this cloud container the package is installed system-wide (`python`, Python 3.13,
torch 2.14.1); there is no `.venv`. A full rebuild takes about 2 minutes; the full test
suite about 4-8 minutes here.

**Fresh-clone reproduction** (last done 5 Nov on `1860199`): ruff clean, full pytest
passing, all 41 summary tables byte-identical; only PNGs differ, by fonts (5 here, 3 in
Nourhane's container). Figures are byte-identical only on the same machine.

**CI** (`.github/workflows/ci.yml`): Linux and Windows, ruff, pytest, smoke run. **Since 2
Nov about 21:00 UTC no job starts**: every check run fails in 3-4 s with the annotation
"The job was not started because recent account payments have failed or your spending
limit needs to be increased". Only Hiba can fix it (GitHub Settings → Billing & plans).
Until then: run ruff, pytest and the build locally, say so in the PR, and merge on Hiba's
explicit ask (#59, #31 and later PRs were merged this way). To confirm a red check is
billing and not code:

```bash
curl -s https://api.github.com/repos/Hiba-elouazi/forgetme/commits/<sha>/check-runs
curl -s https://api.github.com/repos/Hiba-elouazi/forgetme/check-runs/<id>/annotations
```

---

## 6. Rules (from CLAUDE.md; they override everything here)

- `models/`, `unlearning/`, `calibrate/` never read H_eval or the test set
  (`tests/test_access_rules.py`). Only `evaluation/`, the runner and reporting may.
- Tuning, thresholds and stopping decisions use the dev condition and H_cal only.
- `splits/v1.json` is frozen; normalization constants come from H_cal only.
- Seed through `forgetme.seeding`; the same seed gives bit-identical results.
- A change that alters what a cached model or a result row would contain bumps
  `CODE_VERSION` in `runner.py` (currently `"0.2.0"`).
- Unlearners never modify the input model; every pass is counted in a `CostRecord`
  (forward-only passes count 1/3).
- Interface (8.1) or protocol changes need a decision record signed by both. A criterion
  changed after seeing data is disclosed as such.
- Code runs on Linux and Windows: no Unix-only modules at import time; `encoding="utf-8"`
  on every text read and write.
- Every similarity number next to the retrain-vs-retrain noise floor; example-bootstrap
  intervals and every seed; no significance tests on 3 seeds; negative and null results
  kept with the same weight; never "guaranteed", "certified" or "compliant" about a
  neural network (`tests/test_report_language.py`); parameter distance is only a
  diagnostic for the CNN.
- Conventions: Python 3.10+, type hints, `from __future__ import annotations`, English
  code and docs, tests first on tiny synthetic deterministic data.
- Git: never commit to `main`; branches `hiba/<topic>` or `nourhane/<topic>`; ruff and
  pytest pass before any commit; PR description follows the template with one number or
  plot as evidence.

---

## 7. The scientific design

### 7.1 Data and splits

Fashion-MNIST, `splits/v1.json`: D_train 50,000; H_cal 5,000; H_eval 5,000; test 10,000;
E4 pool P = 20,000 examples inside D_train. Normalization from H_cal only.

### 7.2 Models

- **CNN**, 421,642 parameters, padding 1, SGD momentum 0.9, batch 128, weight decay 5e-4,
  cosine schedule, no augmentation, 20 epochs (0004). Every original passes 99.5%
  training accuracy.
- **Logistic regression** on 14x14 pooled images plus a bias input, summed loss, L2 = 1.0,
  fit to a gradient norm below 1e-8 (0004). Its optimum is unique, so parameters can be
  compared directly (the convex track).
- Retrains use `derive_seed(seed, "retrain")`; noise-floor retrains
  `derive_seed(seed, "retrain", "noise-floor")`.

### 7.3 Forget sets

Random and atypical at 1%, 5%, 10% of D_train (500, 2,500, 5,000), seeds 0-2. Atypical:
uniform from the hardest within-class quintile of a cross-fitted difficulty proxy (two
half-size models per seed), class-balanced like D_train. Caveat (0007): about 40% of an
atypical 1% set has low out-of-sample loss, because easy classes have no truly hard
examples. Also: a whole-class set (sanity) and **dev** (random 1% under its own seed,
tuning only, the only place the oracle may be used for choices).

### 7.4 Methods and frozen settings (dev-tuned, then transferred unchanged)

Selection: smallest distance to the dev retrain, at most 1 point of retained-probe
accuracy lost.

| Method | Setting | Fixed budget (steps of 128 retained examples) |
| --- | --- | --- |
| Fine-tune | lr 0.01 | 450 |
| NegGrad+ | lr 0.01, beta 0.95 | 300 |
| SCRUB v2 | lr 0.02, max_epochs 1 (alpha 0.001, gamma 0.99, T 4); no effective max step at 1% (0013); diverges at 5% and 10% (0015) | 774 (re-tuned, 0013) |
| Newton removal | one Newton step with the full-data Hessian (no Guo et al. noise, so not certified) | closed form |
| SSD (stretch, 0018) | alpha 2, lam 1 (dev-selected; the authors' setting is alpha 10, lam 1); matches the authors' code bit for bit (`tests/test_ssd.py`) | one shot: two importance passes, |D| + |F| example passes |

### 7.5 Metrics

- **Primary**: 1-Wasserstein distance between the forget set's **log(1 + loss)**
  distributions, unlearned vs retrained (0010). History: KS (proposal) did not separate the
  original from retraining (0.92 < 1 over 5 dev retrains); raw W1 (0006) separated them
  (3.3) but 10 of 500 examples held 57% of it; W1 log1p separates best (4.6).
- **Noise floor**: the same distance between two retrains of the same seed. Distances are
  reported in floors: 1 = as close as a second retrain.
- Secondary: utility (accuracy and loss on F, retained, test; per class); population
  attacks (loss, confidence, entropy; AUC with bootstrap CI; TPR at 1% FPR; F vs H_eval);
  tail share (0005); agreement and JS divergence on F and test; raw W1 and KS; parameter
  distance (CNN: diagnostic only); E4's KLoM-lite and per-example LRT; cost in passes,
  FLOPs (logreg), seconds (median of 3 on one laptop) and peak memory.

### 7.6 Experiments

| Block | Design | Where it ran |
| --- | --- | --- |
| E0 | timing calibration (0002) | both laptops, cloud |
| E1 | random 1%, 3 methods, seeds 0-2, noise floor on every seed (`configs/e1_mvp.yaml`) | timing laptop (#18); replicated on Hiba's laptop (#9) and the cloud |
| E2 | random 5%, 10%; atypical 1%, 5%, 10%; seeds 0-2 (`configs/e2/*`) | timing laptop (#28) |
| E3 | logistic regression, random 1%, 5%, 10% (0014) | timing laptop |
| E4 | 16 originals + 2 x 16 retrains on P, random 1% and atypical 1% of P; budgets as epochs (0011); every comparison 8 vs 8, cross-fitted; per-example LRT, KLoM-lite; population attacks and H7b's E4 half on the same models (#35) | cloud (#25, #35) |
| E5 | every stopping arm read off one run per (condition, seed, method) to 2x the fixed budget | 1%: cloud (re-run #49); E2 cells: timing laptop (re-run #53) |
| 0016 | NegGrad+ at 5% and 10% to 4x its budget, exploratory, post hoc (`configs/exploratory/`) | timing laptop (#42) |
| SSD | SSD on the six E2 cells (`configs/stretch/`) | timing laptop (#48); dev grid in the cloud |

The protocol froze before E2 and E4. E1, E3 and the two 1% E5 conditions were seen before
the freeze and are labelled so; the four E2 conditions at 5% and 10% are confirmatory.

### 7.7 MRS in detail (proposal 7.3, decisions 0007-0009, 0020)

- Every **K = 50** steps, compute g = stratified AUC gap (or tail gap, q = 0.9) between the
  forget set's losses and all of H_cal in the strata F occupies, weighted as in F. Strata:
  class, or class x difficulty quintile.
- tau = 95th percentile of |g| over 1,000 within-stratum permutations.
- **Band** epsilon = max(tau at the run's first check, |g| of the retrained dev model).
- **Stop** when |g| <= epsilon at **2** consecutive checks. **Overshoot** (g < -epsilon):
  stop and rewind to the smallest-|g| checkpoint.
- **Utility guard**: fires when accuracy on a fixed 1,000-example retained probe drops by
  **more than** 1 point below the original's (`controller.drop_exceeds`, with a 1e-9
  rounding tolerance since 0020).
- **Drift guard**: fires when the references drift by more than delta_M for 2 consecutive
  checks (0009). delta_M = 0.0445 in the cloud (E5 at 1%, re-measured under SCRUB v2,
  0013; 0.0476 with v1) and 0.05145 on the timing laptop (E2).
- **Hard cap**: 2x the fixed budget. Compute charged: passes up to the deciding check plus
  F + H_cal + probe forward passes per check (1/3 each).
- **Variants** (`stopping.VARIANTS`): `mrs_class_auc`, `mrs_class_tail`,
  `mrs_classdiff_auc` (**primary**, 0007), `mrs_classdiff_tail`; each also with
  `_guard2` (2-point utility guard, sensitivity 0012).
- **E5 arms**: `fixed` (transferred budget), `oracle` (best checkpoint by the primary
  metric, uses the retrain: an upper reference, never deployable), `oracle_w1`, `rewind`
  (SCRUB+R style), and the MRS variants.

### 7.8 Hypotheses (protocol, verbatim in short)

- RQ1: at random 1%, NegGrad+ and SCRUB bring forget-vs-unseen membership to the
  retrained level; fine-tuning does not.
- RQ2: on test data all methods are inside the noise floor; on the forget set they are not.
- RQ3: test-accuracy loss grows with forget-set size and is largest for ascent methods.
- RQ4: population attacks report less residual signal than per-example ensemble tests.
- RQ5: approximate methods need a small fraction of retraining's passes at 1%, the
  advantage shrinks with |F|; for logistic regression the Hessian costs about one retrain,
  so Newton pays only with a precomputed Hessian.
- RQ6: atypical forget sets leave more residual signal than random ones at equal utility.
- RQ7: MRS ends closer to the oracle than a transferred fixed budget, most of all on
  atypical sets.
- H3: one Newton step closes ≥ 90% of the original-to-retrain parameter distance and cuts
  the retained gradient ≥ 10x at random 1% (0004, revised post hoc from 100x).
- H7a: the indicator accepts the retrained model in ≥ 90% of draws and rejects the
  original; report power by forget-set size.
- H7b: |g_t| rank-correlates with the oracle distance across checkpoints.
- H7c: MRS ends closer than the fixed budget at no more compute (criterion 7.5), and
  matches rewind at less compute.
- H7d: on atypical sets class-only matching stops too early; difficulty matching fixes
  it; on random sets the two agree.

**Criterion 7.5, operationalized**: for ≥ 2 of 3 methods, MRS (class x difficulty AUC)
closes ≥ 50% of the gap between the fixed budget and the oracle in the primary metric,
as the ratio of means over all (condition, seed) runs, **without more compute on every
run**. Reported over all six conditions and over the four unseen at the freeze
(`python -m forgetme.reporting.e5`).

**Declared sensitivity analyses (0012)**: 2-point utility guard; raw W1; the three
non-primary variants; atypical from the global hardest quintile (exploratory). They never
change the verdict.

---

## 8. Every result, with numbers

All from `results/summary/` on `main`. Brackets after a post-0020 number give the
pre-0020 value.

### 8.1 E1 / E2: distance to retraining in noise floors (`e2_grid.md`)

Mean [min, max] over 3 seeds; floor = W1 log1p between two retrains.

| Method | random 1% | random 5% | random 10% | atypical 1% | atypical 5% | atypical 10% |
| --- | --- | --- | --- | --- | --- | --- |
| Noise floor | 0.015 | 0.006 | 0.005 | 0.024 | 0.014 | 0.018 |
| Original | 6.0 [3.7, 7.5] | 16.4 [14.4, 17.4] | 20.1 [12.1, 27.6] | 19.8 [10.8, 29.1] | 31.8 [18.0, 46.5] | 25.4 [18.0, 36.7] |
| Fine-tune | 5.4 [3.1, 6.8] | 15.1 [13.0, 16.2] | 18.3 [11.0, 25.3] | 18.4 [10.0, 27.1] | 29.1 [16.5, 42.8] | 23.1 [16.6, 33.3] |
| NegGrad+ | 1.6 [0.8, 2.2] | 14.3 [12.0, 15.5] | 17.7 [10.5, 23.8] | 4.7 [3.1, 6.2] | 26.8 [15.1, 39.4] | 21.8 [15.6, 31.2] |
| SCRUB | 3.8 [1.6, 5.3] | diverged 3/3 | diverged 3/3 | 14.9 [8.5, 22.5] | diverged 3/3 | diverged 3/3 |
| SSD | 3.2 [1.3, 4.5] | 13.4 [12.1, 15.5] | 25.4 [10.6, 54.7] | 40.9 [22.2, 59.8] | 71.6 [40.2, 101.5] | 53.8 [38.4, 75.2] |

- Only NegGrad+ at random 1% gets near retraining (one seed under 1 floor). One SCRUB seed
  reaches 1.6 floors at random 1% but loses 2.65 points of retained accuracy.
- Budgets are fixed step counts: NegGrad+ sees each forget example ~75 times at 1%, 15 at
  5%, 7.5 at 10%. Multiples also grow because the floor shrinks with |F|.
- RQ6: the original is 4.2x (5%), 4.4x (10%), 4.9x (1%) farther on atypical sets in
  absolute distance; 1.3-3.3x in floor units; reversed on one seed.
- Test accuracy: fine-tuning and NegGrad+ within 0.5 point of retraining everywhere; SCRUB
  costs 1.1 points at 1%.
- MVP (E1, `mvp.md`): two retrains differ by raw W1 0.045 / W1 log1p 0.015; NegGrad+ forget
  accuracy 0.951 vs retrain 0.935 vs original 0.999.

### 8.2 SSD (0018, #48)

- Floors above. Cost 5.10% / 5.53% / 6.11% of a retrain at 1/5/10%, exactly as 0018
  predicted; 0.05% / 0.26% / 0.56% with the full-data importances precomputed (computed,
  not measured); 40-85 s per request (median 50 s), 3.5-11.5% of the same seed's retrain.
- Utility: more than 1 point of retained accuracy lost (vs the original, full R as the
  probe) in 15 of 18 runs, including 3 of 3 at random 1% (1.02 / 4.73 / 7.83). Random 10%
  seed 2: 54.7 floors vs the original's 27.6, -15.7 test points, one class at 10.7%.
- Atypical: the model collapses in 9 of 9 runs (test accuracy 0.11-0.34, classes at 0%);
  about 2x farther from retraining than the original.
- Diagnosis (Hiba, after the result, cloud originals, seed 0, no training): alpha 2,
  chosen on random dev, selects 38-62% of the weights on atypical 1% and 5%, against 6% at
  random 5%. A transfer failure of the setting, not an implementation bug.

### 8.3 E4: privacy (`e4_intervals.md`, `e4_ensembles_population.md`)

| Ensemble | LRT acc - reference, random | atypical | Population AUC - retrained, random | atypical |
| --- | --- | --- | --- | --- |
| Original | +0.074 [+0.047, +0.102] | +0.232 [+0.200, +0.264] | +0.029 [+0.019, +0.040] | +0.077 [+0.061, +0.096] |
| Fine-tune | +0.070 [+0.045, +0.097] | +0.207 [+0.176, +0.240] | +0.028 [+0.019, +0.038] | +0.071 [+0.056, +0.089] |
| NegGrad+ | +0.046 [+0.024, +0.071] | +0.133 [+0.108, +0.159] | +0.021 [+0.013, +0.029] | +0.045 [+0.034, +0.058] |
| SCRUB | +0.085 [+0.059, +0.112] | +0.174 [+0.145, +0.203] | +0.024 [+0.015, +0.032] | +0.064 [+0.049, +0.080] |
| Floor (retrain halves) | LRT reference 0.510 | 0.503 | -0.005 [-0.012, +0.002] | -0.001 [-0.008, +0.006] |

- Fine-tuning removes nothing measurable at random (-0.004 [-0.015, +0.007] vs the
  original). 120 intervals, uncorrected for multiple comparisons (~6 would exclude 0 by
  chance).
- Share of the original's gap left, population vs per-example LRT: random fine-tune 96%
  [90, 103] vs 95%, NegGrad+ 72% [61, 81] vs 62%, SCRUB 81% [65, 97] vs 115%; atypical
  92% vs 89%, 59% vs 57%, 83% vs 75%. SCRUB's 115% is a ratio of point estimates, not
  measurably above the original (+0.011 [-0.009, +0.030]).
- RQ4 not supported; RQ1 not supported on ensembles, inconclusive on single models.
- RQ6 (`privacy.md`): per seed, the atypical/random ratio of the paired excess over the
  floor is 4.2-4.3x at 5% and 4.1-4.7x at 10%; smaller in floor units, reversed on one seed.

### 8.4 E5: criterion 7.5 (`e5_both_1pct.md`, `e5_unseen_conditions.md`, `e5_all_conditions.md`)

| Method | 1% (seen at the freeze) | 5% and 10% (unseen, the verdict) | What decides it |
| --- | --- | --- | --- |
| Fine-tune | 58.6%, more compute | 44.9% (42.1%), more compute | almost nothing to close: the gap is under the floor in 7 of 12 runs |
| NegGrad+ | -295% (-370%) | 89.1% (86.7%), at 19.2% (18.9%) of a retrain vs 8.3% | the transferred budget is too short, so the compute clause decides |
| SCRUB | -179% | diverged 12/12 | the setting does not transfer |

- All six conditions: fine-tune 49.7% (41.2%), NegGrad+ 46.5% (44.4%), both with more
  compute. NOT MET everywhere, both versions of 0020.
- Per condition at 1%: NegGrad+ -49% random, -580% (-742%) atypical; fine-tuning 54.5%
  random, 60.1% atypical.
- Per run, unseen: NegGrad+ mean 80% (78%), median 100%, range -47% to 100%; fine-tuning
  -8% (-11%), median 38%, range -613% to 100%. MRS ends 0.0037 above its oracle (0.0045).
- Rewind (H7c's second half): NegGrad+ MRS 0.185 at 19.2% vs rewind 0.211 at 18.4%;
  fine-tuning MRS 0.225 at 17.1% vs 0.221 at 15.1% (within the floor in 10 of 12 runs).
  MRS uses more compute than rewinding in 11 of 12 runs for both methods.
- Sensitivity: 2-point guard NegGrad+ 94.0%; raw W1 88.5% (83.6%). Verdict unchanged.
- RQ7 (distance only): NegGrad+ 91.6% atypical vs 67.5% random beyond 1%; fine-tuning
  41.1% vs 52.8%. Mixed: yes beyond 1%, no at 1% for NegGrad+ and SCRUB.
- Stops at unseen: NegGrad+ 8 budget, 4 utility guard.
- Costs (unseen, ranges over 12 runs): NegGrad+ fixed 8.3%, oracle 15.8% [12.8, 17.1],
  MRS 19.2% [3.7, 22.0]; fine-tuning fixed 6.2%, oracle 9.4% [5.0, 12.1], MRS 17.1%
  [2.2, 20.1].

### 8.5 Decision 0016: the 4x cap (exploratory, `x0016_exploratory.md`)

- The first 12 checks reproduce #28 bit for bit in 12 of 12 runs.
- NegGrad+ keeps improving: the oracle is at the 1,200-step cap in 8 runs, one check
  before it in 4 (censored). Mean distance 0.181 (2x oracle) -> 0.095 (4x oracle), still
  4.8-19.7 floors; 4x oracle cost 32.8% [31.0%, 34.1%] of a retrain; MRS 30.0%
  [3.7%, 43.9%].
- The primary |g| never enters its band (0 of 288 checks; lowest g/epsilon +1.76).
- MRS: at the cap in 5 of 6 random runs (random 10% seed 1: utility guard at step 100).
  Atypical: utility guard 4 times, drift guard 2 times, decided at 550-900 steps
  (checkpoints returned 500-850). Atypical 10% re-decided under 0020: seed 0 650 -> 800,
  seed 1 450 -> 550.

### 8.6 H7a, H7b, H7d (`h7a_calibration.md`, `h7b_validity.md`, `e4_ensembles_h7b.md`)

**H7a** (decision 0019): a draw is accepted if |g| <= every method run's band of its
condition and seed; rejected if g is above every band; overshoot if below minus every
band; otherwise mixed (not accepted). Diverged runs have no band.

| Variant | Retrains accepted, 0019 | with diverged bands | Originals rejected, 0019 | with diverged bands |
| --- | --- | --- | --- | --- |
| class x difficulty AUC (primary) | **34/36** (CI 81-99%) | 28/36 | 18/18 | 18/18 |
| class x difficulty tail | 35/36 | 35/36 | 17/18 | 5/18 |
| class AUC | 18/36 | 18/36 | 8/18 (9/18 overshoot) | 8/18 |
| class tail | 17/36 | 17/36 | 9/18 | 3/18 |

- Smallest original at +1.69 band widths. Not-accepted retrains: atypical 1% s0 noise
  floor at -1.04 band widths; random 10% s0 oracle at +1.10.
- Power on random sets (originals rejected): 21% at 50 examples, 48% at 100, 82% at 250,
  100% at full size. Tail variant 27/53/63% vs AUC 60/74/91% pooled.
- E1's band comes from E5 at random 1% (cloud) while E1's scores are laptop models (a
  disclosed mix of machines).

**H7b** (descriptive, 0017): |g| positive in 49 of 51 defined trajectories (63 total, 12
diverged), median +0.79; step counter 45 of 51, median +0.83. |g| beats the counter in 21
of 51, but in 8 of 11 where the counter's rho < 0.5 (mostly NegGrad+ overshooting at 1%).
Unseen conditions: |g| positive 24 of 24 (+0.82), counter +0.91. E4 half: mixed, positive
on atypical, negative on random, mostly as the clock.

**H7d**: on unseen atypical sets class-only matching stops at the first check on
overshoot in 12 of 12 runs (closing -65% NegGrad+, -187% fine-tuning); class x difficulty
closes 91.6% (88.9%) for NegGrad+. On random sets the two decide at the same check in 12
of 12 and return the same checkpoint in 11 (fine-tuning random 5% s1: 600 vs 750). In H7a
class-only accepts 0 of 18 atypical retrains and reads the original as overshoot 9 of 9.

### 8.7 E3 and cost (`e3_sizes.md`, `docs/report/cost.md`)

| Forget set | Distance closed | Gradient drop | Request / retrain | Request + Hessian / retrain |
| --- | --- | --- | --- | --- |
| 1% (500) | 96.4% [93.9, 97.9] | 28.3x [22.5, 34.0] | 2.2% | 103% |
| 5% (2,500) | 93.0% [91.3, 94.7] | 10.4x [9.6, 11.5] | 6.5% | 112% |
| 10% (5,000) | 88.6% [83.5, 91.6] | 6.7x [5.0, 7.7] | 12.5% (0014 predicted 11.3%) | 124% |

Request GFLOP 4.7 / 13.2 / 23.9 (as predicted), Hessian 213 GFLOP, retrain 211 / 203 / 192.
Request 0.24-0.79 s vs 35-69 s per retrain on the timing laptop.

CNN pass ratios (measured = predicted): fine-tune 5.8 / 6.1 / 6.4%, NegGrad+ 7.8 / 8.1 /
8.5%, SCRUB 13.4% (diverged beyond). E1 wall-clock 6.6-21.9% of a retrain; the laptop ran
28.3 s/epoch in calibration but 37-58 s sustained (issue #24 era), 19-20 min per E2 retrain.

### 8.8 Verdict on every hypothesis (`docs/report/conclusion.md`)

| Hypothesis | Verdict |
| --- | --- |
| RQ1 | not supported on E4's ensembles; inconclusive on single models (E1) |
| RQ2 | supported on the forget set (exceptions at random 1%); inconclusive on test data, except SCRUB at random 1% |
| RQ3 | not supported for fine-tuning and NegGrad+ at the transferred budgets; SCRUB collapses at 5-10% |
| RQ4 | not supported on the same E4 models |
| RQ5 | supported, both halves |
| RQ6 | supported in the paired excess on every seed; smaller in noise-floor units |
| RQ7 | mixed: yes beyond 1% (most on atypical for NegGrad+); no at 1% for NegGrad+ and SCRUB |
| H3 | met on seeds 0-2 (93.9-97.9%, 22.5-34.0x); thresholds revised post hoc (0004) |
| H7a | met as a point estimate, not with confidence, under 0019 (post hoc) |
| H7b | descriptive (0017): a step counter does almost as well |
| H7c | not supported: criterion 7.5 NOT MET everywhere |
| H7d | supported by E5's decisions on unseen data |

---

## 9. Decision records (`docs/decisions/`)

All 20 are signed by both. 0018, 0019 and 0020 read "accepted" since #61 (their status
lines say accepted + date of the second signature); the older ones keep their original
status line format.

| # | Decision | Timing relative to data |
| --- | --- | --- |
| 0001 | Module interfaces | before data |
| 0002 | Compute budget (G0) | before data |
| 0003 | The iterative unlearning loop and its budget | before data |
| 0004 | G0 settings, logistic-regression L2, Newton criterion (90%, 10x; was 100x) | post hoc |
| 0005 | G1 fails as written; the signal is in the tail (restated G1) | post hoc |
| 0006 | Primary metric W1 instead of KS; dev-tuned settings | before E2/E5 |
| 0007 | Indicator = stratified AUC with class x difficulty (answer to 0005) | after E5 at 1%; returns to the pre-registered design |
| 0008 | E5 arms and MRS calibration | before E5 |
| 0009 | Drift guard recalibrated (patience 2); how "averaged" is computed | post hoc, after E5 v1 |
| 0010 | Primary metric W1 of log(1 + loss) | before E5 |
| 0011 | E4 budgets transfer as epochs; comparison design | design after the pilot |
| 0012 | Sensitivity analyses declared at the freeze | at the freeze |
| 0013 | SCRUB max pass over the whole forget set (v2), SCRUB re-tuned; delta_M 0.0476 -> 0.0445 | after E1 and E5 1%, before E2/E4 |
| 0014 | E3 at random 5% and 10% (with FLOP predictions) | before those runs |
| 0015 | SCRUB diverges at 5-10%; diverged runs counted, never dropped | reporting rule after one E2 row |
| 0016 | Exploratory NegGrad+ with a 4x cap | post hoc, exploratory, no verdict |
| 0017 | H7b descriptive next to a clock baseline; E4 half specified before measured | post hoc (after the curves) |
| 0018 | SSD as the stretch method after G3 met early | after core results, before any SSD run |
| 0019 | H7a's band: how bands combine; diverged runs have none (amends 0015 pt 2 for H7a only) | post hoc; signed Nourhane 1 Nov, Hiba 2 Nov |
| 0020 | Utility guard fires on more than 1 point (float rounding made it fire on exactly 1) | code fix after E2/E5 seen; both versions reported |

**0020 in detail** (the last scientific change): 0.995 - 0.985 = 0.010000000000000009 in
floats, so a drop of exactly 10 of 1,000 probe examples fired the "more than 1 point"
guard. `controller.drop_exceeds(original, current, max_drop)` now returns
`original - current > max_drop + 1e-9`; tuning (`tune.select`) and rescoring use it too
(#52). `reporting/arms_replay.py` re-decides every stored MRS arm from its curves: 17 of
504 arms moved (9 in E5 1%, 8 in E2), all re-run without training (#49, #53); the replay
now lists 0 differences out of 600 arms (504 + 96 from 0016). `tests/test_utility_guard.py`
pins it.

---

## 10. The results store and reporting pipeline

- Every run appends JSON lines to `results/<source>.jsonl` (git-ignored, local). The store
  `results/results.parquet` (tracked) keeps every source verbatim: columns `source`,
  `line`, `row`. `python -m forgetme.reporting.build` rebuilds every summary and figure
  from it, with no model and no training. Hand-written `## Reading` sections in summaries
  are kept across rebuilds.
- 49 sources on `main`: `dev_scrub_authors`, `dev_tuning`, `dev_tuning_ks_run`,
  `e0_timing`, `e0_timing_nourhane_laptop`, `e1_mvp`, `e1_mvp_week1`,
  `e2_{random_05,random_10,atypical_01,atypical_05,atypical_10}` (+ `_arms`, `_curves`),
  `e2ssd_{random,atypical}_{01,05,10}`, `e3_convex`, `e3_random_05`, `e3_random_10`,
  `e4_ensembles_examples`, `e4_ensembles_h7b`, `e4_ensembles_population`,
  `e5_{random,atypical}_{arms,curves}`, `e5_random_v1`, `h7a`, `h7a_power`,
  `x0016_{random,atypical}_{05,10}_{arms,curves}`.
- `HISTORICAL` (kept as written, not rebuilt as current): `dev_tuning_ks_run`,
  `e1_mvp_week1`, `e5_random_v1`. `NEEDS_MODELS` (not rebuildable from the store):
  `dev_tuning.csv`, `gate_g1.csv`, `indicator_*`.
- Only 186 of 14,525 non-historical rows carry an `env` record (runner, timing, rescore
  rows; H7a's 6,696 rows carry none); `results/summary/environments.md` lists the rest by
  source (#54).

**Never run `build --collect` or `store` without `--only` in this cloud container.** The
`results/*.jsonl` here are cloud copies; folding them would overwrite the timing laptop's
rows. `python -m forgetme.reporting.store --only <source> ...` folds only named sources.

**Folding a PR's own sources onto main's store** (the procedure used for #42, #48, #31 when
a store conflicted): start from `main`'s parquet, write the PR's new sources as jsonl in a
temporary directory, `store.collect(tmpdir, only=[...])`, copy the result over
`results/results.parquet`, check that every other source equals `main`'s byte for byte,
rebuild, and confirm that no summary changes except the PR's own. A helper:

```python
# fold.py <main.parquet> <pr.parquet> <out.parquet> <prefix>...
import shutil, sys, tempfile
from pathlib import Path
import pandas as pd
from forgetme.reporting import store
main_p, pr_p, out_p, *prefixes = sys.argv[1:]
main, pr = pd.read_parquet(main_p), pd.read_parquet(pr_p)
extra = sorted(s for s in pr["source"].unique() if s.startswith(tuple(prefixes)))
assert extra and not set(extra) & set(main["source"])
with tempfile.TemporaryDirectory() as d:
    shutil.copy(main_p, Path(d) / store.STORE)
    for s in extra:
        rows = pr[pr.source == s].sort_values("line")["row"]
        (Path(d) / f"{s}.jsonl").write_text("".join(r + "\n" for r in rows), encoding="utf-8")
    store.collect(d, only=extra)
    shutil.copy(Path(d) / store.STORE, out_p)
```

(`git show origin/main:results/results.parquet > main.parquet`, the same for the PR head.)

**Machines.** Timing laptop = Nourhane's (Windows 11, Intel family 6 model 142, Python
3.12.10, torch 2.14.1 CPU, 4 threads; package versions in
`results/environment/timing-laptop.txt`): E1, E2, E3, the E2 arms, 0016, SSD, H7a. Hiba's
laptop: the E1 replication (#9). Cloud: E4, E5 at 1%, the SSD dev grid, population
attacks, H7b's E4 half.

---

## 11. History: every pull request

Issues: #7 (peak memory per job, fixed in #13), #24 (SCRUB diverges at 5-10%, -> 0015).

| PR | Branch | What |
| --- | --- | --- |
| #1 | claude/great-cannon-wo30tv | Weeks 1-2: fixes, G0/G1, all core unlearners, MRS controller, dev tuning, MVP |
| #2 | nourhane/windows-cost-fix | Windows support (portable peak memory, UTF-8, Windows CI), Nourhane's G0 timing |
| #3 | nourhane/claude-code-setup | CLAUDE.md, permissions, /deliverable and /review-pr, proposal PDF |
| #4 | nourhane/difficulty-and-indicator | N6 difficulty proxy, N8 indicator, dev study (0007 proposed) |
| #5 | claude/great-cannon-wo30tv | Line-buffered progress in nohup logs |
| #6 | nourhane/n4-n5-metrics | N4 similarity with noise floor, N5 attacks, versioned rows, cached unlearned models |
| #8 | nourhane/novelty-check | Novelty re-check (7.4, G2) |
| #9 | hiba/mvp-replication | MVP replication on Hiba's laptop (E1, E3, G1) |
| #10 | claude/great-cannon-wo30tv | E5 pipeline, first E5 (NOT MET at 1%), E2 configs and runbook |
| #11 | nourhane/n7-ensemble-tests | N7 ensemble tests, E4; freeze decisions 0007 final, 0010-0012 |
| #12 | nourhane/e1-ready | log1p W1 in rows; review follow-ups |
| #13 | claude/great-cannon-wo30tv | H7: E5 curves and figure, results store, one-command rebuild; report drafts; peak memory per job |
| #14 | claude/great-cannon-wo30tv | H5: SCRUB vs the authors' code; max pass fixed (v2), re-tuned (0013) |
| #15 | claude/great-cannon-wo30tv | E5 at the freeze: primary metric (0010), primary variant (0007), sensitivity (0012) |
| #16 | claude/great-cannon-wo30tv | Protocol freeze (G2), 0014, signatures |
| #17 | hiba/replication-compare | Replication tool (H7) |
| #18 | nourhane/e1-timing-laptop | E1 on the timing laptop: NegGrad+ within the floor on all seeds |
| #19 | hiba/report-cost | Cost draft (RQ5) |
| #20 | hiba/demo-app | Demo app (M5) |
| #21 | hiba/e3-sizes | E3 at 5% and 10% vs 0014's predictions |
| #22 | hiba/report-intro | Introduction draft; novelty screen completed |
| #23 | hiba/e2-summary | E2 grid summary, ready before E2 |
| #25 | hiba/e4-cloud | E4 full campaign in the cloud |
| #26 | hiba/scrub-divergence | 0015, diverged runs counted |
| #27 | nourhane/diverged-runs | Diverged runs leave every column |
| #28 | nourhane/e2-e3-timing-laptop | E2 and E3 on the timing laptop: 7.5 NOT MET on unseen; H7d confirmed |
| #29 | nourhane/e4-intervals | E4 paired intervals vs the retrain reference |
| #30 | nourhane/h7b-validity | H7b descriptive (0017) |
| #31 | nourhane/h7a-calibration | H7a under the frozen band (0019) |
| #32 | hiba/exploratory-cap | Decision 0016 |
| #33 | nourhane/report-mrs-validation | MRS validation draft |
| #34 | nourhane/report-evaluation-privacy | Evaluation and privacy drafts |
| #35 | nourhane/e4-population | Same-model population attacks, H7b's E4 half |
| #36 | hiba/e5-all-diverged | "all N runs diverged" instead of nan |
| #37 | nourhane/gates-g3 | Gates G3/G4 status |
| #38 | nourhane/report-related-conclusion | Related work, conclusion, limitations |
| #39 | hiba/report-e2 | Cost draft with E2 measured |
| #40 | hiba/yang-yeung-scope | Yang & Yeung's bound is combinatorial, not our power limit |
| #41 | hiba/ssd | SSD (0018), matched to the authors' code |
| #42 | nourhane/x0016-run | 0016 run and report |
| #43 | nourhane/report-figures | Figures: E2 floors, E4 intervals |
| #44 | nourhane/runs-log | Runs log (G4) |
| #45 | nourhane/readme-status | README status |
| #46 | nourhane/demo-claims | Demo: criterion not met on any condition |
| #47 | hiba/utility-guard | 0020 + arms_replay |
| #48 | nourhane/e2-ssd | SSD on the E2 grid |
| #49 | hiba/e5-1pct-0020 | E5 1% re-run under 0020 |
| #50 | hiba/e5-one-decimal | Criterion lines with one decimal (49.7% no longer prints "50%") |
| #51 | hiba/methods-ssd-0020 | Methods: SSD, 0020 |
| #52 | nourhane/rescore-drop-exceeds | Rescoring through drop_exceeds |
| #53 | nourhane/e2-arms-0020 | E2 arms re-run under 0020 |
| #54 | nourhane/environment-record | Environment record (12.2) |
| #55 | nourhane/report-abstract | Abstract, assembly order |
| #56 | hiba/e2-cells-public | `e2.cells` public |
| #57 | nourhane/x0016-figure | 0016 figure |
| #58 | nourhane/readme-followup | README follow-ups |
| #59 | hiba/cost-update | Cost: post-0020 MRS, 0016, SSD cost |
| #60 | hiba/h7a-tags | Pending tags removed from report drafts |
| #61 | nourhane/g4-met | G4 met, checklist 10/10, 0018-0020 accepted |

**Unmerged branches**: `nourhane/report-word` (the Word report sources, section 13; no PR
yet) and `nourhane/readme-status` (superseded by #45/#58). `claude/great-cannon-wo30tv` is
the cloud session's designated branch, used for #1, #5, #10, #13-#16.

---

## 12. How reviews, merges and messages were done (copy this style)

**Review** (draft, then post on request with `pull_request_review_write`, method
`create`, the full head SHA as `commitID`, event APPROVE / REQUEST_CHANGES / COMMENT):

- First line in bold: the verdict and why, in one sentence.
- What was checked, at which SHA: ruff, pytest, build reproduces summaries, merges
  cleanly into main (`git merge-tree --write-tree origin/main <head>`), and every number
  recomputed with your own code from the store.
- Numbered points: blocking first, then "Nits, optional". Each with file:line, the
  current text, a suggested replacement, and the number that proves it.
- End with "I'll approve once ..." when requesting changes.
- Every GitHub post ends with the footer:

```
---
_Generated by [Claude Code](https://claude.ai/code)_
```

**Before posting**: re-check that the head SHA did not change (`git ls-remote origin
refs/pull/<n>/head`); if it did, re-review the new commits and adjust the draft.

**Merging** (only when Hiba asks): CI green or confirmed billing-blocked with local checks
passing; `merge_method: merge`, `expectedHeadSha` = full SHA. If the PR conflicts with
`main`: check out its branch, `git merge origin/main`, resolve (keep both sides' hooks in
`build.py`/`figures.py`; fold the store as in section 10), rebuild, ruff, pytest, commit
"Merge main into #N (...)", push to the PR branch, wait for CI or local checks, then
merge. When several PRs merge in a row, merge `main` into each in turn. Pitfall seen on
#57: git's conflict blocks can move a shared `return _save(fig, out)` so one function
loses its return; count the returns after resolving.

**Signing a decision** (only when Hiba asks): on the PR branch, change
`Hiba ☐` to `Hiba ☑ (<date>, review of #N)`, keep lines under 100 characters, commit
"<NNNN>: signed by Hiba (...)", push, then merge if asked.

**Messages to Nourhane**: French, warm and concise, starting "Salut Nourhane !",
thanking her, then: what was merged/approved, numbered remarks with the exact proposed
wording, what is left, signed "Hiba". Do not commit Hiba to actions she did not state.

**Commit messages**: a summary line, a body explaining what and why (numbers welcome),
and the attribution lines the harness asks for. Never put a model name in commits, PRs
or code.

**PRs Hiba opens through you**: branch `hiba/<topic>` from `origin/main`, PR body from
`.github/pull_request_template.md` (What changed, Why, Tests added or updated, Evidence,
Checklist), with one number as evidence. Open a PR only when she asks; then subscribe to
its activity and keep it green.

---

## 13. Deliverables and their state

**Report** (`docs/report/`, all merged): `abstract.md` (both), `introduction.md` (both),
`related_work.md` (both), `methods.md` (Hiba), `evaluation.md` (Nourhane), `privacy.md`
(Nourhane), `cost.md` (Hiba), `mrs_validation.md` (Nourhane), `limitations.md` (both),
`conclusion.md` (both). Assembly order and the claims checklist (10 of 10) are in
`docs/report/README.md`: abstract; 1 introduction; 2 related work; 3 methods; 4
evaluation; 5 results (5.1 privacy, 5.2 cost, 5.3 MRS validation); 6 limitations; 7
conclusion; references (29); appendix A (where every number comes from); appendix B
(decision records).

**Word report** (English and French): on branch `nourhane/report-word`, not merged, no PR:
`docs/report/word/ForgetMe_report_EN.docx`, `ForgetMe_rapport_FR.docx`, their Markdown
sources, `references_*.md`, `appendix_en.md`, `translation_brief.md`, the four figures and
the build tools (pandoc + LibreOffice + python-docx; `tools/check_fr.py` checks the French
has the same digits as the English). Hiba checked both files on 4 Nov: every
number-bearing sentence matches `main`, the French has the same numbers as the English,
29 references cover every cited author, 4 figures. Her three fixes (0019 accepted in
appendix B; both fresh-clone checks dated in appendix A; defence date) are applied on
that branch (`1934e52`, `ebd8aeb`, cover now "to be confirmed").

**Defence deck**: a Claude Slides artifact owned by Nourhane,
<https://claude.ai/artifact/9GWMuj8obukUbsio2MfJSU>, shared with Hiba from another
organization. The page itself shows only "Slides": read its files with the Artifact tool
(`action: "list", scope: "files"`, then `action: "read"` with `paths`
`project/deck.json` and `project/slides/*.html`). Twenty slides, in French, in this
order: cover, probleme, verifier, approche, mrs, experiences, plancher, res-e2, res-e4,
res-ssd, res-critere, res-0016, res-h7a, res-h7b, res-h7d, controle (Newton), rigueur,
limites, conclusion, merci (demo). Every number was checked against `main` on 4 Nov; the
four fixes Hiba asked for are in (SSD measured on atypical 1%/5% vs random 5%, seed 0;
0016 notes give 4 utility + 2 drift stops and the step-100 utility stop; delta_M for both
machines; "1 % aléatoire" in the conclusion). Cover: "Encadrant : M. Bahri", defence
"1er janvier 2027" (still to confirm). Comments on the deck can only be answered by
Claude on threads someone has sent to Claude; Claude cannot open new threads.

**Project guide** (for Hiba, private): <https://claude.ai/artifact/Q8NL2xNdYieV3tcvwgqDFZ>,
a one-page overview of everything here.

**Demo** (`docs/demo.md`, `app/streamlit_app.py`, `src/forgetme/demo.py`): about 10
minutes, offline, from cached models on the timing laptop. Preflight:
`python -m forgetme.demo configs/e1_mvp.yaml,configs/e5_random.yaml configs/e2/atypical_01.yaml,configs/e5_atypical.yaml`
prints `ready` or what is missing. Run of show: original + retrain at random 1% seed 0;
predefined deletion sets; NegGrad+ stopped live by MRS (seed 0 stops in band at step 350,
10.6% of a retrain's passes; 62 s in the cloud at 4 threads), then SCRUB stopped by the
utility guard at step 50; side-by-side table and histograms (noise floor W1 0.045);
atypical set; provenance and a figure rebuilt with the build command. It passes after two
clean rehearsals without network; **the rehearsal log is still empty**.

---

## 14. What is left (as of 17 Nov 2026)

| Item | Who | Notes |
| --- | --- | --- |
| Fix GitHub Actions billing | Hiba (repository owner) | Settings → Billing & plans; then re-run CI on `main` |
| Two offline demo rehearsals, logged in `docs/demo.md` | Nourhane (timing laptop), both | needed for M5 (proposal 12.1); fill the measured step-3 time |
| Word report: merge `nourhane/report-word` (or keep as files) | Nourhane opens a PR; Hiba reviews | Hiba's three fixes are already on the branch |
| Confirm the defence date | both | deck says 1 Jan 2027 (a public holiday), Word says "to be confirmed" |
| M5 delivery | both | 3 Jan 2027: report, deck, demo, reproduction (met) |
| Possible follow-ups (not planned) | | size-adaptive budget, band calibrated per size, other datasets (conclusion) |

Nothing scientific is open: every hypothesis has a verdict, every decision is signed, G4
is met, and the store reproduces every summary.

---

## 15. Pitfalls already met (do not repeat them)

- Folding cloud `results/*.jsonl` into the store would overwrite laptop rows: use
  `--only`, or the fold procedure in section 10.
- A PR that adds store sources conflicts with any other PR that does: whichever merges
  second needs `main` merged in and its store re-folded.
- Naively concatenating conflict blocks broke `tests/test_ensemble.py` once and dropped a
  `return` in `figures.py` once: rebuild conflicted files from both sides deliberately.
- Float rounding in a threshold changed confirmatory results (0020): compare with an
  explicit tolerance and test the exact boundary.
- A percentage printed with no decimal turned 49.7% into "50%" (#50).
- A diagnosis stated too broadly ("2-5x in every layer") had to be corrected publicly:
  state only what was measured, on which seed, cell and machine.
- A push can be rejected because Nourhane pushed the same branch meanwhile: fetch, look at
  her commits, redo your merge on top, never force-push her branch.
- `textwrap` breaks words at hyphens ("re- run"): use `break_on_hyphens=False`.
- Status words go stale fast ("in review", "pending #31", "proposed"): grep for them after
  every merge round.
- Reading a cross-organization artifact returns only a summary; read its files by path.

---

## 16. Glossary

| Term | Meaning |
| --- | --- |
| F, R, D | forget set, retained set (D minus F), training set D_train |
| H_cal, H_eval | never-seen calibration set (MRS references, normalization) and evaluation set (attacks only) |
| Pool P | the 20,000-example subset of D_train used by E4 |
| Oracle | a model retrained without F; the reference for every judgement |
| Noise floor | distance between two retrains with different seeds; the unit of every distance |
| W1 log1p | 1-Wasserstein distance between log(1 + loss) distributions on F, the primary metric |
| Fixed budget | the dev-tuned step count, transferred unchanged to every condition |
| Oracle arm | the checkpoint closest to the retrain (needs the retrain; reference only) |
| Rewind | stop at the checkpoint with the smallest |g| (SCRUB+R style) |
| g, epsilon, tau | MRS gap statistic, its band, the permutation threshold |
| delta_M | drift-guard threshold on the reference losses |
| Gap closed | (fixed - MRS) / (fixed - oracle) in the primary metric, ratio of means |
| Seen / unseen at the freeze | 1% conditions were seen before the protocol froze; the four E2 cells at 5-10% were not |
| Diverged | a run whose weights became NaN; counted in every table, never dropped (0015) |
| Timing laptop | Nourhane's Windows laptop, the reference machine for seconds (0002) |
| Store | `results/results.parquet`; build = `python -m forgetme.reporting.build` |
| Gates G0-G4, M5 | the proposal's checkpoints (10.2) and final delivery |
| H1-H7, N1-N8 | Hiba's and Nourhane's deliverables in the proposal (9.2-9.3) |
