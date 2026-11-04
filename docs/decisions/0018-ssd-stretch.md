# 0018: SSD as the stretch method, after G3 was met early

Status: **accepted** (1 Nov); proposed (31 Oct) by Hiba, prepared with Claude Code. Signed: Hiba ☑ (1 Nov)
Nourhane ☑ (1 Nov, review of #41). Written **after** the core results had been seen (E1, E2, E4, E5 for
fine-tuning, NegGrad+ and SCRUB) and **before** any SSD run on Fashion-MNIST. Adding SSD
follows a clause written before the study (proposal section 5, "Why not more": "Add SSD
only if gate G3 in week 6 is met early"); its settings are fixed here, before its first
run. Nothing in the frozen protocol's core methods, settings, hypotheses or criterion
changes.

## Why now

G3 (E2 complete for the three core methods, E4 ensembles trained, indicator tested
against a mock) was met on 30 Oct, in week 1 (#28, #25; `docs/gates.md`, #37), five
weeks ahead of its gate. The proposal lists SSD (Foster, Schoepf & Brintrup, AAAI 2024)
as the stretch method, "the zero-training point on cost curves" (section 4), with the
deliverable `unlearning/ssd.py` and the acceptance test "same tests as H2 and H3"
(section 9.2, week 8). The other stretch items (certified Newton variant,
sequential-deletion trigger, CIFAR-10) are not decided here.

## Decision

1. **Implementation** (`src/forgetme/unlearning/ssd.py`): the authors' code
   (github.com/if-loops/selective-synaptic-dampening, main, `src/ssd.py`,
   `ParameterPerturber.calc_importance` and `modify_weight`, called as in
   `src/forget_random_strategies.py`), transcribed in `tests/test_ssd.py` and matched
   bit for bit on synthetic data. Importance is the mean over mini-batches of the
   squared gradient of the batch-mean cross-entropy, over D = R + F (unshuffled, R then
   F) and over F; a weight is selected when imp_F > alpha * imp_D and multiplied by
   min(1, lam * imp_D / imp_F). Fixed: exponent 1, bound 1, batch 128, eval mode.
2. **Tuning on the dev condition only** (`configs/dev_ssd.yaml`, `forgetme.tune`), as
   the core methods were: alpha in {1, 2, 5, 10, 20, 50} x lam in {0.1, 0.5, 1}, 18
   settings including the authors' random-forgetting setting (10, 1). Selected: the
   smallest primary metric (W1 of log(1 + loss) on the forget set, decision 0010) to the
   dev oracle, among settings within 1 point of the original's retained-probe accuracy.
   H_eval and the test set are not read.
   - **If no setting passes the probe constraint,** SSD is reported as such, with the
     dev rows, and is not run on any evaluation condition.
3. **Evaluation:** the six E2 cells (random and atypical, 1%, 5% and 10%), seeds 0-2,
   against the same cached originals, retrained models and noise-floor retrains, with
   the same metrics and 3 timed repeats, on the timing laptop where those models are
   cached. Reported as a separate row, "SSD (stretch, 0018)", next to the core methods,
   with the same noise floors.
4. **Out of scope:**
   - **MRS and criterion 7.5:** SSD has no iterative path, so no stopping decision; it
     does not enter E5, H7a-H7d or the criterion.
   - **E4:** not run here; it could be added later as its own record.
5. **Cost**, counted as for the other methods: one forward-backward per example of each
   importance pass, |D| + |F| per request. Predicted from the frozen sizes, before any
   run: 5.10%, 5.53% and 6.11% of a retrain's passes at 1%, 5% and 10%. The full-data
   importance does not depend on the request, so a deployment could precompute it once
   per original model, as Newton removal's Hessian; a request would then cost 0.05%,
   0.26% and 0.56%. Both numbers are reported, the first as the measured cost.
6. **Expectation, stated now, not a hypothesis:** published SSD evaluations are mostly
   whole-class forgetting. On random examples the forget and full-data importances are
   similar, so few weights should be selected and SSD may stay close to the original;
   that would be reported as a result, with the same weight as any other.

## Dev result (1 Nov)

Run on 1 Nov at 4368a91, where the grid above was already committed, on the cloud
container's cached dev models (the same models as `results/summary/dev_tuning.csv`:
original W1 0.2355, floor 0.0247), **before Nourhane's signature**; if the grid changes
when she reviews it, it is re-run. 18 settings, 50,500 passes each (5.10% of a retrain,
as predicted). Forget-set W1 of log(1 + loss) to the dev oracle (original 0.0932, noise
floor 0.0066) and retained-probe accuracy (original 0.9964; the constraint keeps 0.9864
and above):

| alpha \ lam | 0.1 | 0.5 | 1 |
| --- | --- | --- | --- |
| 1 | 0.2631 (probe 0.798) | 0.0941 (0.907) | 0.0495 (0.973) |
| 2 | 0.0426 (0.968) | 0.0520 (0.979) | **0.0633 (0.987)** |
| 5 | 0.0846 (0.996) | 0.0852 (0.996) | 0.0860 (0.996) |
| 10 | 0.0912 (0.996) | 0.0913 (0.996) | 0.0914 (0.996) |
| 20 | 0.0928 (0.996) | 0.0928 (0.996) | 0.0928 (0.996) |
| 50 | 0.0932 (0.996) | 0.0932 (0.996) | 0.0932 (0.996) |

- **Selected by point 2: alpha 2, lam 1** (`configs/stretch/e2ssd_*.yaml`). It closes
  35% of the original's distance to the oracle above the floor (0.0932 to 0.0633,
  floor 0.0066), at forget accuracy 0.974 (oracle 0.938).
- **The utility constraint binds:** the three settings closer to the oracle (0.0426,
  0.0495, 0.0520) lose 1.7-2.8 points of probe accuracy, and the selected one is
  0.0006 inside the limit, so it may not stay within 1 point on other conditions.
- **The authors' setting (10, 1) barely moves the model** (0.0914 against 0.0932), as
  point 6 expected for random examples; from alpha 5 up, lam hardly matters.

## Compute (planned before the dev run)

No training. Dev tuning: 18 settings of about one epoch's forward-backward passes each,
about 20-30 min where the dev models are cached. E2: 18 runs x 3 timed repeats, about
30-60 min on the timing laptop. On a machine without these cached models the runner
would first train the originals and retrained models (hours): run only where they exist.

## Consequences

- Code: `unlearning/ssd.py` and `tune.py` (Hiba); a four-line `ssd` branch in
  `runner.unlearn` (Nourhane's module, flagged in the PR).
- Report: the methods section gains SSD as the stretch method, labelled as added after
  G3 under the proposal's clause, with this record cited; limitations: SSD tuned at 1% on
  dev, like the core methods.
