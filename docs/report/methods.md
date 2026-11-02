# Methods (first draft, Hiba: models, unlearning, cost, MRS controller)

Numbers below come from `results/summary/` and the decision records; seconds are from
the timing laptop (decision 0002; `cost.md`).

## Models

**CNN.** Two 3x3 convolutions with padding 1 (32 and 64 channels), each followed by ReLU
and 2x2 max-pooling, a dense layer of 128 units and a 10-way output: 421,642 parameters.
SGD with momentum 0.9, batch 128, weight decay 5e-4, a cosine schedule over 20 epochs,
no augmentation and no dropout, so that training examples are memorized measurably. 20
epochs is the smallest count above 99.5% training accuracy (99.55-99.75% on seeds 0-2);
held-out accuracy is the same at 15, 20, 25 and 30 epochs (92.7-93.0% on H_cal), so the
extra epochs add memorization, not generalization (decision 0004). Training is seeded
and bit-reproducible on a given machine and thread count; every retrained model uses a
fresh derived seed, so it is an independent draw from retraining.

**Logistic regression (convex track).** Multinomial, on 14x14 average-pooled images plus
a constant input, 1,970 parameters, with a summed cross-entropy and an L2 penalty of 1.0
on every parameter including biases; without the penalty on biases the softmax Hessian is
singular. Originals and retrained models are fitted to the unique optimum: L-BFGS, then
Newton steps with backtracking to a gradient norm below 1e-8. Undamped Newton diverged
at small penalties (gradient norm 3.7e5 at l2 = 1e-3), which is why the steps backtrack.

## Unlearning methods

All iterative methods share one loop: the input model is copied, never modified; batches
come from seeded permutations; every K = 50 steps the loop checkpoints and, if a
stopping monitor is attached, asks it to continue, stop or rewind; every pass is counted.
A step is one retained mini-batch of 128 (NegGrad+ adds one forget batch per step).

- **Retraining** (exact; the oracle): training from scratch on D \ F with a fresh seed.
- **Fine-tuning**: SGD on retained batches only; relies on catastrophic forgetting.
- **NegGrad+** (Kurmanji et al. 2023): minimizes beta · CE(retain) − (1 − beta) · CE(forget).
- **SCRUB** (Kurmanji et al. 2023): a student initialized from the original moves away
  from the frozen teacher on forget batches (max-steps: one full pass over F at the start
  of each of the first `max_epochs` epochs) and stays close to it while fitting labels on
  retained batches (min-steps); distillation at temperature 4 with alpha 0.001 and gamma
  0.99, the authors' defaults. Checked against the authors' code: given the same batches,
  our updates match theirs to 1e-6 (decision 0013). The first max pass happens while the
  student still equals the teacher, where the KL gradient is zero, so with one max epoch
  (our tuned setting) and a 1% forget set SCRUB takes no effective max-step and acts as
  distillation-regularized fine-tuning. With larger forget sets the pass is longer and
  amplifies the float-level KL about six-fold per batch: at 5% and 10% it diverges to NaN
  weights within 16-18 batches (decision 0015). Settings with effective max-steps lost more than 1 point of
  retained accuracy on the dev condition. With the authors' own configuration (lr 5e-4,
  batches 512 / 256, 3 epochs) SCRUB does not move on our dev condition (W1 0.235, as the
  original's).
- **SSD**, Selective Synaptic Dampening (Foster et al. 2024), the stretch method
  (decision 0018), added after gate G3 was met early, under the proposal's clause and
  after the core results had been seen. No training: two importance passes give, per
  weight, the mean over mini-batches of the squared gradient of the batch-mean
  cross-entropy, over D = R + F and over F. A weight whose forget importance exceeds
  alpha times its full-data importance is multiplied by min(1, lam x imp_D / imp_F), so
  weights only shrink. Matched bit for bit against the authors' code on synthetic data.
  SSD makes one decision, not a sequence, so MRS does not apply: it is outside E5 and the
  criterion.
- **Newton removal** (convex track; Guo et al. 2020, without loss perturbation): one
  Newton step on the retained objective from the original optimum, with the retained
  Hessian obtained as the precomputed full-data Hessian minus the forget set's. It closes
  93.9-97.9% of the distance to the exact retrained optimum and cuts the retained
  gradient norm 22-34x at random 1%; removing a single example is near-exact (over 100x),
  as a second-order step should be.

**Tuning.** Each method was tuned once, on a dev condition (random 1% under its own seed)
where the retrained model may be used: every checkpoint of 21 settings was scored, and
the setting and budget with the smallest W1 to the retrained model were kept, subject to
losing at most 1 point of retained accuracy (decision 0006). The result is frozen and
transferred unchanged to every condition: fine-tuning lr 0.01 for 450 steps; NegGrad+ lr
0.01, beta 0.95, 300 steps; SCRUB lr 0.02, one max-epoch, 774 steps (re-tuned after a
fix to its max pass, decision 0013; a near-tie with 550 steps on a noisy curve). At the
authors' learning rate (5e-4) SCRUB did not move at this scale.

SSD was tuned the same way on its own grid (alpha 1-50 x lam 0.1-1, 18 settings, fixed
before any SSD run; decision 0018): alpha 2, lam 1, which closes 35% of the original's
distance to the dev oracle above the noise floor, 0.0006 inside the 1-point limit. This
is off the authors' setting (alpha 10, lam 1), which barely moves the model on random
examples (0.0914 against the original's 0.0932). [pending #48] On atypical forget sets
the same alpha selects 38-62% of the weights instead of about 6%, because atypical
examples' gradients are larger than average, and the model collapses: a transfer
failure of the tuned setting, like SCRUB's at 5-10%.

## Cost accounting

Compute is counted in example passes: one forward-backward pass of one example counts 1;
a forward-only pass (a teacher output in SCRUB, a monitor check, an evaluation inside
the loop) counts 1/3, since a backward pass costs about two forwards. Logistic
regression reports FLOPs instead, because its cost is dominated by the Hessian (213
GFLOP for the full-data Hessian, built once per original model; 4.7 GFLOP per removal
request). Costs are reported relative to retraining the same seed, which makes them
hardware-independent: at random 1% the transferred budgets cost 5.8% (fine-tuning), 7.8%
(NegGrad+) and 13.4% (SCRUB at its re-tuned 774 steps, decision 0013) of one retraining.
SSD's two importance passes cost |D| + |F| example passes, 5.1%, 5.5% and 6.1% of a
retraining at 1%, 5% and 10%; the full-data pass does not depend on the request, so a
deployment could compute it once per original model, as Newton removal's Hessian, and a
request would then cost 0.05-0.56% (decision 0018). Wall-clock is the median of three
repeated unlearning runs at a fixed thread count on one laptop. Peak memory is the
largest resident set (Windows: working set) during the job itself, sampled every 10 ms,
and exact whenever the job sets a new peak for the process; the resident set at the
job's start is reported next to it, so the memory the job itself added can be read off.
A process-lifetime peak would give every job after the heaviest one that job's memory,
since the runner runs every job in one process (issue #7). tracemalloc, which the
proposal names, is not used: it does not see torch tensors and it slows the timed code.

## The MRS controller

Matched-reference stopping turns the indicator's signed gap g_t (section on the
indicator: forget examples vs never-seen H_cal examples matched on class, or class and
difficulty quintile, scored by the current model) into a decision at every check. The
rules (proposal 7.3, decisions 0008 and 0009):

1. Stop when |g_t| ≤ epsilon at two consecutive checks.
2. If g_t < −epsilon (forget examples now look worse than never-seen ones: overshoot),
   rewind to the checkpoint with the smallest |g| so far and stop.
3. Drift guard: if the references' mean loss has risen by more than delta_M above the
   original model's at two consecutive checks, rewind and stop.
4. Utility guard: if accuracy on a fixed 1,000-example retained probe falls more than 1
   point below the original's, rewind and stop. Until decision 0020 the code also fired
   on a drop of exactly 1 point (10 of 1,000 examples; float rounding made
   0.995 - 0.985 exceed 0.01); this was found and corrected after E2 and E5 had been
   seen, 17 of 504 MRS arms moved, the criterion's verdict did not, and both versions are
   reported.
5. Hard cap: twice the transferred budget.

**Calibration, on the dev condition only.** epsilon = max(tau of the run's first check,
|g| of the retrained dev model for that variant), where tau is the 95th percentile of |g|
under 1,000 within-stratum permutations, so the band shrinks as forget sets grow.
delta_M is the largest reference drift that legitimate unlearning reaches on the dev
condition before each method's best dev checkpoint: 0.0445 (0.0476 before SCRUB's fix,
decision 0013). Its first, pre-registered
value (twice the drift between the original and a retrained dev model, 0.0021) fired at
the first check in all 36 MRS cases of the first E5 run, because ordinary unlearning
moves the reference loss 5-20x more; it was replaced after that run, and the change is
disclosed (decision 0009).

**One rule, two uses.** The decision is a pure function of the per-check history, and
the same function runs online inside the unlearning loop and offline over recorded
trajectories, so the stopping arms of E5 cannot disagree with what the live controller
would have done (tested: rewinds restore checkpoints bit-identically, and the offline
replay matches the online run).

## E5 arms

Each method runs once per (condition, seed) to its hard cap with a checkpoint every 50
steps; per-example losses on F, H_cal and the retained probe are stored at every
checkpoint, and every stopping arm is replayed from them without re-running unlearning:

| Arm | Checkpoint | Charged |
| --- | --- | --- |
| Fixed budget | the transferred dev budget | passes up to it |
| Oracle (upper bound, unavailable in practice) | smallest primary distance (W1 of log(1 + loss), decision 0010) to the retrained model | passes up to it |
| SCRUB+R-style rewind | after the full run, forget error closest to the final model's class-matched H_cal error | the full run |
| MRS (class, or class x difficulty; AUC or tail statistic; utility guard 1 point, or 2 as sensitivity) | the controller's decision | passes up to the deciding check, plus monitor passes |

A rewind ends at an earlier checkpoint but is charged up to the check that triggered it.
The pre-registered success criterion compares the primary MRS variant (class x
difficulty strata, AUC statistic; decision 0007) against the fixed budget and the oracle
on the primary distance, as a ratio of means over all (condition, seed) runs, at no more
compute than the fixed budget on any run (protocol, decisions 0009 and 0010). Raw W1 (with
its own oracle), the other three variants and a 2-point utility guard are declared
sensitivity analyses (0012), reported separately and never part of the verdict.
