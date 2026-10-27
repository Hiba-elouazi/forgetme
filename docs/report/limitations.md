# Limitations (first draft, Hiba side; Nourhane adds the evaluation limits)

**Scale.** One dataset (Fashion-MNIST), one small CNN (421,642 parameters) and an L2
logistic regression, trained on laptop CPUs. Nothing here is extrapolated to large
models or other data. Costs are reported as example passes and seconds on one stated
laptop; a speed-up at this scale says little about large models, where retraining costs
weeks rather than minutes.

**Empirical, not formal.** No result is a guarantee of forgetting for the CNN. Closeness
to retraining is measured on chosen statistics (W1 of forget-set losses, agreement, JS
divergence, population and per-example membership tests) against a retrain-vs-retrain
noise floor; a model can match retraining on these and still differ elsewhere. The only
formal statement concerns the convex track, under Guo et al.'s assumptions, and our
Newton removal omits their loss perturbation, so it is not certified either. No claim of
legal compliance is made or implied.

**Retraining is a distribution.** Every "as close as retraining" compares against one or
two retrained draws per condition (16 per side in E4), so the reference itself is noisy.

**Parameter distance is not evidence.** For the CNN, different data can give the same
weights (Thudi et al. 2022), seed noise is large and neurons can be permuted; the
measured distance between two retrains (1.40) equals the original's (1.41). It is
reported as a diagnostic only.

**Decisions made after seeing data.** Five rules changed after a first measurement and
are disclosed with their records: the Newton criterion (0004), gate G1's statistic
(0005), the primary metric KS -> W1 (0006, before any E2/E5 data), the drift guard and
the averaging rule of the success criterion (0009, after the first E5 run). The
protocol was frozen after E1, E3 and E5 at 1% had been seen; only E2 at 5%/10% and E4
are confirmatory (docs/protocol.md).

**The stopping rule's evidence base.** MRS is calibrated on one dev condition (random
1%, one seed) and evaluated on forget sets of 500 to 5,000 examples. At 500 examples the
indicator's signal is only 1.5-2.5x its tolerance, and small deletion requests cannot be
calibrated without an oracle, a limit Yang & Yeung (2026, Proposition 1) state in general
form. The difficulty proxy used for matching is itself trained on data that includes the
forget set; a deployed rule would need it refreshed or argued harmless.

**Fixed choices.** Hyperparameters were tuned once, on the dev condition, and
transferred; other grids, budgets or optimizers could change every method's numbers.
SCRUB's authors' default learning rate did nothing at this scale, so SCRUB ran with a
dev-tuned rate that sits at the utility limit.
