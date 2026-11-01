# Limitations (first draft, Hiba side; Nourhane adds the evaluation limits)

**Scale.** One dataset (Fashion-MNIST), one small CNN (421,642 parameters) and an L2
logistic regression, trained on laptop CPUs. Nothing here is extrapolated to large
models or other data. Costs are reported as example passes and seconds on one stated
laptop; a speed-up at this scale says little about large models, where retraining costs
weeks rather than minutes.

**A dataset where forgetting is hard to see.** Fashion-MNIST is close to degenerate for
unlearning evaluation: Mavrothalassitis et al. (2025, appendix) find original and
retrained models "too similar on forget points, which can inflate apparent success", with
Fashion-MNIST only modestly better than MNIST. Our own gate G1 says the same: at random 1%
the original model's loss AUC on the forget set is 0.517-0.545 against 0.501-0.530 for the
retrained model, and G1 failed as written. Every similarity number is therefore shown
against the retrain-vs-retrain noise floor. The signal is larger on atypical forget sets:
in the E4 pilot (3 vs 3 models), the original's per-example test reaches 0.66 accuracy on
an atypical forget set against 0.55 on a random one.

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
indicator's signal is only 1.5-2.5x its tolerance: a statistical power limit of small
deletion requests. Yang & Yeung (2026, Proposition 1) give a related but different,
combinatorial limit for exact rank tests with Holm correction (the smallest attainable
p-value is 1/C(m+n, m)); in their words "the constraint is combinatorial rather than
statistical", and at m = n = 40 it is "satisfied by a wide margin", so it is not the limit we
measure. The difficulty proxy used for matching is itself trained on data that includes the
forget set; a deployed rule would need it refreshed or argued harmless.

**Fixed choices.** Hyperparameters were tuned once, on the dev condition, and
transferred; other grids, budgets or optimizers could change every method's numbers.
SCRUB's authors' own configuration did not move the model on our dev condition (W1 to
retraining 0.235, as the original's), so SCRUB ran with a dev-tuned rate that sits at the
utility limit. **The SCRUB we evaluate is not SCRUB's max-min mechanism**: with the tuned
single max epoch, the only max pass runs while the student still equals the teacher,
where the KL gradient is zero. At 1% (four max batches) no effective max-step is taken
and our SCRUB acts as distillation-regularized fine-tuning. At 5% and 10% the same pass
amplifies the float-level KL about six-fold per batch and the model diverges to NaN
weights (issue #24, decision 0015): SCRUB's 5% and 10% cells record that the tuned
setting does not transfer, and are reported as diverged. Settings where max-steps do act lost more than 1
point of retained accuracy on the dev condition (decision 0013). Conclusions about SCRUB
are therefore about SCRUB as tuned at this scale under a 1-point utility limit, not
about its maximization step. Its tuned budget (774 steps) is a near-tie with 550 steps
on a noisy curve, and its max pass was fixed after E1 and E5 at 1% had first been run
(0013, disclosed).
