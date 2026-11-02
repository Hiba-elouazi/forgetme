# Limitations (first draft: Hiba's side, then Nourhane's evaluation limits)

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

**Decisions made after seeing data.** These rules changed after a first measurement and
are disclosed with their records:
- the Newton criterion (0004);
- gate G1's statistic (0005);
- the primary metric KS -> W1 (0006, before any E2/E5 data);
- the indicator's primary statistic (0007, after E5 at 1%);
- the drift guard and the averaging rule of the success criterion (0009, after the first
  E5 run);
- SCRUB's max pass (0013, after E1 and E5 at 1%);
- the reporting rule for diverged runs (0015, after one E2 row);
- H7b's descriptive reading (0017, after the curves);
- how H7a's bands combine and that diverged runs have none (0019, proposed, #31, after
  the laptop re-run);
- the utility guard corrected to the written rule, "more than 1 point" (0020, after every
  E2 and E5 result; both versions reported).

Two more records were written after the core results: the exploratory 4x-cap run of
NegGrad+ (0016, post hoc, outside every verdict) and SSD as the stretch method (0018, under
the proposal's clause for G3 met early).

The protocol was frozen after E1, E3 and E5 at 1% had been seen; only E2 at 5%/10% and E4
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

## Limits of the evaluation (Nourhane)

**Few draws of everything.** Three seeds per condition, so seeds are shown individually and
never tested for significance. Each seed has two retrained draws (the oracle and the
noise-floor retrain), and they share its forget set. E4 has 16 models per side, one forget
set per kind, and 200 points per set. Its intervals cover example sampling; model sampling
is averaged by cross-fitting but has no interval of its own.

**Many intervals, no correction.** `e4_intervals.md` reports about 120 intervals (72 against
the reference, 36 against the original, 12 between methods) without a correction for
multiple comparisons, so about 6 with no real effect would exclude 0 by chance. The
borderline cases are named where they appear.

**Two per-example statistics that sometimes disagree.** KLoM-lite flags cases the LRT does
not (NegGrad+ on atypical never-seen points), and its difference of medians can exclude 0
where the median of per-example differences does not. Both are reported. LRT accuracy is
also fooled by a broken model, so it is always read next to utility.

**Single-model population attacks are weak here.** At 1% the loss attack separates the
original from retraining by about 0.02 AUC. The paired difference excludes 0 on all three
timing-laptop seeds (`mvp.md`), but it is too small to tell the methods apart, so a null
population result on one model says little. Averaged over E4's 16-model ensembles, the
same attack separates every method from retraining (#35). TPR at 1% FPR stays at or below chance throughout (0.000 on atypical sets).

**The indicator's validity is descriptive** [H7a pending #31; H7b on main, #30]. H7b's reading ("positive")
was fixed after the curves were seen (0017). A step counter is as good on most trajectories.
H7a's band for E1 comes from E5 at random 1%, which ran in the cloud: the band is set by the
permutation tolerance, which for the AUC depends on stratum sizes rather than on the model.
Power at 50-250 examples uses the scored model's own tolerance, since E5 has no run at those
sizes.

**The indicator reads a broken model as matched** (`h7b_validity.md`). On the 12 diverged SCRUB
runs, its gap is 0 to float precision with the AUC and exactly the band with the tail
statistic, both inside the band; only the utility guard stops MRS. This is a limitation of
the frozen rule, reported rather than changed.

**Machines.** E1, E2 and E3 ran on the timing laptop, and E4 and E5 at 1% in the cloud.
E5 at 5% and 10% ran with E2 on the timing laptop, so the all-conditions E5 verdict mixes
machines (random 1% from the cloud, the five E2 cells from the laptop).
Per-seed verdicts at 1% differ between machines (NegGrad+'s raw-W1 interval excludes 0 on
two cloud seeds and on none of the laptop's), so per-seed results are reported with their
machine. Figures are byte-identical only on the same machine.
