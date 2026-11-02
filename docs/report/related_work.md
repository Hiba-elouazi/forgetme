# Related work (first draft, Nourhane; both own it, proposal 9.5)

Draft of 31 Oct, revised 1 and 2 Nov after Hiba's reviews of #38, from the novelty check and the
full-text reading of 29 Oct (`docs/literature/novelty-check.md`). Quotes are the ones checked
against the texts. How each paper was read is marked:
- (a) read from its abstract only: MASC, HAMU, CUD and the memorization study;
- (n) MU-Mis's stopping rule as described by a third-party notes page;
- (p) cited from the proposal, not re-read for this section: Hayes et al., Georgiev et al.,
  Carlini et al., Zhao et al.;
- (c) cited from the novelty check, not re-read for this section: Watson et al.

Every other paper was read in full.

## Evaluating approximate unlearning against retraining

Retraining without the forget set is the reference that approximate methods are measured
against, and the measurement is harder than it looks.

- **Hayes et al. (2024)** (p) show that population-level membership attacks overstate
  forgetting, that per-example stopping criteria fail, and that a fair audit needs
  per-example tests against retrained models (U-LiRA).
- **Georgiev et al. (2024)** (p) compare ensembles of unlearned and retrained models example
  by example through their margins (KLoM). Our E4 uses a Gaussian ("lite") version of KLoM
  and a size-matched leave-one-out likelihood-ratio test in the spirit of U-LiRA and of
  Carlini et al. (2022) (p).
- **Mavrothalassitis et al. (2025)** find that gradient-ascent methods fail to forget, name
  the missing "stopping criterion", and warn that MNIST and Fashion-MNIST are close to
  degenerate for this evaluation, because original and retrained models stay "too similar on
  forget points". Our failed gate G1 is the same observation (`limitations.md`).
- Retrain-free **verification** has been proposed as a post-hoc audit:
  - a statistical membership estimate of the share of forget features that look like
    non-members (SMI, Sun et al. 2026);
  - a split-half independence test against member and non-member references (Zhang et al.
    2026);
  - a reference-based audit across methods (RULER, Cosma & Finke 2026).

  None of them is used to decide when to stop.
- **Benchmarks against oracles.** D'Angelo et al. (2026) evaluate methods against a
  retrained "Gold" model and note "no clear strategy for hyperparameter selection". Ye
  (2026) benchmarks unlearning in finance with 3,200 paired reference-oracle comparisons
  (including 200 placebo pairs) and argues that "a model owner cannot locate the exact
  target without retraining". That is the counter-position MRS is tested against, and the
  reason every MRS stop here is validated against oracles.

We follow this line: every unlearned model is compared with retrained models from fresh
seeds; every similarity number sits next to a retrain-vs-retrain noise floor; membership is
measured by population attacks and per-example ensemble tests on the same models.

## When to stop: rules that avoid the oracle

| Work | Setting | What decides the stop | Retrained model needed at deployment? |
| --- | --- | --- | --- |
| SCRUB+R (Kurmanji et al. 2023) | image classifiers, SCRUB | after the full run, rewind to "the checkpoint where the forget error is closest to" the error on held-out examples of the same classes | no |
| MU-Mis (Cheng et al., ICLR 2026) (n) | image classifiers, its own objective | the sensitivity of a non-target logit recovers past a ratio of its initial value | no |
| PURGE (Jawandhia et al. 2026) | class forgetting, its own projected method | a retain-loss budget and a forget-accuracy target | no |
| MASC (2026) (a) | language models, its own margin objective | the forget-token logit gap is small on enough positions | no |
| UnAct (Muizz et al. 2026) | class removal, three methods | offline selection of an operating point on a grid | no, because a removed class's retrained accuracy is known to be 0 |
| HAMU (2026) (a) | images and text, constrained optimization | not a stopping rule: a forget-retain similarity signals when "stopping should be considered" | – |
| **MRS (this work)** | **image classifier; fine-tuning, NegGrad+, SCRUB as tuned** | **online: the stratified AUC of forget losses against never-seen references matched on class and difficulty stays within a permutation-test tolerance for two checks** | **no (the band and drift guard are calibrated once on a dev condition that uses one); every stop is audited against retraining** |

SCRUB+R is the closest prior art: it already used a class-matched held-out reference,
without retraining, to choose a checkpoint. MRS extends that idea in five ways:

- it decides online rather than after a full run;
- it compares per-example loss distributions (a stratified AUC) rather than one aggregate
  error;
- it matches on difficulty as well as class;
- its tolerance comes from a permutation test and must hold for two checks;
- one rule serves three methods: fine-tuning, NegGrad+ and SCRUB as tuned (not its max-min
  mechanism, 0013). Beyond 1% SCRUB diverged, so there the rule was exercised on two.

MU-Mis, PURGE and MASC stop their own objectives; HAMU gives a signal, not a rule; UnAct
relies on class removal, where the target is known. **A retrain-free stopping rule is
therefore not new by itself; the combination is the claim** (`introduction.md`).

## Held-out references as objectives

Two recent methods train toward what never-seen data looks like, instead of using it to
stop:

- **Reference-Guided MU** (Mirlach, Laguna & Vogt 2026) distils forget-batch predictions
  toward those of a class-matched held-out batch, for a fixed number of epochs.
- **RAUL** (Khosrowshahli et al. 2026) aligns forget predictions with a reference
  distribution (uniform, or the average prediction on held-out data).

Both share MRS's target, forget examples that behave like unseen ones, but neither matches
on difficulty or decides when to stop. MRS could stop either of them; that would be a fourth
method for the rule, left as future work.

A third route avoids stopping altogether: Dine & Furon (2026) correct logits in closed form
from class-conditional proxies, which "requires no rewind or stopping criterion".

## Rank tests and what small requests allow

Yang & Yeung (2026) screen finished language models with a one-sided Mann-Whitney test
against never-learned probes of the same type. This is the same statistic family as MRS's
gap, used post hoc rather than online. Their Proposition 1 bounds what an exact one-sided
rank test with Holm correction over several candidates can reject ("the smallest attainable
p-value is 1/C(m+n, m)"); in their words "the constraint is combinatorial rather than
statistical", and at m = n = 40 it is "satisfied by a wide margin". It is related to, but
not the same as, the limit we measure on small forget sets, which is statistical power: at 50
forget examples, the dev study told 42% of originals apart from retraining (decision 0007),
and H7a 17-30% on random sets [pending #31].

## Difficulty, memorization and matched references

- **Watson et al. (2022)** (c) calibrate membership scores by per-example difficulty and
  show that this mainly cuts false positives: easy never-seen examples look like members
  under an uncalibrated score. MRS's difficulty strata apply the same idea to the reference
  side, and H7d tests it.
- **Zhao et al. (2024, RUM)** (p) show that unlearning is harder for memorized examples and
  partition the forget set accordingly. Our atypical forget sets are drawn from the hardest
  examples for the same reason.
- **Ravikumar et al. (2026)** find that a single model's final sample loss correlates weakly
  with memorization scores on CIFAR-100 (0.17), more strongly on ImageNet (0.49). Our
  difficulty proxy is cross-fitted instead: each example is scored by a model that did not
  see it. It remains a proxy, and we do not claim more for it.
- **CheckMIABench (Wang et al. 2026)** argues that member and non-member distributions must
  match for a membership test to mean anything. This is the reason for matching references
  at all.
- **Background on memorization and unlearning:** a circuit-based difficulty metric for
  language models (CUD, 2026) (a) and a study of how memorization shapes unlearning (2026)
  (a). Neither proposes a stopping rule.

## What is new here, in one sentence

To our knowledge, MRS is the first stopping rule that combines four properties:

1. one rule for several iterative methods (fine-tuning, NegGrad+, SCRUB as tuned);
2. an online decision without a retrained model at deployment;
3. never-seen references matched on class and difficulty, compared by a stratified AUC
   rather than one aggregate error;
4. every stop audited against retraining oracles, on a testbed small enough to retrain for
   every condition.

Its pre-registered success criterion was not met, and the reasons are reported
(`mrs_validation.md`, pending #33).
