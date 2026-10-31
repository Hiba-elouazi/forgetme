# Related work (first draft, Nourhane; both own it, proposal 9.5)

Draft of 31 Oct, from the novelty check and the full-text reading of 29 Oct
(`docs/literature/novelty-check.md`). Every paper below was read there, in full or from its
abstract as marked in that file. Quotes are the ones checked against the texts.

## Evaluating approximate unlearning against retraining

Retraining without the forget set is the reference that approximate methods are measured
against, and the measurement is harder than it looks.

- **Hayes et al. (2024)** show that population-level membership attacks overstate
  forgetting, that per-example stopping criteria fail, and that a fair audit needs
  per-example tests against retrained models (U-LiRA).
- **Georgiev et al. (2024)** compare ensembles of unlearned and retrained models example
  by example through their margins (KLoM). Our E4 uses a Gaussian ("lite") version of KLoM
  and a size-matched leave-one-out likelihood-ratio test in the spirit of U-LiRA and of
  Carlini et al. (2022).
- **Mavrothalassitis et al. (2025)** find that gradient-ascent methods fail to forget,
  name the missing "stopping criterion", and warn that MNIST and Fashion-MNIST are close
  to degenerate for this evaluation, because original and retrained models stay "too
  similar on forget points". Our failed gate G1 is the same observation
  (`limitations.md`).
- Retrain-free **verification** has been proposed as a post-hoc audit:
  - a statistical membership estimate of the share of forget features that look like
    non-members (SMI, Sun et al. 2026);
  - a split-half independence test against member and non-member references (Zhang et
    al. 2026);
  - a reference-based audit across methods (RULER, Cosma & Finke 2026).

  None of them is used to decide when to stop.
- **Benchmarks against oracles.** D'Angelo et al. (2026) evaluate methods against a
  retrained "Gold" model and note "no clear strategy for hyperparameter selection". Ye
  (2026) benchmarks unlearning against 3,200 exact retraining oracles in finance and
  argues that "a model owner cannot locate the exact target without retraining". That is
  the counter-position MRS is tested against, and the reason every MRS stop here is
  validated against oracles.

We follow this line: every unlearned model is compared with retrained models from fresh
seeds; every similarity number sits next to a retrain-vs-retrain noise floor; membership
is measured by population attacks and per-example ensemble tests on the same models.

## When to stop: rules that avoid the oracle

| Work | Setting | What decides the stop | Retrained model needed? |
| --- | --- | --- | --- |
| SCRUB+R (Kurmanji et al. 2023) | image classifiers, SCRUB | after the full run, rewind to "the checkpoint where the forget error is closest to" the error on held-out examples of the same classes | no |
| MU-Mis (Cheng et al., ICLR 2026) | image classifiers, its own objective | the sensitivity of a non-target logit recovers past a ratio of its initial value | no |
| PURGE (Jawandhia et al. 2026) | class forgetting, its own projected method | a retain-loss budget and a forget-accuracy target | no |
| MASC (2026) | language models, its own margin objective | the forget-token logit gap is small on enough positions | no |
| UnAct (Muizz et al. 2026) | class removal, three methods | offline selection of an operating point on a grid | no, because a removed class's retrained accuracy is known to be 0 |
| HAMU (2026) | images and text, constrained optimization | a forget-retain similarity signals when "stopping should be considered" | no |
| **MRS (this work)** | **image classifier; fine-tuning, NegGrad+, SCRUB** | **online: the stratified AUC of forget losses against never-seen references matched on class and difficulty stays within a permutation-test tolerance for two checks** | **no; every stop is audited against retraining** |

SCRUB+R is the closest prior art: it already used a class-matched held-out reference,
without retraining, to choose a checkpoint. MRS extends that idea in five ways:

- it decides online rather than after a full run;
- it compares per-example loss distributions (a stratified AUC) rather than one aggregate
  error;
- it matches on difficulty as well as class;
- its tolerance comes from a permutation test and must hold for two checks;
- one rule serves three methods.

MU-Mis, PURGE, MASC and HAMU stop their own objectives, and UnAct relies on class removal,
where the target is known. **A retrain-free stopping rule is therefore not new by itself;
the combination is the claim** (`introduction.md`).

## Held-out references as objectives

Two recent methods train toward what never-seen data looks like, instead of using it to
stop:

- **Reference-Guided MU** (Mirlach, Laguna & Vogt 2026) distils forget-batch predictions
  toward those of a class-matched held-out batch, for a fixed number of epochs.
- **RAUL** (Khosrowshahli et al. 2026) aligns forget predictions with a reference
  distribution (uniform, or the average prediction on held-out data).

Both share MRS's target, forget examples that behave like unseen ones, but neither matches
on difficulty or decides when to stop. MRS could stop either of them; that would be a
fourth method for the rule, left as future work.

A third route avoids stopping altogether: Dine & Furon (2026) correct logits in closed
form from class-conditional proxies, which "requires no rewind or stopping criterion".

## Rank tests and what small requests allow

Yang & Yeung (2026) screen finished language models with a one-sided Mann-Whitney test
against never-learned probes of the same type. This is the same statistic family as MRS's
gap, used post hoc rather than online. Their Proposition 1 ("the smallest attainable
p-value is 1/C(m+n, m)") bounds what any rank test can reject with few examples per
stratum. It is the general form of the power limit we measure on small forget sets (H7a,
power by size; decision 0007): small deletion requests cannot be audited without an
oracle at any useful resolution.

## Difficulty, memorization and matched references

- **Watson et al. (2022)** calibrate membership scores by per-example difficulty and show
  that this mainly cuts false positives: easy never-seen examples look like members under
  an uncalibrated score. MRS's difficulty strata apply the same idea to the reference
  side, and H7d tests it.
- **Zhao et al. (2024, RUM)** show that unlearning is harder for memorized examples and
  partition the forget set accordingly. Our atypical forget sets are drawn from the
  hardest examples for the same reason.
- **Ravikumar et al. (2026)** find that a single model's final loss correlates weakly with
  memorization scores. Our difficulty proxy is cross-fitted instead: each example is
  scored by a model that did not see it. It remains a proxy, and we do not claim more for
  it.
- **CheckMIABench (Wang et al. 2026)** argues that member and non-member distributions must
  match for a membership test to mean anything. This is the reason for matching
  references at all.
- **Background on memorization and unlearning:** a circuit-based difficulty metric for
  language models (CUD, 2026) and a study of how memorization shapes unlearning (2026).
  Neither proposes a stopping rule.

## What is new here, in one sentence

To our knowledge, MRS is the first stopping rule that combines four properties:

1. one rule for several iterative methods;
2. an online decision without a retrained model;
3. never-seen references matched on class and difficulty;
4. every stop audited against retraining oracles, on a testbed small enough to retrain
   for every condition.

Its pre-registered success criterion was not met, and the reasons are reported
(`mrs_validation.md`).
