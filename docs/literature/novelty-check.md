# Novelty re-check for MRS (proposal 7.4, gate G2)

Done 27 Oct 2026 by Nourhane with Claude Code, earlier than the week-4 date so that a
switch to fallback (e) would still be cheap. Searches covered the queries named in 7.4
("unlearning stopping criterion without retraining", "oracle-free unlearning hyperparameter
selection", "difficulty-matched membership reference") and follow-ups of SCRUB, Hayes et
al. and Zhao et al. Like the October 24 search, it is targeted, not exhaustive. Hiba should
repeat it at G2 with Google Scholar's "cited by" lists, which this search could not
browse.

## Verdict

**No paper found does what MRS does:** an *online stopping rule* for *any iterative*
unlearning method on *image classifiers* that compares forget examples with never-seen
examples *matched on class and difficulty*, under a stated tolerance, and is validated
against retraining oracles. The contribution stands, and we do not switch to fallback (e).
Two 2026 papers are close enough that the report must position MRS against them
explicitly (first two rows below).

## Closest work

| Paper | What it does | Overlap with MRS | Difference |
| --- | --- | --- | --- |
| Mirlach, Laguna & Vogt (ETH Zurich, 2026), *Reference-Guided Machine Unlearning*, [arXiv 2603.11210](https://arxiv.org/html/2603.11210) | Unlearning **objective** for image classifiers (ResNet-18 on CIFAR-10/100, Swin-T on Tiny-ImageNet): forget-batch predictions are distilled toward the predictions on a **class-matched held-out batch**, so forget examples "behave like unseen data" | Same target (forget examples should look like never-seen ones), held-out reference, class matching | It is a method with a fixed number of steps, not a stopping rule; class matching only, no difficulty; no test or tolerance; hyperparameters chosen on a validation split. MRS could stop *their* method too |
| Yang & Yeung (NYU, 21 Jul 2026), *Unlearning as Distribution Restoration…*, [arXiv 2607.19442](https://arxiv.org/html/2607.19442v1) | **Language models** (nonce facts injected by continued pretraining): a post-hoc, base-anchored one-sided Mann–Whitney **screen** of finished candidates against never-learned probes of the same nonce type; limits of oracle-free certification | Same statistic family (rank test, forget vs never-learned), same "necessary, not sufficient" framing | Post-hoc screen of finished models, not an online stop; LMs, not image classifiers; matching by fact type, no difficulty strata. Their Proposition 1 (smallest attainable p-value 1/C(m+n, m)) is the LM analogue of our small-forget-set power limit (decision 0007): cite it |
| Sun et al. (2026), *SMI: Statistical Membership Inference for Reliable Unlearned Model Auditing*, [arXiv 2602.01150](https://arxiv.org/html/2602.01150v2) | Post-hoc **audit**: estimates the share of the unlearned samples' feature distribution that looks like non-members (moment or MMD matching), CIFAR-10/100, CINIC-10 | "Failed membership inference does not imply forgetting"; set-level, not per-example | Audit after the fact, against retraining; not a stopping rule; no difficulty matching |
| Zhang et al. (2026), *Unlearning Evaluation through Subset Statistical Independence*, [arXiv 2603.00587](https://arxiv.org/html/2603.00587) | Post-hoc **verification** without retraining: HSIC split-half dependence of the forget subset vs in- and out-of-training reference sets | Retrain-free, reference sets of known members and non-members | Verification metric only; the paper does not use it to stop or tune |
| Dine & Furon (Inria, 2026), *Behavioral Guarantees for Proxy-Based Unlearning*, [arXiv 2605.10680](https://arxiv.org/html/2605.10680) | Closed-form logit correction from class-conditional parametric proxies of the data and retain distributions, CIFAR with frozen DINOv2 features | Avoids the stopping problem altogether ("requires no rewind or stopping criterion") | Different route: no iterative method to stop; class (and membership) proxies, no difficulty |
| Ye (2026), *Can You Delete a Year of Market Data?*, [arXiv 2609.26242](https://arxiv.org/abs/2609.26242) | Benchmark of approximate unlearning against **exact retraining oracles** on financial forecasting (3,200 paired models) | Same methodological stance as our E2/E4: validate against oracles, power-aware auditing | Different domain; no stopping rule |
| Ha, Park & Yoon (2025–26), *Unlearning's Blind Spots*, [arXiv 2506.01318](https://arxiv.org/abs/2506.01318v3) | Over-unlearning metric and a relearning attack for class unlearning | Over-unlearning is our overshoot | Objective and metric; no stopping rule |

Already in the proposal and unchanged by this check: SCRUB+R (rewind to a class-matched
validation error after a full run), RUM (Zhao et al. 2024: partition the forget set by
memorization), Hayes et al. 2024 (per-example stopping criteria fail), Georgiev et al. 2024
(datamodel matching sidesteps stopping). On calibration, MRS's difficulty matching follows
Watson et al. 2022 ([arXiv 2111.08440](https://arxiv.org/abs/2111.08440)), whose finding
that uncalibrated membership scores miss memorized hard examples is exactly what decision
0007 measured on the dev condition.

## Consequences for the report

1. Position MRS against Reference-Guided MU (same target, used as an objective rather than a
   stopping rule; class-only matching) and Yang & Yeung (same test family, post-hoc, LMs).
2. Cite Yang & Yeung's resolution bound next to our power-vs-size curve (H7a): both say
   that small deletion requests cannot be certified without an oracle.
3. Optional and labelled exploratory: Reference-Guided MU is a natural fourth iterative
   method for MRS to stop, which would show the rule is method-agnostic.

## Not read in full (rate-limited), to check at G2

- *How Learning Governs Unlearning across the Memorization–Generalization Spectrum*
  ([arXiv 2610.08577](https://arxiv.org/html/2610.08577), Oct 2026): may report how
  unlearning budgets depend on memorization, which bears on H7d.
- *Toward Understanding Unlearning Difficulty: A Mechanistic Perspective and Circuit-Guided
  Difficulty Metric* ([arXiv 2601.09624](https://arxiv.org/html/2601.09624v1)): a
  difficulty metric for unlearning; relevant to our difficulty proxy (N6).
