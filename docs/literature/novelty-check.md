# Novelty re-check for MRS (proposal 7.4, gate G2)

Done 27 Oct 2026 by Nourhane with Claude Code, earlier than the week-4 date so that a
switch to fallback (e) would still be cheap. Searches covered the queries named in 7.4
("unlearning stopping criterion without retraining", "oracle-free unlearning hyperparameter
selection", "difficulty-matched membership reference") and follow-ups of SCRUB, Hayes et
al. and Zhao et al. Like the October 24 search, it is targeted, not exhaustive. Hiba should
repeat it at G2 with Google Scholar's "cited by" lists, which this search could not
browse.

## Verdict

**Retrain-free stopping rules for image-classifier unlearning exist** (MU-Mis, first row
below), but each is tied to its own unlearning objective. **No paper found does what MRS
does:** a *method-agnostic, online* stopping rule that compares forget examples with
*matched never-seen references* (class; class x difficulty in the H7d arm) under a stated
tolerance, validated against retraining oracles. The contribution stands, so we do not
switch to fallback (e). The claim must be phrased that narrowly. Three papers are close
enough that the report must position MRS against them explicitly (first three rows).

## Closest work

| Paper | What it does | Overlap with MRS | Difference |
| --- | --- | --- | --- |
| Cheng et al. (SJTU), *Remaining-data-free Machine Unlearning by Suppressing Sample Contribution* (MU-Mis), ICLR 2026, [arXiv 2402.15109](https://arxiv.org/html/2402.15109) | Unlearning objective that suppresses the forget samples' contribution (sensitivity disparity between target and non-target logits), with **its own retrain-free stopping rule**: stop once the sensitivity of a non-target logit has recovered past a threshold ratio δ of its initial value ([ICLR 2026 note](https://en.papernotes.org/ICLR2026/ai_safety/remaining-data-free_machine_unlearning_by_suppressing_sample_contribution/)) | The closest prior work to our claim: a retrain-free answer to "when to stop" for image classifiers | The rule monitors a quantity specific to MU-Mis's objective, so it does not transfer to fine-tuning, NegGrad+ or SCRUB. It uses no never-seen reference, no class or difficulty matching and no stated tolerance from a test, and its validation is not against retraining oracles in our sense |
| Mirlach, Laguna & Vogt (ETH Zurich, 2026), *Reference-Guided Machine Unlearning*, [arXiv 2603.11210](https://arxiv.org/html/2603.11210) | Unlearning **objective** for image classifiers (ResNet-18 on CIFAR-10/100, Swin-T on Tiny-ImageNet): forget-batch predictions are distilled toward the predictions on a **class-matched held-out batch**, so forget examples "behave like unseen data" | Same target (forget examples should look like never-seen ones), held-out reference, class matching | It is a method with a fixed number of steps, not a stopping rule; class matching only, no difficulty; no test or tolerance; hyperparameters chosen on a validation split. MRS could stop *their* method too |
| Khosrowshahli et al. (Brock), *Multi-Objective Reference-Aligned Machine Unlearning* (RAUL), PMLR v318 / Canadian AI 2026, [arXiv 2606.00399](https://huggingface.co/papers/2606.00399) | Unlearning **objective**: bounded KL alignment of forget-set predictions toward a reference distribution (uniform, or the average prediction on a held-out set), jointly with the retain loss (Jacobian descent); ResNet-18 on CIFAR-10 | Held-out reference for "what unseen looks like", like Reference-Guided MU | An objective trained for a fixed number of epochs: no stopping rule, and no class or difficulty matching described |
| Yang & Yeung (NYU, 21 Jul 2026), *Unlearning as Distribution Restoration…*, [arXiv 2607.19442](https://arxiv.org/html/2607.19442v1) | **Language models** (nonce facts injected by continued pretraining): a post-hoc, base-anchored one-sided Mann–Whitney **screen** of finished candidates against never-learned probes of the same nonce type; limits of oracle-free certification | Same statistic family (rank test, forget vs never-learned), same "necessary, not sufficient" framing | Post-hoc screen of finished models, not an online stop; LMs, not image classifiers; matching by fact type, no difficulty strata. Their Proposition 1 (smallest attainable p-value 1/C(m+n, m)) is the LM analogue of our small-forget-set power limit (decision 0007): cite it |
| Sun et al. (2026), *SMI: Statistical Membership Inference for Reliable Unlearned Model Auditing*, [arXiv 2602.01150](https://arxiv.org/html/2602.01150v2) | Post-hoc **audit**: estimates the share of the unlearned samples' feature distribution that looks like non-members (moment or MMD matching), CIFAR-10/100, CINIC-10 | "Failed membership inference does not imply forgetting"; set-level, not per-example | Audit after the fact, against retraining; not a stopping rule; no difficulty matching |
| Zhang et al. (2026), *Unlearning Evaluation through Subset Statistical Independence*, [arXiv 2603.00587](https://arxiv.org/html/2603.00587) | Post-hoc **verification** without retraining: HSIC split-half dependence of the forget subset vs in- and out-of-training reference sets | Retrain-free, reference sets of known members and non-members | Verification metric only; the paper does not use it to stop or tune |
| Dine & Furon (Inria, 2026), *Behavioral Guarantees for Proxy-Based Unlearning*, [arXiv 2605.10680](https://arxiv.org/html/2605.10680) | Closed-form logit correction from class-conditional parametric proxies of the data and retain distributions, CIFAR with frozen DINOv2 features | Avoids the stopping problem altogether ("requires no rewind or stopping criterion") | Different route: no iterative method to stop; class (and membership) proxies, no difficulty |
| Ye (2026), *Can You Delete a Year of Market Data?*, [arXiv 2609.26242](https://arxiv.org/abs/2609.26242) | Benchmark of approximate unlearning against **exact retraining oracles** on financial forecasting (3,200 paired models) | Same methodological stance as our E2/E4: validate against oracles, power-aware auditing | Different domain; no stopping rule |
| Ha, Park & Yoon (2025–26), *Unlearning's Blind Spots*, [arXiv 2506.01318](https://arxiv.org/abs/2506.01318v3) | Over-unlearning metric and a relearning attack for class unlearning | Over-unlearning is our overshoot | Objective and metric; no stopping rule |

Already in the proposal and unchanged by this check: SCRUB+R (rewind to a class-matched
validation error after a full run), RUM (Zhao et al. 2024: partition the forget set by
memorization), Hayes et al. 2024 (per-example stopping criteria fail), Georgiev et al. 2024
(datamodel matching sidesteps stopping). On calibration, the H7d arm's difficulty
matching follows Watson et al. 2022 ([arXiv 2111.08440](https://arxiv.org/abs/2111.08440)).
They show that calibrating membership scores by per-example difficulty mainly **cuts false
positives**: easy never-seen examples look like members under an uncalibrated score. The
dev study of decision 0007 measured a related effect: the gap between forget examples and
never-seen ones is concentrated in the hardest quintile.

## Consequences for the report

1. Position MRS against MU-Mis (a retrain-free stopping rule, but tied to its own objective),
   Reference-Guided MU and RAUL (held-out references used as objectives, not to stop) and
   Yang & Yeung (same test family, post-hoc, LMs).
2. Cite Yang & Yeung's resolution bound next to our power-vs-size curve (H7a): both say
   that small deletion requests cannot be certified without an oracle.
3. Optional and labelled exploratory: Reference-Guided MU is a natural fourth iterative
   method for MRS to stop, which would show the rule is method-agnostic.

## Not read in full (arXiv rate-limited this session twice), to read before G2

- *How Learning Governs Unlearning across the Memorization–Generalization Spectrum*
  ([arXiv 2610.08577](https://arxiv.org/html/2610.08577), Oct 2026): may report how
  unlearning budgets depend on memorization, which bears on H7d.
- *A Mechanistic Perspective and Circuit-Guided Difficulty Metric for Unlearning* (v2 title;
  v1 was *Toward Understanding Unlearning Difficulty…*,
  [arXiv 2601.09624](https://arxiv.org/html/2601.09624v1)): a difficulty metric for
  unlearning, relevant to our difficulty proxy (N6).

## Repeat at G2 (29 Oct 2026, Hiba, prepared with Claude Code)

**What was searched.** The arXiv API, sorted by submission date, for unlearning with
"stopping" / "when to stop" / "early stopping"; with "without retraining" / "oracle-free" /
"retrain-free" and hyperparameters or stopping; and with held-out references matched on
difficulty. The two papers left unread above were read (abstracts). **Not done: the
citation lists** ("cited by" SCRUB, Hayes et al. 2024, Zhao et al. 2024): Google Scholar
cannot be browsed automatically, and Semantic Scholar and OpenAlex refused requests from
this network that day (rate limit; OpenAlex's free daily budget exhausted). To finish G2,
open each paper's "Cited by" list in Google Scholar and screen the titles for stopping,
retrain-free tuning or matched references:
[SCRUB](https://scholar.google.com/scholar?q=%22Towards+Unbounded+Machine+Unlearning%22),
[Hayes et al.](https://scholar.google.com/scholar?q=%22Inexact+Unlearning+Needs+More+Careful+Evaluations%22),
[Zhao et al.](https://scholar.google.com/scholar?q=%22What+makes+unlearning+hard+and+what+to+do+about+it%22).

**Verdict unchanged, claim narrower.** Three June 2026 papers add retrain-free stopping
rules, each tied to its own method; none compares forget examples with matched never-seen
references, matches on difficulty, uses a test tolerance, or validates the rule against
retraining oracles. Read from abstracts; the full texts should be checked before the
report's related-work section is final.

| Paper | What it does | Difference from MRS |
| --- | --- | --- |
| *PURGE: Projected Unlearning via Retain-Guided Erasure*, [arXiv 2606.03808](https://arxiv.org/abs/2606.03808) | Image classifiers (CIFAR-10, MNIST, SVHN, STL10, PathMNIST), class-level forgetting: A-GEM-style projected unlearning toward the retain set's confusion pattern, with **two self-regulating stopping criteria** (a retain-loss budget and a forget-accuracy target) | The second retrain-free stopping rule for image classifiers after MU-Mis, again tied to its own method and to class forgetting; thresholds on accuracy and loss, no never-seen reference, no matching, no tolerance from a test |
| *Fast Unlearning at Scale via Margin Self-Correction* (MASC), [arXiv 2606.02920](https://arxiv.org/abs/2606.02920) | Language models: shrinks the logit gap of forget tokens, with an **online stopping rule** (stop when the gap is small on enough token positions) that needs no downstream evaluation | Online and retrain-free like MRS, but language models and a rule specific to its own objective |
| *How Hard Can It Be? Hardness-Aware Multi-Objective Unlearning* (HAMU), [arXiv 2606.02119](https://arxiv.org/abs/2606.02119) | Constrained-optimization unlearning (images and text); a hardness measure (forget-retain similarity) signals when retain damage becomes unavoidable and "stopping should be considered" | "Hardness" is forget-retain similarity, not per-example difficulty; a method with a stopping signal, not a method-agnostic rule over checkpoints |
| *How Learning Governs Unlearning across the Memorization-Generalization Spectrum*, [arXiv 2610.08577](https://arxiv.org/abs/2610.08577) | Modular addition and LLMs: generalization-heavy models suffer more retain damage when unlearned than memorization-heavy ones | No stopping rule; background for H7d (how memorization shapes unlearning) |
| *A Mechanistic Perspective and Circuit-Guided Difficulty Metric for Unlearning* (CUD), [arXiv 2601.09624](https://arxiv.org/abs/2601.09624) | Language models: a pre-unlearning, circuit-based per-sample difficulty score, stable across methods | An alternative difficulty proxy (ours is cross-fitted loss, N6); no stopping rule |

**Consequence for the report.** Retrain-free stopping rules now exist for three methods
(MU-Mis, PURGE, MASC), so "a retrain-free stopping rule" is not new by itself. The claim
is the combination: **method-agnostic** (one rule for fine-tuning, NegGrad+ and SCRUB),
**matched never-seen references** (class, and class x difficulty), **a test tolerance**,
and **validation against retraining oracles**. Position against MU-Mis, PURGE and MASC
together.
