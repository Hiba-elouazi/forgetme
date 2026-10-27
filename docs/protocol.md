# Experimental protocol (draft; freeze at the end of week 4)

Anything added after the freeze is labelled exploratory. Section numbers refer to the
project proposal.

## Data (6.1)
Fashion-MNIST, frozen splits `splits/v1.json`: D_train 50,000; H_cal 5,000; H_eval
5,000; test 10,000; pool P 20,000 ⊂ D_train. Normalization from H_cal only.

## Models (6.2)
- CNN, 421,642 parameters, padding 1, SGD momentum 0.9, batch 128, weight decay 5e-4,
  cosine schedule, no augmentation. Epoch count fixed at G0: 20 (decision 0004).
- Logistic regression on 14×14 pooled images plus bias input, summed loss, L2 = 1.0
  on all parameters, fit to gradient norm < 1e-8 (decision 0004).
- Retrained models: fresh seed `derive_seed(seed, "retrain")`.
- Newton removal check (H3): closes ≥ 90% of the original-to-retrain parameter
  distance and cuts the retained gradient norm ≥ 10× at random 1% (decision 0004;
  revised from a provisional 100×).

## Forget sets (6.3)
Random and atypical at 1%, 5%, 10%; whole class (sanity); dev (random 1%, tuning only).

## Gate G1 (decision 0005)
Passes when, on every E1 seed, the paired example-bootstrap 95% interval of
(share of forget losses above H_eval's 90th loss percentile: retrained minus original)
excludes 0. Restated after the first measurement; the AUC criterion of the proposal
failed and is reported as such.

## Primary metric (6.4, changed by decision 0006)
1-Wasserstein distance (W1) between the forget-set loss distributions of the unlearned
and retrained models. Used for dev tuning, the oracle-chosen stopping point and the
MRS success criterion. Originally the Kolmogorov–Smirnov distance; replaced before the
freeze because at 500 forget examples KS did not separate the original model from a
second retrain (signal/noise 1.4x vs 9.5x for W1). KS remains a secondary metric.

## Secondary metrics (6.5)
- Utility: accuracy and mean loss on F, the retained set and D_test; per-class test accuracy.
- Population attacks (`evaluation/mia.py`): loss, top-1 confidence and entropy thresholds;
  AUC with an example-bootstrap 95% interval and TPR at 1% FPR; F vs H_eval, and a fixed
  5,000-example retained sample vs H_eval. The probability of the true label is not a
  separate attack: it is exp(−loss) and ranks examples identically.
- Similarity (`evaluation/similarity.py`), each against the retrained model AND for a
  second retrain against the same retrained model (noise floor): prediction agreement and
  mean Jensen–Shannon divergence (bits) on F and on D_test; W1 and KS of the forget-set
  losses; relative parameter distance (CNN: diagnostic only, never evidence). Paired
  bootstrap 95% intervals of the excess over the noise floor for W1 and agreement on F:
  an interval reaching 0 means "not measurably further from retraining than retraining".
- KLoM-lite and the likelihood-ratio test (E4); cost in passes, seconds, peak memory.

## Statistics (6.6)
Example-bootstrap intervals within runs; all seeds plotted; no significance tests on 3
seeds; noise-floor retrain for every E2 cell.

## Hypotheses (section 2, RQ1–RQ7)
Copy the hypothesis column here verbatim at the freeze, then do not edit it.

## MRS (7.3)
K = ____ steps between checks; ε = ____; δ_M = ____; hard cap = 2 × dev budget.
