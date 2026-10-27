# Indicator study (dev condition, decision 0005)

Forget set: dev, 500 examples; references: H_cal, 5000 examples; seed-0 original, retrained dev oracle and a noise-floor retrain. epsilon = max(tau, |g| of the oracle), the band rule of section 7.3.

## Full dev forget set

| Variant | g original | tau | g oracle | g noise floor | epsilon | original / epsilon | noise floor in band |
| --- | --- | --- | --- | --- | --- | --- | --- |
| auc / class / raw | +0.0389 | 0.0261 | +0.0096 | +0.0180 | 0.0257 | 1.51 | yes |
| auc / class+diff / raw | +0.0689 | 0.0258 | +0.0070 | +0.0220 | 0.0258 | 2.67 | yes |
| auc / class / calibrated | +0.0603 | 0.0275 | +0.0039 | +0.0061 | 0.0257 | 2.35 | yes |
| tail / class / raw | +0.0640 | 0.0280 | +0.0080 | +0.0120 | 0.0260 | 2.46 | yes |
| tail / class+diff / raw | +0.0480 | 0.0320 | -0.0020 | +0.0100 | 0.0320 | 1.50 | yes |
| tail / class / calibrated | +0.0480 | 0.0280 | +0.0040 | +0.0100 | 0.0260 | 1.85 | yes |

## Rejection rate vs forget-set size (40 random subsets each)

Wanted: high for the original, about 5% for the two retrains.

| Variant | n | original | oracle | noise floor |
| --- | --- | --- | --- | --- |
| auc / class / raw | 50 | 0.10 | 0.00 | 0.05 |
| auc / class / raw | 100 | 0.20 | 0.00 | 0.07 |
| auc / class / raw | 250 | 0.68 | 0.05 | 0.10 |
| auc / class / raw | 500 | 1.00 | 0.00 | 0.00 |
| auc / class+diff / raw | 50 | 0.42 | 0.05 | 0.03 |
| auc / class+diff / raw | 100 | 0.70 | 0.00 | 0.12 |
| auc / class+diff / raw | 250 | 1.00 | 0.03 | 0.15 |
| auc / class+diff / raw | 500 | 1.00 | 0.00 | 0.00 |
| auc / class / calibrated | 50 | 0.38 | 0.10 | 0.07 |
| auc / class / calibrated | 100 | 0.45 | 0.00 | 0.03 |
| auc / class / calibrated | 250 | 0.95 | 0.03 | 0.00 |
| auc / class / calibrated | 500 | 1.00 | 0.00 | 0.00 |
| tail / class / raw | 50 | 0.17 | 0.05 | 0.03 |
| tail / class / raw | 100 | 0.55 | 0.00 | 0.05 |
| tail / class / raw | 250 | 1.00 | 0.00 | 0.03 |
| tail / class / raw | 500 | 1.00 | 0.00 | 0.00 |
| tail / class+diff / raw | 50 | 0.20 | 0.00 | 0.00 |
| tail / class+diff / raw | 100 | 0.25 | 0.03 | 0.10 |
| tail / class+diff / raw | 250 | 0.65 | 0.00 | 0.00 |
| tail / class+diff / raw | 500 | 1.00 | 0.00 | 0.00 |
| tail / class / calibrated | 50 | 0.10 | 0.03 | 0.00 |
| tail / class / calibrated | 100 | 0.17 | 0.00 | 0.03 |
| tail / class / calibrated | 250 | 0.75 | 0.00 | 0.03 |
| tail / class / calibrated | 500 | 1.00 | 0.00 | 0.00 |

## Class-stratified AUC gap within each difficulty quintile

| Quintile | n forget | g original | g oracle | g noise floor | forget acc original | forget acc oracle |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 106 | +0.0362 | -0.0010 | +0.0314 | 1.000 | 1.000 |
| 1 | 93 | +0.0415 | +0.0062 | +0.0614 | 1.000 | 1.000 |
| 2 | 105 | +0.0242 | +0.0152 | +0.0146 | 1.000 | 1.000 |
| 3 | 101 | +0.0839 | +0.0145 | +0.0012 | 1.000 | 0.960 |
| 4 | 95 | +0.1659 | -0.0004 | +0.0035 | 1.000 | 0.653 |

## Difficulty proxy stability (seed 0 vs seed 1 half models)

Spearman rank correlation of the out-of-sample losses: 0.898; same quintile: 52.4%; seed-0 hardest quintile also hardest under seed 1: 71.5%.
