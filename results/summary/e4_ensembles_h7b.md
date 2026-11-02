# H7b, E4 half: does the indicator's |g| track KLoM-lite across checks?

Decision 0017 (point 3), specified before any E4 checkpoint was scored; descriptive, no threshold. G: mean |g| over the models at that check (primary variant, class x difficulty, AUC; float64 losses, H_cal reference, as E5). KLoM: median over the forget points of KLoM-lite against the retrained ensemble, cross-fitted half vs half as in E4. Step 0 is the originals, shared by every method. The floor row is the retrained ensemble itself: its models' mean |g|, and the KLoM median of one half against the other (`retrain_split`). `clock` is the same coefficient for -step. A positive coefficient means that the farther the ensemble is from retraining, the larger |g|.

| Forget set | Method | Step | G (mean abs g) | KLoM median |
| --- | --- | --- | --- | --- |
| random | retrained (floor) | – | 0.0053 | 0.280 |
| random | original | 0 | 0.0834 | 0.374 |
| random | finetune | 50 | 0.0789 | 0.440 |
| random | finetune | 100 | 0.0805 | 0.412 |
| random | finetune | 150 | 0.0779 | 0.452 |
| random | finetune | 180 | 0.0794 | 0.450 |
| random | neggrad_plus | 50 | 0.0710 | 0.423 |
| random | neggrad_plus | 100 | 0.0618 | 0.407 |
| random | neggrad_plus | 120 | 0.0576 | 0.394 |
| random | scrub | 50 | 0.0752 | 0.507 |
| random | scrub | 100 | 0.0767 | 0.739 |
| random | scrub | 150 | 0.0711 | 0.750 |
| random | scrub | 200 | 0.0719 | 0.544 |
| random | scrub | 250 | 0.0703 | 0.693 |
| random | scrub | 300 | 0.0685 | 0.614 |
| random | scrub | 310 | 0.0709 | 0.628 |
| atypical | retrained (floor) | – | 0.0283 | 0.259 |
| atypical | original | 0 | 0.1604 | 1.130 |
| atypical | finetune | 50 | 0.1528 | 1.105 |
| atypical | finetune | 100 | 0.1507 | 1.043 |
| atypical | finetune | 150 | 0.1475 | 1.056 |
| atypical | finetune | 180 | 0.1471 | 1.031 |
| atypical | neggrad_plus | 50 | 0.1210 | 0.942 |
| atypical | neggrad_plus | 100 | 0.0778 | 0.936 |
| atypical | neggrad_plus | 120 | 0.0620 | 0.923 |
| atypical | scrub | 50 | 0.1443 | 1.023 |
| atypical | scrub | 100 | 0.1396 | 0.999 |
| atypical | scrub | 150 | 0.1302 | 0.985 |
| atypical | scrub | 200 | 0.1284 | 1.114 |
| atypical | scrub | 250 | 0.1268 | 0.969 |
| atypical | scrub | 300 | 0.1219 | 1.031 |
| atypical | scrub | 310 | 0.1210 | 1.086 |

| Forget set | Method | Points | Spearman (G, KLoM) | clock (-step, KLoM) |
| --- | --- | --- | --- | --- |
| random | finetune | 5 | -0.90 | -0.80 |
| random | neggrad_plus | 4 | -0.20 | -0.20 |
| random | scrub | 8 | -0.36 | -0.36 |
| atypical | finetune | 5 | +0.90 | +0.90 |
| atypical | neggrad_plus | 4 | +1.00 | +1.00 |
| atypical | scrub | 8 | +0.12 | +0.12 |

Pooled over all 30 points (step 0 once per forget set): Spearman (G, KLoM) +0.75; clock -0.15. A pooled coefficient also reflects the difference between the two forget sets. Undefined (–) with fewer than 3 points or a constant series; `diverged` if a value is not finite.
