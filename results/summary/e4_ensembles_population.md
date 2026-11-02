# E4: population attacks on the same models (16 per ensemble)

RQ4 on the same models and points as the per-example test (`e4_intervals.md`): for every model, the loss-attack AUC of the forget set against the same never-seen H_eval sample. Per ensemble: the mean over its models [min, max], and the difference from the retrained ensemble with a 95% bootstrap over examples (forget and H_eval points resampled with the same draw for every model; the models are fixed, as in the per-example test). The floor compares two halves of the retrained ensemble. The retrained ensemble's AUC, not 0.5, is the target. "Share of the original's gap left" is (method minus retrained) / (original minus retrained), the same scale as the per-example test's. Confidence and entropy AUCs are in the rows.

## random forget set

Floor (retrained half vs half, 8 vs 8): -0.005 [-0.012, +0.002].

| Ensemble | Loss-attack AUC, mean [min, max] over models | Mean minus retrained [95%, examples] | Share of the original's gap left [95%] |
| --- | --- | --- | --- |
| original | 0.447 [0.438, 0.463] | +0.029 [+0.019, +0.040] | – |
| retrained | 0.418 [0.406, 0.433] | – | – |
| finetune | 0.446 [0.435, 0.460] | +0.028 [+0.019, +0.038] | 96% [90%, 103%] |
| neggrad_plus | 0.439 [0.425, 0.455] | +0.021 [+0.013, +0.029] | 72% [61%, 81%] |
| scrub | 0.441 [0.430, 0.453] | +0.024 [+0.015, +0.032] | 81% [65%, 97%] |

## atypical forget set

Floor (retrained half vs half, 8 vs 8): -0.001 [-0.008, +0.006].

| Ensemble | Loss-attack AUC, mean [min, max] over models | Mean minus retrained [95%, examples] | Share of the original's gap left [95%] |
| --- | --- | --- | --- |
| original | 0.312 [0.300, 0.328] | +0.077 [+0.061, +0.096] | – |
| retrained | 0.235 [0.222, 0.253] | – | – |
| finetune | 0.307 [0.289, 0.320] | +0.071 [+0.056, +0.089] | 92% [89%, 95%] |
| neggrad_plus | 0.281 [0.269, 0.298] | +0.045 [+0.034, +0.058] | 59% [50%, 67%] |
| scrub | 0.299 [0.288, 0.318] | +0.064 [+0.049, +0.080] | 83% [76%, 88%] |
