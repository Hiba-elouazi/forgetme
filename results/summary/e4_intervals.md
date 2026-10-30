# E4: every ensemble against the retrain-vs-retrain reference

Each ensemble is compared with `retrain_split` (two halves of the retrained ensemble, i.e. chance level for the LRT and the noise floor for KLoM) on the same examples. Differences are ensemble minus reference, with a paired 95% bootstrap interval over examples; an interval containing 0 means the ensemble is not measurably farther from retraining than a second retrained ensemble. KLoM is heavy-tailed, so its median is compared.

## random forget set

| Ensemble | Points | n | LRT acc (reference) | LRT acc minus reference | KLoM median (reference) | KLoM median minus reference |
| --- | --- | --- | --- | --- | --- | --- |
| original | forget | 200 | 0.584 (0.510) | +0.074 [+0.047, +0.102] | 0.374 (0.280) | +0.094 [+0.040, +0.174] |
| finetune | forget | 200 | 0.580 (0.510) | +0.070 [+0.045, +0.097] | 0.450 (0.280) | +0.170 [+0.097, +0.262] |
| neggrad_plus | forget | 200 | 0.556 (0.510) | +0.046 [+0.024, +0.071] | 0.394 (0.280) | +0.114 [+0.046, +0.239] |
| scrub | forget | 200 | 0.595 (0.510) | +0.085 [+0.059, +0.112] | 0.628 (0.280) | +0.348 [+0.253, +0.510] |
| original | retain | 200 | 0.494 (0.505) | -0.010 [-0.030, +0.010] | 0.243 (0.259) | -0.016 [-0.069, +0.039] |
| finetune | retain | 200 | 0.515 (0.505) | +0.011 [-0.009, +0.031] | 0.291 (0.259) | +0.032 [-0.024, +0.086] |
| neggrad_plus | retain | 200 | 0.516 (0.505) | +0.011 [-0.012, +0.034] | 0.322 (0.259) | +0.063 [-0.015, +0.145] |
| scrub | retain | 200 | 0.578 (0.505) | +0.073 [+0.052, +0.096] | 0.565 (0.259) | +0.306 [+0.237, +0.442] |
| original | h_eval | 200 | 0.495 (0.514) | -0.019 [-0.040, +0.001] | 0.230 (0.281) | -0.052 [-0.098, -0.002] |
| finetune | h_eval | 200 | 0.503 (0.514) | -0.011 [-0.032, +0.009] | 0.268 (0.281) | -0.014 [-0.066, +0.026] |
| neggrad_plus | h_eval | 200 | 0.515 (0.514) | +0.001 [-0.020, +0.021] | 0.284 (0.281) | +0.003 [-0.052, +0.039] |
| scrub | h_eval | 200 | 0.564 (0.514) | +0.050 [+0.028, +0.070] | 0.482 (0.281) | +0.201 [+0.122, +0.296] |

## atypical forget set

| Ensemble | Points | n | LRT acc (reference) | LRT acc minus reference | KLoM median (reference) | KLoM median minus reference |
| --- | --- | --- | --- | --- | --- | --- |
| original | forget | 200 | 0.735 (0.503) | +0.232 [+0.200, +0.264] | 1.130 (0.259) | +0.871 [+0.502, +1.288] |
| finetune | forget | 200 | 0.710 (0.503) | +0.207 [+0.176, +0.240] | 1.031 (0.259) | +0.772 [+0.474, +1.127] |
| neggrad_plus | forget | 200 | 0.636 (0.503) | +0.133 [+0.108, +0.159] | 0.923 (0.259) | +0.664 [+0.464, +0.939] |
| scrub | forget | 200 | 0.677 (0.503) | +0.174 [+0.145, +0.203] | 1.086 (0.259) | +0.827 [+0.552, +1.105] |
| original | retain | 200 | 0.518 (0.497) | +0.021 [-0.000, +0.042] | 0.295 (0.250) | +0.045 [+0.004, +0.081] |
| finetune | retain | 200 | 0.523 (0.497) | +0.025 [+0.004, +0.046] | 0.337 (0.250) | +0.088 [+0.025, +0.148] |
| neggrad_plus | retain | 200 | 0.546 (0.497) | +0.048 [+0.027, +0.069] | 0.471 (0.250) | +0.221 [+0.149, +0.338] |
| scrub | retain | 200 | 0.565 (0.497) | +0.068 [+0.046, +0.088] | 0.651 (0.250) | +0.401 [+0.311, +0.462] |
| original | h_eval | 200 | 0.497 (0.505) | -0.008 [-0.030, +0.015] | 0.240 (0.241) | -0.001 [-0.054, +0.058] |
| finetune | h_eval | 200 | 0.500 (0.505) | -0.005 [-0.025, +0.018] | 0.272 (0.241) | +0.031 [-0.024, +0.086] |
| neggrad_plus | h_eval | 200 | 0.520 (0.505) | +0.015 [-0.005, +0.037] | 0.363 (0.241) | +0.122 [+0.037, +0.216] |
| scrub | h_eval | 200 | 0.538 (0.505) | +0.034 [+0.012, +0.056] | 0.405 (0.241) | +0.164 [+0.075, +0.255] |

## Reading (30 Oct)

Nourhane, prepared with Claude Code. E4 is confirmatory: 8 vs 8 models, cross-fitted (0011),
run in the cloud on the frozen protocol (#25); only the 3-vs-3 pilot was seen before.

1. **The design holds at full size.** The reference compares two halves of the retrained
   ensemble and sits at chance on every point set (LRT 0.497-0.514), so an excess over it
   is attributable to the ensemble being compared (N7 acceptance).
2. **The original model is detected on the forget set**, and three times more strongly on
   atypical examples: LRT excess +0.074 [+0.047, +0.102] (random) and +0.232 [+0.200, +0.264]
   (atypical). Memorization is concentrated in hard examples, as in the dev study (0007).
3. **No method reaches the reference on the forget set.** Every interval excludes 0.
   NegGrad+ removes the most: it cuts the original's excess by 38% (random, +0.046
   [+0.024, +0.071]) and 43% (atypical, +0.133 [+0.108, +0.159]). Fine-tuning removes 5% and 11%.
   SCRUB (max_epochs 1) ends *above* the original on random points (+0.085) and removes 25% on
   atypical ones.
4. **Population-level closeness does not imply per-example indistinguishability.** On D_train
   at random 1% (E1), NegGrad+'s single-model loss distribution is within the
   retrain-vs-retrain noise floor on all three timing-laptop seeds (`mvp.md`). Here the
   per-example ensemble test still detects it on the forget set. The two experiments are not
   paired: E4 trains on the pool P with 200 forget examples and budgets transferred as epochs
   (0011). Still, it is the oracle-audit argument of the proposal, measured. Passing a
   population-level test is necessary, not sufficient.
5. **Unlearning changes models beyond the forget set.**
   - SCRUB departs from retraining on retained (+0.073 [+0.052, +0.096]) and never-seen points
     (+0.050 [+0.028, +0.070]) at random.
   - NegGrad+ departs on retained points at atypical (+0.048 [+0.027, +0.069]).
   - KLoM tells the same story.
   - Test accuracy differs from retraining by at most 0.007, so only a per-example ensemble
     test sees this collateral change.

Limits: 16 models per side (8 vs 8 per comparison), 200 points per set, one forget set per
kind on one pool. The intervals cover example sampling; model sampling is averaged by the
cross-fitting but has no interval of its own.
