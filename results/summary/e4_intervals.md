# E4: every ensemble against the retrain-vs-retrain reference

Each ensemble is compared with `retrain_split` (two halves of the retrained ensemble, i.e. chance level for the LRT and the noise floor for KLoM) on the same examples. Differences are paired: the same points on both sides, with a 95% bootstrap interval over examples. An interval containing 0 means no measurable difference. Each method is also compared with the original (did it remove anything measurable?), and the methods with each other on the forget set.

KLoM is heavy-tailed. Its main column is the **difference of medians** (median over the ensemble's points minus the reference's); the median of the per-example differences is given next to it, and the two can disagree.

No correction for multiple comparisons: this summary holds 120 intervals (72 against the reference, 36 against the original, 12 between methods), so about 6 would exclude 0 by chance with no real effect. Read the borderline ones with that in mind.

## random forget set

LRT accuracy (0.5 = cannot be told from retraining):

| Ensemble | Points | n | LRT acc (reference) | minus reference | minus original |
| --- | --- | --- | --- | --- | --- |
| original | forget | 200 | 0.584 (0.510) | +0.074 [+0.047, +0.102] | – |
| finetune | forget | 200 | 0.580 (0.510) | +0.070 [+0.045, +0.097] | -0.004 [-0.015, +0.007] |
| neggrad_plus | forget | 200 | 0.556 (0.510) | +0.046 [+0.024, +0.071] | -0.028 [-0.043, -0.013] |
| scrub | forget | 200 | 0.595 (0.510) | +0.085 [+0.059, +0.112] | +0.011 [-0.009, +0.030] |
| original | retain | 200 | 0.494 (0.505) | -0.010 [-0.030, +0.010] | – |
| finetune | retain | 200 | 0.515 (0.505) | +0.011 [-0.009, +0.031] | +0.021 [+0.008, +0.034] |
| neggrad_plus | retain | 200 | 0.516 (0.505) | +0.011 [-0.012, +0.034] | +0.022 [+0.007, +0.034] |
| scrub | retain | 200 | 0.578 (0.505) | +0.073 [+0.052, +0.096] | +0.084 [+0.063, +0.103] |
| original | h_eval | 200 | 0.495 (0.514) | -0.019 [-0.040, +0.001] | – |
| finetune | h_eval | 200 | 0.503 (0.514) | -0.011 [-0.032, +0.009] | +0.008 [-0.003, +0.019] |
| neggrad_plus | h_eval | 200 | 0.515 (0.514) | +0.001 [-0.020, +0.021] | +0.020 [+0.008, +0.032] |
| scrub | h_eval | 200 | 0.564 (0.514) | +0.050 [+0.028, +0.070] | +0.069 [+0.049, +0.089] |

KLoM-lite (0 = same margins as retraining):

| Ensemble | Points | KLoM median (reference) | minus reference, difference of medians | minus reference, median of differences | minus original, difference of medians |
| --- | --- | --- | --- | --- | --- |
| original | forget | 0.374 (0.280) | +0.094 [+0.040, +0.174] | +0.076 [-0.000, +0.167] | – |
| finetune | forget | 0.450 (0.280) | +0.170 [+0.097, +0.262] | +0.080 [+0.030, +0.224] | +0.076 [+0.020, +0.141] |
| neggrad_plus | forget | 0.394 (0.280) | +0.114 [+0.046, +0.239] | +0.116 [+0.025, +0.207] | +0.020 [-0.035, +0.114] |
| scrub | forget | 0.628 (0.280) | +0.348 [+0.253, +0.510] | +0.335 [+0.241, +0.441] | +0.254 [+0.168, +0.394] |
| original | retain | 0.243 (0.259) | -0.016 [-0.069, +0.039] | +0.005 [-0.039, +0.052] | – |
| finetune | retain | 0.291 (0.259) | +0.032 [-0.024, +0.086] | +0.089 [+0.033, +0.123] | +0.048 [+0.021, +0.074] |
| neggrad_plus | retain | 0.322 (0.259) | +0.063 [-0.015, +0.145] | +0.089 [+0.018, +0.146] | +0.079 [+0.028, +0.137] |
| scrub | retain | 0.565 (0.259) | +0.306 [+0.237, +0.442] | +0.348 [+0.261, +0.442] | +0.322 [+0.266, +0.453] |
| original | h_eval | 0.230 (0.281) | -0.052 [-0.098, -0.002] | -0.027 [-0.078, +0.012] | – |
| finetune | h_eval | 0.268 (0.281) | -0.014 [-0.066, +0.026] | +0.002 [-0.055, +0.037] | +0.038 [+0.003, +0.061] |
| neggrad_plus | h_eval | 0.284 (0.281) | +0.003 [-0.052, +0.039] | +0.053 [-0.016, +0.098] | +0.055 [+0.014, +0.078] |
| scrub | h_eval | 0.482 (0.281) | +0.201 [+0.122, +0.296] | +0.141 [+0.076, +0.238] | +0.253 [+0.184, +0.340] |

## atypical forget set

LRT accuracy (0.5 = cannot be told from retraining):

| Ensemble | Points | n | LRT acc (reference) | minus reference | minus original |
| --- | --- | --- | --- | --- | --- |
| original | forget | 200 | 0.735 (0.503) | +0.232 [+0.200, +0.264] | – |
| finetune | forget | 200 | 0.710 (0.503) | +0.207 [+0.176, +0.240] | -0.025 [-0.034, -0.014] |
| neggrad_plus | forget | 200 | 0.636 (0.503) | +0.133 [+0.108, +0.159] | -0.098 [-0.122, -0.075] |
| scrub | forget | 200 | 0.677 (0.503) | +0.174 [+0.145, +0.203] | -0.058 [-0.073, -0.042] |
| original | retain | 200 | 0.518 (0.497) | +0.021 [-0.000, +0.042] | – |
| finetune | retain | 200 | 0.523 (0.497) | +0.025 [+0.004, +0.046] | +0.005 [-0.009, +0.018] |
| neggrad_plus | retain | 200 | 0.546 (0.497) | +0.048 [+0.027, +0.069] | +0.028 [+0.007, +0.048] |
| scrub | retain | 200 | 0.565 (0.497) | +0.068 [+0.046, +0.088] | +0.047 [+0.029, +0.065] |
| original | h_eval | 200 | 0.497 (0.505) | -0.008 [-0.030, +0.015] | – |
| finetune | h_eval | 200 | 0.500 (0.505) | -0.005 [-0.025, +0.018] | +0.003 [-0.009, +0.016] |
| neggrad_plus | h_eval | 200 | 0.520 (0.505) | +0.015 [-0.005, +0.037] | +0.023 [+0.005, +0.041] |
| scrub | h_eval | 200 | 0.538 (0.505) | +0.034 [+0.012, +0.056] | +0.042 [+0.023, +0.060] |

KLoM-lite (0 = same margins as retraining):

| Ensemble | Points | KLoM median (reference) | minus reference, difference of medians | minus reference, median of differences | minus original, difference of medians |
| --- | --- | --- | --- | --- | --- |
| original | forget | 1.130 (0.259) | +0.871 [+0.502, +1.288] | +0.686 [+0.348, +1.129] | – |
| finetune | forget | 1.031 (0.259) | +0.772 [+0.474, +1.127] | +0.690 [+0.427, +1.067] | -0.099 [-0.216, +0.031] |
| neggrad_plus | forget | 0.923 (0.259) | +0.664 [+0.464, +0.939] | +0.596 [+0.461, +0.776] | -0.207 [-0.568, +0.115] |
| scrub | forget | 1.086 (0.259) | +0.827 [+0.552, +1.105] | +0.721 [+0.443, +0.902] | -0.045 [-0.302, +0.209] |
| original | retain | 0.295 (0.250) | +0.045 [+0.004, +0.081] | +0.058 [+0.011, +0.115] | – |
| finetune | retain | 0.337 (0.250) | +0.088 [+0.025, +0.148] | +0.110 [+0.058, +0.154] | +0.042 [-0.004, +0.093] |
| neggrad_plus | retain | 0.471 (0.250) | +0.221 [+0.149, +0.338] | +0.187 [+0.121, +0.346] | +0.176 [+0.114, +0.289] |
| scrub | retain | 0.651 (0.250) | +0.401 [+0.311, +0.462] | +0.299 [+0.222, +0.422] | +0.356 [+0.277, +0.419] |
| original | h_eval | 0.240 (0.241) | -0.001 [-0.054, +0.058] | -0.002 [-0.041, +0.043] | – |
| finetune | h_eval | 0.272 (0.241) | +0.031 [-0.024, +0.086] | +0.024 [-0.023, +0.073] | +0.032 [-0.006, +0.062] |
| neggrad_plus | h_eval | 0.363 (0.241) | +0.122 [+0.037, +0.216] | +0.097 [+0.044, +0.148] | +0.123 [+0.044, +0.211] |
| scrub | h_eval | 0.405 (0.241) | +0.164 [+0.075, +0.255] | +0.164 [+0.130, +0.226] | +0.165 [+0.088, +0.248] |

## Between methods, forget set

Method minus method on the same forget points; negative LRT means the first removes more.

| Forget set | Comparison | LRT acc | KLoM, difference of medians |
| --- | --- | --- | --- |
| random | finetune minus neggrad_plus | +0.024 [+0.011, +0.037] | +0.056 [-0.039, +0.132] |
| atypical | finetune minus neggrad_plus | +0.074 [+0.051, +0.098] | +0.108 [-0.174, +0.434] |
| random | finetune minus scrub | -0.015 [-0.032, +0.003] | -0.178 [-0.298, -0.083] |
| atypical | finetune minus scrub | +0.033 [+0.019, +0.048] | -0.054 [-0.260, +0.193] |
| random | neggrad_plus minus scrub | -0.039 [-0.056, -0.021] | -0.234 [-0.356, -0.125] |
| atypical | neggrad_plus minus scrub | -0.041 [-0.062, -0.019] | -0.162 [-0.421, +0.080] |

## Reading (30 Oct, revised 31 Oct after Hiba's review)

Nourhane, prepared with Claude Code. E4 is confirmatory: 8 vs 8 models, cross-fitted (0011),
run in the cloud on the frozen protocol (#25); only the 3-vs-3 pilot was seen before.

1. **The design holds at full size.** The reference compares two halves of the retrained
   ensemble and sits at chance on every point set (LRT 0.497-0.514), so an excess over it
   is attributable to the ensemble being compared (N7 acceptance).
2. **The original model is detected on the forget set**, and three times more strongly on
   atypical examples: LRT excess +0.074 [+0.047, +0.102] (random) and +0.232 [+0.200, +0.264]
   (atypical). Memorization is concentrated in hard examples, as in the dev study (0007).
3. **No method reaches the reference on the forget set.** All 6 method intervals on the forget
   set exclude 0 (and the original's), for the LRT and for KLoM. Against the original, on the
   same points:
   - **NegGrad+ removes a measurable part**: LRT -0.028 [-0.043, -0.013] (random) and -0.098
     [-0.122, -0.075] (atypical), i.e. 38% and 42% of the original's excess as point
     estimates. It removes more than both other methods on both forget sets (table above;
     e.g. NegGrad+ minus SCRUB -0.039 [-0.056, -0.021] random).
   - **Fine-tuning removes nothing measurable at random** (-0.004 [-0.015, +0.007]); at
     atypical, -0.025 [-0.034, -0.014] is real but small.
   - **SCRUB (max_epochs 1) is not distinguishable from the original at random** (+0.011
     [-0.009, +0.030]); at atypical it removes -0.058 [-0.073, -0.042].
   - **KLoM is harsher.** No method brings the forget set's margins measurably closer to
     retraining than the original's: every minus-original KLoM interval contains 0 or is
     positive (fine-tuning +0.076 [+0.020, +0.141] and SCRUB +0.254 at random). Unlearning
     moves the margins, but not to where retraining puts them.
4. **Population-level closeness is not sufficient for per-example indistinguishability.** On
   D_train at random 1% (E1), NegGrad+'s single-model loss distribution is within the
   retrain-vs-retrain noise floor on all three timing-laptop seeds; on the cloud machine its
   raw-W1 interval excluded 0 on seeds 0 and 2 (`mvp.md`), so even the population-level
   verdict depends on the weights. Here the per-example ensemble test detects NegGrad+ on the
   forget set. The two experiments are not paired: E4 trains on the pool P with 200 forget
   examples and budgets transferred as epochs (0011); the population attacks on these same
   models are #35. Nothing here shows that passing a population-level test is necessary.
5. **Beyond the forget set, read every method against the original as well.**
   - At atypical, the original itself departs on retained points (KLoM +0.045 [+0.004,
     +0.081]; LRT +0.021 [-0.000, +0.042]). Fine-tuning's LRT +0.025 [+0.004, +0.046] is no
     different from the original's (minus original +0.005 [-0.009, +0.018]): it is not a
     side effect of unlearning.
   - Unlearning does change other points, for every method. LRT minus the original,
     intervals excluding 0:
     - fine-tuning, random retained: +0.021 [+0.008, +0.034];
     - NegGrad+: random retained +0.022 [+0.007, +0.034], random never-seen +0.020 [+0.008,
       +0.032], atypical retained +0.028 [+0.007, +0.048], atypical never-seen +0.023
       [+0.005, +0.041];
     - SCRUB everywhere, most at random: retained +0.084 [+0.063, +0.103] and never-seen
       +0.069 [+0.049, +0.089].
     Against the reference, only SCRUB (+0.073 and +0.050 at random) and NegGrad+ at atypical
     retained (+0.048) remain measurably far: the others move retained and never-seen points
     away from the original but not beyond a second retrained ensemble.
   - Test accuracy differs from retraining by at most 0.007, so only a per-example ensemble
     test sees this change.
6. **Where KLoM and the LRT disagree.** KLoM flags NegGrad+ on atypical never-seen points
   (+0.122 [+0.037, +0.216]) where the LRT does not (+0.015 [-0.005, +0.037]), and puts the
   original *below* the reference on random never-seen points (-0.052 [-0.098, -0.002]). This
   reading uses about 120 intervals (48 minus the reference, 24 medians of differences, 36
   minus the original, 12 between methods), so about 6 would exclude 0 by chance; these
   borderline cases carry little weight alone. The KLoM column is a difference of medians;
   for the weakest forget-set row, the original at random, it is +0.094 [+0.040, +0.174],
   while the median of per-example differences is +0.076 [-0.000, +0.167].

Limits: 16 models per side (8 vs 8 per comparison), 200 points per set, one forget set per
kind on one pool. The intervals cover example sampling; model sampling is averaged by the
cross-fitting but has no interval of its own. No correction for multiple comparisons
(about 120 intervals).
