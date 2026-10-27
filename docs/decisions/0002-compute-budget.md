# 0002: Compute budget (gate G0)

Status: both laptops measured (Hiba 24 and 26 Oct, Nourhane 27 Oct); every plan size kept.

Paste the line printed by `python -m forgetme.timing --epochs 2 --threads <n>`:

| Laptop | CPU | Threads | Seconds per 50k epoch | Projected CPU-hours | G0 decision |
| --- | --- | --- | --- | --- | --- |
| Hiba (24 Oct) | see `results/e0_timing.jsonl` | 4 | 54.6 | 37.9 at 25 epochs, about 30 at 20 | keep the planned sizes |
| Hiba (26 Oct, rerun) | same laptop | 4 | 40.9 | 22.7 at 20 epochs | keep the planned sizes |
| Nourhane (27 Oct) | Intel64 Family 6 Model 142 Stepping 10, Windows 11, Python 3.12 | 4 | 28.3 | 15.7 at 20 epochs | keep the planned sizes |
| Reference: cloud container, 24 Oct | Xeon @ 2.10 GHz, 4 cores | 4 | 10.7 | 7.4 | keep the planned sizes |

Hiba's two runs differ by 25% (54.6 vs 40.9 s), likely background load during the
first one: reported seconds must be the median of three runs on an idle machine (H4).

The reference row is not one of your laptops and does not decide G0; it shows what the
command prints and gives a scale for comparison.

## Convex track (week-1 check)

`python -m forgetme.timing --logreg --l2 <value>` on the 50,000-example D_train, same
container:

| l2 | Gradient norm | Train accuracy | Fit seconds | One Hessian (s) |
| --- | --- | --- | --- | --- |
| 1e-3 | 1.3e-10 | 0.8569 | 64 | 3.3 |
| 1e-2 | 1.3e-10 | 0.8566 | 61 | |
| 1 | 9.6e-11 | 0.8557 | 20 | |

All three pass the 1e-8 bar.

## Newton removal on Fashion-MNIST (H3 acceptance, random 1% = 500 examples, seed 0)

| l2 | Retained gradient norm, original -> Newton | Reduction | Distance to retrain / original's | Request | One-off Hessian |
| --- | --- | --- | --- | --- | --- |
| 1e-3 | 119 -> 7.05 | 17x | 0.096 | 0.2 s, 4.7 GFLOP | 3.3 s, 213 GFLOP |
| 1e-2 | 119 -> 6.97 | 17x | 0.068 | 0.1 s | 3.4 s |
| 1 | 120 -> 5.34 | 23x | 0.028 | 0.1 s | 3.3 s |

The proposal's provisional threshold (at least 100x) is not met at any l2; on
synthetic data, removing a single example gives 280-520x, so the step behaves as a
second-order method should and the shortfall reflects how far 500 deletions move the
optimum. To decide at G2: keep 100x and report the miss, or restate the criterion as
"closes at least 90% of the original-to-retrain distance" (met at every l2 above).
 Before 24 Oct the fit used undamped Newton steps after
L-BFGS; at l2 = 1e-3 and 1e-2, L-BFGS stopped at its 500-iteration cap with gradient
norm about 100 and the full Newton steps diverged (gradient norm 3.7e5, train accuracy
0.42). Newton steps now backtrack on the objective. The l2 value itself is still open:
smaller l2 is closer to unregularized training but worse conditioned, which matters for
Newton removal and for any Guo et al. certificate.

## Rule (proposal section 6.7)

- At most 60 s per epoch: keep D_train 50,000 and pool 20,000.
- Above 60 s: cut D_train to 30,000 and the pool to 12,000 (new splits version v2).
- Above 120 s: also cut E4 to 8 models per side and drop the 10% atypical cell.

## Epoch count (measured 24 Oct, reference container, seed 0, full D_train)

| Epochs | Training accuracy | H_cal accuracy | Final training loss |
| --- | --- | --- | --- |
| 15 | 0.9903 (below 0.995) | 0.9298 | 0.041 |
| 20 | 0.9975 | 0.9266 | 0.019 |
| 25 | 0.9995 | 0.9302 | 0.011 |
| 30 | 0.9999 | 0.9286 | 0.008 |

The cosine schedule spans the whole run, so each row is a separate run. 20 is the
smallest count that passes; 25 passes with more margin for seeds 1 and 2. H_cal
accuracy is flat, so the choice changes memorization, not generalization.

## Fixed at G0

- Epoch count for every original and retrained model: **20** (decision 0004)
- Thread count for experiments: **4**
- Laptop used for all timing numbers in the report: **Nourhane's** (proposed 27 Oct, to
  be confirmed by Hiba in PR review). It is the faster one (28.3 s against 40.9 s per
  epoch on Hiba's idle rerun), so by the rule above it runs the grid, and every reported
  second comes from it. Its peak memory during timing was 566 MB (psapi peak working
  set, Windows).
- Logistic-regression l2 (also in docs/protocol.md): **1.0** (decision 0004)

Hiba's laptop on the convex track (l2 = 1e-3): gradient norm 2.6e-10, train accuracy
0.8569, fit 199 s, one Hessian 11.2 s.

Hiba's laptop is 54.6 s per epoch, close to the 60 s line. If Nourhane's is above 60 s,
the rule applies to the plan, not to a laptop: keep the sizes only if the faster laptop
can carry the extra runs within the schedule; otherwise cut to v2 splits.
