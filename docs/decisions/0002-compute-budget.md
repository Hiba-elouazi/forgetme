# 0002: Compute budget (gate G0)

Status: open until both laptops are measured.

Paste the line printed by `python -m forgetme.timing --epochs 2 --threads <n>`:

| Laptop | CPU | Threads | Seconds per 50k epoch | Projected CPU-hours | G0 decision |
| --- | --- | --- | --- | --- | --- |
| Hiba | | | | | |
| Nourhane | | | | | |
| Reference: cloud container, 24 Oct | Xeon @ 2.10 GHz, 4 cores | 4 | 10.7 | 7.4 | keep the planned sizes |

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

All three pass the 1e-8 bar. Before 24 Oct the fit used undamped Newton steps after
L-BFGS; at l2 = 1e-3 and 1e-2, L-BFGS stopped at its 500-iteration cap with gradient
norm about 100 and the full Newton steps diverged (gradient norm 3.7e5, train accuracy
0.42). Newton steps now backtrack on the objective. The l2 value itself is still open:
smaller l2 is closer to unregularized training but worse conditioned, which matters for
Newton removal and for any Guo et al. certificate.

## Rule (proposal section 6.7)

- At most 60 s per epoch: keep D_train 50,000 and pool 20,000.
- Above 60 s: cut D_train to 30,000 and the pool to 12,000 (new splits version v2).
- Above 120 s: also cut E4 to 8 models per side and drop the 10% atypical cell.

## Fixed at G0

- Epoch count for every original and retrained model: ____ (training accuracy ≥ 99.5%)
- Thread count for experiments: ____
- Laptop used for all timing numbers in the report: ____
- Logistic-regression l2 (also in docs/protocol.md): ____
