# Cost (RQ5): first draft (Hiba)

Draft of 29 Oct, before E2: the E1 and E3 numbers are results (E3 at 5% and 10% from
#21, decision 0014); the E2 rows below are expectations computed from the frozen budgets,
written before E2 ran, and will be replaced by measurements. Method of accounting:
`methods.md`, "Cost accounting".

RQ5 (protocol): *approximate methods need a small fraction of retraining's gradient
evaluations at 1%; the advantage shrinks as the forget set grows. For logistic regression,
building the Hessian costs about as much as an L-BFGS retrain, so Newton removal pays off
only with a precomputed full-data Hessian, and then its cost grows with forget-set size.*

## E1, random 1%: CNN, timing laptop

Timing laptop (decision 0002): Intel Core (family 6, model 142), Windows 11, 4 threads,
PyTorch 2.14.1 CPU; 28.3 s per 50,000-example epoch in the short E0 calibration, but 37-58 s
sustained in E1 and 19-20 min per retrain in E2 (issue #24). Three seeds; unlearning seconds are
the median of three timed runs of the same job.

| Method | Passes / retrain | Seconds / retrain (seeds 0, 1, 2) | Seconds (seeds 0, 1, 2) | Memory added by the job (MB) |
| --- | --- | --- | --- | --- |
| Retrain (reference) | 100% | 100% | 934, 749, 745 | 203, 184, 0 |
| Second retrain (same job) | 100% | 110%, 114%, 124% | 1,027, 855, 924 | 48, 70, 37 |
| Fine-tune (450 steps) | **5.8%** | 10.0%, 6.6%, 7.6% | 93, 50, 56 | 105, 63, 29 |
| NegGrad+ (300 steps) | **7.8%** | 8.8%, 8.6%, 9.9% | 83, 65, 73 | 94, 57, 71 |
| SCRUB, max_epochs 1 (774 steps) | **13.4%** | 14.9%, 17.4%, 21.9% | 139, 130, 163 | 68, 93, 85 |

- **First half of RQ5 at 1%: supported.** Every approximate method needs 6-13% of a
  retraining's example passes, and 6.6-21.9% of its wall-clock on the timing laptop.
- **Passes are the primary cost; seconds are reported next to them, never alone.** On this
  laptop, wall-clock runs 1.1-1.7 times the pass ratio. Two candidate reasons, neither
  measured: the laptop's own speed varies by more than that factor between runs (28.3 to
  58 s per epoch above), so a ratio of seconds taken at different times inherits it; and
  passes do not count checkpoint writes (every 50 steps) or Python overhead per step, which
  weigh more on a short unlearning run than on a 20-epoch training.
- **Wall-clock is noisy here.** The second retrain is the same job as the retrain and took
  10-24% longer; the three timed runs of one unlearning job spread by up to 40% (SCRUB, seed
  0: 116, 139, 161 s). Some early jobs ran on battery power (Nourhane's reading in
  `results/summary/mvp.md`). Differences in seconds below about 25% are not interpreted.
- **SCRUB costs the most** because its re-tuned budget is 774 steps (decision 0013) and each
  step adds a forward-only teacher pass (1/3) to the retained batch.
- **Memory.** Per-job peak working set (issue #7: sampled every 10 ms, the job's own peak).
  Unlearning adds 29-105 MB to what the process holds when the job starts; retraining adds
  up to about 200 MB. Windows trims working sets between jobs, so the starting level varies
  (seed 2's retrain started at its own peak, hence 0); these numbers say that no method
  needs much memory at this scale, not more.

Across machines (`results/summary/replication_e1_mvp.md`), the pass ratios are identical by
construction; seconds are not compared, since each machine runs other jobs and thread
counts.

## E3: logistic regression at random 1%, 5% and 10%

FLOPs, hardware-independent (cloud rows, seeds 0-2, identical across seeds;
`results/summary/e3_sizes.md`). The retrain's FLOPs count one Newton polish step and not
the L-BFGS warm start, so they are a lower bound and every share is an upper bound.

| Forget set | Request GFLOP (predicted in 0014) | Retrain GFLOP | Request / retrain | Request + Hessian (213 GFLOP) / retrain |
| --- | --- | --- | --- | --- |
| 1% (500) | 4.7 (4.7) | 211 | 2.2% | 103% |
| 5% (2,500) | 13.2 (13.2) | 203 | 6.5% | 112% |
| 10% (5,000) | 23.9 (23.9) | 192 | 12.5% | 124% |

- **Second half of RQ5: supported.** Building the full-data Hessian costs about one
  retrain (101% at 1%), so Newton removal pays off only when the Hessian is precomputed
  once and reused across requests; a request alone is then 2.2-12.5% of a retrain.
- **Its cost grows with forget-set size, as predicted**, and its share grows faster than
  its FLOPs, since a retrain on fewer examples costs less: the FLOPs match the
  predictions exactly, the shares run 0.2 and 1.2 points above them (0014 said "slightly
  more"). Request FLOPs grow x5.1 for x10 examples, because the fixed 2.55-GFLOP solve
  dominates a 1% request.
- Closeness falls as the request grows (distance closed 96.4%, 93.0%, 88.6%): a
  larger request costs more and is also less exact. Seconds: 0.08 to 0.66 s per request in the
  cloud; the report's seconds come from the timing laptop (0002).

## E2: expected pass ratios, from the frozen budgets (to be replaced by measurements)

The transferred budgets are fixed numbers of steps, so a method's passes barely depend on
|F|, while a retrain gets cheaper as the retained set shrinks (20 epochs over |D| - |F|).
Computed before E2 ran; the 1% column reproduces the measured E1 ratios exactly:

| Forget set | Retrain passes | Fine-tune | NegGrad+ | SCRUB (max_epochs 1) |
| --- | --- | --- | --- | --- |
| 1% (500) | 990,000 | 5.8% | 7.8% | 13.4% |
| 5% (2,500) | 950,000 | 6.1% | 8.1% | 14.3%, diverged (0015) |
| 10% (5,000) | 900,000 | 6.4% | 8.5% | 15.4%, diverged (0015) |

- **SCRUB at 5% and 10% diverged** (issue #24, decision 0015): its max pass drives the
  weights to NaN. Its passes there are compute spent on a run that failed, so the measured
  E2 table marks them "diverged" instead of giving them as a cost advantage.
- With fixed budgets, the advantage over retraining shrinks only slightly as |F| grows
  (SCRUB the most, since its max pass covers F). RQ5's "the advantage shrinks" would show
  more strongly only if a method needs more steps to approach retraining on a larger
  forget set; E5's oracle and MRS arms measure where each method gets closest, at what
  cost, and this section will report that next to the fixed budget.
- The atypical cells have the same |F| as the random ones, so the same pass ratios; any
  difference in cost-effectiveness between random and atypical sets shows in closeness to
  retraining, not in passes.
