# Cost (RQ5): first draft (Hiba)

Draft of 29 Oct, before E2 and the E3 cells at 5% and 10% (decision 0014): the E1 and E3 1%
numbers are results; the E2 rows below are expectations computed from the frozen budgets,
written before E2 ran, and will be replaced by measurements. Method of accounting:
`methods.md`, "Cost accounting".

RQ5 (protocol): *approximate methods need a small fraction of retraining's gradient
evaluations at 1%; the advantage shrinks as the forget set grows. For logistic regression,
building the Hessian costs about as much as an L-BFGS retrain, so Newton removal pays off
only with a precomputed full-data Hessian, and then its cost grows with forget-set size.*

## E1, random 1%: CNN, timing laptop

Timing laptop (decision 0002): Intel Core (family 6, model 142), Windows 11, 4 threads,
PyTorch 2.14.1 CPU; 28.3 s per 50,000-example epoch (E0). Three seeds; unlearning seconds are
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
  laptop, wall-clock runs 1.1-1.7 times the pass ratio. Passes do not count checkpoint
  writes (every 50 steps) or Python overhead per step, which weigh more on a short
  unlearning run than on a 20-epoch training; this explanation is a candidate, not
  measured.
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

## E3, random 1%: logistic regression

FLOPs, hardware-independent (cloud rows; `results/summary/e3_sizes.md`):

| | GFLOP | Share of one retrain (211 GFLOP) |
| --- | --- | --- |
| Full-data Hessian (once per original model) | 213 | 101% |
| One Newton removal request (500 examples) | 4.7 | 2.2% |
| Request + Hessian, if the Hessian is built for one request | 218 | 103% |

- **Second half of RQ5 at 1%: supported for the precompute claim.** Building the Hessian
  costs about one retrain, so Newton removal pays off only when the Hessian is precomputed
  and reused across requests; a single request is then 2.2% of a retrain.
- Its growth with forget-set size is measured by the E3 cells at 5% and 10% (0014), against
  the predictions written there: about 13.2 and 23.9 GFLOP per request (6.3% and 11.3% of a
  retrain).

## E2: expected pass ratios, from the frozen budgets (to be replaced by measurements)

The transferred budgets are fixed numbers of steps, so a method's passes barely depend on
|F|, while a retrain gets cheaper as the retained set shrinks (20 epochs over |D| - |F|).
Computed before E2 ran; the 1% column reproduces the measured E1 ratios exactly:

| Forget set | Retrain passes | Fine-tune | NegGrad+ | SCRUB (max_epochs 1) |
| --- | --- | --- | --- | --- |
| 1% (500) | 990,000 | 5.8% | 7.8% | 13.4% |
| 5% (2,500) | 950,000 | 6.1% | 8.1% | 14.3% |
| 10% (5,000) | 900,000 | 6.4% | 8.5% | 15.4% |

- With fixed budgets, the advantage over retraining shrinks only slightly as |F| grows
  (SCRUB the most, since its max pass covers F). RQ5's "the advantage shrinks" would show
  more strongly only if a method needs more steps to approach retraining on a larger
  forget set; E5's oracle and MRS arms measure where each method gets closest, at what
  cost, and this section will report that next to the fixed budget.
- The atypical cells have the same |F| as the random ones, so the same pass ratios; any
  difference in cost-effectiveness between random and atypical sets shows in closeness to
  retraining, not in passes.
