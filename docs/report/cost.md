# Cost (RQ5): first draft (Hiba)

Draft of 29 Oct, updated 31 Oct with E2 (#28, timing laptop) and 2 Nov with the MRS costs
after decision 0020 (#49, #53), the exploratory 4x-cap run (0016, #42) and SSD (0018, #48):
the E1, E2 and E3 numbers are results (E3 at 5% and 10% from #21, decision 0014). The E2
pass ratios were computed from the frozen budgets before E2 ran and are shown next to the
measured ones. Method of accounting: `methods.md`, "Cost accounting".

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

## E2: pass ratios, predicted before E2 and measured (#28)

The transferred budgets are fixed numbers of steps, so a method's passes barely depend on
|F|, while a retrain gets cheaper as the retained set shrinks (20 epochs over |D| - |F|).
The predictions were written before E2 ran, from the budgets alone. The measured ratios
(three seeds, random and atypical cells alike) are identical on every run, since passes do
not depend on the data:

| Forget set | Retrain passes | Fine-tune | NegGrad+ | SCRUB (max_epochs 1) |
| --- | --- | --- | --- | --- |
| 1% (500) | 990,000 | 5.8% (5.8%) | 7.8% (7.8%) | 13.4% (13.4%) |
| 5% (2,500) | 950,000 | 6.1% (6.1%) | 8.1% (8.1%) | 14.3% (14.3%), **diverged in 6 of 6 runs** |
| 10% (5,000) | 900,000 | 6.4% (6.4%) | 8.5% (8.5%) | 15.4% (15.4%), **diverged in 6 of 6 runs** |

Measured (predicted). The 1% row is E1 and atypical 1%.

- **SCRUB at 5% and 10% diverged in all 12 runs** (issue #24, decision 0015): its max pass
  drives the weights to NaN. Its passes there are compute spent on a run that failed, so
  they are marked diverged, not counted as a cost advantage.
- **Wall-clock on the timing laptop** is 3.6-15.5% of a retrain for fine-tuning and NegGrad+
  across the E2 cells, i.e. 0.6-1.9 times their pass ratio, a wider spread than in E1
  (1.1-1.7x). The laptop's speed varies between runs (above), so seconds stay next to passes,
  never alone.
- **With fixed budgets, the advantage over retraining shrinks only slightly** as |F| grows
  (fine-tuning 5.8% to 6.4%, NegGrad+ 7.8% to 8.5%). But at those budgets, almost no
  forgetting happens beyond 1% (`e2_grid.md`).
- **The cost of getting close to retraining grows with |F|.** On the four conditions not
  seen at the freeze (12 runs per method, `e5_unseen_conditions.md`; brackets are the
  range over the 12 runs, not intervals):
  - NegGrad+: the oracle checkpoint costs 15.8% of a retrain [12.8%, 17.1%], against 8.3%
    for the fixed budget. MRS stops at 19.2% [3.7%, 22.0%] (18.9% before 0020).
  - Fine-tuning: 9.4% [5.0%, 12.1%] for the oracle checkpoint, against 6.2%; MRS 17.1%
    [2.2%, 20.1%] (16.0% before 0020).
  - The budget that comes closest to retraining at 5-10% thus costs 1.5-1.9 times the
    transferred one (fine-tuning 9.4 / 6.2, NegGrad+ 15.8 / 8.3). RQ5's "the advantage shrinks" shows in that cost, not in the fixed
    budget's.
  - Because the 2x cap binds for NegGrad+ (the oracle is at the cap in 7 of 12 runs), 15.8%
    is a lower bound on what reaching its best point costs.
  - **With a 4x cap the bound only moves up** (0016, #42; exploratory, decided after seeing
    #28's results, NegGrad+ only, timing laptop; `x0016_exploratory.md`). The oracle
    checkpoint then costs 32.8% of a retrain [31.0%, 34.1%], about four times the fixed
    budget, and is still at the cap in 8 of 12 runs and one check before it in 4, so the
    cost of NegGrad+'s best point remains a censored lower bound. What it buys: the mean
    distance falls from 0.181 (2x oracle) to 0.095, still 4.8-19.7 noise floors from
    retraining. MRS under the 4x cap stops at 30.0% [3.7%, 43.9%].
- The atypical cells have the same |F| as the random ones, so the same pass ratios; any
  difference in cost-effectiveness between random and atypical sets shows in closeness to
  retraining, not in passes.

## SSD (stretch, decision 0018): a one-shot method (#48)

SSD makes one decision, with no training and no stopping point: two importance passes, one
over D = R + F and one over F (`methods.md`), so a request costs |D| + |F| example passes.
Timing laptop, three seeds per cell, random and atypical cells alike; seconds are the median
of three timed runs, against the same seed's retrain (`e2ssd_*` rows):

| Forget set | Passes / retrain, measured (predicted in 0018) | With the full-data importances precomputed (computed) |
| --- | --- | --- |
| 1% (500) | 5.1% (5.10%) | 0.05% |
| 5% (2,500) | 5.5% (5.53%) | 0.26% |
| 10% (5,000) | 6.1% (6.11%) | 0.56% |

- **Seconds:** 40-85 s per request (median 50 s), 3.5-11.5% of the same seed's retrain;
  the job added 0.3-186 MB of memory. As in E1, seconds stay next to passes, never alone.
- **The full-data pass does not depend on the request**, so a deployment could compute it
  once per original model, as Newton removal's Hessian. The precomputed column is computed
  from the pass counts, not measured.
- **The cost is comparable to fine-tuning's (5.8-6.4%) and buys little.** At random 1%, SSD
  ends 3.2 noise floors from retraining [1.3, 4.5], between NegGrad+ (1.6) and fine-tuning
  (5.4), but loses more than 1 point of retained accuracy in 3 of 3 runs (15 of 18 runs
  overall). On atypical sets it collapses in 9 of 9 runs and ends farther from retraining
  than the untouched model (40.9-71.6 floors against 19.8-31.8; `e2_grid.md`). A cheap
  request is not a cost advantage when the result fails the utility limit.
