# E5: stopping arms (proposal 7.5)

Conditions: e2_atypical_05 (2500 forget examples), e2_atypical_10 (5000 forget examples), e2_random_05 (2500 forget examples), e2_random_10 (5000 forget examples); seeds [0, 1, 2]. Primary distance: w1_log1p (decisions 0006, 0010). Mean [min, max] over all runs (condition x seed). Gap closed: share of the fixed-budget-to-oracle gap in the primary distance (decisions 0008, 0009). The oracle arm is an upper bound, unavailable in practice.

## finetune

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.230 [0.082, 0.398] | 0.607 [0.196, 1.099] | 0.971 [0.943, 0.993] | 0.996 [0.992, 0.999] | 6.2% [6.1%, 6.4%] | 450 [450, 450] | 0% [0%, 0%] |
| oracle | 0.221 [0.075, 0.397] | 0.592 [0.179, 1.102] | 0.962 [0.922, 0.989] | 0.994 [0.983, 0.999] | 9.4% [5.0%, 12.1%] | 679 [350, 850] | 100% [100%, 100%] |
| oracle_w1 | 0.221 [0.075, 0.399] | 0.592 [0.179, 1.099] | 0.963 [0.922, 0.989] | 0.994 [0.983, 1.000] | 9.4% [5.0%, 12.1%] | 679 [350, 850] | 78% [-164%, 100%] |
| scrub_r | 0.221 [0.075, 0.398] | 0.593 [0.179, 1.099] | 0.962 [0.922, 0.988] | 0.993 [0.983, 0.999] | 15.1% [13.9%, 16.3%] | 675 [400, 850] | 79% [0%, 100%] |
| mrs_classdiff_auc | 0.226 [0.078, 0.402] | 0.601 [0.191, 1.109] | 0.968 [0.933, 0.992] | 0.995 [0.984, 1.000] | 16.0% [1.9%, 20.1%] | 767 [100, 900] | -11% [-613%, 91%] |
| mrs_classdiff_tail | 0.227 [0.079, 0.402] | 0.603 [0.191, 1.109] | 0.969 [0.933, 0.994] | 0.995 [0.984, 1.000] | 16.0% [1.9%, 20.1%] | 762 [50, 900] | -21% [-613%, 91%] |
| mrs_class_auc | 0.239 [0.078, 0.429] | 0.625 [0.191, 1.155] | 0.980 [0.963, 0.992] | 0.995 [0.984, 1.000] | 7.1% [1.0%, 20.1%] | 342 [50, 900] | -427% [-4588%, 76%] |
| mrs_class_tail | 0.240 [0.079, 0.429] | 0.626 [0.191, 1.155] | 0.981 [0.963, 0.994] | 0.996 [0.984, 1.000] | 7.1% [1.0%, 20.1%] | 338 [50, 900] | -437% [-4588%, 76%] |
| mrs_classdiff_auc_guard2 | 0.226 [0.079, 0.402] | 0.602 [0.191, 1.109] | 0.969 [0.933, 0.992] | 0.997 [0.993, 1.000] | 18.8% [17.5%, 20.1%] | 900 [900, 900] | -13% [-613%, 91%] |
| mrs_classdiff_tail_guard2 | 0.226 [0.079, 0.402] | 0.602 [0.191, 1.109] | 0.969 [0.933, 0.992] | 0.997 [0.993, 1.000] | 18.8% [17.5%, 20.1%] | 900 [900, 900] | -13% [-613%, 91%] |
| mrs_class_auc_guard2 | 0.240 [0.079, 0.429] | 0.626 [0.191, 1.155] | 0.981 [0.963, 0.992] | 0.997 [0.994, 1.000] | 9.9% [1.0%, 20.1%] | 475 [50, 900] | -430% [-4588%, 76%] |
| mrs_class_tail_guard2 | 0.240 [0.079, 0.429] | 0.626 [0.191, 1.155] | 0.981 [0.963, 0.992] | 0.997 [0.994, 1.000] | 9.9% [1.0%, 20.1%] | 475 [50, 900] | -430% [-4588%, 76%] |

MRS stop reasons: budget x28, guard: utility x8, overshoot x12

## neggrad_plus

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | 0.215 [0.078, 0.373] | 0.581 [0.190, 1.051] | 0.959 [0.924, 0.992] | 0.993 [0.990, 0.995] | 8.3% [8.1%, 8.5%] | 300 [300, 300] | 0% [0%, 0%] |
| oracle | 0.181 [0.068, 0.332] | 0.501 [0.165, 0.961] | 0.929 [0.848, 0.989] | 0.992 [0.980, 0.997] | 15.8% [12.8%, 17.1%] | 571 [450, 600] | 100% [100%, 100%] |
| oracle_w1 | 0.182 [0.068, 0.335] | 0.500 [0.165, 0.946] | 0.930 [0.848, 0.989] | 0.991 [0.980, 0.997] | 15.6% [12.8%, 17.1%] | 562 [450, 600] | 99% [94%, 100%] |
| scrub_r | 0.211 [0.068, 0.373] | 0.572 [0.165, 1.051] | 0.954 [0.920, 0.987] | 0.995 [0.990, 0.997] | 18.4% [17.4%, 19.5%] | 438 [250, 600] | 47% [-4%, 100%] |
| mrs_classdiff_auc | 0.186 [0.072, 0.332] | 0.514 [0.175, 0.961] | 0.933 [0.871, 0.989] | 0.992 [0.983, 0.997] | 18.9% [3.7%, 22.0%] | 538 [100, 600] | 78% [-47%, 100%] |
| mrs_classdiff_tail | 0.189 [0.072, 0.332] | 0.521 [0.175, 0.961] | 0.936 [0.875, 0.989] | 0.994 [0.983, 0.997] | 18.9% [3.7%, 22.0%] | 525 [100, 600] | 73% [-47%, 100%] |
| mrs_class_auc | 0.232 [0.072, 0.422] | 0.611 [0.175, 1.144] | 0.973 [0.947, 0.989] | 0.995 [0.983, 0.999] | 9.8% [1.6%, 22.0%] | 283 [50, 600] | -4% [-122%, 100%] |
| mrs_class_tail | 0.232 [0.072, 0.422] | 0.611 [0.175, 1.144] | 0.973 [0.947, 0.989] | 0.995 [0.983, 0.999] | 9.8% [1.6%, 22.0%] | 283 [50, 600] | -4% [-122%, 100%] |
| mrs_classdiff_auc_guard2 | 0.183 [0.072, 0.332] | 0.508 [0.175, 0.961] | 0.931 [0.848, 0.989] | 0.994 [0.983, 0.997] | 20.9% [19.7%, 22.0%] | 600 [600, 600] | 91% [60%, 100%] |
| mrs_classdiff_tail_guard2 | 0.183 [0.072, 0.332] | 0.508 [0.175, 0.961] | 0.931 [0.848, 0.989] | 0.994 [0.983, 0.997] | 20.9% [19.7%, 22.0%] | 600 [600, 600] | 91% [60%, 100%] |
| mrs_class_auc_guard2 | 0.232 [0.072, 0.422] | 0.610 [0.175, 1.144] | 0.973 [0.947, 0.989] | 0.996 [0.991, 0.999] | 11.3% [1.6%, 22.0%] | 325 [50, 600] | 7% [-122%, 100%] |
| mrs_class_tail_guard2 | 0.232 [0.072, 0.422] | 0.610 [0.175, 1.144] | 0.973 [0.947, 0.989] | 0.996 [0.991, 0.999] | 11.3% [1.6%, 22.0%] | 325 [50, 600] | 7% [-122%, 100%] |

MRS stop reasons: budget x26, guard: utility x10, overshoot x12

## scrub (max_epochs 1: no effective max-step at 1%, decision 0013; diverges at 5% and 10%, issue #24)

| Arm | w1_log1p to retrain | Raw W1 | Forget acc | Retain probe | Cost / retrain | Stop step | Gap closed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) |
| oracle | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) |
| oracle_w1 | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) |
| scrub_r | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) |
| mrs_classdiff_auc | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) |
| mrs_classdiff_tail | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) |
| mrs_class_auc | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) |
| mrs_class_tail | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) |
| mrs_classdiff_auc_guard2 | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) |
| mrs_classdiff_tail_guard2 | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) |
| mrs_class_auc_guard2 | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) |
| mrs_class_tail_guard2 | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) | diverged (12 of 12) |

MRS stop reasons: guard: utility x48

## Pre-registered success criterion (7.5)

Primary MRS variant (0007) under the primary distance (0010).

**mrs_classdiff_auc (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.230, oracle 0.221, mrs_classdiff_auc 0.226 -> gap closed 42% (12 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.215, oracle 0.181, mrs_classdiff_auc 0.186 -> gap closed 87% (12 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_classdiff_auc nan -> gap closed nan% (12 runs; 12 of 12 runs diverged, means over the others), compute within the fixed budget -> does not meet

## Sensitivity (declared in 0012; never changes the verdict)

**mrs_classdiff_auc (w1): NOT MET**

- finetune: w1 fixed 0.607, oracle 0.592, mrs_classdiff_auc 0.601 -> gap closed 39% (12 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1 fixed 0.581, oracle 0.500, mrs_classdiff_auc 0.514 -> gap closed 84% (12 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1 fixed nan, oracle nan, mrs_classdiff_auc nan -> gap closed nan% (12 runs; 12 of 12 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_classdiff_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.230, oracle 0.221, mrs_classdiff_tail 0.227 -> gap closed 32% (12 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.215, oracle 0.181, mrs_classdiff_tail 0.189 -> gap closed 76% (12 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_classdiff_tail nan -> gap closed nan% (12 runs; 12 of 12 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_auc (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.230, oracle 0.221, mrs_class_auc 0.239 -> gap closed -110% (12 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.215, oracle 0.181, mrs_class_auc 0.232 -> gap closed -51% (12 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_class_auc nan -> gap closed nan% (12 runs; 12 of 12 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_tail (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.230, oracle 0.221, mrs_class_tail 0.240 -> gap closed -120% (12 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.215, oracle 0.181, mrs_class_tail 0.232 -> gap closed -51% (12 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_class_tail nan -> gap closed nan% (12 runs; 12 of 12 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_classdiff_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.230, oracle 0.221, mrs_classdiff_auc_guard2 0.226 -> gap closed 40% (12 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.215, oracle 0.181, mrs_classdiff_auc_guard2 0.183 -> gap closed 94% (12 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_classdiff_auc_guard2 nan -> gap closed nan% (12 runs; 12 of 12 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_classdiff_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.230, oracle 0.221, mrs_classdiff_tail_guard2 0.226 -> gap closed 40% (12 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.215, oracle 0.181, mrs_classdiff_tail_guard2 0.183 -> gap closed 94% (12 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_classdiff_tail_guard2 nan -> gap closed nan% (12 runs; 12 of 12 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_auc_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.230, oracle 0.221, mrs_class_auc_guard2 0.240 -> gap closed -113% (12 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.215, oracle 0.181, mrs_class_auc_guard2 0.232 -> gap closed -50% (12 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_class_auc_guard2 nan -> gap closed nan% (12 runs; 12 of 12 runs diverged, means over the others), compute within the fixed budget -> does not meet

**mrs_class_tail_guard2 (w1_log1p): NOT MET**

- finetune: w1_log1p fixed 0.230, oracle 0.221, mrs_class_tail_guard2 0.240 -> gap closed -113% (12 runs), compute ABOVE the fixed budget -> does not meet
- neggrad_plus: w1_log1p fixed 0.215, oracle 0.181, mrs_class_tail_guard2 0.232 -> gap closed -50% (12 runs), compute ABOVE the fixed budget -> does not meet
- scrub: w1_log1p fixed nan, oracle nan, mrs_class_tail_guard2 nan -> gap closed nan% (12 runs; 12 of 12 runs diverged, means over the others), compute within the fixed budget -> does not meet

## Reading (30 Oct, timing laptop)

Nourhane, prepared with Claude Code. These four conditions were not seen at the freeze; this
is the confirmatory verdict of 7.5, and it is **NOT MET** for all three methods. The criterion
is applied as pre-registered; what follows only decomposes why each method fails it.

1. **SCRUB diverged in 12 of 12 runs** (0015) and fails by rule.
2. **Fine-tuning has almost nothing to close.** Its fixed-budget-to-oracle gap is below the
   seed's own noise floor in 7 of 12 runs, as `e2_grid.md` compares since #23 (8 of 12 against
   the cell's mean floor; the difference is atypical 5% seed 1, a gap of 0.0132 against 0.0123
   own and 0.0144 mean). At random 10% all three are below: 0.003-0.005 against floors of
   0.004-0.007. "Gap closed" then measures noise; MRS runs to the cap in 10 of 12 runs, which
   costs compute (16.0% against 6.2%) for no measurable gain.
3. **NegGrad+: MRS recovers 87% of the oracle's improvement, but not within the fixed
   budget's compute.** The transferred budget (300 steps) is far too short at 5% and 10%: the
   oracle checkpoint is at the 2x cap (600) in 7 of 12 runs and within 100 steps of it in 11.
   MRS keeps going in 8 of 12 runs, because the forget set still looks like training data to
   the indicator, and stops on the utility guard in 4. It ends at 0.186 against an oracle of
   0.181 and a fixed budget of 0.215, at 18.9% of a retrain against 8.3%. Any arm that improves
   on a budget that is too short has to spend more, so the compute clause decides this verdict.
   Because the cap binds, these runs cannot show where MRS would stop if allowed further.
4. **H7d is confirmed on unseen data.** On random sets, class-only and class x difficulty
   matching take the same decisions (identical stop steps in all 12 runs). On atypical sets,
   class-only matching stops at the first check on overshoot in **12 of 12** runs, closing
   -65% (NegGrad+) and -187% (fine-tuning), while class x difficulty keeps going and closes 89%
   (NegGrad+). This was predicted in the proposal before any data.
5. **Sensitivity (0012) does not change the verdict.** With the 2-point utility guard,
   NegGrad+ closes 94%, still at more compute than the fixed budget; under raw W1, 84%.

What this means for the report: beyond 1%, the result is shaped less by the indicator than
by how budgets transfer across deletion sizes. A stopping rule cannot meet a "no more compute
than the fixed budget" clause when that budget is too short. Running with a longer cap at 5%
and 10% would test where MRS stops when allowed further, but it would be post hoc and
exploratory, so it needs a decision record.
