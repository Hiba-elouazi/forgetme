# 0003: The iterative unlearning loop and its budget

Status: accepted (24 Oct). Signed off by: Hiba ☑ Nourhane ☑ (both asked for the
recommended option; recorded at Hiba's request)

## Decision

- Every iterative unlearner (fine-tuning, NegGrad+, later SCRUB) runs through
  `unlearning/iterative.py`; a method only defines one optimizer step.
- **Budget unit:** one step = one retained mini-batch (plus one forget batch for
  NegGrad+). Configs give `steps` or `epochs`; `epochs` means passes over the
  retained set, `ceil(n_retain / batch_size)` steps each.
- **Checks and checkpoints:** a check after every `check_every` steps and after the
  last step. Checkpoint i holds the model after `(i + 1) * check_every` steps and the
  passes spent so far, so E5 arms are replayed from one run and charged up to their stop.
- **REWIND** restores `checkpoints[rewind_to]`, i.e. `rewind_to` is a check index.
- **Interface extension:** a `StopMonitor` may expose `check_cost`, the number of
  examples it scores per check. The loop charges them as forward passes (1/3 each), so
  MRS is not cheaper than it really is. Monitors without it are charged nothing.
- `stopped_by` is `"guard"` when the decision's reason starts with `"guard"`, else
  `"monitor"`; `"budget"` when the cap is reached.
- Logistic-regression originals and retrains are fit to the exact optimum (gradient
  norm < 1e-8) by `models.train.init_and_train`; seeds do not affect them.

## Consequences

The MRS indicator (N8) should set `check_cost = n_forget + n_reference`, and the
controller (H6) should pass it through.
