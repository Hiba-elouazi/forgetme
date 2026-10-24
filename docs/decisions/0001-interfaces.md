# 0001: Module interfaces

Status: accepted (week 1). Signed off by: Hiba ☐ Nourhane ☐

## Decision

The interfaces of proposal section 8.1 are fixed in code:

- `unlearning/base.py`: `UnlearnRequest`, `UnlearnResult`, `Budget`, `Unlearner`.
  Unlearners never modify the input model, check the monitor every `Budget.check_every`
  optimizer steps, checkpoint at each check, and record every pass in a `CostRecord`.
- `calibrate/controller.py`: `StopMonitor.update(model, step) -> Decision`, where a
  Decision is CONTINUE, STOP, or REWIND to the check with the smallest |g|.
- `calibrate/indicator.py`: `Indicator.gap(model) -> GapResult(g, tau, ref_drift, ...)`.
- `evaluation/suite.py`: `evaluate(...)` for one model, `evaluate_ensembles(...)` for E4.

## Also decided

- Originals and retrained models are built with `models.train.init_and_train`, which
  seeds before constructing the model. Retrained models use `derive_seed(seed, "retrain")`.
- Compute is counted in forward-backward example passes; forward-only passes count 1/3.
- Normalization constants come from H_cal only.

## Consequences

Changing any signature above needs a new decision record signed by both.
