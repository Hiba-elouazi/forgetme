## What changed

## Why

## Tests added or updated

## Evidence
<!-- One number or one plot that shows it works, e.g. a metric from the smoke run. -->

## Checklist
- [ ] `ruff check src tests` and `pytest` pass locally
- [ ] No module under `models/`, `unlearning/` or `calibrate/` touches H_eval or the test set
- [ ] Interface or protocol change? Then a decision record is added in `docs/decisions/`
- [ ] Reviewed by the other owner (Hiba ↔ Nourhane)
