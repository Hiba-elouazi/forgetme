# 0002: Compute budget (gate G0)

Status: open until both laptops are measured.

Paste the line printed by `python -m forgetme.timing --epochs 2 --threads <n>`:

| Laptop | CPU | Threads | Seconds per 50k epoch | Projected CPU-hours | G0 decision |
| --- | --- | --- | --- | --- | --- |
| Hiba | | | | | |
| Nourhane | | | | | |

## Rule (proposal section 6.7)

- At most 60 s per epoch: keep D_train 50,000 and pool 20,000.
- Above 60 s: cut D_train to 30,000 and the pool to 12,000 (new splits version v2).
- Above 120 s: also cut E4 to 8 models per side and drop the 10% atypical cell.

## Fixed at G0

- Epoch count for every original and retrained model: ____ (training accuracy ≥ 99.5%)
- Thread count for experiments: ____
- Laptop used for all timing numbers in the report: ____
