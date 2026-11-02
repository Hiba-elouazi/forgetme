# Provenance: E1 on Hiba's laptop (replication, 27 Oct 2026)

What this folder is: the MVP (E1, random 1%, seeds 0-2) re-run on a second machine, kept to
check that the MVP's result does not depend on one machine (gates G1 and G2). It is a
replication, **not a result under the frozen protocol**, and is not in `results.parquet`.

| | |
| --- | --- |
| Machine | Hiba's laptop: Linux 6.8.0-138-generic, x86_64, 2 threads; Python 3.10.12, torch 2.14.1+cpu |
| Run | 27 Oct 2026, `python -m forgetme.runner configs/e1_mvp.yaml` |
| Code | git commit `5ec1fa7bad0c` **with uncommitted local changes** (`-dirty` in every row); config hash `53b169cf082db3ff`; rows predate the `code_version` and `eval_version` fields |
| Rows | `e1_mvp.jsonl`: 18 rows (original, retrain, noise-floor retrain, fine-tune, NegGrad+, SCRUB x 3 seeds) |
| Summaries | `mvp.md`, `mvp_forgetting.png`, `mvp_cost.png`, `gate_g1.csv`, as produced on the laptop that day |

Rules of that day, kept as they were (like the HISTORICAL sources in `reporting/build.py`):

- **SCRUB is v1 at 550 steps**, before decision 0013 fixed the max pass and moved the budget
  to 774; the replication tool flags this method rather than comparing it.
- `mvp.md` names raw W1 as the primary metric (0006), as before decision 0010.
- Fine-tune (450 steps) and NegGrad+ (300 steps) have the settings still in force.

How it is used: `python -m forgetme.reporting.replication cloud=... hiba-laptop=... timing-laptop=...`
compares each machine against its own noise floor (W1 0.045 here), never paired by seed.
Result (#9): the ranking NegGrad+ < SCRUB < fine-tuning is the same on all three machines;
G1 fails as written and passes as restated (0005) on every seed of this laptop.

Because the run was made from a modified working tree, the exact code cannot be recovered
from the commit alone; the rows and summaries are kept as a record of that run, and no
number in the report depends on them alone.
