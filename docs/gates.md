# Gates (proposal 10.2): status and evidence

Status on 29 Oct (week 1 started Monday 26 Oct). Each gate lists its criteria verbatim
in short, the evidence, and what is still open. Updated as gates are reached.

| Gate | Due (end of week) | Status |
| --- | --- | --- |
| G0 Compute calibrated | 1 (1 Nov) | **met** |
| G1 Memorization signal | 2 (8 Nov) | **met as restated (0005); failed as written, disclosed** |
| G2 MVP | 4 (22 Nov) | **4 of 5 criteria met**; the protocol freeze waits on Nourhane's re-confirmation (#16) |
| G3 Main grid | 6 (6 Dec) | not yet due; 1 of 3 criteria met |
| G4 Results frozen | 8 (20 Dec) | not yet due |
| M5 Delivered | 10 (3 Jan) | not yet due; one item already met |

## G0: compute calibrated (met)

- Seconds per epoch on both laptops: Hiba 40.9 s, Nourhane 28.3 s per 50,000-example
  epoch (decision 0002; Hiba's first run, 54.6 s, had background load).
- Data sizes by the rule of 6.7: planned sizes kept (G0 decision in every E0 row).
- Splits frozen: `splits/v1.json`, sha256 f238f46e...
- CI green on Linux and Windows.

## G1: memorization signal (met as restated; disclosed)

- **As written** (loss AUC of the original above the retrained model's, non-overlapping
  example-bootstrap 95% intervals, every seed): **failed** on every machine (AUC 0.51-0.54).
  Reported as such.
- **As restated in 0005, post hoc** (paired bootstrap interval of the tail-share difference
  excludes 0 on every seed): **passed** on three machines, each on seeds 0-2: cloud,
  Hiba's laptop (#9), timing laptop (#18: retrain minus original [+0.056, +0.106],
  [+0.042, +0.094], [+0.046, +0.094]).

## G2: MVP (4 of 5 met)

| Criterion | Status | Evidence |
| --- | --- | --- |
| The MVP regenerates from one command | **met** | `python -m forgetme.reporting.build` from the tracked `results/results.parquet` (#13); a fresh clone reproduced every summary and figure byte for byte |
| Newton check passes | **met** | 93.9-97.9% of the distance closed and a 22-34x gradient drop at random 1%, against 0004's 90% and 10x, on every seed |
| Protocol frozen | **pending** | #16: Hiba signed; Nourhane re-confirms with decision 0014 |
| Novelty re-check done | **met** | #8 (Nourhane), merged 29 Oct; repeated 29 Oct (`docs/literature/novelty-check.md`): MRS still novel, claim narrowed (PURGE, MASC and MU-Mis are retrain-free stopping rules tied to their own methods). Open for Hiba before 22 Nov: the Google Scholar "cited by" lists, which could not be fetched automatically |
| Both of you reviewed the MVP against the protocol | **met** | Nourhane's reading of the timing-laptop E1 (#18) and Hiba's approving review of #18 (29 Oct) |

If G2 failed: cut all stretch goals and keep the core. Nothing points that way: the MVP
replicates on three machines with the same ranking of methods
(`results/summary/replication_e1_mvp.md`).

## G3: main grid (week 6)

| Criterion | Status |
| --- | --- |
| E2 complete for fine-tuning, NegGrad+ and SCRUB | not started: after the freeze; about 7.5 h on the timing laptop over two nights (`docs/runbook-e2.md`) |
| E4 ensembles trained | not started: 16 originals and 2 x 16 retrains on the pool, about 3-4 h (`configs/e4_ensembles.yaml`) |
| Indicator implemented and tested against a mock | **met**: `calibrate/indicator.py` with `tests/test_indicator.py`; the controller driven by a scripted mock monitor, rewinds bit-identical (`tests/test_unlearning.py`, `tests/test_calibrate.py`) |

If it fails: drop the 10% atypical cell; cut E4 to 8 models per side.

## G4: results frozen (week 8)

E5 complete (two 1% conditions done; the five E2 cells follow E2); H7a and H7b measured
(Nourhane, from the `*_curves.jsonl` files and the indicator study); final figures; every
failed run documented. If it fails: report MRS as a negative result (the pre-registered
criterion is not met at 1% so far), or switch to fallback (e).

## M5: delivered (week 10)

Report, slides, demo rehearsed twice, reproduction from a fresh clone. The last item is
already met for tables; figures are byte-identical on the same machine only (fonts).
