# Gates (proposal 10.2): status and evidence

Status on 31 Oct (week 1 started Monday 26 Oct). Each gate lists its criteria verbatim
in short, the evidence, and what is still open. Updated as gates are reached.

| Gate | Due (end of week) | Status |
| --- | --- | --- |
| G0 Compute calibrated | 1 (1 Nov) | **met** |
| G1 Memorization signal | 2 (8 Nov) | **met as restated (0005); failed as written, disclosed** |
| G2 MVP | 4 (22 Nov) | **met** (29 Oct): all 5 criteria, the protocol frozen with #16 |
| G3 Main grid | 6 (6 Dec) | **met** (31 Oct): all 3 criteria, E2 merged with #28 |
| G4 Results frozen | 8 (20 Dec) | not yet due; E5 complete, H7a and H7b in review (#30, #31, #35) |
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

## G2: MVP (met)

| Criterion | Status | Evidence |
| --- | --- | --- |
| The MVP regenerates from one command | **met** | `python -m forgetme.reporting.build` from the tracked `results/results.parquet` (#13); a fresh clone reproduced every summary and figure byte for byte |
| Newton check passes | **met** | 93.9-97.9% of the distance closed and a 22-34x gradient drop at random 1%, against 0004's 90% and 10x, on every seed |
| Protocol frozen | **met** | frozen 29 Oct (#16): both signed, Nourhane re-confirmed after decision 0014 |
| Novelty re-check done | **met** | #8's text (Nourhane), merged via #16; repeated 29 Oct (`docs/literature/novelty-check.md`): MRS still novel, claim narrowed (PURGE, MASC and MU-Mis are retrain-free stopping rules tied to their own methods). Open for Hiba before 22 Nov: the Google Scholar "cited by" lists, which could not be fetched automatically |
| Both of you reviewed the MVP against the protocol | **met** | Nourhane's reading of the timing-laptop E1 (#18) and Hiba's approving review of #18 (29 Oct) |

If G2 failed: cut all stretch goals and keep the core. Nothing points that way: the MVP
replicates on three machines with the same ranking of methods
(`results/summary/replication_e1_mvp.md`).

## G3: main grid (week 6)

| Criterion | Status |
| --- | --- |
| E2 complete for fine-tuning, NegGrad+ and SCRUB | **met** (30 Oct, #28): the five E2 cells x 3 seeds on the timing laptop, with their E5 arms; SCRUB diverged in 12 of 12 runs at 5% and 10%, counted, not dropped (0015) |
| E4 ensembles trained | **met** (#25): 16 originals and 2 x 16 retrains on the pool, every method on every original, in the cloud; paired intervals in #29 |
| Indicator implemented and tested against a mock | **met**: `calibrate/indicator.py` with `tests/test_indicator.py`; the controller driven by a scripted mock monitor, rewinds bit-identical (`tests/test_unlearning.py`, `tests/test_calibrate.py`) |

If it fails: drop the 10% atypical cell; cut E4 to 8 models per side. Not needed: every cell
and the full E4 ran.

## G4: results frozen (week 8)

E5 complete (two 1% conditions done; the five E2 cells follow E2); H7a and H7b measured
(Nourhane, from the `*_curves.jsonl` files and the indicator study); final figures; every
failed run documented. If it fails: report MRS as a negative result (the pre-registered
criterion is not met at 1% so far), or switch to fallback (e).

| Criterion | Status (31 Oct) |
| --- | --- |
| E5 complete | **met** (#28): E5 at 1% and the arms of the five E2 cells. Criterion 7.5 is **NOT MET** on all six conditions and on the four unseen ones, reported as the pre-registered negative result |
| H7a measured | in review (#31): re-run on the timing laptop under the frozen band (signed verdicts, power on subsets) |
| H7b measured | in review: E2/E5 half descriptive, next to a step-counter baseline (#30, decision 0017, Hiba to sign); E4 half specified in 0017, to run on the cached E4 checkpoints (#35) |
| Final figures | open |
| Every failed run documented | **met** so far: SCRUB's divergence at 5% and 10% (#24, 0015), the stopped E1 run resumed from cache (#18) |

Exploratory, outside the verdict: NegGrad+ with a 4x cap at 5% and 10% (0016, #32).

## M5: delivered (week 10)

Report, slides, demo rehearsed twice, reproduction from a fresh clone. The last item is
already met for tables; figures are byte-identical on the same machine only (fonts).
