# Gates (proposal 10.2): status and evidence

Status on 2 Nov (week 1 started Monday 26 Oct). Each gate lists its criteria verbatim
in short, the evidence, and what is still open. Updated as gates are reached.

| Gate | Due (end of week) | Status |
| --- | --- | --- |
| G0 Compute calibrated | 1 (1 Nov) | **met** |
| G1 Memorization signal | 2 (8 Nov) | **met as restated (0005); failed as written, disclosed** |
| G2 MVP | 4 (22 Nov) | **met** (29 Oct): all 5 criteria, the protocol frozen with #16 |
| G3 Main grid | 6 (6 Dec) | **met** (30 Oct, recorded 31 Oct): all 3 criteria, E2 merged with #28 |
| G4 Results frozen | 8 (20 Dec) | **met** (4 Nov, with #44): E5 complete, every failed run documented (#44), H7a merged (#31, 0019 signed by both), H7b merged (E2/E5 half #30, E4 half #35), final figures merged (#43, #31, #57); 0016 merged as exploratory (#42) |
| M5 Delivered | 10 (3 Jan) | not yet due; reproduction met, report and slides drafted, demo rehearsals to do |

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
| The MVP regenerates from one command | **met** | `python -m forgetme.reporting.build` from the tracked `results/results.parquet` (#13); a fresh clone of 93a9a29 on 2 Nov rebuilt all 39 summaries byte-identical in 17 s, and the MVP figures too; only `e2_curves.png` and `e5_curves_1pct.png` differ (fonts) |
| Newton check passes | **met** | 93.9-97.9% of the distance closed and a 22-34x gradient drop at random 1%, against 0004's 90% and 10x, on every seed |
| Protocol frozen | **met** | frozen 29 Oct (#16): both signed, Nourhane re-confirmed after decision 0014 |
| Novelty re-check done | **met** | #8's text (Nourhane), merged via #16; repeated 29 Oct (`docs/literature/novelty-check.md`): MRS still novel, claim narrowed (PURGE, MASC and MU-Mis are retrain-free stopping rules tied to their own methods). The "cited by" screen and the full-text reading followed on 29 Oct (same file) |
| Both of you reviewed the MVP against the protocol | **met** | Nourhane's reading of the timing-laptop E1 (#18) and Hiba's approving review of #18 (29 Oct) |

If G2 failed: cut all stretch goals and keep the core. Nothing points that way: by mean
raw W1, the MVP gives the same ranking of methods on three machines
(`python -m forgetme.reporting.replication`; Hiba's laptop is in `results/replications/hiba-laptop/` (#9, merged 2 Nov), with SCRUB
v1 at 550 steps, which the tool flags rather than compares).

## G3: main grid (week 6)

| Criterion | Status |
| --- | --- |
| E2 complete for fine-tuning, NegGrad+ and SCRUB | **met** (30 Oct, #28): the five E2 cells x 3 seeds on the timing laptop, with their E5 arms; SCRUB diverged in 12 of 12 runs at 5% and 10%, counted, not dropped (0015) |
| E4 ensembles trained | **met** (#25): 16 originals and 2 x 16 retrains on the pool, every method on every original, in the cloud; paired intervals in #29 |
| Indicator implemented and tested against a mock | **met**: `calibrate/indicator.py` with `tests/test_indicator.py`; the controller driven by a scripted mock monitor, rewinds bit-identical (`tests/test_unlearning.py`, `tests/test_calibrate.py`) |

If it fails: drop the 10% atypical cell; cut E4 to 8 models per side. Not needed: every cell
and the full E4 ran.

## G4: results frozen (week 8)

E5 complete (all six conditions done: 1% on 27 Oct, the five E2 cells with #28); H7a and
H7b measured (Nourhane, from the `*_curves.jsonl` files and the indicator study); final
figures; every failed run documented. If it fails: report MRS as a negative result (the
pre-registered criterion is NOT MET on all six conditions and on the four unseen ones), or
switch to fallback (e).

| Criterion | Status (2 Nov) |
| --- | --- |
| E5 complete | **met** (1%: 27 Oct; E2 cells: #28). Criterion 7.5 is **NOT MET** on all six conditions and on the four unseen ones, in both versions of decision 0020 (the utility guard corrected to "more than 1 point", #47; E5 at 1% re-run with #49 and E2's arms with #53; `arms_replay.md` lists none), reported as the pre-registered negative result |
| H7a measured | **measured** (#31, merged 2 Nov; 0019 signed by both): met as a point estimate, not with confidence (34 of 36; 28 of 36 with the diverged bands), re-run on the timing laptop under the frozen band, with power on subsets |
| H7b measured | E2/E5 half **measured** (#30, merged 2 Nov): descriptive, next to a step-counter baseline (decision 0017, signed by both). E4 half specified in 0017 and run by Hiba on the cached E4 checkpoints; results merged 2 Nov (#35) |
| Final figures | **met**: E2 floors and E4 intervals merged (#43), H7a with #31, 0016 with #57 (3 Nov) |
| Every failed run documented | **met** (#44, merged 4 Nov): `docs/runs-log.md` lists every failed (SCRUB 12/12 at 5-10%, #24, 0015), interrupted (E1, #18) and superseded run, with where its rows are |

Exploratory, outside the verdict: NegGrad+ with a 4x cap at 5% and 10% (0016, decided in
#32; run on the timing laptop on 1 Nov, results merged 2 Nov, #42).

**Stretch after G3 met early.** The proposal (section 5) allows SSD "only if gate G3 in week
6 is met early". G3 was met in week 1, so SSD is added as the stretch method (decision 0018,
signed by both and merged with #41 on 1 Nov), outside E5, MRS and criterion 7.5: dev tuning
selected alpha 2, lam 1. Its E2 runs (timing laptop, 1 Nov) are merged (#48, 2 Nov).

## M5: delivered (week 10)

Report, slides, demo rehearsed twice, reproduction from a fresh clone. The last item is
already met: a fresh clone of 93a9a29 on 2 Nov rebuilt all 39 summaries byte-identical in
17 s (Linux, Python 3.13, torch 2.14.1); the MVP figures too, and only `e2_curves.png` and
`e5_curves_1pct.png` differ (fonts). Checked again on e82c8e8 (3 Nov, after #57; later
merges change documents only) in a cloud container (Linux, Python 3.13.17, torch 2.14.1,
numpy 2.5.4, pandas 3.1.0, matplotlib 3.11.2): every Markdown summary byte-identical, the
CSVs unchanged, and of the PNGs only `e2_curves.png`, `e5_curves_1pct.png` and `fig_e2_floors.png` differ
(fonts).

The report and the slides are drafted: the report sections are all on main
(`docs/report/`, assembly order in its README), and the deck is a Claude Slides artifact
that Hiba reviewed on 4 Nov. Left: the two offline demo rehearsals (`docs/demo.md`).
