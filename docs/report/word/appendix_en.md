# Appendix A. Where every number comes from {-}

Every number in this report is read from a summary that the code generates from the stored
results, never typed by hand. The repository is `github.com/Hiba-elouazi/forgetme`.

- **Summaries.** File names in backticks (`e2_grid.md`, `e4_intervals.md`,
  `e5_unseen_conditions.md`, `h7a_calibration.md`, and so on) are the summaries in
  `results/summary/`. Each one is rebuilt, with every figure, from the tracked results store
  `results/results.parquet` by one command, without any model or training:
  `python -m forgetme.reporting.build`. A fresh clone of 93a9a29 on 2 Nov rebuilt all 39
  summaries identically in about 17 s; checked again on e82c8e8 on 3 Nov, every Markdown
  summary identical.
- **Protocol and decisions.** The frozen protocol is `docs/protocol.md` (signed on 28 October,
  frozen on 29 October). Every later change is a numbered decision record in
  `docs/decisions/`, listed in appendix B, with the moment it was made relative to the data.
- **Runs.** Every failed, interrupted or superseded run is listed in `docs/runs-log.md`, with
  where its rows are kept.
- **Environment.** `results/summary/environments.md` lists, for every stored row that records
  it, the operating system, processor, Python and PyTorch versions and thread count. The rows
  of E1, E2 and E3 record the timing laptop (Windows 11, Intel Core family 6 model 142,
  Python 3.12.10, PyTorch 2.14.1 CPU, 4 threads), whose package versions are in
  `results/environment/timing-laptop.txt`; the sources that record no environment (tuning,
  E4, the E5 arms and curves) are listed there by name rather than assigned one.
- **Seeds.** Every run is seeded; the same seed gives bit-identical results on the same
  machine and thread count.

# Appendix B. Decision records {-}

| Record | Subject |
| --- | --- |
| 0001 | Module interfaces |
| 0002 | Compute budget (gate G0) |
| 0003 | The iterative unlearning loop and its budget |
| 0004 | G0 settings, logistic-regression L2 and the Newton acceptance criterion |
| 0005 | Gate G1 fails as written; the signal is in the tail |
| 0006 | Primary metric W1 instead of KS; dev-tuned settings |
| 0007 | MRS indicator: the stratified AUC with class x difficulty matching |
| 0008 | E5 stopping arms and the calibration of the MRS rules |
| 0009 | Recalibration of the drift guard, and how "averaged" is computed |
| 0010 | Primary metric W1 of log(1 + loss), amending 0006 |
| 0011 | E4 budgets transfer as epochs over the retained set |
| 0012 | Sensitivity analyses declared at the freeze |
| 0013 | SCRUB's max pass covers the whole forget set; SCRUB re-tuned on dev |
| 0014 | E3 at random 5% and 10% (Newton removal's cost and closeness against the forget-set size) |
| 0015 | SCRUB's tuned max pass diverges at 5% and 10%; diverged runs are counted, never dropped |
| 0016 | Exploratory, post hoc: NegGrad+ at 5% and 10% with a 4x cap |
| 0017 | H7b is reported descriptively, next to a clock baseline; its E4 half specified before it was measured |
| 0018 | SSD as the stretch method, after gate G3 was met early |
| 0019 | H7a's band: how a condition's method-run bands combine, and a diverged run has none |
| 0020 | The utility guard fires on more than 1 point, as written; float rounding made it fire on exactly 1 |
