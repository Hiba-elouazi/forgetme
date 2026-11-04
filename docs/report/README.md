# Report drafts

Owners follow proposal 9.5: Hiba writes methods, cost and the MRS controller; Nourhane
the evaluation protocol, privacy results and MRS validation; both write the
introduction, contribution framing, limitations and conclusion. Limitations were drafted
first, as the risk table asks.

| File | Section | Owner | State |
| --- | --- | --- | --- |
| `abstract.md` | Abstract | both | first draft (Nourhane side), after the 0020 re-runs |
| `introduction.md` | Introduction and contribution framing | both | first draft (Hiba side) |
| `limitations.md` | Limitations | both | first draft (Hiba side) |
| `methods.md` | Models, unlearning methods, cost accounting, MRS controller, E5 arms | Hiba | first draft |
| `cost.md` | Cost results (RQ5): E1 and E3 at 1%; E2 expectations from the frozen budgets | Hiba | first draft, before E2 |
| `evaluation.md` | Evaluation protocol: oracles, noise floor, metrics, attacks, ensemble tests | Nourhane | first draft |
| `privacy.md` | Privacy and utility results: RQ1-RQ4, RQ6 (E1, E2, E4) | Nourhane | first draft, after E2 and E4 (#28, #29 and #35 merged) |
| `mrs_validation.md` | MRS validation: H7a-H7d and the pre-registered criterion (7.5) | Nourhane | first draft, after E2 and the 0020 re-runs (#28, #30, #31, #49, #53) |
| `related_work.md` | Related work (section 2), from the novelty check | both | first draft (Nourhane side) |
| `conclusion.md` | Conclusion and future work | both | first draft (Nourhane side) |

## Claims checklist (proposal 12.2): check before any section is final

- [x] Every pre-registered hypothesis marked supported, not supported or inconclusive
      (`conclusion.md`, one table: RQ1-RQ7, H3, H7a-H7d).
- [x] Every similarity number shown against the retrain-vs-retrain noise floor (E2 and
      0016 in floors, E4 against the retrain-vs-retrain reference, H7a in band widths).
- [x] Membership results from population attacks AND per-example ensemble tests, with
      utility next to them (`privacy.md`: both on the same E4 models since #35).
- [x] Intervals over seeds and every individual point; failed runs disclosed. Intervals
      and per-seed points are in every summary; failed, interrupted and superseded runs are
      in `docs/runs-log.md` (#44).
- [x] Costs in gradient evaluations (passes) and seconds, hardware stated, no
      extrapolation to large models. Passes and seconds are in `cost.md`; the machine of
      every row that records one is in `results/summary/environments.md` (#54).
- [x] The logistic-regression check shows the pipeline recognises near-exact unlearning.
- [x] The contribution claim scoped to what was tested, positioned against SCRUB+R, RUM,
      Hayes et al., Yang & Yeung, Reference-Guided MU and MU-Mis; negative results kept.
- [x] Limitations: small models and data, CPU scale, empirical not formal evidence, no
      legal-compliance claim, why parameter distance is excluded as evidence.
- [x] A fresh clone reproduces every figure from cached results with one command
      (`python -m forgetme.reporting.build`, from the tracked `results/results.parquet`):
      tables are identical on any machine; figures are byte-identical on the same machine
      only, since fonts differ across systems. The environment of every row that records
      one (OS, processor, Python, torch, threads) is in `results/summary/environments.md`,
      and the timing laptop's package versions in `results/environment/timing-laptop.txt`.
      Only runner, timing and rescore rows record one, a small share of the store (the
      summary gives the count); arms, curves, E4's per-example rows and dev rows carry none.
- [x] No "guaranteed", "certified" or "compliant" about a neural network. Enforced on
      the report drafts, summaries, protocol and README by `tests/test_report_language.py`
      (a sentence passes only if it negates the word or is about the convex track); every
      section is now drafted and passes.

## Assembly order (for the final report)

The sections are drafted in separate files and assembled in this order once every draft
is merged. Each file keeps its own owner line. A first assembled version (English and
French Word files) was built on 2 Nov and rebuilt the same day once #33, #34 and #38 had
merged. Methods come before the evaluation protocol
because the protocol refers to the methods' runs and to the E5 arms.

- Abstract (`abstract.md`), unnumbered
1. Introduction and contribution (`introduction.md`)
2. Related work (`related_work.md`, #38)
3. Methods: models, unlearning methods, cost accounting, MRS controller, E5 arms
   (`methods.md`)
4. Evaluation protocol (`evaluation.md`, #34)
5. Results
   1. Privacy and utility: RQ1-RQ4, RQ6 (`privacy.md`, #34)
   2. Cost: RQ5 (`cost.md`)
   3. MRS validation: H7a-H7d and the pre-registered criterion (`mrs_validation.md`, #33)
6. Limitations (`limitations.md`)
7. Conclusion and future work (`conclusion.md`, #38)
- References: every cited work, with three entries whose details are still to confirm
- Appendix A, where every number comes from: the summaries in `results/summary/`, the
  protocol and decision records, the runs log (`docs/runs-log.md`, #44), where every
  result ran (`results/summary/environments.md`, #54), and how to rebuild every table
  and figure (`python -m forgetme.reporting.build`)
- Appendix B, the decision records (`docs/decisions/`), one line each
