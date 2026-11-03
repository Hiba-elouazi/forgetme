# Report drafts

Owners follow proposal 9.5: Hiba writes methods, cost and the MRS controller; Nourhane
the evaluation protocol, privacy results and MRS validation; both write the
introduction, contribution framing, limitations and conclusion. Limitations were drafted
first, as the risk table asks.

| File | Section | Owner | State |
| --- | --- | --- | --- |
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

- [ ] Every pre-registered hypothesis marked supported, not supported or inconclusive.
- [ ] Every similarity number shown against the retrain-vs-retrain noise floor.
- [ ] Membership results from population attacks AND per-example ensemble tests, with
      utility next to them.
- [ ] Intervals over seeds and every individual point; failed runs disclosed.
- [ ] Costs in gradient evaluations (passes) and seconds, hardware stated, no
      extrapolation to large models.
- [ ] The logistic-regression check shows the pipeline recognises near-exact unlearning.
- [ ] The contribution claim scoped to what was tested, positioned against SCRUB+R, RUM,
      Hayes et al., Yang & Yeung, Reference-Guided MU and MU-Mis; negative results kept.
- [ ] Limitations: small models and data, CPU scale, empirical not formal evidence, no
      legal-compliance claim, why parameter distance is excluded as evidence.
- [x] A fresh clone reproduces every figure from cached results with one command
      (`python -m forgetme.reporting.build`, from the tracked `results/results.parquet`):
      tables are identical on any machine; figures are byte-identical on the same machine
      only, since fonts differ across systems. The environment of every row that records
      one (OS, processor, Python, torch, threads) is in `results/summary/environments.md`,
      and the timing laptop's package versions in `results/environment/timing-laptop.txt`.
      Only runner, timing and rescore rows record one, a small share of the store (the
      summary gives the count); arms, curves, E4's per-example rows and dev rows carry none.
- [ ] No "guaranteed", "certified" or "compliant" about a neural network. Enforced on
      the report drafts, summaries, protocol and README by `tests/test_report_language.py`
      (a sentence passes only if it negates the word or is about the convex track); tick
      once the final sections exist.
