"""Editorial fixes to the assembled English report: no PR numbers, section references."""
from __future__ import annotations

import sys
from pathlib import Path

P = Path(sys.argv[1])
s = P.read_text(encoding="utf-8")

READING_MARKS = """How each paper was read is marked, from the novelty check and the full-text reading of 29
October (`docs/literature/novelty-check.md`); quotes are the ones checked against the texts:
- (a) read from its abstract only: MASC, HAMU, CUD and the memorization study;
- (n) MU-Mis's stopping rule as described by a third-party notes page;
- (p) cited from the proposal, not re-read for this section: Hayes et al., Georgiev et al.,
  Carlini et al., Zhao et al.;
- (c) cited from the novelty check, not re-read for this section: Watson et al.

Every other paper was read in full."""

REPS = [
    ("(decisions 0004-0020; 0019 is still proposed, #31)", "(decisions 0004-0020; 0019 is still proposed)", 1),
    ("(0019, proposed, #31, after\n  the laptop re-run);", "(0019, proposed, after the\n  laptop re-run);", 1),
    ("(`e4_ensembles_population.md`, #35).", "(`e4_ensembles_population.md`).", 1),
    ("cloud; #25). A per-example", "cloud). A per-example", 1),
    ("with the indicator's calibration and validity measured (`mrs_validation.md`, pending\n  #33).",
     "with the indicator's calibration and validity measured (section 5.3).", 1),
    ("## What we find so far", "## What we find", 1),
    ("""Section 2 relates MRS to the work above; section 3 describes models, methods, cost
accounting and the controller (`methods.md`); section 4 the evaluation protocol and the
noise floor; section 5 the results (methods vs oracles, membership, cost, MRS); section 6
the limitations (`limitations.md`); section 7 concludes.""",
     """Section 2 relates MRS to the work above; section 3 describes models, methods, cost
accounting and the controller; section 4 the evaluation protocol and the noise floor;
section 5 the results (privacy and utility, cost, MRS validation); section 6 the
limitations; section 7 concludes, with every pre-registered hypothesis and its verdict.
Appendix A lists where every number comes from and how to rebuild it; appendix B lists the
decision records.""", 1),
    ("# 2. Related work\n\n\nEvery other paper was read in full.", "# 2. Related work\n\n" + READING_MARKS, 1),
    ("(`mrs_validation.md`, pending #33)", "(section 5.3)", 1),
    (" (issue #7)", "", 1),
    ("(#24; decision 0015, \"Also found\")", "(decision 0015, \"Also found\")", 1),
    ("over examples (#29). Each method", "over examples. Each method", 1),
    ("on the same cached E4 models (#35), so the two audits", "on the same cached E4 models, so the two audits", 1),
    ("It is descriptive (0017, #30).", "It is descriptive (0017).", 1),
    ("(0017;\n    `e4_ensembles_h7b.md`, #35).", "(0017;\n    `e4_ensembles_h7b.md`).", 1),
    ("on Hiba's laptop\n  (#9, merged 2 Nov), used", "on Hiba's laptop,\n  used", 1),
    ("(0015, #27)", "(0015)", 1),
    ("19-20 min per retrain in E2 (issue #24).", "19-20 min per retrain in E2.", 1),
    ("(Nourhane's reading in\n  `results/summary/mvp.md`)", "(`mvp.md`)", 1),
    ("(issue #7: sampled every 10 ms", "(sampled every 10 ms", 1),
    ("Across machines (`results/summary/replication_e1_mvp.md`), the pass ratios",
     "Across the three machines that ran E1 (`python -m forgetme.reporting.replication`), the pass ratios", 1),
    ("(cloud rows, seeds 0-2, identical across seeds;", "(seeds 0-2, identical across seeds and machines;", 1),
    ("Seconds: 0.08 to 0.66 s per request in the\n  cloud; the report's seconds come from the timing laptop (0002).",
     "Seconds: 0.24 to 0.79 s per request on the timing laptop (0002), against 35-69 s per\n  retrain.", 1),
    ("### E2: pass ratios, predicted before E2 and measured (#28)", "### E2: pass ratios, predicted before E2 and measured", 1),
    ("(issue #24, decision 0015)", "(decision 0015)", 2),
    ("MRS stops at 18.9% [3.7%, 22.0%].", "MRS stops at 19.2% [3.7%, 22.0%] (18.9% before decision 0020).", 1),
    ("against 6.2%; MRS 16.0%.", "against 6.2%; MRS 17.1% (16.0% before 0020).", 1),
    ("is a lower bound on what reaching its best point costs; the exploratory run of 0016\n    measures it with a 4x cap.",
     "is a lower bound on what reaching its best point costs. The exploratory run of 0016\n    raises that bound to 32.8% [31.0%, 34.1%], still at or one check before the 4x cap in\n    12 of 12 runs and 4.8-19.7 floors from retraining, so again a lower bound.", 1),
    ("**Decision 0020** (#47, signed by both)", "**Decision 0020** (signed by both)", 1),
    ("(re-run in the cloud, #49)", "(re-run in the cloud)", 1),
    ("(re-run on the timing\nlaptop, #53)", "(re-run on the timing\nlaptop)", 1),
    ("**Supported by E5's decisions** (confirmatory, on main); the H7a and H7b angles agree\n. The three",
     "**Supported by E5's decisions** (confirmatory); the H7a and H7b angles agree. The three", 1),
    ("- **Supported (on main):**", "- **Supported:**", 1),
    ("- **Pending #31:** the indicator", "- **Met as a point estimate (H7a):** the indicator", 1),
    ("- **Descriptive (H7b, on main):**", "- **Descriptive (H7b):**", 1),
    ("(0017, #30). Next to it", "(0017). Next to it", 1),
    ("per checkpoint, `e4_ensembles_h7b.md`, #35)", "per checkpoint, `e4_ensembles_h7b.md`)", 1),
    ("## Limits of the evaluation (Nourhane)", "## Limits of the evaluation", 1),
    ("separates every method from retraining (#35). TPR", "separates every method from retraining. TPR", 1),
    ("""On main: H7b (#30, decision 0017, signed by both), the same-model population attacks and
H7b's E4 half (#35), and both re-runs of decision 0020 (#49, #53). Where 0020 moved a
number, the post-0020 value comes first and the old one follows in parentheses.""",
     """Where decision 0020 moved a number, the post-0020 value comes first and the old one
follows in parentheses.""", 1),
    ("is calibrated enough to stop well on its own is pending #31.",
     "is calibrated enough to stop well on its own is answered only as a point estimate (H7a,\nsection 5.3).", 1),
    ("Hayes et al. found the opposite at larger scale;",
     "Hayes et al. found population attacks reporting less at larger scale;", 1),
    ("(0016, #42; exploratory, decided after seeing\n    #28's results,", "(0016; exploratory, decided after seeing\n    E2's results,", 1),
    ("a one-shot method (#48)", "a one-shot method", 1),
    (" [H7a, #31; H7b, #30]", "", 2),
    ("(confirmatory, on main); the H7a and H7b angles agree.", "(confirmatory); the H7a and H7b angles agree.", 1),
    ("- **Met as a point estimate only (H7a, on main):**", "- **Met as a point estimate only (H7a):**", 1),
    ("# 7. Conclusion\n\n\n## What we set out to do", "# 7. Conclusion\n\nWhere decision 0020 moved a number, the post-0020 value comes first and the old one\nfollows in parentheses.\n\n## What we set out to do", 1),
    ("a study of how memorization shapes unlearning (2026)", "a study of how memorization shapes unlearning (Lee et al. 2026)", 1),
]
for a, b, n in REPS:
    c = s.count(a)
    if c == 0:  # the draft itself was fixed since this replacement was written
        print("no-op:", a[:70].replace("\n", " "))
        continue
    assert c == n, (c, a[:80])
    s = s.replace(a, b)

SECTIONS = {"`introduction.md`": "section 1", "`related_work.md`": "section 2",
            "`methods.md`": "section 3", "`evaluation.md`": "section 4",
            "`privacy.md`": "section 5.1", "`cost.md`": "section 5.2",
            "`mrs_validation.md`": "section 5.3", "`limitations.md`": "section 6",
            "`conclusion.md`": "section 7"}
for a, b in SECTIONS.items():
    s = s.replace(a, b)
P.write_text(s, encoding="utf-8")
