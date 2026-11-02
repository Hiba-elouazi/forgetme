# Abstract (first draft, Nourhane; both own it, proposal 9.5)

Draft of 2 Nov, after the 0020 re-runs (#49, #53). Every number is the one its summary on
main gives, or is marked [pending #n] for an open PR.

Approximate unlearning methods are iterative, and when to stop them is usually tuned
against a retrained model, the very oracle they are meant to avoid. We study this on a
testbed small enough to retrain for every condition. It uses Fashion-MNIST, a
421,642-parameter CNN and an L2 logistic regression, all on CPUs (two laptops and a
cloud container). Every
similarity number is reported against the distance between two retrained models (the
noise floor), and the protocol, hypotheses and success criterion were frozen before the
confirmatory runs.

**Methods against retraining.** At a random 1% deletion, NegGrad+ ends 1.6 noise floors
from retraining on the forget set's loss distribution (0.8-2.2 across seeds). On
16-model ensembles, a per-example likelihood-ratio test still separates it from
retraining (+0.046 [+0.024, +0.071]), and so does a population loss attack on the same
models (+0.021 [+0.013, +0.029] AUC); no method reaches retraining by either. At 5% and
10%, with budgets tuned at 1%, the methods stay 14-29 floors away on average, against
16-32 for the untouched model, and SCRUB as tuned diverges in 12 of 12 runs. On
atypical deletions the untouched model is four to five times farther from retraining
than on random ones of the same size in absolute distance (1.3-3.3 times in noise
floors), and every method leaves more behind.

**A retrain-free stopping rule.** Matched-reference stopping (MRS) compares the forget
set's losses with never-seen examples of the same class and difficulty. Its
pre-registered criterion is **not met**, at 1%, on all six conditions, or on the four not
seen at the freeze. There, NegGrad+'s MRS recovers 89% of the oracle's improvement, but
at 19.2% of a retrain against 8.3% for the transferred budget. The indicator puts 18 of
18 untouched models on the member side, and 34 of 36 retrained draws inside its band
under a rule set after seeing the data (28 of 36 otherwise) [pending #31]. Matching on
difficulty was necessary: without it, MRS stops every unseen atypical run at its first
check.

**A positive control.** For logistic regression, one Newton step closes 89-96% of the
distance to the exact retrained optimum on average (83.5% on the worst seed), at
2.2-12.5% of a retrain per request once the Hessian, which costs about one retrain, is
precomputed.

No result is a formal guarantee of forgetting for a neural network.
