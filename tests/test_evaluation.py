import math

import numpy as np

from forgetme.evaluation import mia
from forgetme.evaluation.cost import CostRecord, measure, peak_rss_mb


def test_peak_memory_is_measured_on_every_platform():
    """Also runs on the Windows CI job, where the Unix-only `resource` module is missing."""
    mb = peak_rss_mb()
    assert math.isfinite(mb) and mb > 1.0
    cost = CostRecord()
    with measure(cost):
        sum(range(1000))
    assert cost.peak_rss_mb >= mb and cost.seconds >= 0.0


def test_auc_extremes_and_ties(rng):
    assert mia.auc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert mia.auc(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == 0.0
    assert mia.auc(np.ones(5), np.ones(7)) == 0.5


def test_auc_matches_pairwise_definition(rng):
    m, n = rng.normal(0.3, 1, 200), rng.normal(0, 1, 300)
    pairwise = (m[:, None] > n[None, :]).mean() + 0.5 * (m[:, None] == n[None, :]).mean()
    assert abs(mia.auc(m, n) - pairwise) < 1e-12


def test_identical_distributions_give_auc_near_half(rng):
    a, lo, hi = mia.bootstrap_auc(rng.normal(size=500), rng.normal(size=5000), n_boot=200)
    assert lo < 0.5 < hi and abs(a - 0.5) < 0.05


def test_tpr_at_fpr(rng):
    non = rng.normal(size=5000)
    assert mia.tpr_at_fpr(non + 10, non) == 1.0
    assert abs(mia.tpr_at_fpr(rng.normal(size=5000), non) - 0.01) < 0.01


def test_tail_share_and_paired_bootstrap(rng):
    from forgetme.reporting.gate_g1 import bootstrap, tail_share

    ref = rng.normal(size=5000)
    assert abs(tail_share(rng.normal(size=5000), ref) - 0.1) < 0.02
    assert tail_share(ref - 10, ref) == 0.0
    a = rng.normal(size=300)
    lo, hi = bootstrap(lambda f, r: float(f[0].mean() - f[1].mean()), [a, a], [ref], n_boot=200)
    assert lo == hi == 0.0  # paired: the same indices for both arrays


def test_ks_distance(rng):
    from forgetme.evaluation.similarity import ks_distance

    a, b = rng.normal(size=300), rng.normal(0.5, 1, size=200)
    grid = np.concatenate([a, b])
    brute = max(abs((a <= x).mean() - (b <= x).mean()) for x in grid)
    assert abs(ks_distance(a, b) - brute) < 1e-12
    assert ks_distance(a, a) == 0.0
    assert ks_distance(np.zeros(5), np.ones(7)) == 1.0


def test_wasserstein1(rng):
    from forgetme.evaluation.similarity import wasserstein1

    a, b = rng.exponential(size=400), rng.exponential(2.0, size=400)
    assert abs(wasserstein1(a, b) - np.abs(np.sort(a) - np.sort(b)).mean()) < 1e-9  # equal n
    assert wasserstein1(a, a) == 0.0
    assert abs(wasserstein1(np.zeros(3), np.full(5, 2.0)) - 2.0) < 1e-12  # unequal n
    assert abs(wasserstein1(a, a + 0.5) - 0.5) < 1e-9  # a shift moves mass by exactly 0.5
