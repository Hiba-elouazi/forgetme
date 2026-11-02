"""H7a (calibration): the indicator on cached original and retrained models, no training."""

import pytest

from forgetme.config import from_dict
from forgetme.runner import run as run_runner

METHODS = ("finetune", "neggrad_plus", "scrub")


def _cfg(tmp_path, experiment="h7a_test", forget_type="random"):
    return from_dict({
        "experiment": experiment, "dataset": "synthetic",
        "synthetic": {"n_train": 600, "n_test": 200, "seed": 3}, "splits": None,
        "model": {"epochs": 2, "batch_size": 64},
        "forget": {"type": forget_type, "fraction": 0.05},
        "methods": [{"name": "original"}, {"name": "retrain"},
                    {"name": "retrain_noise_floor", "seeds": [0]}],
        "seeds": [0, 1], "threads": 1,
        "results_dir": str(tmp_path / "results"), "artifacts_dir": str(tmp_path / "artifacts")})


def _curves(experiment, eps=(0.020, 0.021, 0.022), seeds=(0, 1)):
    """E5 curve rows as the store holds them: one band per (seed, method, variant)."""
    from forgetme.stopping import VARIANTS

    return [{"experiment": experiment, "seed": s, "method": m,
             **{v: {"epsilon": e, "g": [], "tau": [], "delta_m": 0.05} for v, _, _ in VARIANTS}}
            for s in seeds for m, e in zip(METHODS, eps, strict=True)]


def test_h7a_scores_every_cached_model_with_the_e5_band(tmp_path):
    from forgetme.calibrate.h7a import ROLES, measure
    from forgetme.stopping import VARIANTS

    cfg = _cfg(tmp_path)
    run_runner(cfg)  # caches the original, the retrained model and the noise floor per seed
    rows, power, missing = measure(cfg, _curves("h7a_test"), n_perm=50, sizes=(10,), n_sub=2)
    assert not missing
    assert len(rows) == len(cfg.seeds) * len(ROLES) * len(VARIANTS)
    for r in rows:
        assert r["epsilon"] == {"finetune": 0.020, "neggrad_plus": 0.021, "scrub": 0.022}
        assert r["band_source"] == "h7a_test"
    assert {r["role"] for r in rows} == {"original", "retrain-oracle", "retrain-noise-floor"}
    assert len(power) == len(cfg.seeds) * len(ROLES) * len(VARIANTS) * 1 * 2
    assert all(p["n"] == 10 and p["epsilon"] >= p["tau"] > 0 for p in power)


def test_verdicts_use_the_sign_of_the_gap():
    from forgetme.calibrate.h7a import verdict

    eps = {"finetune": 0.020, "neggrad_plus": 0.021, "scrub": 0.022}
    assert verdict(0.010, eps) == "accepted"
    assert verdict(0.050, eps) == "rejected"  # still looks like training data
    assert verdict(-0.050, eps) == "overshoot"  # MRS would rewind, not reject
    assert verdict(0.0205, eps) == "mixed"  # accepted under one method's band only


def test_a_condition_without_e5_bands_is_listed_not_guessed(tmp_path):
    from forgetme.calibrate.h7a import measure

    cfg = _cfg(tmp_path)
    run_runner(cfg)
    rows, power, missing = measure(cfg, _curves("another_condition"), n_perm=10, n_sub=1)
    assert rows == [] and power == []
    assert missing == ["h7a_test: E5 bands (no h7a_test_curves rows)"]


def test_h7a_never_trains_and_lists_what_is_missing(tmp_path):
    from forgetme.calibrate.h7a import measure

    rows, _, missing = measure(_cfg(tmp_path, "never_run"), _curves("never_run"), n_perm=10)
    assert rows == [] and len(missing) == 2 * 3  # seeds x roles
    assert not (tmp_path / "artifacts" / "models").exists()


def test_h7a_never_trains_difficulty_scores_for_an_atypical_condition(tmp_path):
    """make_forget_ids would train two half-models per seed for missing scores (#31)."""
    from forgetme.calibrate.h7a import measure

    cfg = _cfg(tmp_path, "atypical_never_run", forget_type="atypical")
    rows, _, missing = measure(cfg, _curves("atypical_never_run"), n_perm=10)
    assert rows == [] and missing == [f"atypical_never_run seed {s}: difficulty scores"
                                      for s in (0, 1)]
    assert not (tmp_path / "artifacts").exists()


def _rows():
    eps = {m: 0.02 for m in METHODS}
    gaps = {"original": 0.08, "retrain-oracle": 0.0}
    return [{"experiment": "e2_random_05", "n_forget": 2500, "seed": s, "role": role,
             "variant": "mrs_classdiff_auc", "g": g, "epsilon": eps, "band_source": "e2_random_05"}
            for s in (0, 1, 2)
            for role, g in (*gaps.items(),
                            ("retrain-noise-floor", 0.03 if s == 2 else 0.01))] + [
            {"experiment": "e2_atypical_05", "n_forget": 2500, "seed": 0, "role": "original",
             "variant": "mrs_classdiff_auc", "g": -0.3, "epsilon": eps,
             "band_source": "e2_atypical_05"}]


def test_report_counts_rejection_and_overshoot_separately_and_lists_misses():
    from forgetme.calibrate.h7a import report

    md = report(_rows(), [])
    assert "| e2_random_05 | 2500 | 5 of 6 (83%) | 3 of 3 (100%) | 0 of 3 |" in md
    assert "| e2_atypical_05 | 2500 | – | 0 of 1 (0%) | 1 of 1 |" in md
    assert "| e2_random_05 | 2 | retrain-noise-floor | +0.0300 | 0.0200-0.0200 | +1.50 |" in md


def test_report_gives_power_by_forget_set_size():
    from forgetme.calibrate.h7a import report

    power = [{"experiment": "e2_random_05", "seed": 0, "role": role, "variant": "mrs_classdiff_auc",
              "n": n, "subset": j, "g": g, "tau": 0.05, "epsilon": 0.05,
              "verdict": "rejected" if g > 0.05 else "accepted"}
             for n, g in ((50, 0.04), (250, 0.08)) for j in (0, 1)
             for role in ("original",)]
    md = report(_rows(), power)
    assert "Power by forget-set size" in md
    assert "| mrs_classdiff_auc | e2_random_05 | 50 | 0 of 2 (0%) |" in md
    assert "| mrs_classdiff_auc | e2_random_05 | 250 | 2 of 2 (100%) |" in md


@pytest.mark.parametrize("g,expected", [(0.03, 1.5), (-0.01, -0.5)])
def test_gap_in_bands(g, expected):
    from forgetme.calibrate.h7a import in_bands

    assert in_bands(g, {"a": 0.02, "b": 0.02}) == pytest.approx(expected)


def test_build_rebuilds_h7a_from_the_store(tmp_path):
    import json

    import pandas as pd

    from forgetme.reporting import build, store

    results = tmp_path / "results"
    results.mkdir()
    lines = [json.dumps(r) for r in _rows()]
    pd.DataFrame({"source": "h7a", "line": range(len(lines)), "row": lines}).to_parquet(
        results / store.STORE, index=False)
    out = results / "summary" / "h7a_calibration.md"
    assert out in build.build(results)
    assert "| e2_random_05 | 2500 | 5 of 6 (83%) |" in out.read_text(encoding="utf-8")


def test_clopper_pearson_matches_the_exact_interval():
    from forgetme.calibrate.h7a import clopper_pearson

    lo, hi = clopper_pearson(34, 36)
    assert lo == pytest.approx(0.8134, abs=1e-3) and hi == pytest.approx(0.9932, abs=1e-3)
    assert clopper_pearson(36, 36)[1] == 1.0 and clopper_pearson(0, 36)[0] == 0.0


def test_a_diverged_run_has_no_band():
    """Its tau comes from a NaN model (0 to 1.1e-16): epsilon would be the dev term only."""
    from forgetme.calibrate.h7a import bands

    curves = _curves("e2_random_05", eps=(0.014, 0.014, 0.0109))
    for c in curves:
        c["w1_log1p"] = [float("nan")] * 3 if c["method"] == "scrub" else [0.1, 0.09, 0.08]
    _, band = bands("e2_random_05", curves)
    assert band[(0, "mrs_classdiff_auc")] == {"finetune": 0.014, "neggrad_plus": 0.014}


def test_report_reads_the_bands_again_from_the_curves():
    from forgetme.calibrate.h7a import report

    rows = [{"experiment": "e2_random_05", "n_forget": 2500, "seed": 0, "role": "retrain-oracle",
             "variant": "mrs_classdiff_auc", "g": 0.012,
             "epsilon": {"finetune": 0.014, "neggrad_plus": 0.014, "scrub": 0.0109}}]
    curves = _curves("e2_random_05", eps=(0.014, 0.014, 0.0109), seeds=(0,))
    for c in curves:
        c["w1_log1p"] = [float("nan")] if c["method"] == "scrub" else [0.1]
    assert "| e2_random_05 | 2500 | 0 of 1 (0%) |" in report(rows, [])  # the stored band
    assert "| e2_random_05 | 2500 | 1 of 1 (100%) |" in report(rows, [], curves)


def test_the_headline_gives_both_versions_of_0019():
    """0019 reports H7a with the diverged runs' bands left out and included: the 'All
    conditions' line carries both, so the first is never quoted alone."""
    from forgetme.calibrate.h7a import bands, report

    rows = [{"experiment": "e2_random_05", "n_forget": 2500, "seed": 0, "role": "retrain-oracle",
             "variant": "mrs_classdiff_auc", "g": 0.012, "epsilon": {}}]
    curves = _curves("e2_random_05", eps=(0.014, 0.014, 0.0109), seeds=(0,))
    for c in curves:
        c["w1_log1p"] = [float("nan")] if c["method"] == "scrub" else [0.1]
    assert "scrub" in bands("e2_random_05", curves, keep_diverged=True)[1][
        (0, "mrs_classdiff_auc")]
    md = report(rows, [], curves)
    assert "retrained accepted 1 of 1 (100.0%" in md
    assert "with the diverged runs' bands included (0019): 0 of 1" in md
