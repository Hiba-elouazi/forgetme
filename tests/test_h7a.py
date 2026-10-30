"""H7a (calibration): the indicator on cached original and retrained models, no training."""

from forgetme.config import from_dict
from forgetme.runner import run as run_runner


def _cfg(tmp_path, experiment="h7a_test"):
    return from_dict({
        "experiment": experiment, "dataset": "synthetic",
        "synthetic": {"n_train": 600, "n_test": 200, "seed": 3}, "splits": None,
        "model": {"epochs": 2, "batch_size": 64},
        "forget": {"type": "random", "fraction": 0.05},
        "methods": [{"name": "original"}, {"name": "retrain"},
                    {"name": "retrain_noise_floor", "seeds": [0]}],
        "seeds": [0, 1], "threads": 1,
        "results_dir": str(tmp_path / "results"), "artifacts_dir": str(tmp_path / "artifacts")})


def test_h7a_scores_every_cached_model_and_variant(tmp_path):
    from forgetme.calibrate.h7a import ROLES, measure
    from forgetme.stopping import VARIANTS

    cfg = _cfg(tmp_path)
    run_runner(cfg)  # caches the original, the retrained model and the noise floor per seed
    rows, missing = measure(cfg, n_perm=50)
    assert not missing
    assert len(rows) == len(cfg.seeds) * len(ROLES) * len(VARIANTS)
    for r in rows:
        assert r["accepted"] == (abs(r["g"]) <= r["epsilon"])
        assert r["epsilon"] >= r["tau"] > 0
    assert {r["role"] for r in rows} == {"original", "retrain-oracle", "retrain-noise-floor"}


def test_h7a_never_trains_and_lists_what_is_missing(tmp_path):
    from forgetme.calibrate.h7a import measure

    rows, missing = measure(_cfg(tmp_path, "never_run"), n_perm=10)
    assert rows == [] and len(missing) == 2 * 3  # seeds x roles
    assert not (tmp_path / "artifacts" / "models").exists()


def test_h7a_report_gives_acceptance_and_power(tmp_path):
    from forgetme.calibrate.h7a import report

    rows = [{"experiment": "e2_random_05", "n_forget": 2500, "seed": s, "role": role,
             "variant": "mrs_classdiff_auc", "g": g, "tau": 0.01, "epsilon": 0.02,
             "accepted": abs(g) <= 0.02}
            for s in (0, 1, 2) for role, g in (("original", 0.08), ("retrain-oracle", 0.0),
                                               ("retrain-noise-floor", 0.03 if s == 2 else 0.01))]
    md = report(rows)
    assert "| e2_random_05 | 2500 | 5 of 6 (83%) | 3 of 3 (100%) |" in md
