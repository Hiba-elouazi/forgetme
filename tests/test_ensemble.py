"""N7 ensemble oracle tests: KLoM-lite and the leave-one-out likelihood-ratio test."""

import numpy as np
import pandas as pd
import pytest

from forgetme.config import ModelConfig
from forgetme.data.datasets import to_dataset
from forgetme.evaluation.ensemble import (
    evaluate_ensembles,
    gaussian_kl,
    klom_lite,
    lrt_accuracy,
    margins,
    summarize,
)
from forgetme.models.train import init_and_train


def _ensemble(rng, n_models, n_points, mu, sd=1.0):
    return rng.normal(mu, sd, size=(n_models, n_points))


def test_gaussian_kl_basics():
    assert gaussian_kl(0.0, 1.0, 0.0, 1.0) == 0.0
    assert gaussian_kl(1.0, 1.0, 0.0, 1.0) == pytest.approx(0.5)
    assert gaussian_kl(0.0, 4.0, 0.0, 1.0) > 0 and gaussian_kl(0.0, 1.0, 0.0, 4.0) > 0


def test_split_of_one_ensemble_gives_chance_and_original_vs_retrained_does_not():
    """N7 acceptance on margins: 16 'retrained' models split 8/8 give LRT accuracy near 0.5;
    'originals' whose margins on the forget set are higher are caught clearly above it."""
    rng = np.random.default_rng(0)
    mu = rng.normal(2.0, 1.0, size=400)  # each forget example has its own retrained margin
    retrained = _ensemble(rng, 16, 400, mu)
    acc_split = lrt_accuracy(retrained[:8], retrained[8:])
    assert abs(acc_split.mean() - 0.5) < 0.05
    originals = _ensemble(rng, 16, 400, mu + 3.0)  # memorized: margins pushed up
    acc = lrt_accuracy(originals, retrained)
    assert acc.mean() > 0.9
    assert klom_lite(originals, retrained).mean() > 10 * klom_lite(retrained[:8], retrained[8:]).mean()


@pytest.mark.parametrize("n", [3, 8])
def test_size_matched_lrt_is_unbiased_for_small_ensembles(n):
    """Two draws from the same distribution: mean accuracy 0.5, even with 3 models per side
    (the unmatched leave-one-out gave 0.42 there in the E4 pilot)."""
    rng = np.random.default_rng(n)
    mu = rng.normal(2.0, 1.0, size=4000)
    acc = lrt_accuracy(_ensemble(rng, n, 4000, mu), _ensemble(rng, n, 4000, mu))
    assert abs(acc.mean() - 0.5) < 0.02


def test_lrt_and_klom_need_enough_models():
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError):
        lrt_accuracy(_ensemble(rng, 2, 5, 0), _ensemble(rng, 5, 5, 0))
    with pytest.raises(ValueError):
        klom_lite(_ensemble(rng, 4, 5, 0), _ensemble(rng, 4, 6, 0))


def test_margin_definition(tiny):
    raw, s, mean, std = tiny["raw"], tiny["splits"], tiny["mean"], tiny["std"]
    data = to_dataset(raw.x_train, raw.y_train, s.train[:50], mean, std)
    model = init_and_train("cnn_small", data, ModelConfig(epochs=1, batch_size=50), 0, 1).model
    m = margins(model, data)
    from forgetme.evaluation.utility import logits

    z = logits(model, data).double().numpy()
    y = data.y.numpy()
    others = z.copy()
    others[np.arange(len(y)), y] = -np.inf
    assert np.allclose(m, z[np.arange(len(y)), y] - others.max(1))
    assert ((m > 0) == (z.argmax(1) == y)).all()  # positive margin <=> correct


def test_real_models_originals_vs_retrained(tiny):
    """On real (tiny) CNNs: models trained WITH the forget set are told apart from models
    trained without it on the forget points, but much less on never-seen points."""
    raw, s, mean, std = tiny["raw"], tiny["splits"], tiny["mean"], tiny["std"]

    def ds(ids):
        return to_dataset(raw.x_train, raw.y_train, ids, mean, std)

    forget_ids, retain_ids = s.train[:40], s.train[40:]
    cfg = ModelConfig(epochs=6, batch_size=64)
    with_f = [init_and_train("cnn_small", ds(s.train), cfg, 100 + i, 1).model for i in range(4)]
    without = [init_and_train("cnn_small", ds(retain_ids), cfg, 200 + i, 1).model
               for i in range(4)]
    df = evaluate_ensembles(with_f, without, {"forget": ds(forget_ids),
                                              "h_eval": ds(s.h_eval[:40])})
    assert set(df.columns) >= {"points", "id", "klom", "lrt_acc", "margin_u_mean"}
    assert len(df) == 80 and (df["id"][:40].to_numpy() == forget_ids).all()
    summ = summarize(df)
    assert summ.loc["forget", "lrt_acc_mean"] > summ.loc["h_eval", "lrt_acc_mean"]
    assert summ.loc["forget", "klom_mean"] > summ.loc["h_eval", "klom_mean"]
    assert summ.loc["forget", "lrt_acc_mean"] > 0.6


def test_e4_campaign_end_to_end_on_synthetic_data(tmp_path):
    import yaml

    from forgetme.e4 import load_e4, run

    raw = {"experiment": "e4_test", "dataset": "synthetic",
           "synthetic": {"n_train": 1500, "n_test": 300, "seed": 3}, "splits": None,
           "model": {"epochs": 2, "batch_size": 64},
           "methods": [{"name": "finetune", "lr": 0.01, "epochs": 0.5, "check_every": 5},
                       {"name": "neggrad_plus", "lr": 0.01, "beta": 0.95, "epochs": 0.5,
                        "check_every": 5},
                       {"name": "scrub", "lr": 0.01, "max_epochs": 1, "epochs": 0.3,
                        "check_every": 5}],
           "seeds": [0], "threads": 1, "results_dir": str(tmp_path / "results"),
           "artifacts_dir": str(tmp_path / "artifacts"),
           "e4": {"n_models": 6, "forget_sets": ["random", "atypical"], "fraction": 0.05,
                  "points": {"retain": 30, "h_eval": 30}, "test_points": 100}}
    path = tmp_path / "e4.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    cfg, e4 = load_e4(path)
    assert e4["n_models"] == 6 and cfg.experiment == "e4_test"
    md = run(cfg, e4)
    text = md.read_text(encoding="utf-8")
    for name in ("original", "retrain_split", "finetune", "neggrad_plus", "scrub"):
        assert f"| random | {name} |" in text and f"| atypical | {name} |" in text
    import json

    specs = [json.loads(p.read_text(encoding="utf-8"))["spec"]
             for p in (tmp_path / "artifacts" / "models").rglob("*.json")]
    unlearned = [s for s in specs if s["role"].startswith("e4-unlearn-")]
    assert len(unlearned) == 2 * 6 * 3  # forget sets x originals x methods
    for spec in unlearned:  # a fixed method (SCRUB v2, decision 0013) gets its own cache keys
        assert spec.get("method_version") == (2 if spec["role"] == "e4-unlearn-scrub" else None)
    rows = (tmp_path / "results" / "e4_test_examples.jsonl").read_text(encoding="utf-8")
    # sets x ensembles x points; the synthetic pool is 40% of 1,250 = 500, so F = 25
    assert len(rows.splitlines()) == 2 * 5 * (30 + 30 + 25)
    n_models = len(list((tmp_path / "artifacts" / "models").rglob("*.pt")))
    run(cfg, e4)  # resumes from the cache: no new model
    assert len(list((tmp_path / "artifacts" / "models").rglob("*.pt"))) == n_models


def _e4_rows(shift_lrt: float, shift_klom: float, n: int = 300, seed: int = 1,
             noise: float = 0.02):
    """E4 example rows: a reference ensemble at chance and a method shifted on the forget set."""
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(n):
        ref_lrt, ref_klom = 0.5 + rng.normal(0, 0.05), abs(rng.normal(0.3, 0.1))
        rows.append({"forget_set": "random", "ensemble": "retrain_split", "points": "forget",
                     "id": pid, "lrt_acc": ref_lrt, "klom": ref_klom})
        rows.append({"forget_set": "random", "ensemble": "neggrad_plus", "points": "forget",
                     "id": pid, "lrt_acc": ref_lrt + shift_lrt + rng.normal(0, noise),
                     "klom": ref_klom + shift_klom})
    return rows


def test_paired_intervals_against_the_reference_on_the_same_points():
    from forgetme.evaluation.ensemble import paired_vs_reference

    out = paired_vs_reference(pd.DataFrame(_e4_rows(0.1, 0.5)), n_boot=500)
    row = out[out.ensemble == "neggrad_plus"].iloc[0]
    assert abs(row.lrt_diff - 0.1) < 0.01 and 0.0 < row.lrt_lo < row.lrt_diff < row.lrt_hi
    assert abs(row.klom_diff - 0.5) < 1e-9 and row.klom_lo > 0
    assert "retrain_split" not in set(out.ensemble)  # the reference is not compared with itself
    same = paired_vs_reference(pd.DataFrame(_e4_rows(0.0, 0.0, noise=0.0)), n_boot=500)
    r0 = same.iloc[0]  # an ensemble identical to the reference: every difference is 0
    assert r0.lrt_lo == r0.lrt_diff == r0.lrt_hi == 0.0
    assert r0.klom_lo == r0.klom_diff == r0.klom_hi == 0.0


def test_paired_intervals_pair_by_example_and_are_deterministic():
    from forgetme.evaluation.ensemble import paired_vs_reference

    rows = pd.DataFrame(_e4_rows(0.1, 0.5))
    a = paired_vs_reference(rows, n_boot=300)
    b = paired_vs_reference(rows.sample(frac=1.0, random_state=3), n_boot=300)  # row order
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_paired_intervals_refuse_unequal_point_sets():
    from forgetme.evaluation.ensemble import paired_vs_reference

    rows = pd.DataFrame(_e4_rows(0.1, 0.5))
    rows = rows[~((rows.ensemble == "neggrad_plus") & (rows.id == 0))]  # one point missing
    with pytest.raises(ValueError, match="same points"):
        paired_vs_reference(rows, n_boot=10)


def test_klom_reports_the_difference_of_medians_and_the_median_of_differences():
    from forgetme.evaluation.ensemble import paired_vs_reference

    rows = []
    for pid, (ref, m) in enumerate([(0.0, 1.0), (1.0, 1.0), (2.0, 2.5), (3.0, 3.0), (4.0, 0.0)]):
        rows += [{"forget_set": "random", "ensemble": "retrain_split", "points": "forget",
                  "id": pid, "lrt_acc": 0.5, "klom": ref},
                 {"forget_set": "random", "ensemble": "m", "points": "forget",
                  "id": pid, "lrt_acc": 0.5, "klom": m}]
    r = paired_vs_reference(pd.DataFrame(rows), n_boot=50).iloc[0]
    assert r.klom_diff == 1.0 - 2.0  # medians: 1.0 (method) and 2.0 (reference)
    assert r.klom_mdiff == 0.0  # per-example differences 1, 0, 0.5, 0, -4: median 0


def test_intervals_report_compares_methods_with_the_original_and_each_other():
    from forgetme.evaluation.ensemble import intervals_report

    rows = []
    rng = np.random.default_rng(0)
    for pid in range(200):
        for name, shift in (("retrain_split", 0.0), ("original", 0.2), ("a", 0.1), ("b", 0.1)):
            rows.append({"forget_set": "random", "ensemble": name, "points": "forget",
                         "id": pid, "lrt_acc": 0.5 + shift + rng.normal(0, 0.01),
                         "klom": 0.3 + shift})
    text = intervals_report(pd.DataFrame(rows))
    assert "minus original" in text and "difference of medians" in text
    assert "| a minus b |" in text  # between methods, paired on the same points
    assert "| original minus original" not in text and "retrain_split minus" not in text
    assert "intervals" in text and "by chance" in text  # multiplicity is stated


def test_intervals_report_is_written_from_the_store(tmp_path):
    import json

    from forgetme.reporting import build, store

    results = tmp_path / "results"
    results.mkdir()
    lines = [json.dumps(r) for r in _e4_rows(0.1, 0.5, n=50)]
    pd.DataFrame({"source": "e4_ensembles_examples", "line": range(len(lines)),
                   "row": lines}).to_parquet(results / store.STORE, index=False)
    written = build.build(results)
    out = results / "summary" / "e4_intervals.md"
    assert out in written
    text = out.read_text(encoding="utf-8")
    assert "neggrad_plus" in text and "retrain_split" in text and "[+0." in text


def _small_e4(tmp_path, experiment="e4_pop"):
    import yaml

    from forgetme.e4 import load_e4

    raw = {"experiment": experiment, "dataset": "synthetic",
           "synthetic": {"n_train": 1500, "n_test": 300, "seed": 3}, "splits": None,
           "model": {"epochs": 2, "batch_size": 64},
           "methods": [{"name": "finetune", "lr": 0.01, "epochs": 0.5, "check_every": 5}],
           "seeds": [0], "threads": 1, "results_dir": str(tmp_path / "results"),
           "artifacts_dir": str(tmp_path / "artifacts"),
           "e4": {"n_models": 6, "forget_sets": ["random"], "fraction": 0.05,
                  "points": {"retain": 30, "h_eval": 30}, "test_points": 100}}
    path = tmp_path / f"{experiment}.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return load_e4(path)


def test_population_attacks_on_the_same_e4_models(tmp_path):
    """RQ4 on the same models: one population AUC per cached model, nothing trained."""
    import json

    from forgetme.e4 import population, run

    cfg, e4 = _small_e4(tmp_path)
    run(cfg, e4)
    n_models = len(list((tmp_path / "artifacts" / "models").rglob("*.pt")))
    md = population(cfg, e4, n_boot=200)
    assert len(list((tmp_path / "artifacts" / "models").rglob("*.pt"))) == n_models
    rows = [json.loads(x) for x in (tmp_path / "results" / "e4_pop_population.jsonl")
            .read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3 * 6  # original, retrained, finetune x 6 models
    assert {r["ensemble"] for r in rows} == {"original", "retrained", "finetune"}
    assert all(0.0 <= r["auc_loss"] <= 1.0 for r in rows)
    text = md.read_text(encoding="utf-8")
    assert "finetune" in text and "minus retrained" in text


def test_population_refuses_to_train(tmp_path):
    from forgetme.e4 import population

    cfg, e4 = _small_e4(tmp_path, "never_run")
    with pytest.raises(SystemExit, match="not cached"):
        population(cfg, e4, n_boot=10)
    assert not (tmp_path / "artifacts" / "models").exists()


def test_h7b_e4_half_scores_every_cached_checkpoint(tmp_path):
    """Decision 0017: G_t (mean |g|) and the KLoM-lite median at step 0 and every check."""
    import json

    from forgetme.e4 import h7b, run

    cfg, e4 = _small_e4(tmp_path, "e4_h7b")
    run(cfg, e4)
    n_models = len(list((tmp_path / "artifacts" / "models").rglob("*.pt")))
    md = h7b(cfg, e4)
    assert len(list((tmp_path / "artifacts" / "models").rglob("*.pt"))) == n_models
    rows = [json.loads(x) for x in (tmp_path / "results" / "e4_h7b_h7b.jsonl")
            .read_text(encoding="utf-8").splitlines()]
    steps = [r["step"] for r in rows if r["method"] == "finetune"]
    assert steps == sorted(steps) and steps[0] > 0
    assert [r["method"] for r in rows if r["step"] == 0] == ["original"]
    assert all(r["G"] >= 0 and r["klom"] == r["klom"] and r["n_models"] == 6 for r in rows)
    text = md.read_text(encoding="utf-8")
    assert "Spearman" in text and "clock" in text and "Pooled" in text


def test_h7b_e4_half_refuses_missing_checkpoints(tmp_path):
    import shutil

    from forgetme.e4 import h7b, run

    cfg, e4 = _small_e4(tmp_path, "e4_h7b_missing")
    run(cfg, e4)
    shutil.rmtree(tmp_path / "artifacts" / "checkpoints")
    with pytest.raises(SystemExit, match="not cached"):
        h7b(cfg, e4)
    assert not (tmp_path / "results" / "e4_h7b_missing_h7b.jsonl").exists()


def test_population_never_trains_difficulty_scores_for_atypical_sets(tmp_path):
    """forget_set('atypical') would train the two difficulty half-models (Hiba, #31)."""
    from forgetme.e4 import population

    cfg, e4 = _small_e4(tmp_path, "atypical_never_run")
    e4["forget_sets"] = ["atypical"]
    with pytest.raises(SystemExit, match="not cached"):
        population(cfg, e4, n_boot=10)
    assert not (tmp_path / "artifacts").exists()


def test_build_rebuilds_the_e4_population_and_h7b_summaries_from_the_store(tmp_path):
    import json

    import pandas as pd

    from forgetme.reporting import build, store

    results = tmp_path / "results"
    results.mkdir()
    rng = np.random.default_rng(0)
    shift = {"original": 1.0, "retrained": 0.0, "neggrad_plus": 0.5}
    pop = []
    for e in ("original", "retrained", "neggrad_plus"):
        for i in range(4):
            f, nv = rng.normal(shift[e], 1, 50), rng.normal(0, 1, 50)
            pop.append({"forget_set": "random", "ensemble": e, "model": i,
                        "auc_loss": float(np.mean(f[:, None] > nv[None, :])),
                        "auc_conf": 0.5, "auc_entropy": 0.5,
                        "loss_forget": f.tolist(), "loss_never": nv.tolist()})
    h7 = [{"forget_set": "random", "method": m, "step": s, "G": g, "klom": k, "n_models": 4}
          for m, s, g, k in (("original", 0, 0.1, 1.0), ("neggrad_plus", 50, 0.05, 0.5),
                             ("neggrad_plus", 100, 0.02, 0.3))]
    frames = [pd.DataFrame({"source": src, "line": range(len(r)),
                            "row": [json.dumps(x) for x in r]})
              for src, r in (("e4_ensembles_population", pop), ("e4_ensembles_h7b", h7))]
    pd.concat(frames).to_parquet(results / store.STORE, index=False)
    written = build.build(results)
    pop_md = results / "summary" / "e4_ensembles_population.md"
    h7_md = results / "summary" / "e4_ensembles_h7b.md"
    assert pop_md in written and h7_md in written
    pop_text = pop_md.read_text(encoding="utf-8")
    assert "minus retrained" in pop_text and "Floor (retrained half vs half" in pop_text
    assert "Share of the original's gap left" in pop_text
    assert "| random | neggrad_plus | 3 | +1.00 | +1.00 |" in h7_md.read_text(encoding="utf-8")


def test_store_collects_only_the_named_sources(tmp_path):
    import json

    import pandas as pd

    from forgetme.reporting import store

    results = tmp_path / "results"
    results.mkdir()
    pd.DataFrame({"source": ["e1_mvp"], "line": [0], "row": [json.dumps({"a": "laptop"})]}
                 ).to_parquet(results / store.STORE, index=False)
    (results / "e1_mvp.jsonl").write_text(json.dumps({"a": "cloud"}) + "\n", encoding="utf-8")
    (results / "e4_x_h7b.jsonl").write_text(json.dumps({"b": 1}) + "\n", encoding="utf-8")
    store.collect(results, only=["e4_x_h7b"])
    assert store.read(results, "e1_mvp") == [{"a": "laptop"}]  # untouched
    assert store.read(results, "e4_x_h7b") == [{"b": 1}]
    with pytest.raises(FileNotFoundError, match="missing_source"):
        store.collect(results, only=["missing_source"])


def test_population_report_resamples_examples_with_the_same_draw_for_every_model():
    from forgetme.reporting.e4 import _auc_matrix, _boot_aucs, _counts

    rng = np.random.default_rng(1)
    rows = [{"loss_forget": rng.normal(0.3, 1, 40).tolist(),
             "loss_never": rng.normal(0, 1, 30).tolist()} for _ in range(3)]
    wf, wn = _counts(np.random.default_rng(2), 50, 40), _counts(np.random.default_rng(3), 50, 30)
    boot = _boot_aucs(rows, wf, wn)
    exact = np.mean([_auc_matrix(np.array(r["loss_forget"]), np.array(r["loss_never"])).mean()
                     for r in rows])
    assert boot[0] == pytest.approx(exact)  # draw 0 is the data itself
    assert wf[1:].sum(1).tolist() == [40.0] * 50 and boot[1:].std() > 0


def test_h7b_coefficients_say_diverged_for_non_finite_points():
    from forgetme.reporting.e4 import rho

    assert rho([1, 2, 3], [3, 2, float("nan")]) == "diverged"
    assert rho([1, 2], [2, 1]) == "–"
    assert rho([1, 2, 3], [1, 2, 3]) == "+1.00"


def test_h7b_refuses_a_last_checkpoint_that_is_not_the_cached_model(tmp_path):
    import torch

    from forgetme.e4 import h7b, run

    cfg, e4 = _small_e4(tmp_path, "e4_h7b_swapped")
    run(cfg, e4)
    last = sorted((tmp_path / "artifacts" / "checkpoints").rglob("check_*.pt"))[-1]
    blob = torch.load(last, weights_only=False)
    key = next(iter(blob["state_dict"]))
    blob["state_dict"][key] = blob["state_dict"][key] + 1.0
    torch.save(blob, last)
    with pytest.raises(SystemExit, match="not the cached final model"):
        h7b(cfg, e4)
