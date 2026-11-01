"""Acceptance tests for the SSD stretch deliverable (proposal 9.2: "same tests as H2")."""

import copy

import numpy as np
import pytest
import torch

from forgetme.config import ModelConfig
from forgetme.data.datasets import to_dataset
from forgetme.data.forget_sets import random_forget
from forgetme.evaluation.utility import per_example_loss
from forgetme.models.train import init_and_train
from forgetme.unlearning.base import Budget, UnlearnRequest
from forgetme.unlearning.ssd import SSD, dampen, importance


@pytest.fixture(scope="module")
def setup(tiny):
    raw, s, mean, std = tiny["raw"], tiny["splits"], tiny["mean"], tiny["std"]
    f = random_forget(s.train, 0.05, seed=0)
    ds = lambda ids: to_dataset(raw.x_train, raw.y_train, ids, mean, std)  # noqa: E731
    original = init_and_train("cnn_small", tiny["train"], ModelConfig(epochs=4, batch_size=64),
                              seed=0, threads=1).model
    return {"original": original, "forget": ds(f), "retain": ds(np.setdiff1d(s.train, f))}


def _request(setup, seed=0):
    return UnlearnRequest(setup["original"], setup["forget"], setup["retain"], Budget(1), seed)


def _weights(model):
    return [p.detach().clone() for p in model.parameters()]


def test_input_model_never_modified_and_runs_are_deterministic(setup):
    before = _weights(setup["original"])
    a = SSD(batch_size=64, threads=1).unlearn(_request(setup))
    b = SSD(batch_size=64, threads=1).unlearn(_request(setup))
    for x, y in zip(before, _weights(setup["original"]), strict=True):
        assert torch.equal(x, y)
    for x, y in zip(_weights(a.model), _weights(b.model), strict=True):
        assert torch.equal(x, y)
    assert a.stopped_by == "closed_form" and a.checkpoints == []
    assert a.cost.seconds > 0 and a.cost.peak_rss_mb > 0
    assert all(p.grad is None for p in a.model.parameters())


def test_cost_counter_matches_analytic_count(setup):
    """One forward-backward per example of D = R + F, then one per example of F."""
    n_r, n_f = len(setup["retain"]), len(setup["forget"])
    cost = SSD(batch_size=64, threads=1).unlearn(_request(setup)).cost
    assert cost.passes == n_r + 2 * n_f
    assert cost.breakdown == {"importance_full": n_r + n_f, "importance_forget": n_f}


def _authors_ssd(original, retain, forget, batch_size, alpha, lam):
    """SSD as in the authors' code (github.com/if-loops/selective-synaptic-dampening, main,
    src/ssd.py `ParameterPerturber.calc_importance` / `modify_weight`, called as in
    src/forget_random_strategies.py `ssd_tuning`), transcribed: unshuffled DataLoaders of
    (x, _, y) triples, the full one over ConcatDataset((retain, forget)); lower_bound 1,
    exponent 1; model in eval mode."""
    from torch import nn
    from torch.utils.data import ConcatDataset, DataLoader, TensorDataset

    model = copy.deepcopy(original)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)  # only zero_grad is used

    def triples(d):
        return TensorDataset(d.x, torch.zeros(len(d)), d.y)

    def calc_importance(dataloader):
        criterion = nn.CrossEntropyLoss()
        importances = {k: torch.zeros_like(p) for k, p in model.named_parameters()}
        for batch in dataloader:
            x, _, y = batch
            opt.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            for (_, p), (_, imp) in zip(model.named_parameters(), importances.items(), strict=True):
                if p.grad is not None:
                    imp.data += p.grad.data.clone().pow(2)
        for _, imp in importances.items():
            imp.data /= float(len(dataloader))
        return importances

    model.eval()
    full_dl = DataLoader(ConcatDataset((triples(retain), triples(forget))),
                         batch_size=batch_size)
    original_importances = calc_importance(full_dl)
    sample_importances = calc_importance(DataLoader(triples(forget), batch_size=batch_size))
    with torch.no_grad():
        for (_, p), (_, oimp), (_, fimp) in zip(model.named_parameters(),
                                                original_importances.items(),
                                                sample_importances.items(), strict=True):
            oimp_norm = oimp.mul(alpha)
            locations = torch.where(fimp > oimp_norm)
            weight = ((oimp.mul(lam)).div(fimp)).pow(1)
            update = weight[locations]
            min_locs = torch.where(update > 1)
            update[min_locs] = 1
            p[locations] = p[locations].mul(update)
    return model


@pytest.mark.parametrize("alpha, lam", [(10.0, 1.0), (2.0, 0.5)])
def test_ssd_matches_the_authors_code(setup, alpha, lam):
    """Same weights, bit for bit, as the transcribed reference; batch 64 so that one
    importance batch straddles the retain/forget boundary, as in their ConcatDataset."""
    assert len(setup["retain"]) % 64
    ours = SSD(alpha=alpha, lam=lam, batch_size=64, threads=1).unlearn(_request(setup)).model
    theirs = _authors_ssd(setup["original"], setup["retain"], setup["forget"], 64, alpha, lam)
    changed = 0
    for x, y, p in zip(_weights(ours), _weights(theirs), _weights(setup["original"]),
                       strict=True):
        assert torch.equal(x, y)
        changed += int((x != p).sum())
    assert changed > 0  # the comparison is not vacuous


def test_dampening_only_shrinks_selected_weights():
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 2)
    before = _weights(model)
    full = [torch.full_like(p, 1.0) for p in model.parameters()]
    forget = [torch.full_like(p, 1.0) for p in model.parameters()]
    forget[0][0, 0], forget[0][1, 2] = 20.0, 4.0  # selected at alpha 10: only [0, 0]
    forget[1][1] = 0.0
    n = dampen(model, full, forget, alpha=10.0, lam=1.0)
    w, b = _weights(model)
    assert n == 1
    assert torch.equal(w[0, 0], before[0][0, 0] * (1.0 / 20.0))
    mask = torch.ones_like(w, dtype=torch.bool)
    mask[0, 0] = False
    assert torch.equal(w[mask], before[0][mask]) and torch.equal(b, before[1])
    # lambda large enough that the factor reaches 1: selected, but left unchanged
    model2 = copy.deepcopy(model)
    assert dampen(model2, full, forget, alpha=10.0, lam=100.0) == 1
    for x, y in zip(_weights(model), _weights(model2), strict=True):
        assert torch.equal(x, y)


def test_importance_is_the_mean_over_batches_of_squared_batch_gradients(setup):
    from forgetme.evaluation.cost import CostRecord

    model, data = copy.deepcopy(setup["original"]), setup["forget"]
    model.eval()
    imp = importance(model, [data], 8, CostRecord(), "x")
    expected = [torch.zeros_like(p) for p in model.parameters()]
    starts = range(0, len(data), 8)
    for i in starts:
        model.zero_grad()
        torch.nn.functional.cross_entropy(model(data.x[i:i + 8]), data.y[i:i + 8]).backward()
        for e, p in zip(expected, model.parameters(), strict=True):
            e += p.grad.pow(2)
    for got, e in zip(imp, expected, strict=True):
        assert torch.allclose(got, e / len(starts), rtol=1e-6, atol=0)


def test_large_alpha_changes_nothing_and_default_raises_forget_loss(setup):
    original, forget, retain = setup["original"], setup["forget"], setup["retain"]
    untouched = SSD(alpha=1e12, batch_size=64, threads=1).unlearn(_request(setup)).model
    for x, y in zip(_weights(untouched), _weights(original), strict=True):
        assert torch.equal(x, y)
    model = SSD(batch_size=64, threads=1).unlearn(_request(setup)).model

    def rise(data):
        return float(per_example_loss(model, data).mean() / per_example_loss(original, data).mean())

    assert rise(forget) > 1.0 and rise(forget) > rise(retain)


def _synthetic(tmp_path, experiment, forget, methods):
    from forgetme.config import from_dict

    return from_dict({
        "experiment": experiment, "dataset": "synthetic",
        "synthetic": {"n_train": 600, "n_test": 200, "seed": 3}, "splits": None,
        "model": {"epochs": 2, "batch_size": 64}, "forget": forget, "methods": methods,
        "seeds": [0], "threads": 1, "results_dir": str(tmp_path / "results"),
        "artifacts_dir": str(tmp_path / "artifacts")})


def test_runner_runs_ssd_and_caches_it(tmp_path):
    import json

    from forgetme.runner import run

    cfg = _synthetic(tmp_path, "ssd", {"type": "random", "fraction": 0.05},
                     [{"name": "ssd", "alpha": 10.0, "lam": 1.0}])
    (row,) = [json.loads(line) for line in run(cfg).read_text().splitlines()]
    assert row["method"] == "ssd" and row["stopped_by"] == "closed_form"
    assert row["n_checkpoints"] == 0
    assert row["cost_passes"] == 500 + row["n_forget"]  # |D| + |F|: D is 500 of the 600


def test_tuning_scores_one_row_per_ssd_setting(tmp_path):
    import json

    from forgetme.tune import run

    cfg = _synthetic(tmp_path, "dev_ssd", {"type": "dev"},
                     [{"name": "ssd", "alpha": [1.0, 10.0], "lam": 1.0}])
    summary = run(cfg)
    rows = [json.loads(line) for line in (tmp_path / "results" / "dev_ssd.jsonl").open()]
    assert [r["params"]["alpha"] for r in rows] == [1.0, 10.0]
    assert all(r["step"] == 0 and r["check"] == 0 and r["passes"] > 0 for r in rows)
    assert summary.read_text(encoding="utf-8").count("ssd") <= 1
    run(cfg)  # resumes: nothing new
    assert len((tmp_path / "results" / "dev_ssd.jsonl").read_text().splitlines()) == 2


def _cell_rows(method_rows):
    rows = []
    for seed in (0, 1):
        common = {"seed": seed, "params": {}, "mia_tpr1_forget": 0.01,
                  "w1log_forget_noise_floor": 0.02, "agree_test_noise_floor": 0.95}
        rows.append({**common, "method": "retrain", "acc_forget": 0.90, "acc_test": 0.92,
                     "mia_auc_forget": 0.50, "w1log_forget_vs_retrain": 0.0,
                     "agree_test_vs_retrain": 1.0, "cost_passes": 100.0})
        rows += [{**common, "method": m, "acc_forget": 0.95, "acc_test": 0.91,
                  "mia_auc_forget": 0.52, "w1log_forget_vs_retrain": w1log,
                  "agree_test_vs_retrain": 0.94, "cost_passes": 5.0}
                 for m, w1log in method_rows]
    return rows


def test_e2_grid_takes_ssd_rows_from_their_own_source():
    """Decision 0018: SSD runs as e2ssd_<type>_<pct> against the same cached retrains;
    the grid shows its row next to the core methods, and no SSD row while none has run."""
    from forgetme.reporting.e2 import cell_of, report

    assert cell_of("e2ssd_random_01") == ("random", 1)
    assert cell_of("e2ssd_atypical_05_arms") is None
    core = _cell_rows([("original", 0.10), ("finetune", 0.06)])
    without = report({"e2_random_05": core, "e2_atypical_05": core})
    assert "SSD" not in without
    with_ssd = report({"e2_random_05": core, "e2_atypical_05": core,
                       "e2ssd_random_05": _cell_rows([("ssd", 0.08), ("original", 9.9)])})
    assert with_ssd.splitlines()[:6] == without.splitlines()[:6]
    assert "| SSD (stretch, 0018) | 4.0 [4.0, 4.0] | – |" in with_ssd
    assert "| Original | 5.0 [5.0, 5.0] | 5.0 [5.0, 5.0] |" in with_ssd  # core rows only
    assert with_ssd.count("| SSD (stretch, 0018) |") == 2  # grid table + random 5% table
