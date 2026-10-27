"""Acceptance tests for H2 (fine-tuning, NegGrad+, shared loop) and H3 (Newton removal)."""

import numpy as np
import pytest
import torch

from forgetme.calibrate.controller import Action, Decision
from forgetme.config import ModelConfig
from forgetme.data.forget_sets import random_forget
from forgetme.evaluation.utility import accuracy, per_example_loss
from forgetme.models.logreg import LogReg, features, fit, gradient
from forgetme.models.train import init_and_train
from forgetme.unlearning.base import Budget, UnlearnRequest
from forgetme.unlearning.finetune import FineTune
from forgetme.unlearning.iterative import load_checkpoint
from forgetme.unlearning.neggrad import NegGradPlus
from forgetme.unlearning.newton_lr import NewtonRemoval, newton_removal
from forgetme.unlearning.scrub import Scrub


@pytest.fixture(scope="module")
def setup(tiny):
    raw, s, mean, std = tiny["raw"], tiny["splits"], tiny["mean"], tiny["std"]
    from forgetme.data.datasets import to_dataset

    f = random_forget(s.train, 0.05, seed=0)
    ds = lambda ids: to_dataset(raw.x_train, raw.y_train, ids, mean, std)  # noqa: E731
    original = init_and_train("cnn_small", tiny["train"], ModelConfig(epochs=4, batch_size=64),
                              seed=0, threads=1).model
    return {"original": original, "forget": ds(f), "retain": ds(np.setdiff1d(s.train, f))}


def _request(setup, steps, check_every=5, seed=0):
    return UnlearnRequest(setup["original"], setup["forget"], setup["retain"],
                          Budget(steps, check_every), seed)


def _weights(model):
    return [p.detach().clone() for p in model.state_dict().values()]


def _mean_loss(model, data):
    return float(per_example_loss(model, data).mean())


@pytest.mark.parametrize("cls", [FineTune, NegGradPlus, Scrub])
def test_input_model_never_modified_and_runs_are_deterministic(setup, cls, tmp_path):
    before = _weights(setup["original"])
    a = cls(batch_size=64, threads=1, checkpoint_dir=tmp_path / "a").unlearn(_request(setup, 12))
    b = cls(batch_size=64, threads=1, checkpoint_dir=tmp_path / "b").unlearn(_request(setup, 12))
    for x, y in zip(before, _weights(setup["original"]), strict=True):
        assert torch.equal(x, y)
    for x, y in zip(_weights(a.model), _weights(b.model), strict=True):
        assert torch.equal(x, y)
    assert a.stopped_by == "budget" and a.cost.seconds > 0 and a.cost.peak_rss_mb > 0


def test_cost_counter_matches_analytic_count(setup, tmp_path):
    steps, bs, n_f = 12, 64, len(setup["forget"])
    ft = FineTune(batch_size=bs, threads=1, checkpoint_dir=tmp_path / "ft")
    assert ft.unlearn(_request(setup, steps)).cost.passes == steps * bs
    ng = NegGradPlus(batch_size=bs, threads=1, checkpoint_dir=tmp_path / "ng")
    cost = ng.unlearn(_request(setup, steps)).cost
    assert cost.passes == steps * (bs + min(bs, n_f))
    assert cost.breakdown == {"retain": steps * bs, "forget": steps * min(bs, n_f)}


def test_checkpoints_at_every_check_and_at_the_cap(setup, tmp_path):
    res = FineTune(batch_size=64, threads=1, checkpoint_dir=tmp_path).unlearn(
        _request(setup, 12, check_every=5))
    steps = [torch.load(p, weights_only=False)["step"] for p in res.checkpoints]
    assert steps == [5, 10, 12]
    model = type(res.model)()
    load_checkpoint(res.checkpoints[-1], model)
    for x, y in zip(_weights(model), _weights(res.model), strict=True):
        assert torch.equal(x, y)


def test_neggrad_plus_raises_forget_loss_and_keeps_retain_accuracy(setup, tmp_path):
    original = setup["original"]
    res = NegGradPlus(beta=0.8, lr=0.01, batch_size=64, threads=1,
                      checkpoint_dir=tmp_path).unlearn(_request(setup, 20))
    assert _mean_loss(res.model, setup["forget"]) > 1.5 * _mean_loss(original, setup["forget"])
    assert accuracy(res.model, setup["retain"]) >= accuracy(original, setup["retain"]) - 0.01


def test_scrub_raises_forget_loss_and_counts_teacher_passes(setup, tmp_path):
    original, bs = setup["original"], 64
    steps_per_epoch = -(-len(setup["retain"]) // bs)
    res = Scrub(max_epochs=3, lr=1e-2, batch_size=bs, threads=1,
                checkpoint_dir=tmp_path).unlearn(_request(setup, 5 * steps_per_epoch, 8))
    assert _mean_loss(res.model, setup["forget"]) > 1.5 * _mean_loss(original, setup["forget"])
    assert accuracy(res.model, setup["retain"]) >= accuracy(original, setup["retain"]) - 0.01
    n_f, n_retain_seen = len(setup["forget"]), 5 * steps_per_epoch * bs
    assert res.cost.breakdown["forget"] == 3 * n_f  # one forget pass in each of 3 epochs
    assert res.cost.breakdown["teacher_forget"] == pytest.approx(3 * n_f / 3)
    assert res.cost.breakdown["teacher_retain"] == pytest.approx(n_retain_seen / 3)


class ScriptedMonitor:
    """Mock StopMonitor: returns a scripted decision at a scripted step."""

    check_cost = 100

    def __init__(self, at_step, decision):
        self.at_step, self.decision, self.calls = at_step, decision, []

    def update(self, model, step):
        self.calls.append(step)
        return self.decision if step == self.at_step else Decision(Action.CONTINUE)


def test_monitor_stop_and_rewind(setup, tmp_path):
    stop = ScriptedMonitor(10, Decision(Action.STOP))
    res = FineTune(batch_size=64, threads=1, checkpoint_dir=tmp_path / "s").unlearn(
        _request(setup, 30), monitor=stop)
    assert stop.calls == [5, 10] and res.stopped_by == "monitor" and len(res.checkpoints) == 2
    assert res.cost.passes == 10 * 64 + 2 * 100 / 3  # monitor forward passes count 1/3

    rewind = ScriptedMonitor(15, Decision(Action.REWIND, rewind_to=0, reason="guard: utility"))
    res = FineTune(batch_size=64, threads=1, checkpoint_dir=tmp_path / "r").unlearn(
        _request(setup, 30), monitor=rewind)
    assert res.stopped_by == "guard"
    restored = type(res.model)()
    load_checkpoint(res.checkpoints[0], restored)  # the model after 5 steps
    for x, y in zip(_weights(restored), _weights(res.model), strict=True):
        assert torch.equal(x, y)


# ---- H3: Newton removal ----------------------------------------------------------------


def test_newton_removal_is_exact_for_ridge_regression():
    """For a quadratic objective one Newton step lands exactly on the retrained optimum."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(200, 8, dtype=torch.float64, generator=g)
    y = torch.randn(200, 1, dtype=torch.float64, generator=g)
    lam, keep = 0.5, torch.arange(200) >= 20  # forget the first 20 rows

    def ridge(xs, ys):
        return torch.linalg.solve(xs.T @ xs + lam * torch.eye(8, dtype=torch.float64), xs.T @ ys)

    theta_d = ridge(x, y)
    xf, yf = x[~keep], y[~keep]
    grad_f = xf.T @ (xf @ theta_d - yf)  # sum of forget-set gradients of 1/2 (x.theta - y)^2
    h_full = x.T @ x + lam * torch.eye(8, dtype=torch.float64)
    theta_u = newton_removal(theta_d, grad_f, h_full, xf.T @ xf)
    assert torch.allclose(theta_u, ridge(x[keep], y[keep]), atol=1e-12)


@pytest.mark.parametrize("n_forget, min_ratio, max_rel_dist", [
    (1, 100, 0.01),  # a small change: the second-order step is nearly exact
    (25, 3, 0.1),  # 5% of a 500-example set: still far closer than the original
])
def test_newton_removal_lands_near_retrained_logreg(tiny, n_forget, min_ratio, max_rel_dist):
    from forgetme.data.datasets import to_dataset

    l2, raw, s = 1e-2, tiny["raw"], tiny["splits"]
    ds = lambda ids: to_dataset(raw.x_train, raw.y_train, ids, tiny["mean"], tiny["std"])  # noqa: E731
    forget, retain = ds(s.train[:n_forget]), ds(s.train[n_forget:])
    cfg = ModelConfig(arch="logreg", l2=l2)
    original = init_and_train("logreg", tiny["train"], cfg, seed=0).model
    retrained = init_and_train("logreg", retain, cfg, seed=1).model
    before = original.theta.detach().clone()
    res = NewtonRemoval(l2=l2).unlearn(UnlearnRequest(original, forget, retain, Budget(1), 0))
    assert torch.equal(original.theta, before) and res.stopped_by == "closed_form"
    with torch.no_grad():
        z_r, y_r = features(retain.x), retain.y
        ratio = gradient(before, z_r, y_r, l2).norm() / gradient(res.model.theta, z_r, y_r, l2).norm()
        rel = (res.model.theta - retrained.theta).norm() / (before - retrained.theta).norm()
    assert ratio > min_ratio and rel < max_rel_dist
    assert res.cost.flops > 0


def test_logreg_originals_are_exact_and_seed_free(tiny):
    cfg = ModelConfig(arch="logreg", l2=1e-2)
    a = init_and_train("logreg", tiny["train"], cfg, seed=0)
    b = init_and_train("logreg", tiny["train"], cfg, seed=7)
    assert isinstance(a.model, LogReg) and torch.allclose(a.model.theta, b.model.theta, atol=1e-9)
    z, y = features(tiny["train"].x), tiny["train"].y
    assert float(gradient(a.model.theta.detach(), z, y, 1e-2).norm()) < 1e-8
    assert fit(LogReg(), z, y, 1e-2) < 1e-8 and a.cost.flops > 0
