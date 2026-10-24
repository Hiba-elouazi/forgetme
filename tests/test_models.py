import torch

from forgetme.config import ModelConfig
from forgetme.models import SmallCNN, build_model
from forgetme.models.cache import ModelCache
from forgetme.models.cnn import n_parameters
from forgetme.models.logreg import LogReg, features, fit, gradient, hessian, objective
from forgetme.models.train import init_and_train


def test_cnn_parameter_count_and_shape():
    model = SmallCNN()
    assert n_parameters(model) == 421_642  # requires padding=1, as in the proposal
    assert model(torch.zeros(2, 1, 28, 28)).shape == (2, 10)


def test_training_is_bit_reproducible(tiny):
    cfg = ModelConfig(epochs=2, batch_size=64)
    a = init_and_train("cnn_small", tiny["train"], cfg, seed=11, threads=1).model
    b = init_and_train("cnn_small", tiny["train"], cfg, seed=11, threads=1).model
    for pa, pb in zip(a.state_dict().values(), b.state_dict().values(), strict=True):
        assert torch.equal(pa, pb)


def test_training_learns_something(tiny):
    cfg = ModelConfig(epochs=4, batch_size=64)
    res = init_and_train("cnn_small", tiny["train"], cfg, seed=0, threads=1)
    assert res.final_train_loss < 1.5
    assert res.cost.passes == 4 * len(tiny["train"])


def test_cache_roundtrip(tmp_path, tiny):
    cache = ModelCache(tmp_path)
    model = SmallCNN()
    key = cache.key({"role": "original", "seed": 0})
    assert not cache.has(key)
    cache.save(key, model, {"cost": {"passes": 1.0}})
    loaded, meta = cache.load(key, build_model("cnn_small"))
    assert cache.has(key) and meta["cost"]["passes"] == 1.0
    for pa, pb in zip(model.state_dict().values(), loaded.state_dict().values(), strict=True):
        assert torch.equal(pa, pb)


def _small_problem(tiny, n=150):
    z = features(tiny["train"].x[:n])
    y = tiny["train"].y[:n]
    return z, y


def test_logreg_analytic_gradient_and_hessian_match_autograd(tiny):
    z, y = _small_problem(tiny, n=40)
    theta = 0.01 * torch.randn(10, z.shape[1], dtype=torch.float64)
    t = theta.clone().requires_grad_(True)
    objective(t, z, y, 0.5).backward()
    assert torch.allclose(gradient(theta, z, y, 0.5), t.grad, atol=1e-9)
    flat = theta.flatten()
    auto = torch.autograd.functional.hessian(
        lambda v: objective(v.view_as(theta), z, y, 0.5), flat)
    assert torch.allclose(hessian(theta, z, 0.5, chunk=16), auto, atol=1e-8)


def test_logreg_hessian_singular_without_full_penalty(tiny):
    """Why the L2 penalty must cover biases too: softmax alone leaves a null direction."""
    z, _ = _small_problem(tiny, n=60)
    theta = torch.zeros(10, z.shape[1], dtype=torch.float64)
    assert torch.linalg.eigvalsh(hessian(theta, z, 0.0)).min() < 1e-8
    assert torch.linalg.eigvalsh(hessian(theta, z, 1e-3)).min() >= 1e-3 - 1e-9


def test_logreg_fit_reaches_exact_optimum(tiny):
    z, y = _small_problem(tiny)
    model = LogReg()
    gnorm = fit(model, z, y, l2=1e-2)
    assert gnorm < 1e-8


def test_logreg_newton_is_damped_far_from_optimum(tiny):
    """Small l2 on Fashion-MNIST left L-BFGS far off and full Newton steps diverged."""
    z, y = _small_problem(tiny)
    theta = torch.randn(10, z.shape[1], dtype=torch.float64,
                        generator=torch.Generator().manual_seed(0))
    step = torch.linalg.solve(hessian(theta, z, 1e-3),
                              gradient(theta, z, y, 1e-3).flatten()).view_as(theta)
    assert objective(theta - step, z, y, 1e-3) > objective(theta, z, y, 1e-3)  # overshoots
    model = LogReg()
    model.theta.data.copy_(theta)
    assert fit(model, z, y, l2=1e-3, lbfgs_iter=0) < 1e-8
