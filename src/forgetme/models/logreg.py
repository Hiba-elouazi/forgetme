"""Multinomial logistic regression for the convex track. Owner: Hiba (H1, H3).

Inputs are 14x14 average-pooled images plus a constant 1, so theta has shape
(10, 197) = 1,970 parameters. The objective is a SUM of per-example cross-entropies
plus (l2 / 2) * ||theta||^2 over ALL parameters, biases included. Two reasons:

* without a penalty on every parameter the softmax Hessian is singular (adding the
  same vector to every class row leaves the probabilities unchanged), so Newton
  removal is undefined;
* the Newton removal formula assumes a summed loss with the same fixed l2 for the
  original and the retrained model.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

N_CLASSES = 10
N_FEATURES = 14 * 14 + 1  # pooled pixels plus the constant bias input


def features(x: torch.Tensor) -> torch.Tensor:
    """(N, 1, 28, 28) images -> (N, 197) float64 features with a trailing 1."""
    pooled = F.avg_pool2d(x.to(torch.float64), 2).flatten(1)
    return torch.cat([pooled, torch.ones(len(pooled), 1, dtype=torch.float64)], dim=1)


class LogReg(nn.Module):
    def __init__(self, n_classes: int = N_CLASSES, n_features: int = N_FEATURES):
        super().__init__()
        self.theta = nn.Parameter(torch.zeros(n_classes, n_features, dtype=torch.float64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x if x.dim() == 2 else features(x)
        return z @ self.theta.T


def objective(theta: torch.Tensor, z: torch.Tensor, y: torch.Tensor, l2: float) -> torch.Tensor:
    return F.cross_entropy(z @ theta.T, y, reduction="sum") + 0.5 * l2 * theta.pow(2).sum()


def gradient(theta: torch.Tensor, z: torch.Tensor, y: torch.Tensor, l2: float) -> torch.Tensor:
    """Analytic gradient of `objective`, same shape as theta."""
    residual = torch.softmax(z @ theta.T, dim=1) - F.one_hot(y, theta.shape[0]).to(z.dtype)
    return residual.T @ z + l2 * theta


def hessian(theta: torch.Tensor, z: torch.Tensor, l2: float, chunk: int = 4096) -> torch.Tensor:
    """Exact Hessian of `objective` w.r.t. theta flattened row-major (class-major).

    H = sum_n kron(diag(p_n) - p_n p_n^T, z_n z_n^T) + l2 * I, built block by block:
    block (k, l) = Z^T diag(w_kl) Z with w_kl = p_k * (delta_kl - p_l). Cost O(n * K^2 * d^2).
    Removal can subtract the forget set's part from a precomputed full-data Hessian.
    """
    k_cls, d = theta.shape
    h = torch.zeros(k_cls * d, k_cls * d, dtype=torch.float64)
    for start in range(0, len(z), chunk):
        zc = z[start : start + chunk]
        p = torch.softmax(zc @ theta.T, dim=1)
        for k in range(k_cls):
            for l_ in range(k, k_cls):
                w = p[:, k] * ((1.0 if k == l_ else 0.0) - p[:, l_])
                block = zc.T @ (w[:, None] * zc)
                h[k * d : (k + 1) * d, l_ * d : (l_ + 1) * d] += block
                if l_ != k:
                    h[l_ * d : (l_ + 1) * d, k * d : (k + 1) * d] += block.T
    return h + l2 * torch.eye(k_cls * d, dtype=torch.float64)


def hessian_flops(n: int, k: int, d: int) -> float:
    """FLOPs of `hessian`: K(K+1)/2 blocks Z^T diag(w) Z, 2 n d^2 each."""
    return 2.0 * n * d * d * k * (k + 1) / 2


def fit(model: LogReg, z: torch.Tensor, y: torch.Tensor, l2: float, tol: float = 1e-8,
        max_newton: int = 50, lbfgs_iter: int = 500) -> float:
    """Fit to the unique optimum: L-BFGS warm start, then damped Newton polishing.

    With a small l2 the problem is ill-conditioned: L-BFGS stops well short of the
    optimum and a full Newton step from there overshoots and diverges (seen on
    Fashion-MNIST at l2 = 1e-3). Backtracking on the objective keeps every Newton step
    a descent step; near the optimum the full step is accepted and convergence is
    quadratic. Returns the final gradient norm, which must be below `tol` for the
    retrained model to count as the exact oracle (gate in week 1).
    """
    theta = model.theta
    if lbfgs_iter > 0:
        opt = torch.optim.LBFGS([theta], lr=1.0, max_iter=lbfgs_iter, tolerance_grad=1e-12,
                                tolerance_change=1e-14, history_size=20,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = objective(theta, z, y, l2)
            loss.backward()
            return loss

        opt.step(closure)
    with torch.no_grad():
        f = float(objective(theta, z, y, l2))
        for _ in range(max_newton):
            g = gradient(theta, z, y, l2)
            gnorm = float(g.norm())
            if gnorm < tol:
                return gnorm
            step = torch.linalg.solve(hessian(theta, z, l2), g.flatten()).view_as(theta)
            decrement = float((g * step).sum())  # g^T H^-1 g > 0
            t = 1.0
            while True:  # Armijo backtracking; the slack absorbs float64 rounding in f
                f_new = float(objective(theta - t * step, z, y, l2))
                if f_new <= f - 1e-4 * t * decrement + 1e-12 * abs(f) or t < 1e-8:
                    break
                t *= 0.5
            theta -= t * step
            f = f_new
        return float(gradient(theta, z, y, l2).norm())
