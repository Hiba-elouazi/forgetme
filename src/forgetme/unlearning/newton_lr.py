"""Newton-step removal for L2 logistic regression (Guo et al. 2020). Owner: Hiba (H3).

The objective is L_D(theta) = sum_{i in D} l_i(theta) + (l2 / 2) ||theta||^2, and the
original model sits at its optimum, so the retained objective L_R = L_D - sum_{i in F} l_i
has gradient -sum_F grad l_i there. One Newton step on L_R gives

    theta_U = theta_D + H_R^{-1} sum_{i in F} grad l_i(theta_D),   H_R = H_D - H_F,

with H_D the full-data Hessian (penalty included) precomputed ONCE per original model
and H_F the forget set's data Hessian, so a request costs O(n_F d^2 + d^3). This is the
uncertified variant: no loss perturbation and no residual budget (proposal section 5).
Cost is reported in FLOPs, split into the one-off precompute and the per-request part.
"""

from __future__ import annotations

import copy

import torch

from forgetme.evaluation.cost import CostRecord, measure
from forgetme.models.logreg import LogReg, features, gradient, hessian, hessian_flops
from forgetme.unlearning.base import UnlearnRequest, UnlearnResult


def newton_removal(theta: torch.Tensor, forget_grad_sum: torch.Tensor, h_full: torch.Tensor,
                   h_forget: torch.Tensor) -> torch.Tensor:
    """theta + (h_full - h_forget)^{-1} forget_grad_sum, via Cholesky (H_R is SPD)."""
    chol = torch.linalg.cholesky(h_full - h_forget)
    step = torch.cholesky_solve(forget_grad_sum.reshape(-1, 1), chol)
    return theta + step.view_as(theta)


class NewtonRemoval:
    name = "newton"

    def __init__(self, l2: float, h_full: torch.Tensor | None = None):
        self.l2 = l2
        self.h_full = h_full  # full-data Hessian at theta_D; built on first use if None
        self.precompute_cost = CostRecord()

    def precompute(self, model: LogReg, train_x: torch.Tensor) -> torch.Tensor:
        """Build H_D at theta_D once; later requests on this model reuse it."""
        with measure(self.precompute_cost), torch.no_grad():
            z = features(train_x)
            self.h_full = hessian(model.theta.detach(), z, self.l2)
            k, d = model.theta.shape
            self.precompute_cost.flops += hessian_flops(len(z), k, d)
        return self.h_full

    def unlearn(self, req: UnlearnRequest, monitor=None) -> UnlearnResult:
        if not isinstance(req.model, LogReg):
            raise TypeError("Newton removal is defined for the logistic-regression track only")
        if self.h_full is None:
            x_all = torch.cat([req.retain.x, req.forget.x])
            self.precompute(req.model, x_all)
        model = copy.deepcopy(req.model)
        cost = CostRecord()
        with measure(cost), torch.no_grad():
            theta = model.theta.detach()
            z_f = features(req.forget.x)
            k, d = theta.shape
            g_f = gradient(theta, z_f, req.forget.y, 0.0)  # data part only: no penalty
            h_f = hessian(theta, z_f, 0.0)
            model.theta.copy_(newton_removal(theta, g_f, self.h_full, h_f))
            p = k * d
            cost.flops += hessian_flops(len(z_f), k, d) + 4.0 * len(z_f) * p + p**3 / 3
        model.eval()
        return UnlearnResult(model=model, cost=cost, stopped_by="closed_form")
