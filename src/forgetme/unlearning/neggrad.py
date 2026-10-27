"""NegGrad+: descent on retained data, ascent on forget data. Owner: Hiba (H2).

    L(theta) = beta * mean CE(retain batch) - (1 - beta) * mean CE(forget batch)

as defined by Kurmanji et al. (2023). Without a stopping rule the forget loss rises
without limit: this is the missing-targets problem the MRS contribution addresses.
Each step uses one retained batch and one forget batch.
"""

from __future__ import annotations

import torch.nn.functional as F

from forgetme.unlearning.iterative import IterativeUnlearner


class NegGradPlus(IterativeUnlearner):
    name = "neggrad_plus"

    def __init__(self, beta: float = 0.95, **kwargs):
        super().__init__(**kwargs)
        if not 0 <= beta <= 1:
            raise ValueError("beta must be in [0, 1]")
        self.beta = beta

    def step(self, model, opt, retain, forget, cost) -> None:
        xr, yr = retain.next()
        xf, yf = forget.next()
        loss = (self.beta * F.cross_entropy(model(xr), yr)
                - (1 - self.beta) * F.cross_entropy(model(xf), yf))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        cost.add_train(len(yr), "retain")
        cost.add_train(len(yf), "forget")
