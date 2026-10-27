"""Fine-tuning on retained data only. Owner: Hiba (H2).

A baseline, labelled as such: it relies on catastrophic forgetting and carries no
forgetting guarantee. Each step is one retained batch.
"""

from __future__ import annotations

import torch.nn.functional as F

from forgetme.unlearning.iterative import IterativeUnlearner


class FineTune(IterativeUnlearner):
    name = "finetune"

    def step(self, model, opt, retain, forget, cost) -> None:
        x, y = retain.next()
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        cost.add_train(len(y), "retain")
