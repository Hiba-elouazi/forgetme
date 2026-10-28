"""SCRUB (Kurmanji et al., 2023). Owner: Hiba (H5).

The student starts as a copy of the original model; the teacher is a frozen copy.
Each epoch over the retained set begins, for the first `max_epochs` epochs, with one
pass of max-steps over the forget set, every forget example once:

    max-step on a forget batch:    minimize  -KL_T(teacher || student)
    min-step on a retained batch:  minimize  gamma * CE(student, y) + alpha * KL_T(teacher || student)

KL_T is the temperature-T distillation divergence scaled by T^2, as in the authors'
code. The defaults (alpha 0.001, gamma 0.99, T 4, lr 5e-4, SGD with momentum 0.9 and
weight decay 5e-4) follow their large-scale configuration (github.com/meghdadk/SCRUB,
commit 98ffb11, `train_distill` and large_scale_unlearning.ipynb); our steps are checked
against a transcription of that loop (tests/test_unlearning.py, H5). Their loaders use a
forget batch of 512 and a retained batch of 256; ours default to 128 for every method,
and `forget_batch_size` / `batch_size` reproduce theirs. In the runner, `epochs` is the
total number of epochs over the retained set and `max_epochs` the number that start with
max-steps (their sgda_epochs and msteps). Teacher outputs are forward-only passes (1/3).

Version 2 (decision 0013): the max pass visits every forget example once. Version 1 drew
it from the endless stream, which drops a pass's last partial batch and reshuffles, so at
500 forget examples it reached about 83% of them.

SCRUB+R (rewind to the checkpoint whose forget error matches a validation error) is a
stopping arm, read off the checkpoints by `calibrate.arms.scrub_r_select`.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn

from forgetme.unlearning.iterative import IterativeUnlearner


def distill_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
               temperature: float) -> torch.Tensor:
    log_p_s = F.log_softmax(student_logits / temperature, dim=1)
    p_t = F.softmax(teacher_logits / temperature, dim=1)
    kl = F.kl_div(log_p_s, p_t, reduction="sum") * temperature**2
    return kl / len(student_logits)


class Scrub(IterativeUnlearner):
    name = "scrub"
    version = 2  # max pass over all of F (decision 0013)

    def __init__(self, max_epochs: int = 3, alpha: float = 0.001, gamma: float = 0.99,
                 temperature: float = 4.0, lr: float = 5e-4, **kwargs):
        super().__init__(lr=lr, **kwargs)
        self.max_epochs, self.alpha, self.gamma = max_epochs, alpha, gamma
        self.temperature = temperature

    def begin(self, req, model: nn.Module) -> None:
        self.teacher = copy.deepcopy(req.model).eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self._t = 0

    def _teacher(self, x: torch.Tensor, cost, tag: str) -> torch.Tensor:
        with torch.no_grad():
            out = self.teacher(x)
        cost.add_forward(len(x), tag)
        return out

    def step(self, model, opt, retain, forget, cost) -> None:
        # an epoch is ceil(n / bs) steps (387 on dev), as in the authors' DataLoader; the
        # retained stream yields floor(n / bs) full batches per permutation (386), so epoch
        # 2's max pass starts one batch into the second permutation (negligible)
        steps_per_epoch = math.ceil(len(retain.data) / retain.batch_size)
        if self._t % steps_per_epoch == 0 and self._t // steps_per_epoch < self.max_epochs:
            for xf, _ in forget.full_pass():
                loss = -distill_kl(model(xf), self._teacher(xf, cost, "teacher_forget"),
                                   self.temperature)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                cost.add_train(len(xf), "forget")
        xr, yr = retain.next()
        logits = model(xr)
        loss = (self.gamma * F.cross_entropy(logits, yr)
                + self.alpha * distill_kl(logits, self._teacher(xr, cost, "teacher_retain"),
                                          self.temperature))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        cost.add_train(len(yr), "retain")
        self._t += 1
