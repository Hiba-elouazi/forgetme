"""Selective Synaptic Dampening (Foster, Schoepf & Brintrup, AAAI 2024). Owner: Hiba (stretch).

No training. Two importance passes give, per parameter, the mean over mini-batches of
the squared gradient of the batch-mean cross-entropy: once over the full training set
D = R + F (the retained batches, then the forget batches, unshuffled, one batch may span
both, as the authors' ConcatDataset) and once over F. A parameter is selected when its
forget importance exceeds alpha times its full-data importance, and is multiplied by
min(1, lam * full / forget), so weights only shrink:

    selected:  imp_F > alpha * imp_D,     theta <- theta * min(1, lam * imp_D / imp_F).

This follows the authors' code (github.com/if-loops/selective-synaptic-dampening, main,
src/ssd.py `calc_importance` and `modify_weight`, called as in
src/forget_random_strategies.py `ssd_tuning`), transcribed in tests/test_ssd.py; their
random-forgetting setting is alpha 10, lam 1, batch 128, exponent and bound 1 (fixed
here). The model is in eval mode for both passes, as theirs (ours has no batch norm or
dropout, so this changes nothing).

Cost: one forward-backward per example of each pass, counted 1 (no optimizer step, but a
backward pass all the same): |D| + |F| per request. The full-data importance does not
depend on the request, so a deployment could compute it once per original model, like
Newton removal's Hessian; it is recomputed and charged per request here, and the
breakdown keeps the two parts apart. There is no stopping decision, so MRS does not
apply: `monitor` is accepted and ignored.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from forgetme.data.datasets import ArrayDataset
from forgetme.evaluation.cost import CostRecord, measure
from forgetme.seeding import seed_everything
from forgetme.unlearning.base import UnlearnRequest, UnlearnResult


def _batches(parts: Sequence[ArrayDataset],
             batch_size: int) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Consecutive batches over the concatenation of `parts`, in order, the last partial,
    without copying the whole concatenation (only a batch that spans two parts)."""
    xs, ys, held = [], [], 0
    for part in parts:
        start = 0
        while start < len(part):
            take = min(batch_size - held, len(part) - start)
            xs.append(part.x[start:start + take])
            ys.append(part.y[start:start + take])
            held, start = held + take, start + take
            if held == batch_size:
                yield (xs[0], ys[0]) if len(xs) == 1 else (torch.cat(xs), torch.cat(ys))
                xs, ys, held = [], [], 0
    if held:
        yield (xs[0], ys[0]) if len(xs) == 1 else (torch.cat(xs), torch.cat(ys))


def importance(model: nn.Module, parts: Sequence[ArrayDataset], batch_size: int,
               cost: CostRecord, tag: str) -> list[torch.Tensor]:
    """Per parameter: the mean over mini-batches of the squared gradient of the batch-mean
    cross-entropy, over the concatenation of `parts` (see `_batches`)."""
    imps = [torch.zeros_like(p) for p in model.parameters()]
    n_batches = 0
    for x, y in _batches(parts, batch_size):
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), y).backward()
        for imp, p in zip(imps, model.parameters(), strict=True):
            if p.grad is not None:
                imp += p.grad.pow(2)
        n_batches += 1
        cost.add_train(len(y), tag)
    model.zero_grad(set_to_none=True)
    return [imp / float(n_batches) for imp in imps]


def dampen(model: nn.Module, full_imp: Sequence[torch.Tensor],
           forget_imp: Sequence[torch.Tensor], alpha: float, lam: float) -> int:
    """Scale the selected parameters in place; returns how many were selected."""
    n = 0
    with torch.no_grad():
        for p, d, f in zip(model.parameters(), full_imp, forget_imp, strict=True):
            loc = f > d.mul(alpha)
            factor = d.mul(lam)[loc].div(f[loc]).clamp(max=1.0)
            p[loc] = p[loc].mul(factor)
            n += int(loc.sum())
    return n


class SSD:
    name = "ssd"
    version = 1

    def __init__(self, alpha: float = 10.0, lam: float = 1.0, batch_size: int = 128,
                 threads: int | None = None):
        self.alpha, self.lam, self.batch_size, self.threads = alpha, lam, batch_size, threads

    def unlearn(self, req: UnlearnRequest, monitor=None) -> UnlearnResult:
        seed_everything(req.seed, self.threads)  # nothing is drawn; deterministic kernels
        model = copy.deepcopy(req.model)  # never modify the input model
        model.eval()
        cost = CostRecord()
        with measure(cost):
            full = importance(model, [req.retain, req.forget], self.batch_size, cost,
                              "importance_full")
            forget = importance(model, [req.forget], self.batch_size, cost,
                                "importance_forget")
            dampen(model, full, forget, self.alpha, self.lam)
        return UnlearnResult(model=model, cost=cost, stopped_by="closed_form")
