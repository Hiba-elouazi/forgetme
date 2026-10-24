"""Per-example losses and accuracy. Owner: Nourhane (N4)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from forgetme.data.datasets import ArrayDataset


@torch.no_grad()
def logits(model: nn.Module, data: ArrayDataset, batch: int = 2048) -> torch.Tensor:
    model.eval()
    return torch.cat([model(data.x[i : i + batch]) for i in range(0, len(data), batch)])


@torch.no_grad()
def per_example_loss(model: nn.Module, data: ArrayDataset) -> torch.Tensor:
    return F.cross_entropy(logits(model, data), data.y, reduction="none").double()


@torch.no_grad()
def accuracy(model: nn.Module, data: ArrayDataset) -> float:
    return float((logits(model, data).argmax(1) == data.y).double().mean())
