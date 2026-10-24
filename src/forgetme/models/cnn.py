"""Small CNN for Fashion-MNIST. Owner: Hiba (H1).

conv 3x3 pad 1 (32) -> ReLU -> max-pool -> conv 3x3 pad 1 (64) -> ReLU -> max-pool
-> dense 128 -> ReLU -> dense 10. Exactly 421,642 parameters (tested).
"""

from __future__ import annotations

import torch
from torch import nn


class SmallCNN(nn.Module):
    def __init__(self, n_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
