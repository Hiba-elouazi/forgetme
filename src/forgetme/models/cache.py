"""Content-addressed model cache. Owner: Hiba (H1).

A model is stored under the hash of everything that determines it (config, seed,
split version, forget-set ids, code version). The runner asks the cache before
training, so re-running an experiment never retrains an existing model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from forgetme.config import stable_hash


class ModelCache:
    def __init__(self, root: str | Path = "artifacts/models"):
        self.root = Path(root)

    @staticmethod
    def key(spec: dict[str, Any]) -> str:
        return stable_hash(spec, length=24)

    def path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.pt"

    def has(self, key: str) -> bool:
        return self.path(key).exists()

    def save(self, key: str, model: nn.Module, meta: dict[str, Any]) -> Path:
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save({"state_dict": model.state_dict(), "meta": meta}, tmp)
        tmp.replace(path)  # atomic: a killed run never leaves a half-written model
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        return path

    def load(self, key: str, model: nn.Module) -> tuple[nn.Module, dict[str, Any]]:
        blob = torch.load(self.path(key), map_location="cpu", weights_only=False)
        model.load_state_dict(blob["state_dict"])
        model.eval()
        return model, blob["meta"]
