"""Experiment configuration: schema, YAML loader and a stable config hash.

Shared module. Changing a field's meaning needs a decision record in docs/decisions/.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    arch: str = "cnn_small"  # "cnn_small" | "logreg"
    epochs: int = 20  # fixed at gate G0 (decision 0004); the same for originals and retrains
    lr: float = 0.05
    momentum: float = 0.9
    batch_size: int = 128
    weight_decay: float = 5e-4
    l2: float = 1.0  # logreg only (decision 0004): penalty on ALL parameters, biases included


@dataclass
class ForgetConfig:
    type: str = "random"  # "random" | "whole_class" | "atypical" | "dev"
    fraction: float = 0.01
    cls: int | None = None  # whole_class only


@dataclass
class MethodConfig:
    name: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class MonitorConfig:
    type: str = "mrs"
    match: list[str] = field(default_factory=lambda: ["class", "difficulty"])
    check_every: int = 50  # optimizer steps between checks
    patience: int = 2


@dataclass
class SyntheticConfig:
    n_train: int = 3000
    n_test: int = 600
    seed: int = 7


@dataclass
class ExperimentConfig:
    experiment: str
    dataset: str = "fashion_mnist"  # "fashion_mnist" | "synthetic"
    data_root: str = "data"
    splits: str | None = "splits/v1.json"
    synthetic: SyntheticConfig = field(default_factory=SyntheticConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    forget: ForgetConfig = field(default_factory=ForgetConfig)
    methods: list[MethodConfig] = field(default_factory=list)
    monitor: MonitorConfig | None = None
    seeds: list[int] = field(default_factory=lambda: [0])
    threads: int = 4
    primary_metric: str = "w1"  # forget-loss distance to retrain (decision 0006): w1 | ks
    timing_repeats: int = 1  # unlearning runs repeated; seconds = median (H4: 3 for the report)
    results_dir: str = "results"
    artifacts_dir: str = "artifacts"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _method(entry: dict[str, Any]) -> MethodConfig:
    entry = dict(entry)
    name = entry.pop("name")
    return MethodConfig(name=name, params=entry)


def from_dict(raw: dict[str, Any]) -> ExperimentConfig:
    raw = dict(raw)
    known = set(ExperimentConfig.__dataclass_fields__)
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    return ExperimentConfig(
        experiment=raw["experiment"],
        dataset=raw.get("dataset", "fashion_mnist"),
        data_root=raw.get("data_root", "data"),
        splits=raw.get("splits", "splits/v1.json"),
        synthetic=SyntheticConfig(**(raw.get("synthetic") or {})),
        model=ModelConfig(**(raw.get("model") or {})),
        forget=ForgetConfig(**(raw.get("forget") or {})),
        methods=[_method(m) for m in raw.get("methods", [])],
        monitor=MonitorConfig(**raw["monitor"]) if raw.get("monitor") else None,
        seeds=list(raw.get("seeds", [0])),
        threads=int(raw.get("threads", 4)),
        primary_metric=raw.get("primary_metric", "w1"),
        timing_repeats=int(raw.get("timing_repeats", 1)),
        results_dir=raw.get("results_dir", "results"),
        artifacts_dir=raw.get("artifacts_dir", "artifacts"),
    )


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, encoding="utf-8") as f:
        return from_dict(yaml.safe_load(f))


def stable_hash(obj: Any, length: int = 16) -> str:
    """Hash any JSON-serializable object independently of key order."""
    payload = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def config_hash(cfg: ExperimentConfig) -> str:
    return stable_hash(cfg.to_dict())
