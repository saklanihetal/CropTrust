"""Phase 2 training configuration (configs/decisions.md proposed settings, section 7)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainingConfig:
    img_size: int = 224
    batch_size: int = 64
    eval_batch_size: int = 128
    epochs: int = 12
    early_stopping_patience: int = 3
    optimizer: str = "adamw"
    lr: float = 1e-4
    warmup_epochs: int = 1
    scheduler: str = "cosine"
    seed: int = 42
    mixed_precision: bool = True
    num_workers: int = 4
    num_classes: int = 34
