"""Phase 2: checkpoint save/resume for ConvNeXt-Tiny training.

Saves everything needed to resume training exactly between Kaggle sessions: model, optimizer,
scheduler and AMP scaler state, RNG states, epoch/history, class-to-index mapping and the
split metadata used (so a resumed run can be checked against the same splits).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def save_checkpoint(path: Path | str, *, model, optimizer, scheduler, scaler, epoch: int,
                     history: list[dict], class_to_idx: dict[str, int], split_csv_sha256: str,
                     config: dict, gpu_name: str, peak_gpu_memory_mb: float) -> None:
    import random

    import numpy as np
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "epoch": epoch,
        "history": history,
        "class_to_idx": class_to_idx,
        "split_csv_sha256": split_csv_sha256,
        "config": config,
        "gpu_name": gpu_name,
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
    }, path)


def load_checkpoint(path: Path | str, *, model, optimizer=None, scheduler=None, scaler=None,
                     map_location: str = "cpu") -> dict[str, Any]:
    import random

    import numpy as np
    import torch

    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and ckpt.get("optimizer_state_dict"):
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict"):
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict"):
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    rng = ckpt.get("rng_state") or {}
    if rng.get("python") is not None:
        random.setstate(rng["python"])
    if rng.get("numpy") is not None:
        np.random.set_state(rng["numpy"])
    if rng.get("torch") is not None:
        torch.set_rng_state(rng["torch"])
    if rng.get("torch_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["torch_cuda"])
    return ckpt
