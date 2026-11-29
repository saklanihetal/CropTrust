"""Phase 2: ConvNeXt-Tiny training loop for the 34-class in-distribution PlantVillage split.

Must run on a GPU (Kaggle). Refuses to silently fall back to CPU training. Resumable between
Kaggle sessions via --resume (reads last.pt and continues from the saved epoch/optimizer/
scheduler/scaler/RNG state).

Usage (Kaggle):
    python -m croptrust.train --plantvillage-root /kaggle/input/<your-dataset>/plantvillage \\
        --split-csv reports/splits/plantvillage_indist_splits.csv --out-dir reports/phase2/checkpoints
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

from croptrust.checkpoint import load_checkpoint, save_checkpoint
from croptrust.dataset import PlantVillageIndist, build_transforms
from croptrust.model import build_convnext_tiny
from croptrust.training_config import TrainingConfig


def _require_gpu():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No GPU detected. This project never trains silently on CPU (configs/decisions.md). "
            "Run this on Kaggle: Notebook settings -> Accelerator -> GPU T4 x2, Internet -> On, "
            "then re-run this script in that notebook."
        )
    return torch.cuda.get_device_name(0)


def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _build_scheduler(optimizer, warmup_epochs: int, total_epochs: int, steps_per_epoch: int):
    import torch

    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = total_epochs * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        import math
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def run_epoch(model, loader, optimizer, scaler, scheduler, device, train: bool):
    import torch
    import torch.nn.functional as F

    model.train(train)
    total_loss, total_correct, total_n = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            with torch.autocast(device_type="cuda", enabled=scaler is not None):
                logits = model(images)
                loss = F.cross_entropy(logits, labels)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                scheduler.step()
        total_loss += loss.item() * images.size(0)
        total_correct += (logits.argmax(1) == labels).sum().item()
        total_n += images.size(0)
    return total_loss / total_n, total_correct / total_n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plantvillage-root", type=Path, required=True,
                     help="Folder containing raw/<variant>/<class>/<file> (e.g. a mounted Kaggle Dataset).")
    ap.add_argument("--split-csv", type=Path, default=Path("reports/splits/plantvillage_indist_splits.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("reports/phase2/checkpoints"))
    ap.add_argument("--variant", default="color")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    import torch

    cfg = TrainingConfig()
    gpu_name = _require_gpu()
    _set_seed(cfg.seed)
    device = "cuda"

    train_tf = build_transforms(cfg.img_size, train=True)
    eval_tf = build_transforms(cfg.img_size, train=False)
    train_ds = PlantVillageIndist(args.split_csv, args.plantvillage_root, "train", args.variant, train_tf)
    val_ds = PlantVillageIndist(args.split_csv, args.plantvillage_root, "val", args.variant, eval_tf,
                                 class_to_idx=train_ds.class_to_idx)

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                                                num_workers=cfg.num_workers, pin_memory=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=cfg.eval_batch_size, shuffle=False,
                                              num_workers=cfg.num_workers, pin_memory=True)

    model = build_convnext_tiny(num_classes=cfg.num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    scheduler = _build_scheduler(optimizer, cfg.warmup_epochs, cfg.epochs, len(train_loader))
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.mixed_precision)

    start_epoch = 0
    history: list[dict] = []
    best_val_acc = -1.0
    epochs_without_improvement = 0
    last_path = args.out_dir / "last.pt"
    best_path = args.out_dir / "best.pt"

    if args.resume and last_path.is_file():
        ckpt = load_checkpoint(last_path, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler)
        start_epoch = ckpt["epoch"] + 1
        history = ckpt["history"]
        best_val_acc = max((h["val_acc"] for h in history), default=-1.0)
        print(f"Resumed from {last_path} at epoch {start_epoch}")

    split_sha = _sha256_of(args.split_csv)
    torch.cuda.reset_peak_memory_stats()

    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, optimizer, scaler, scheduler, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, optimizer, scaler, scheduler, device, train=False)
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        elapsed = time.time() - t0

        record = {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                   "val_loss": val_loss, "val_acc": val_acc, "seconds": elapsed,
                   "peak_gpu_memory_mb": peak_mb}
        history.append(record)
        print(json.dumps(record))

        config_dict = {k: getattr(cfg, k) for k in cfg.__dataclass_fields__}
        save_checkpoint(last_path, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                         epoch=epoch, history=history, class_to_idx=train_ds.class_to_idx,
                         split_csv_sha256=split_sha, config=config_dict, gpu_name=gpu_name,
                         peak_gpu_memory_mb=peak_mb)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_without_improvement = 0
            save_checkpoint(best_path, model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler,
                             epoch=epoch, history=history, class_to_idx=train_ds.class_to_idx,
                             split_csv_sha256=split_sha, config=config_dict, gpu_name=gpu_name,
                             peak_gpu_memory_mb=peak_mb)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.early_stopping_patience:
                print(f"Early stopping at epoch {epoch} (no val_acc improvement for "
                      f"{cfg.early_stopping_patience} epochs)")
                break

    print(f"Done. GPU: {gpu_name}. Best val_acc: {best_val_acc:.4f}. "
          f"Checkpoints in {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    raise SystemExit(main())
