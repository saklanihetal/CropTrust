import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from croptrust.dataset import PlantVillageIndist, build_transforms
from croptrust.vit import build_vit_small
from croptrust.checkpoint import save_checkpoint, load_checkpoint


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_scheduler(optimizer, warmup_epochs, epochs, steps_per_epoch):
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = epochs * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        import math
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def run_epoch(model, loader, optimizer, scaler, scheduler, train):
    model.train(train)
    total_loss, total_correct, total = 0.0, 0, 0

    for images, labels in loader:
        images = images.cuda(non_blocking=True)
        labels = labels.cuda(non_blocking=True)

        with torch.set_grad_enabled(train):
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(images)
                loss = F.cross_entropy(logits, labels)

            if train:
                optimizer.zero_grad(set_to_none=True)
                old_scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                # Do not advance the scheduler if AMP skipped the optimizer step.
                if scaler.get_scale() >= old_scale:
                    scheduler.step()

        total_loss += loss.item() * images.size(0)
        total_correct += (logits.argmax(1) == labels).sum().item()
        total += images.size(0)

    return total_loss / total, total_correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plantvillage-root", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path,
                        default=Path("reports/splits/plantvillage_indist_splits.csv"))
    parser.add_argument("--out-dir", type=Path,
                        default=Path("reports/phase2/vit_small"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("GPU required. Enable GPU in Kaggle settings.")

    device = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    set_seed(42)

    epochs = 12
    batch_size = 32
    eval_batch_size = 64
    workers = 4
    learning_rate = 1e-4
    patience = 3

    print("GPU:", gpu_name)
    print("Building datasets...", flush=True)

    train_ds = PlantVillageIndist(
        args.split_csv, args.plantvillage_root, "train",
        transform=build_transforms(224, train=True)
    )

    val_ds = PlantVillageIndist(
        args.split_csv, args.plantvillage_root, "val",
        transform=build_transforms(224, train=False),
        class_to_idx=train_ds.class_to_idx
    )

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=workers, pin_memory=True, drop_last=True
    )

    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=eval_batch_size, shuffle=False,
        num_workers=workers, pin_memory=True
    )

    print("Train:", len(train_ds), "Validation:", len(val_ds))
    print("Classes:", len(train_ds.class_to_idx))

    print("Loading pretrained ViT-Small...", flush=True)
    model = build_vit_small(num_classes=34).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = build_scheduler(
        optimizer, 1, epochs, len(train_loader)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    last_path = args.out_dir / "last.pt"
    best_path = args.out_dir / "best.pt"

    start_epoch = 0
    history = []
    best_val_acc = -1.0
    no_improvement = 0

    if args.resume and last_path.is_file():
        ckpt = load_checkpoint(
            last_path, model=model, optimizer=optimizer,
            scheduler=scheduler, scaler=scaler
        )
        start_epoch = ckpt["epoch"] + 1
        history = ckpt["history"]
        best_val_acc = max(
            (item["val_acc"] for item in history), default=-1.0
        )
        print("Resuming at epoch", start_epoch + 1)

    split_sha = sha256_file(args.split_csv)

    for epoch in range(start_epoch, epochs):
        start = time.time()
        torch.cuda.reset_peak_memory_stats()

        train_loss, train_acc = run_epoch(
            model, train_loader, optimizer, scaler, scheduler, True
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, optimizer, scaler, scheduler, False
        )

        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "seconds": time.time() - start,
            "peak_gpu_memory_mb": peak_mb,
        }
        history.append(record)
        print(json.dumps(record), flush=True)

        config = {
            "model": "ViT-Small",
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "img_size": 224,
            "num_classes": 34,
        }

        save_checkpoint(
            last_path, model=model, optimizer=optimizer,
            scheduler=scheduler, scaler=scaler, epoch=epoch,
            history=history, class_to_idx=train_ds.class_to_idx,
            split_csv_sha256=split_sha, config=config,
            gpu_name=gpu_name, peak_gpu_memory_mb=peak_mb
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improvement = 0
            save_checkpoint(
                best_path, model=model, optimizer=optimizer,
                scheduler=scheduler, scaler=scaler, epoch=epoch,
                history=history, class_to_idx=train_ds.class_to_idx,
                split_csv_sha256=split_sha, config=config,
                gpu_name=gpu_name, peak_gpu_memory_mb=peak_mb
            )
        else:
            no_improvement += 1

        if no_improvement >= patience:
            print("Early stopping triggered.")
            break

    print("Training complete.")
    print("Best validation accuracy:", round(best_val_acc, 4))
    print("Best checkpoint:", best_path)


if __name__ == "__main__":
    main()
