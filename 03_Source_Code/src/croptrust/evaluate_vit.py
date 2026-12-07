import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from croptrust.dataset import PlantVillageIndist, build_transforms
from croptrust.vit import build_vit_small


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plantvillage-root", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("GPU required.")

    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False
    )

    class_to_idx = checkpoint["class_to_idx"]
    model = build_vit_small(
        num_classes=len(class_to_idx), pretrained=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.cuda().eval()

    test_ds = PlantVillageIndist(
        args.split_csv,
        args.plantvillage_root,
        "test",
        transform=build_transforms(224, train=False),
        class_to_idx=class_to_idx,
    )

    loader = torch.utils.data.DataLoader(
        test_ds, batch_size=64, shuffle=False,
        num_workers=4, pin_memory=True
    )

    all_labels, all_predictions = [], []
    total_loss, total = 0.0, 0

    with torch.inference_mode():
        for images, labels in loader:
            images = images.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(images)
                loss = F.cross_entropy(logits, labels)

            total_loss += loss.item() * images.size(0)
            total += images.size(0)

            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(logits.argmax(1).cpu().tolist())

    names = [
        name for name, idx in sorted(
            class_to_idx.items(), key=lambda item: item[1]
        )
    ]

    report = classification_report(
        all_labels, all_predictions,
        labels=list(range(len(names))),
        target_names=names,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        all_labels, all_predictions,
        labels=list(range(len(names)))
    )

    accuracy = accuracy_score(all_labels, all_predictions)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(matrix, index=names, columns=names).to_csv(
        args.out_dir / "confusion_matrix.csv"
    )

    with open(args.out_dir / "classification_report.json", "w") as f:
        json.dump(report, f, indent=2)

    summary = {
        "model": "ViT-Small",
        "test_images": total,
        "test_accuracy": float(accuracy),
        "test_loss": float(total_loss / total),
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
    }

    with open(args.out_dir / "test_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("TEST RESULTS")
    print(json.dumps(summary, indent=2))
    print("Results saved to:", args.out_dir)


if __name__ == "__main__":
    main()
