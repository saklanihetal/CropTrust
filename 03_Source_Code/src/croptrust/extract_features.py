"""Phase 3: run a trained checkpoint once over the combined Phase 3 manifest
(reports/phase3/ood_manifest.csv) and cache logits + penultimate-layer features.

Every OOD scoring method (softmax, energy, k-NN, Mahalanobis) reads from this cache instead
of re-running the model, so each checkpoint only needs one GPU pass over the data.

Works for either architecture used in this project (configs/decisions.md, 2026-11-29):
ConvNeXt-Tiny or ViT-Small. Both are timm models, so the same forward_features /
forward_head(..., pre_logits=True) API gives logits and pre-classifier features generically.

Usage (Kaggle):
    python -m croptrust.extract_features \\
        --arch convnext --checkpoint reports/phase2/checkpoints/best.pt \\
        --data-root data_root_phase3 \\
        --ood-manifest reports/phase3/ood_manifest.csv \\
        --out-dir reports/phase3/features/convnext
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

ARCH_MODEL_NAMES = {
    "convnext": "convnext_tiny.fb_in22k_ft_in1k",
    "vit": "vit_small_patch16_224.augreg_in21k_ft_in1k",
}


def _normalize_whitespace(name: str) -> str:
    """See croptrust.dataset: some upload/zip pipelines drop whitespace from filenames."""
    return "".join(name.split())


class _OODManifestDataset(Dataset):
    """Generic image dataset over the combined Phase 3 manifest, resolving each row's
    `rel_path` under a single mounted `data_root` (a replica of the local `data/` folder
    layout). Falls back to a whitespace-normalized filename match, same as croptrust.dataset,
    since upload pipelines can alter filenames without changing which files exist."""

    def __init__(self, df: pd.DataFrame, data_root: Path, class_to_idx: dict[str, int], transform):
        self.df = df.reset_index(drop=True)
        self.data_root = Path(data_root)
        self.class_to_idx = class_to_idx
        self.transform = transform
        self._index_cache: dict[str, dict[str, Path]] = {}

    def __len__(self) -> int:
        return len(self.df)

    def _resolve(self, rel_path: str) -> Path:
        exact = self.data_root / rel_path
        if exact.is_file():
            return exact
        parent_key = str(Path(rel_path).parent)
        filename = Path(rel_path).name
        if parent_key not in self._index_cache:
            parent_dir = self.data_root / parent_key
            idx = {}
            if parent_dir.is_dir():
                for f in parent_dir.iterdir():
                    if f.is_file():
                        idx[_normalize_whitespace(f.name)] = f
            self._index_cache[parent_key] = idx
        hit = self._index_cache[parent_key].get(_normalize_whitespace(filename))
        if hit is not None:
            return hit
        raise FileNotFoundError(f"'{rel_path}' not found under {self.data_root} "
                                 f"(exact or whitespace-normalized match).")

    def __getitem__(self, idx: int):
        from PIL import Image

        row = self.df.iloc[idx]
        img = Image.open(self._resolve(row["rel_path"])).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = self.class_to_idx.get(row["label"], -1) if isinstance(row["label"], str) else -1
        return img, label, idx


def _build_model(arch: str, num_classes: int, checkpoint_path: Path):
    import timm
    import torch

    model_name = ARCH_MODEL_NAMES[arch]
    model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    class_to_idx = ckpt["class_to_idx"]
    return model, class_to_idx


def extract(arch: str, checkpoint_path: Path, ood_manifest_path: Path, data_root: Path,
            out_dir: Path, img_size: int = 224, batch_size: int = 128, num_workers: int = 4):
    import torch

    from croptrust.dataset import build_transforms

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU detected. Feature extraction runs on Kaggle with a GPU, same as training.")
    device = "cuda"

    model, class_to_idx = _build_model(arch, num_classes=34, checkpoint_path=checkpoint_path)
    model = model.to(device).eval()

    df = pd.read_csv(ood_manifest_path)
    ds = _OODManifestDataset(df, data_root, class_to_idx, build_transforms(img_size, train=False))
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False,
                                          num_workers=num_workers, pin_memory=True)

    all_logits, all_feats, all_rows = [], [], []
    with torch.inference_mode():
        for images, labels, row_idx in loader:
            images = images.to(device, non_blocking=True)
            feats = model.forward_features(images)
            logits = model.forward_head(feats)
            pooled = model.forward_head(feats, pre_logits=True)
            all_logits.append(logits.float().cpu().numpy())
            all_feats.append(pooled.float().cpu().numpy())
            all_rows.append(row_idx.numpy())

    logits = np.concatenate(all_logits, axis=0)
    feats = np.concatenate(all_feats, axis=0)
    row_order = np.concatenate(all_rows, axis=0)
    ordered_df = df.iloc[row_order].reset_index(drop=True)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "logits.npy", logits)
    np.save(out_dir / "features.npy", feats)
    ordered_df.to_csv(out_dir / "rows.csv", index=False)
    import json
    (out_dir / "class_to_idx.json").write_text(json.dumps(class_to_idx, indent=2), encoding="utf-8")
    print(f"Wrote {logits.shape[0]:,} rows: logits {logits.shape}, features {feats.shape} to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=sorted(ARCH_MODEL_NAMES), required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--ood-manifest", type=Path, default=Path("reports/phase3/ood_manifest.csv"))
    ap.add_argument("--data-root", type=Path, required=True,
                     help="Mounted root replicating the local data/ folder layout (dataset/... subfolders).")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    extract(args.arch, args.checkpoint, args.ood_manifest, args.data_root, args.out_dir,
            args.img_size, args.batch_size, args.num_workers)
