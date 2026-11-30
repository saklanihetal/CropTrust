"""Phase 2: PyTorch Dataset for the PlantVillage in-distribution split.

Reads reports/splits/plantvillage_indist_splits.csv (built by croptrust.splits) and loads
images from "<plantvillage_root>/raw/<variant>/<image_id>". Never loads images from any
other dataset for training (configs/decisions.md: PlantVillage is the only training dataset).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(img_size: int = 224, train: bool = True):
    import torchvision.transforms as T

    if train:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return T.Compose([
        T.Resize(int(img_size * 1.14)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def _normalize_whitespace(name: str) -> str:
    """Strip ALL whitespace. Some upload/zip pipelines (e.g. Kaggle's dataset uploader) drop
    or alter whitespace in filenames (observed: a trailing space right before the extension
    disappears, e.g. "...copy .jpg" -> "...copy.jpg"), so exact manifest names can drift from
    what's actually on disk even though no files are added or removed. Stripping whitespace
    entirely (not just collapsing runs of it) matches both the original and the altered name."""
    return "".join(name.split())


class PlantVillageIndist(Dataset):
    """One split ("train"/"val"/"calib"/"test") of the 34-class in-distribution pool."""

    def __init__(self, split_csv: Path | str, plantvillage_root: Path | str, split: str,
                 variant: str = "color", transform=None, class_to_idx: dict[str, int] | None = None):
        df = pd.read_csv(split_csv)
        self.df = df[df["split"] == split].reset_index(drop=True)
        if len(self.df) == 0:
            raise ValueError(f"split '{split}' has 0 rows in {split_csv}")
        self.root = Path(plantvillage_root) / "raw" / variant
        self.transform = transform
        classes = sorted(df["label"].unique())
        self.class_to_idx = class_to_idx or {c: i for i, c in enumerate(classes)}
        self._by_normalized_name = self._index_root()

    def _index_root(self) -> dict[str, Path]:
        """One-time walk of the mounted image folder, keyed by whitespace-normalized
        "<class>/<filename>" so lookups survive filename drift from upload/zip pipelines."""
        index: dict[str, Path] = {}
        for class_dir in self.root.iterdir():
            if not class_dir.is_dir():
                continue
            for f in class_dir.iterdir():
                if f.is_file():
                    key = f"{class_dir.name}/{_normalize_whitespace(f.name)}"
                    index[key] = f
        return index

    def __len__(self) -> int:
        return len(self.df)

    def _resolve(self, image_id: str) -> Path:
        exact = self.root / image_id
        if exact.is_file():
            return exact
        key = _normalize_whitespace(image_id)
        hit = self._by_normalized_name.get(key)
        if hit is not None:
            return hit
        raise FileNotFoundError(
            f"'{image_id}' not found under {self.root} (exact or whitespace-normalized match). "
            f"Check that the PlantVillage image folder is mounted at {self.root.parent.parent} "
            f"(e.g. a Kaggle Dataset input)."
        )

    def __getitem__(self, idx: int):
        from PIL import Image

        row = self.df.iloc[idx]
        path = self._resolve(row["image_id"])
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = self.class_to_idx[row["label"]]
        return img, label
