"""Phase 4 Kaggle helpers: find attached inputs under /kaggle/input and build the `data_root`
folder layout that croptrust.extract_features expects (rel_path = '<dataset>/...').

Nothing here downloads anything; it only finds what is attached and creates symlinks.

Layout built under data_root (each entry is a symlink to the attached folder):
    plantvillage/raw/color/<class>/...      PlantVillage colour images
    plant_pathology_2020/images/...         (only needed to re-extract Phase 3)
    cassava/train_images/...                (only needed to re-extract Phase 3)
    digigreen/images/...                    (only needed to re-extract Phase 3)
    coco_val2017/val2017/...                (only needed to re-extract Phase 3)
"""
from __future__ import annotations

import os
from pathlib import Path

ARCHS = ("convnext", "vit")
# dataset -> (sub-folder that must exist inside the dataset folder, a file name that should be in it)
DATASET_MARKERS = {
    "plant_pathology_2020": ("images", "Train_0.jpg"),
    "cassava": ("train_images", None),
    "digigreen": ("images", None),
    "coco_val2017": ("val2017", None),
}


def _walk_dirs(root: Path, max_depth: int = 7):
    root = Path(root)
    base = len(root.parts)
    for dirpath, dirnames, _ in os.walk(root, followlinks=True):
        p = Path(dirpath)
        if len(p.parts) - base >= max_depth:
            dirnames[:] = []
        yield p, dirnames


def _arch_from_text(text: str) -> str | None:
    t = text.lower()
    hits = [a for a in ARCHS if a in t]
    return hits[0] if len(hits) == 1 else None


def _arch_from_checkpoint(path: Path) -> str | None:
    import torch

    sd = torch.load(path, map_location="cpu", weights_only=False).get("model_state_dict", {})
    keys = " ".join(list(sd)[:50])
    if "stages." in keys:
        return "convnext"
    if "blocks." in keys or "cls_token" in keys:
        return "vit"
    return None


def find_checkpoints(input_root: Path | str = "/kaggle/input") -> dict[str, Path]:
    """{arch: best.pt}. Uses the path name when it says 'vit' or 'convnext', otherwise opens
    the checkpoint and recognises the architecture from its weight names."""
    found: dict[str, Path] = {}
    for p in sorted(Path(input_root).rglob("*.pt")):
        arch = _arch_from_text(str(p)) or _arch_from_checkpoint(p)
        if arch and (arch not in found or p.name == "best.pt"):
            found[arch] = p
    return found


def find_phase3_caches(input_root: Path | str = "/kaggle/input") -> dict[str, Path]:
    """{arch: folder} for every attached folder holding logits.npy + features.npy + rows.csv
    + class_to_idx.json whose path names the architecture."""
    import pandas as pd

    out: dict[str, Path] = {}
    for p in sorted(Path(input_root).rglob("rows.csv")):
        d = p.parent
        if not all((d / f).exists() for f in ("logits.npy", "features.npy", "class_to_idx.json")):
            continue
        groups = set(pd.read_csv(p, usecols=["ood_group"])["ood_group"])
        if "id_test" not in groups:          # e.g. a validation-only cache (fit_val)
            continue
        arch = _arch_from_text(str(d))
        if arch:
            out.setdefault(arch, d)
    return out


def find_plantvillage_color(input_root: Path | str = "/kaggle/input") -> Path | None:
    """Folder whose sub-folders are the PlantVillage class folders (colour variant preferred)."""
    best = None
    for d, subdirs in _walk_dirs(input_root):
        if "Apple___Apple_scab" in subdirs and "Tomato___healthy" in subdirs:
            low = str(d).lower()
            if "grayscale" in low or "segmented" in low:
                continue
            if best is None or ("color" in low and "color" not in str(best).lower()):
                best = d
    return best


def find_dataset(name: str, input_root: Path | str = "/kaggle/input") -> Path | None:
    """Folder that contains the dataset's marker sub-folder. 'images' is a generic name, so
    Digital Green additionally requires 'digi' in the path (and Plant Pathology needs Train_0.jpg)."""
    sub, must = DATASET_MARKERS[name]
    for d, subdirs in _walk_dirs(input_root):
        if sub not in subdirs:
            continue
        if must is not None and not (d / sub / must).exists():
            continue
        if name == "digigreen" and "digi" not in str(d).lower():
            continue
        return d
    return None


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        if dst.is_symlink() and Path(os.readlink(dst)) == Path(src):
            return
        raise FileExistsError(f"{dst} already exists and points elsewhere; remove it first")
    dst.symlink_to(src, target_is_directory=True)


def build_data_root(data_root: Path | str, plantvillage_color: Path | None,
                    others: dict[str, Path | None] | None = None) -> dict[str, str]:
    """Create the symlink layout; returns {dataset: source} for what was linked."""
    data_root = Path(data_root)
    linked = {}
    if plantvillage_color is not None:
        _link(Path(plantvillage_color), data_root / "plantvillage" / "raw" / "color")
        linked["plantvillage"] = str(plantvillage_color)
    for name, src in (others or {}).items():
        if src is not None:
            _link(Path(src), data_root / name)
            linked[name] = str(src)
    return linked
