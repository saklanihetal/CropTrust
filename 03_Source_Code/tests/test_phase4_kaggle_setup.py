"""Kaggle input discovery and data_root layout, on a fake /kaggle/input tree."""
import json

import numpy as np
import pandas as pd
import pytest

from croptrust.kaggle_setup import (build_data_root, find_checkpoints, find_dataset,
                                    find_phase3_caches, find_plantvillage_color)


@pytest.fixture
def kin(tmp_path):
    r = tmp_path / "input"
    for v in ("color", "grayscale"):
        for c in ("Apple___Apple_scab", "Tomato___healthy"):
            (r / "plantvillage-dataset" / v / c).mkdir(parents=True)
            (r / "plantvillage-dataset" / v / c / "a b.JPG").write_bytes(b"x")
    (r / "plant-pathology-2020-fgvc7" / "images").mkdir(parents=True)
    (r / "plant-pathology-2020-fgvc7" / "images" / "Train_0.jpg").write_bytes(b"x")
    (r / "cassava-leaf-disease-classification" / "train_images").mkdir(parents=True)
    (r / "digigreen-crop" / "data" / "images").mkdir(parents=True)
    (r / "coco-2017" / "val2017").mkdir(parents=True)
    for a in ("convnext", "vit"):
        d = r / f"croptrust-phase3-features" / a
        d.mkdir(parents=True)
        for f in ("logits.npy", "features.npy"):
            np.save(d / f, np.zeros((1, 2)))
        pd.DataFrame({"ood_group": ["id_test"]}).to_csv(d / "rows.csv", index=False)
        (d / "class_to_idx.json").write_text(json.dumps({"a": 0}))
    v = r / "croptrust-phase4-val" / "features_val" / "convnext"   # must NOT be taken for a Phase 3 cache
    v.mkdir(parents=True)
    for f in ("logits.npy", "features.npy"):
        np.save(v / f, np.zeros((1, 2)))
    pd.DataFrame({"ood_group": ["fit_val"]}).to_csv(v / "rows.csv", index=False)
    (v / "class_to_idx.json").write_text("{}")
    for name in ("croptrust-convnext-checkpoint", "croptrust-vit-checkpoint1"):
        (r / name).mkdir()
        (r / name / "best.pt").write_bytes(b"not loaded: the path names the arch")
    return r


def test_discovery(kin):
    assert find_plantvillage_color(kin) == kin / "plantvillage-dataset" / "color"
    ck = find_checkpoints(kin)
    assert ck["convnext"].parent.name == "croptrust-convnext-checkpoint"
    assert ck["vit"].parent.name == "croptrust-vit-checkpoint1"
    caches = find_phase3_caches(kin)
    assert set(caches) == {"convnext", "vit"}
    assert all(c.parent.name == "croptrust-phase3-features" for c in caches.values())
    assert find_dataset("plant_pathology_2020", kin) == kin / "plant-pathology-2020-fgvc7"
    assert find_dataset("cassava", kin) == kin / "cassava-leaf-disease-classification"
    assert find_dataset("digigreen", kin) == kin / "digigreen-crop" / "data"
    assert find_dataset("coco_val2017", kin) == kin / "coco-2017"


def test_build_data_root_matches_manifest_paths(kin, tmp_path):
    root = tmp_path / "data_root"
    build_data_root(root, find_plantvillage_color(kin), {"cassava": find_dataset("cassava", kin), "coco_val2017": None})
    assert (root / "plantvillage/raw/color/Apple___Apple_scab/a b.JPG").is_file()
    assert (root / "cassava/train_images").is_dir() and not (root / "coco_val2017").exists()
    build_data_root(root, find_plantvillage_color(kin))           # idempotent
    with pytest.raises(FileExistsError):
        build_data_root(root, kin / "plantvillage-dataset" / "grayscale")


def test_extract_features_dataset_resolves_through_symlinks(kin, tmp_path):
    """The Phase 3 extractor's own path resolver finds val images via the symlinked layout,
    including Kaggle's dropped spaces in file names."""
    pytest.importorskip("torch")
    from croptrust.extract_features import _OODManifestDataset

    root = tmp_path / "data_root"
    build_data_root(root, find_plantvillage_color(kin))
    (kin / "plantvillage-dataset/color/Tomato___healthy/a b.JPG").rename(kin / "plantvillage-dataset/color/Tomato___healthy/ab.JPG")
    df = pd.DataFrame({"rel_path": ["plantvillage/raw/color/Apple___Apple_scab/a b.JPG",
                                    "plantvillage/raw/color/Tomato___healthy/a b.JPG"], "label": ["x", "y"]})
    ds = _OODManifestDataset(df, root, {}, None)
    assert ds._resolve(df.rel_path[0]).name == "a b.JPG"
    assert ds._resolve(df.rel_path[1]).name == "ab.JPG"
