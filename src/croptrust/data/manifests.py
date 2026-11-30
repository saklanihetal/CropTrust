"""Build one manifest table per dataset with a shared schema.

Every row is one image file that actually exists on disk (or is referenced by the dataset's
label file - in that case `exists=False` is recorded instead of silently dropping it).

Shared columns
--------------
dataset      dataset key (see config.DATASETS)
image_id     dataset-specific identifier (file name or id column)
path         absolute path to the image file
exists       file present on disk
labelled     whether a ground-truth label is published for this image
label        primary class string used for single-label classification (None if unlabelled
             or if the image has several diagnoses)
label_raw    the label exactly as published (Cassava integer, Plant Pathology one-hot row,
             Digital Green diagnosis string per expert row, PlantVillage folder name)
crop         crop species (normalised lower-case)
condition    condition / disease string as published
n_labels     number of distinct diagnoses attached to the image
group_id     leakage-group identifier if the dataset publishes one (PlantVillage leaf id);
             images sharing a group_id must never be split across train and test
site         the finest location field the dataset actually publishes (e.g. Indian state);
             None when the dataset has none. This is NEVER a farm identifier.
split_hint   train / test_unlabelled as published
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from croptrust.config import DATASETS

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
COLUMNS = ["dataset", "image_id", "path", "exists", "labelled", "label", "label_raw", "crop", "condition",
           "n_labels", "group_id", "site", "source_code", "split_hint", "leaf_mapped"]


class DatasetMissing(FileNotFoundError):
    """Raised when a dataset's files are not on disk. Never replaced with substitute data."""


def _finish(df: pd.DataFrame, key: str, extra: tuple[str, ...] = ()) -> pd.DataFrame:
    df["dataset"] = key
    for c in COLUMNS:
        if c not in df:
            df[c] = None
    df["exists"] = df["path"].map(lambda p: Path(p).is_file())
    return df[COLUMNS + [c for c in extra if c in df]].reset_index(drop=True)


def _require(path: Path, key: str) -> Path:
    if not path.exists():
        raise DatasetMissing(f"[{key}] expected {path} - run scripts/download_data.py {key}")
    return path


# ----------------------------------------------------------------------------- Cassava
def cassava_manifest(root: Path | None = None) -> pd.DataFrame:
    key = "cassava"
    root = Path(root or DATASETS[key].local_dir)
    train = pd.read_csv(_require(root / "train.csv", key))
    names = json.loads(_require(root / "label_num_to_disease_map.json", key).read_text())
    names = {int(k): v for k, v in names.items()}
    df = pd.DataFrame({
        "image_id": train["image_id"],
        "path": [str(root / "train_images" / i) for i in train["image_id"]],
        "labelled": True,
        "label": train["label"].map(names),
        "label_raw": train["label"].astype(str),
        "crop": "cassava",
        "condition": train["label"].map(names),
        "n_labels": 1,
        "split_hint": "train",
    })
    test_dir = root / "test_images"
    if test_dir.is_dir():
        tests = sorted(p for p in test_dir.iterdir() if p.suffix.lower() in IMG_EXT)
        df = pd.concat([df, pd.DataFrame({"image_id": [p.name for p in tests], "path": [str(p) for p in tests],
                                          "labelled": False, "crop": "cassava", "split_hint": "test_unlabelled"})])
    df.attrs["extra_columns"] = sorted(set(train.columns) - {"image_id", "label"})
    df.attrs["label_file_columns"] = list(train.columns)
    return _finish(df, key)


# ------------------------------------------------------------------ Plant Pathology 2020
PP_CLASSES = ["healthy", "multiple_diseases", "rust", "scab"]


def plant_pathology_manifest(root: Path | None = None) -> pd.DataFrame:
    key = "plant_pathology_2020"
    root = Path(root or DATASETS[key].local_dir)
    train = pd.read_csv(_require(root / "train.csv", key))
    onehot = train[PP_CLASSES].to_numpy()
    row_sums = onehot.sum(1)
    label = [PP_CLASSES[r.argmax()] if s == 1 else None for r, s in zip(onehot, row_sums)]
    df = pd.DataFrame({
        "image_id": train["image_id"],
        "path": [str(root / "images" / f"{i}.jpg") for i in train["image_id"]],
        "labelled": True,
        "label": label,
        "label_raw": [",".join(f"{c}={int(v)}" for c, v in zip(PP_CLASSES, r)) for r in onehot],
        "crop": "apple",
        "condition": label,
        "n_labels": row_sums,
        "split_hint": "train",
    })
    test_csv = root / "test.csv"
    if test_csv.exists():
        test = pd.read_csv(test_csv)
        df = pd.concat([df, pd.DataFrame({"image_id": test["image_id"],
                                          "path": [str(root / "images" / f"{i}.jpg") for i in test["image_id"]],
                                          "labelled": False, "crop": "apple", "split_hint": "test_unlabelled"})])
    df.attrs["label_file_columns"] = list(train.columns)
    return _finish(df, key)


# ------------------------------------------------------------------------ Digital Green
def digigreen_manifest(root: Path | None = None) -> pd.DataFrame:
    """One row per image. Multiple expert rows for the same image are merged; the audit keeps
    the raw annotation table separately to measure inter-expert agreement."""
    key = "digigreen"
    root = Path(root or DATASETS[key].local_dir)
    ann_path = root / "annotations.csv"
    if not ann_path.exists() and (root / "annotations.parquet").exists():
        ann = pd.read_parquet(root / "annotations.parquet")
    else:
        ann = pd.read_csv(_require(ann_path, key))
    ann = ann.copy()
    ann["diag_set"] = ann["diagnosis"].fillna("").map(
        lambda s: tuple(sorted({d.strip() for d in str(s).split(";") if d.strip()})))

    rows = []
    for img, g in ann.groupby("image_file", sort=True):
        diags = sorted({d for t in g["diag_set"] for d in t})
        crops = sorted({str(c).strip().lower() for c in g["crop"].dropna()})
        rows.append({
            "image_id": img,
            "path": str(root / img) if "/" in str(img) else str(root / "images" / img),
            "labelled": True,
            "label": diags[0] if len(diags) == 1 else None,
            "label_raw": " || ".join(str(x) for x in g["diagnosis"]),
            "crop": crops[0] if len(crops) == 1 else "|".join(crops),
            "condition": ";".join(diags),
            "n_labels": len(diags),
            "site": "|".join(sorted({f"{c}/{s}" for c, s in zip(g.get("country", [None] * len(g)),
                                                                      g.get("state", [None] * len(g)))})),
            "split_hint": "train",
            "n_annotations": len(g),
            "experts_agree": g["diag_set"].nunique() == 1,
        })
    df = pd.DataFrame(rows)
    out = _finish(df, key)
    out["n_annotations"] = df["n_annotations"].values
    out["experts_agree"] = df["experts_agree"].values
    out.attrs["label_file_columns"] = list(pd.read_csv(ann_path, nrows=0).columns) if ann_path.exists() else list(ann.columns)
    out.attrs["annotations"] = ann
    return out


# ------------------------------------------------------------------------- PlantVillage
def _pv_image_identifier(file_name: str) -> str:
    """Same normalisation as the dataset author's loader (plant_village.py, _generate_examples)."""
    ident = file_name.replace("_final_masked", "")
    if "___" in ident:
        ident = ident.split("___")[-1]
    ident = ident.split("copy")[0]
    for ext in (".jpg", ".JPG", ".png", ".PNG"):
        ident = ident.replace(ext, "")
    return ident.strip()


def _pv_leaf_id(file_name: str, class_name: str, leaf_map: dict) -> tuple[str, bool]:
    ident = _pv_image_identifier(file_name)
    sugg = leaf_map.get(ident.lower().strip())
    if sugg:
        if len(sugg) == 1:
            return sugg[0], True
        for s in sugg:
            if class_name in s:
                return s, True
    return f"fallback_{class_name}_{ident}", False


def plantvillage_manifest(root: Path | None = None, variant: str = "color") -> pd.DataFrame:
    key = "plantvillage"
    root = Path(root or DATASETS[key].local_dir)
    img_root = _require(root / "raw" / variant, key)
    map_path = root / "leaf_grouping" / "leaf-map.json"
    leaf_map = json.loads(map_path.read_text()) if map_path.exists() else {}

    rows = []
    for cls_dir in sorted(p for p in img_root.iterdir() if p.is_dir()):
        cls = cls_dir.name
        crop, _, disease = cls.partition("___")
        for f in sorted(cls_dir.iterdir()):
            if not f.is_file():
                continue
            leaf_id, mapped = _pv_leaf_id(f.name, cls, leaf_map)
            m = re.match(r"^(.*?)\s+\d+", _pv_image_identifier(f.name))
            rows.append({
                "image_id": f"{cls}/{f.name}",
                "path": str(f),
                "labelled": True,
                "label": cls,
                "label_raw": cls,
                "crop": crop.lower(),
                "condition": disease,
                "n_labels": 1,
                "group_id": leaf_id,
                "source_code": m.group(1).lower() if m else None,
                "split_hint": "train",
                "leaf_mapped": mapped,
                "suffix": f.suffix,
            })
    df = pd.DataFrame(rows)
    out = _finish(df, key)
    out["leaf_mapped"] = df["leaf_mapped"].values
    out.attrs["leaf_map_found"] = map_path.exists()
    out.attrs["label_file_columns"] = ["<folder name = class>"]
    return out


# ------------------------------------------------------------------- COCO 2017 val (OOD)
COCO_EXTRA = ("coco_id", "license_id", "license_name", "license_url", "flickr_url", "coco_url",
              "thing_categories", "plant_things", "plant_stuff", "plant_stuff_area_frac",
              "stuff_annotations_available", "non_plant_selected", "exclusion_reason")


def coco_manifest(root: Path | None = None) -> pd.DataFrame:
    """One row per val2017 image. Crop-condition label is None: COCO is OOD-only.

    Plant filter (configs/decisions.md): an image is excluded when its official annotations
    contain any plant thing class (config.COCO_PLANT_THING_NAMES, incl. 'potted plant') or any
    vegetation / plant-food stuff class (config.COCO_PLANT_STUFF_NAMES). Category names are
    matched against the categories stored in the files, never assumed by id.
    """
    from croptrust.config import COCO_PLANT_STUFF_NAMES, COCO_PLANT_THING_NAMES

    key = "coco_val2017"
    root = Path(root or DATASETS[key].local_dir)
    inst = json.loads(_require(root / "annotations" / "instances_val2017.json", key).read_text())
    stuff_path = root / "annotations" / "stuff_val2017.json"
    stuff = json.loads(stuff_path.read_text()) if stuff_path.exists() else None

    lic = {l["id"]: l for l in inst.get("licenses", [])}
    tcat = {c["id"]: c["name"] for c in inst["categories"]}
    missing_names = [n for n in COCO_PLANT_THING_NAMES if n not in tcat.values()]
    if missing_names:
        raise ValueError(f"[{key}] plant thing classes not found in file: {missing_names}")
    things: dict[int, set] = {}
    for a in inst["annotations"]:
        things.setdefault(a["image_id"], set()).add(tcat[a["category_id"]])

    plant_stuff: dict[int, set] = {}
    plant_area: dict[int, float] = {}
    if stuff is not None:
        scat = {c["id"]: c["name"] for c in stuff["categories"]}
        miss = [n for n in COCO_PLANT_STUFF_NAMES if n not in scat.values()]
        if miss:
            raise ValueError(f"[{key}] plant stuff classes not found in file: {miss}")
        sizes = {im["id"]: im["width"] * im["height"] for im in inst["images"]}
        for a in stuff["annotations"]:
            n = scat[a["category_id"]]
            if n in COCO_PLANT_STUFF_NAMES:
                plant_stuff.setdefault(a["image_id"], set()).add(n)
                plant_area[a["image_id"]] = plant_area.get(a["image_id"], 0.0) + a["area"] / sizes[a["image_id"]]

    rows = []
    for im in sorted(inst["images"], key=lambda x: x["id"]):
        i = im["id"]
        pt = sorted(things.get(i, set()) & set(COCO_PLANT_THING_NAMES))
        ps = sorted(plant_stuff.get(i, set()))
        reasons = ([f"thing:{n}" for n in pt] + [f"stuff:{n}" for n in ps])
        l = lic.get(im.get("license"), {})
        rows.append({
            "image_id": im["file_name"], "path": str(root / "val2017" / im["file_name"]),
            "labelled": False, "label": None,
            "label_raw": "things=" + ",".join(sorted(things.get(i, set()))),
            "crop": None, "condition": None, "n_labels": 0, "split_hint": "ood_only",
            "coco_id": i, "license_id": im.get("license"), "license_name": l.get("name"),
            "license_url": l.get("url"), "flickr_url": im.get("flickr_url"), "coco_url": im.get("coco_url"),
            "thing_categories": ";".join(sorted(things.get(i, set()))),
            "plant_things": ";".join(pt), "plant_stuff": ";".join(ps),
            "plant_stuff_area_frac": round(plant_area.get(i, 0.0), 5),
            "stuff_annotations_available": stuff is not None,
            "non_plant_selected": (not reasons) and stuff is not None,
            "exclusion_reason": ";".join(reasons) if reasons else ("" if stuff is not None else "stuff annotations missing: not selectable"),
        })
    out = _finish(pd.DataFrame(rows), key, COCO_EXTRA)
    out.attrs["label_file_columns"] = ["instances_val2017.json", "stuff_val2017.json" if stuff else "(stuff file missing)"]
    out.attrs["licenses"] = {k: v.get("name") for k, v in lic.items()}
    return out


BUILDERS = {
    "cassava": cassava_manifest,
    "plant_pathology_2020": plant_pathology_manifest,
    "digigreen": digigreen_manifest,
    "plantvillage": plantvillage_manifest,
    "coco_val2017": coco_manifest,
}
