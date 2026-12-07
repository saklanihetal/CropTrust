"""Phase 4: manifest of the PlantVillage *validation* split, in the same format as
reports/phase3/ood_manifest.csv, so croptrust.extract_features can cache its logits.

Why: docs/EXPERIMENTAL_DESIGN.md (section 3) fits the temperature on the validation split and
the conformal thresholds on the calibration split. The Phase 3 manifest has fit_calib but no
validation rows, and fitting both on fit_calib would reuse the same images, which breaks the
exchangeability that split-conformal coverage relies on. This adds the missing split
(ood_group = "fit_val") without touching the Phase 3 manifest.

Usage:
    python -m croptrust.val_manifest            # -> reports/phase4/val_manifest.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

COLUMNS = ["dataset", "image_id", "rel_path", "label", "crop", "ood_group", "ood_label"]
PV_PREFIX = "plantvillage/raw/color/"  # same prefix as the Phase 3 manifest's PlantVillage rows


def build_val_manifest(split_csv: Path) -> pd.DataFrame:
    s = pd.read_csv(split_csv)
    v = s[s["split"] == "val"].copy()
    if v.empty:
        raise ValueError(f"no rows with split == 'val' in {split_csv}")
    out = pd.DataFrame({
        "dataset": "plantvillage",
        "image_id": v["image_id"].values,
        "rel_path": PV_PREFIX + v["image_id"].astype(str).values,
        "label": v["label"].values,
        "crop": v["label"].str.split("___").str[0].str.lower().values,
        "ood_group": "fit_val",
        "ood_label": 1,
    })
    return out[COLUMNS]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-csv", type=Path, default=Path("reports/splits/plantvillage_indist_splits.csv"))
    ap.add_argument("--out", type=Path, default=Path("reports/phase4/val_manifest.csv"))
    a = ap.parse_args(argv)
    df = build_val_manifest(a.split_csv)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"Wrote {len(df):,} validation rows ({df['label'].nunique()} classes) to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
