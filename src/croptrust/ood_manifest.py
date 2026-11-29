"""Phase 3: build the combined OOD-evaluation manifest.

One row per image, assigned to exactly one `ood_group`:

  id_test                    PlantVillage test split, 34 in-distribution classes
  near_ood                   PlantVillage held-out disease classes (configs/decisions.md)
  external_plant_pathology   Plant Pathology 2020, APPROVED labels only (scab, rust)
  far_ood_cassava            Cassava (no compatible label; unfamiliar crop)
  far_ood_digigreen          Digital Green (no approved label pairs yet; unfamiliar-crop OOD)
  far_ood_coco               COCO 2017 val, only images that passed the plant filter
  fit_train / fit_val / fit_calib
                             PlantVillage train/val/calib rows (not evaluation rows): fit_train
                             fits k-NN/Mahalanobis (Phase 3); fit_val fits temperature scaling
                             and fit_calib fits split conformal (Phase 4), kept separate per
                             EXPERIMENTAL_DESIGN.md section 3 so the conformal coverage
                             guarantee isn't broken by reusing data that already fit T.

Images whose correct status is undecided are excluded, not guessed at (configs/decisions.md,
EXPERIMENTAL_DESIGN.md section 4): Plant Pathology `healthy`/`multiple_diseases`, and Digital
Green images whose crop overlaps PlantVillage but whose disease label has no approved mapping
(ambiguous: could be in-distribution, counting them as OOD would distort AUROC).

`external_plant_pathology` rows carry a `translated_label` column (via the APPROVED rows of
configs/label_correspondence.csv), since their raw label (`scab`/`rust`) is not a class the
model's head was trained on -- `translated_label` is the PlantVillage class name
(`Apple___Apple_scab`/`Apple___Cedar_apple_rust`) that row corresponds to, needed to measure
accuracy/ECE/coverage on this group at all. It is None for every other row.

Never re-derives dataset roles: reuses the columns already produced by the Phase 1 audit
(reports/audit/audited_manifest.csv) and the approved correspondence files in configs/.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from croptrust.config import DATA_ROOT
from croptrust.data.unified import norm_crop
from croptrust.splits import HELD_OUT_CLASSES

# configs/label_correspondence.csv, APPROVED 2026-11-25 rows only (never the NOT APPROVED /
# N/A rows): source label -> the PlantVillage class it translates to for external evaluation.
APPROVED_PLANT_PATHOLOGY_LABELS = {
    "scab": "Apple___Apple_scab",
    "rust": "Apple___Cedar_apple_rust",
}


def _add_rel_path(df: pd.DataFrame, data_root: Path) -> pd.DataFrame:
    """Path relative to DATA_ROOT ("data/"), portable across machines: on another machine
    (e.g. Kaggle) the same relative layout just needs to be recreated under a different root."""
    def rel(p: str) -> str:
        return Path(p).resolve().relative_to(Path(data_root).resolve()).as_posix()

    df = df.copy()
    df["rel_path"] = df["path"].map(rel)
    return df


def _plantvillage_groups(manifest: pd.DataFrame, split_csv: pd.DataFrame) -> list[pd.DataFrame]:
    pv = manifest[manifest["dataset"] == "plantvillage"].copy()
    pv["uid"] = pv["dataset"] + "/" + pv["image_id"].astype(str)

    test_uids = set(split_csv.loc[split_csv["split"] == "test", "uid"])
    id_test = pv[pv["uid"].isin(test_uids)].copy()
    id_test["ood_group"] = "id_test"
    id_test["ood_label"] = 1  # 1 = in-distribution, for AUROC scoring convention

    near_ood = pv[pv["label"].isin(HELD_OUT_CLASSES) & (pv["decode_ok"] == True)].copy()  # noqa: E712
    near_ood["ood_group"] = "near_ood"
    near_ood["ood_label"] = 0

    return [id_test, near_ood]


def _plant_pathology_group(manifest: pd.DataFrame) -> pd.DataFrame:
    pp = manifest[manifest["dataset"] == "plant_pathology_2020"].copy()
    pp = pp[pp["label"].isin(APPROVED_PLANT_PATHOLOGY_LABELS) & (pp["decode_ok"] == True)]  # noqa: E712
    pp["ood_group"] = "external_plant_pathology"
    pp["ood_label"] = 0
    pp["translated_label"] = pp["label"].map(APPROVED_PLANT_PATHOLOGY_LABELS)
    return pp


def _cassava_group(manifest: pd.DataFrame) -> pd.DataFrame:
    cs = manifest[(manifest["dataset"] == "cassava") & (manifest["labelled"] == True) &  # noqa: E712
                  (manifest["decode_ok"] == True)].copy()  # noqa: E712
    cs["ood_group"] = "far_ood_cassava"
    cs["ood_label"] = 0
    return cs


def _digigreen_group(manifest: pd.DataFrame, plantvillage_crops: set[str]) -> pd.DataFrame:
    dg = manifest[(manifest["dataset"] == "digigreen") & (manifest["label"].notna()) &
                  (manifest["decode_ok"] == True)].copy()  # noqa: E712
    dg["crop_norm"] = dg["crop"].map(norm_crop)
    # Only unambiguous unfamiliar-crop images count as far-OOD. Images whose crop overlaps
    # PlantVillage have no approved label mapping yet, so their in/out-of-distribution status
    # is undecided and they are excluded (see module docstring).
    unfamiliar = dg[~dg["crop_norm"].isin(plantvillage_crops)].copy()
    unfamiliar["ood_group"] = "far_ood_digigreen"
    unfamiliar["ood_label"] = 0
    return unfamiliar


def _coco_group(manifest: pd.DataFrame) -> pd.DataFrame:
    coco = manifest[(manifest["dataset"] == "coco_val2017") &
                     (manifest["non_plant_selected"] == True) &  # noqa: E712
                     (manifest["decode_ok"] == True)].copy()  # noqa: E712
    coco["ood_group"] = "far_ood_coco"
    coco["ood_label"] = 0
    return coco


def _fit_groups(split_csv: pd.DataFrame, variant: str = "color") -> list[pd.DataFrame]:
    """PlantVillage train/val/calib rows, needed to FIT Phase 3 detectors (k-NN, Mahalanobis,
    on fit_train) and Phase 4 calibration (temperature scaling on fit_val, split conformal on
    fit_calib -- kept separate so fitting T doesn't contaminate the conformal coverage
    guarantee; see EXPERIMENTAL_DESIGN.md section 3). Not an OOD evaluation set, but carried in
    the same table for a single extraction pass."""
    out = []
    for split_name, group_name in (("train", "fit_train"), ("val", "fit_val"), ("calib", "fit_calib")):
        rows = split_csv[split_csv["split"] == split_name].copy()
        rows["dataset"] = "plantvillage"
        rows["path"] = None
        rows["rel_path"] = "plantvillage/raw/" + variant + "/" + rows["image_id"].astype(str)
        rows["crop"] = None
        rows["ood_group"] = group_name
        rows["ood_label"] = 1
        out.append(rows)
    return out


KEEP_COLUMNS = ["dataset", "image_id", "rel_path", "label", "translated_label", "crop", "ood_group", "ood_label"]


def build_ood_manifest(audited_manifest_path: Path | str, split_csv_path: Path | str,
                        data_root: Path | str = DATA_ROOT, variant: str = "color") -> tuple[pd.DataFrame, dict]:
    manifest = pd.read_csv(audited_manifest_path, low_memory=False)
    split_csv = pd.read_csv(split_csv_path)

    pv_crops = set(manifest.loc[manifest["dataset"] == "plantvillage", "crop"].map(norm_crop).dropna())

    groups = _plantvillage_groups(manifest, split_csv)
    groups.append(_plant_pathology_group(manifest))
    groups.append(_cassava_group(manifest))
    groups.append(_digigreen_group(manifest, pv_crops))
    groups.append(_coco_group(manifest))
    groups = [_add_rel_path(g, data_root) for g in groups]
    groups += _fit_groups(split_csv, variant=variant)

    out = pd.concat(groups, ignore_index=True)
    for col in KEEP_COLUMNS:
        if col not in out:
            out[col] = None
    out = out[KEEP_COLUMNS].reset_index(drop=True)

    report = {
        "counts_by_group": out["ood_group"].value_counts().to_dict(),
        "excluded_notes": [
            "Plant Pathology 'healthy' and 'multiple_diseases' excluded (unapproved / out-of-space mapping).",
            "Digital Green images whose crop overlaps PlantVillage excluded (no approved label pairs yet; "
            "status undecided, not guessed at).",
        ],
    }
    return out, report


def write_report_markdown(report: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 3 OOD evaluation manifest report",
        "",
        "| OOD group | Images |", "|---|---|",
        *[f"| {g} | {n:,} |" for g, n in report["counts_by_group"].items()],
        "",
        "## Exclusions (status undecided, left out of OOD metrics)",
        *[f"- {n}" for n in report["excluded_notes"]],
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("reports/audit/audited_manifest.csv"))
    ap.add_argument("--split-csv", type=Path, default=Path("reports/splits/plantvillage_indist_splits.csv"))
    ap.add_argument("--out-csv", type=Path, default=Path("reports/phase3/ood_manifest.csv"))
    ap.add_argument("--out-report", type=Path, default=Path("reports/phase3/ood_manifest_report.md"))
    args = ap.parse_args()

    ood_df, report = build_ood_manifest(args.manifest, args.split_csv)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    ood_df.to_csv(args.out_csv, index=False)
    write_report_markdown(report, args.out_report)
    print(f"Wrote {len(ood_df):,} rows to {args.out_csv}")
    print(f"Wrote report to {args.out_report}")
