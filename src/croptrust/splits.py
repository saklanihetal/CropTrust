"""Phase 2: leakage-safe train/val/calibration/test split for the 34 in-distribution
PlantVillage classes (configs/decisions.md, 2026-11-28 near-OOD hold-out decision).

Split unit is `split_group` (never a bare image): a group is assigned wholly to one split,
so near-duplicate or exact-duplicate copies of the same leaf can never leak across splits.

Output columns: uid, image_id, label, split_group, split. `image_id` is the PlantVillage
manifest's "<class>/<filename>" identifier; at training time the real path is
"<plantvillage_root>/raw/<variant>/<image_id>".
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

HELD_OUT_CLASSES = (
    "Apple___Black_rot",
    "Corn_(maize)___Common_rust_",
    "Grape___Esca_(Black_Measles)",
    "Tomato___Target_Spot",
)
SPLIT_FRACTIONS = {"train": 0.70, "val": 0.10, "calib": 0.10, "test": 0.10}
SPLIT_NAMES = ("train", "val", "calib", "test")


def _group_bucket(split_group: str, seed: int) -> float:
    """Deterministic pseudo-random value in [0, 1) for one split_group, stable across runs."""
    h = hashlib.sha256(f"{seed}:{split_group}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def build_indist_splits(manifest_path: Path | str, seed: int = 42) -> tuple[pd.DataFrame, dict]:
    """Returns (split_df, report_dict). Raises if required columns are missing."""
    df = pd.read_csv(manifest_path, low_memory=False)
    required = {"dataset", "image_id", "label", "split_group", "decode_ok"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"manifest is missing required columns: {missing}")

    pv = df[df["dataset"] == "plantvillage"].copy()
    total_pv = len(pv)

    exclusions = []
    bad_decode = pv["decode_ok"] != True  # noqa: E712
    exclusions.append(("decode_failed", int(bad_decode.sum())))
    pv = pv[~bad_decode]

    no_label = pv["label"].isna()
    exclusions.append(("missing_label", int(no_label.sum())))
    pv = pv[~no_label]

    held_out_mask = pv["label"].isin(HELD_OUT_CLASSES)
    exclusions.append(("held_out_near_ood_class", int(held_out_mask.sum())))
    indist = pv[~held_out_mask].copy()

    no_group = indist["split_group"].isna()
    exclusions.append(("missing_split_group", int(no_group.sum())))
    indist = indist[~no_group]

    # Assign each split_group to exactly one split, stratified per class by group count.
    group_label = indist.groupby("split_group")["label"].first()
    assignments: dict[str, str] = {}

    for label in sorted(group_label.unique()):
        groups_for_label = sorted(group_label[group_label == label].index.tolist())
        buckets = sorted(groups_for_label, key=lambda g: _group_bucket(g, seed))
        n = len(buckets)
        prev_bound = 0
        cum_frac = 0.0
        for name in SPLIT_NAMES:
            cum_frac += SPLIT_FRACTIONS[name]
            bound = n if name == SPLIT_NAMES[-1] else round(cum_frac * n)
            for g in buckets[prev_bound:bound]:
                assignments[g] = name
            prev_bound = bound

    indist["split"] = indist["split_group"].map(assignments)
    assert indist["split"].isna().sum() == 0, "every in-distribution group must get a split"

    out = indist[["dataset", "image_id", "label", "split_group", "split"]].copy()
    out["uid"] = out["dataset"] + "/" + out["image_id"].astype(str)
    out = out[["uid", "image_id", "label", "split_group", "split"]].reset_index(drop=True)

    accounted = sum(c for _, c in exclusions) + len(out)
    assert accounted == total_pv, f"image accounting mismatch: {accounted} vs {total_pv} PlantVillage rows"

    report = {
        "seed": seed,
        "total_plantvillage_rows": total_pv,
        "exclusions": exclusions,
        "in_distribution_images": len(out),
        "in_distribution_classes": sorted(out["label"].unique().tolist()),
        "n_classes": out["label"].nunique(),
        "n_split_groups": out["split_group"].nunique(),
        "per_split_image_counts": out["split"].value_counts().to_dict(),
        "per_split_group_counts": out.groupby("split")["split_group"].nunique().to_dict(),
    }
    return out, report


def write_report_markdown(report: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Phase 2 in-distribution split report",
        "",
        f"Seed: {report['seed']}",
        f"Total PlantVillage rows (all 38 classes): {report['total_plantvillage_rows']:,}",
        "",
        "## Exclusions (none silently discarded)",
        "| Reason | Count |", "|---|---|",
        *[f"| {reason} | {count:,} |" for reason, count in report["exclusions"]],
        "",
        f"## In-distribution pool: {report['n_classes']} classes, "
        f"{report['in_distribution_images']:,} images, {report['n_split_groups']:,} split_groups",
        "",
        "| Split | Images | Split groups |", "|---|---|---|",
        *[f"| {s} | {report['per_split_image_counts'].get(s, 0):,} | "
          f"{report['per_split_group_counts'].get(s, 0):,} |" for s in SPLIT_NAMES],
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("reports/audit/audited_manifest.csv"))
    ap.add_argument("--out-csv", type=Path, default=Path("reports/splits/plantvillage_indist_splits.csv"))
    ap.add_argument("--out-report", type=Path, default=Path("reports/splits/split_report.md"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    split_df, report = build_indist_splits(args.manifest, seed=args.seed)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(args.out_csv, index=False)
    write_report_markdown(report, args.out_report)
    print(f"Wrote {len(split_df):,} rows to {args.out_csv}")
    print(f"Wrote report to {args.out_report}")
