"""Phase 1 dataset audit.

Usage:  python -m croptrust.audit.run [--datasets ...] [--near-threshold 4] [--workers 2]

Outputs (reports/audit/):
  audit_report.md         human-readable report (everything in it is computed from files on disk,
                          except sections explicitly labelled "documented by publisher")
  audit_summary.json      the same numbers, machine-readable
  audited_manifest.csv    one row per image: labels, groups, integrity, hashes, duplicate groups
  near_duplicate_pairs.csv
  fig_*.png               class distributions and near-duplicate examples
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from croptrust.audit import duplicates as dup
from croptrust.audit import plots
from croptrust.audit.integrity import inspect_many
from croptrust.config import DATASETS
from croptrust.data.manifests import BUILDERS, IMG_EXT, DatasetMissing
from croptrust.data.unified import (assign_roles, build_unified, comparison_table, crop_overlap, feasibility,
                                    propose_digigreen_matches)
from croptrust.data.verify import verify_all

FARM_LIKE = re.compile(r"farm|farmer|grower|orchard|field|plot|village|district|gps|lat|lon|"
                       r"location|site|state|country|region", re.I)
THRESHOLDS = (0, 2, 4, 6, 8, 10)


def _cache_path(out_dir: Path, key: str) -> Path:
    return out_dir / "cache" / f"integrity_{key}.parquet"


def audit_files(man: pd.DataFrame, key: str, out_dir: Path, workers: int) -> pd.DataFrame:
    cache = _cache_path(out_dir, key)
    if cache.exists():
        prev = pd.read_parquet(cache)
        if set(prev["path"]) == set(man["path"]):
            print(f"  [{key}] using cached integrity results ({len(prev):,} files)")
            return man.merge(prev, on="path", how="left")
    t = time.time()
    recs = inspect_many(man["path"].tolist(), workers=workers)
    print(f"  [{key}] inspected {len(recs):,} files in {time.time() - t:.0f}s")
    cache.parent.mkdir(parents=True, exist_ok=True)
    recs.to_parquet(cache, index=False)
    return man.merge(recs, on="path", how="left")


def unreferenced_files(man: pd.DataFrame) -> list[str]:
    """Image files that sit in the dataset's image folders but appear in no label/id file."""
    dirs = {str(Path(p).parent) for p in man["path"]}
    on_disk = {str(f) for d in dirs if Path(d).is_dir() for f in Path(d).iterdir()
               if f.suffix.lower() in IMG_EXT}
    return sorted(on_disk - set(man["path"]))


def describe(df: pd.DataFrame) -> dict:
    ok = df[df["decode_ok"] == True]  # noqa: E712
    lab = df[df["labelled"] & df["label"].notna()]
    counts = lab["label"].value_counts()
    res = {
        "rows": int(len(df)),
        "files_missing_on_disk": int((~df["exists"]).sum()),
        "decode_failures": int((df["exists"] & (df["decode_ok"] != True)).sum()),  # noqa: E712
        "decode_warnings": int(df["error"].fillna("").str.startswith("warning").sum()),
        "labelled_images": int(df["labelled"].sum()),
        "unlabelled_images": int((~df["labelled"]).sum()),
        "single_label_images": int(len(lab)),
        "multi_or_unresolved_label_images": int((df["labelled"] & df["label"].isna()).sum()),
        "n_classes": int(counts.size),
        "class_counts": {k: int(v) for k, v in counts.items()},
        "imbalance_ratio_max_over_min": float(counts.max() / counts.min()) if counts.size else None,
        "formats": {str(k): int(v) for k, v in ok["format"].value_counts().items()},
        "modes": {str(k): int(v) for k, v in ok["mode"].value_counts().items()},
        "resolution": {
            "distinct_sizes": int(ok.groupby(["width", "height"]).ngroups),
            "most_common": [f"{int(w)}x{int(h)}: {int(n)}" for (w, h), n in
                            ok.groupby(["width", "height"]).size().sort_values(ascending=False).head(5).items()],
            "width_min_median_max": [int(ok["width"].min()), int(ok["width"].median()), int(ok["width"].max())] if len(ok) else None,
            "height_min_median_max": [int(ok["height"].min()), int(ok["height"].median()), int(ok["height"].max())] if len(ok) else None,
        },
        "total_bytes": int(df["bytes"].fillna(0).sum()),
        "crops": {str(k): int(v) for k, v in df["crop"].value_counts().head(15).items()},
        "n_crops": int(df["crop"].nunique()),
    }
    errs = df.loc[df["exists"] & (df["decode_ok"] != True), ["image_id", "error"]]  # noqa: E712
    res["decode_failure_examples"] = errs.head(10).to_dict("records")
    return res


def metadata_check(key: str, man: pd.DataFrame) -> dict:
    cols = list(man.attrs.get("label_file_columns", []))
    farm_like = [c for c in cols if FARM_LIKE.search(c)]
    out = {
        "label_file_columns": cols,
        "location_or_farm_like_columns": farm_like,
        "farm_or_farmer_id_column_present": any(re.search(r"farm|farmer|grower|orchard", c, re.I) for c in cols),
        "group_id_available": bool(man["group_id"].notna().any()),
        "site_values": {str(k): int(v) for k, v in man["site"].value_counts().head(20).items()} if man["site"].notna().any() else {},
    }
    if key == "plantvillage":
        out["leaf_map_found"] = bool(man.attrs.get("leaf_map_found"))
        out["images_matched_to_leaf_map"] = int(man["leaf_mapped"].sum())
        out["images_unmatched_fallback_group"] = int((~man["leaf_mapped"]).sum())
        g = man.groupby("group_id").size()
        out["n_leaf_groups"] = int(g.size)
        out["images_per_leaf_group"] = {"mean": round(float(g.mean()), 2), "max": int(g.max()),
                                        "groups_with_>1_image": int((g > 1).sum())}
        out["leaf_groups_spanning_classes"] = int((man.groupby("group_id")["label"].nunique() > 1).sum())
        sc = man["source_code"].value_counts()
        out["filename_prefix_codes"] = {"n_distinct": int(sc.size), "top": {str(k): int(v) for k, v in sc.head(10).items()}}
    if key == "coco_val2017":
        out["licence_types"] = man.attrs.get("licenses", {})
        out["images_per_licence"] = {str(k): int(v) for k, v in man["license_name"].value_counts().items()}
        out["stuff_annotations_available"] = bool(man["stuff_annotations_available"].all())
        out["non_plant_selected"] = int(man["non_plant_selected"].sum())
        out["excluded_for_plant_content"] = int((man["exclusion_reason"].fillna("") != "").sum())
        reasons = man["exclusion_reason"].fillna("").str.split(";").explode()
        out["exclusion_reasons"] = {str(k): int(v) for k, v in reasons[reasons != ""].value_counts().items()}
        frac = man["plant_stuff_area_frac"].astype(float)
        out["sensitivity_plant_stuff_area"] = {
            "any pixel (rule used)": int((frac > 0).sum()), "> 1% of image": int((frac > 0.01).sum()),
            "> 5% of image": int((frac > 0.05).sum())}
        out["selected_by_licence"] = {str(k): int(v) for k, v in
                                      man[man["non_plant_selected"]]["license_name"].value_counts().items()}
    if key == "digigreen":
        out["images_with_multiple_expert_annotations"] = int((man["n_annotations"] > 1).sum())
        multi = man[man["n_annotations"] > 1]
        out["multi_annotated_images_where_experts_agree"] = int(multi["experts_agree"].sum())
        out["multi_label_images"] = int((man["n_labels"] > 1).sum())
        out["distinct_diagnosis_strings"] = int(len({d for s in man["condition"] for d in str(s).split(";") if d}))
    return out


def can_cannot(key: str, d: dict, meta: dict) -> tuple[list[str], list[str]]:
    can, cannot = [], []
    if d["single_label_images"]:
        can.append(f"Supervised classification over {d['n_classes']} classes "
                   f"({d['single_label_images']:,} single-label images).")
    if d["unlabelled_images"]:
        cannot.append(f"{d['unlabelled_images']:,} images have no public labels (hidden competition test set): "
                      "they cannot be used for any accuracy/calibration/coverage metric.")
    if not meta["farm_or_farmer_id_column_present"]:
        cannot.append("No farm or farmer identifier exists in the released files, so leave-one-farm-out "
                      "evaluation and per-farm coverage gaps CANNOT be computed.")
    if key == "plantvillage":
        can.append("Leakage-safe splits grouped by physical leaf (leaf-map.json).")
        can.append("Familiar-domain (lab-background) test set; source dataset for cross-dataset shift tests.")
        cannot.append("Field generalisation: images are lab photographs on uniform backgrounds, so high "
                      "accuracy here does not imply field performance.")
        cannot.append("Filename prefix codes (e.g. 'rs_hl', 'uf.citrus_hlb_lab') are undocumented; they are NOT "
                      "farm IDs and must not be presented as such.")
    if key == "cassava":
        can.append("Real smartphone field photos of one crop: in-domain classification and a "
                   "dataset-level domain-shift target (lab -> field, other crops).")
        cannot.append("Farm-level generalisation: the source paper mentions ~200 farms, but no farm ID is released.")
    if key == "plant_pathology_2020":
        can.append("Apple leaves in an orchard: unseen-crop / cross-dataset shift and a "
                   "'multiple_diseases' class useful as an ambiguous-input probe.")
        cannot.append("Farm/orchard generalisation: the publisher documents a single orchard.")
    if key == "coco_val2017":
        can = [f"Non-plant OOD evaluation: {meta.get('non_plant_selected', 0):,} images pass the annotation-based "
               "plant filter (subject to visual inspection of a sample)."]
        cannot = ["Crop-condition classification or training: COCO is OOD-only by decision.",
                  "A guarantee of zero plant pixels: the filter relies on human annotations, which can miss small "
                  "plants; the visual inspection sample estimates this residual rate."]
        return can, cannot
    if key == "digigreen":
        can.append("Real farmer-submitted photos with expert labels across many crops: open-set probe "
                   "(unseen crops / unseen diagnoses) and state-level (not farm-level) per-domain breakdown.")
        cannot.append(f"Reliable per-class training: {meta.get('distinct_diagnosis_strings', '?')} diagnosis strings "
                      f"over {d['rows']:,} images means most classes have very few examples.")
        cannot.append("Farm-level analysis: only country and state are published.")
    return can, cannot


def coco_inspection_sheets(df: pd.DataFrame, out_dir: Path, n: int = 96, seed: int = 0) -> dict:
    """Random sample of SELECTED non-plant images as contact sheets + a CSV for recording the
    visual verdict (plant_visible = yes/no). Verdicts are filled in by a person, not by code."""
    sel = df[(df["non_plant_selected"] == True) & (df["decode_ok"] == True)]  # noqa: E712
    if sel.empty:
        return {"status": "NOT_RUN", "reason": "no selected images"}
    sample = sel.sample(min(n, len(sel)), random_state=seed)
    sheets = []
    for i in range(0, len(sample), 24):
        f = plots.contact_sheet(sample["path"].iloc[i:i + 24].tolist(), sample["image_id"].iloc[i:i + 24].tolist(),
                                out_dir / f"fig_coco_inspection_{i // 24 + 1}.png")
        sheets.append(f.name)
    csv = out_dir / "coco_inspection_sample.csv"
    if not csv.exists():  # never overwrite verdicts already recorded
        sample[["image_id", "coco_id", "license_name"]].assign(plant_visible="", note="").to_csv(csv, index=False)
    return {"status": "SHEETS_READY", "sample_size": int(len(sample)), "seed": seed, "sheets": sheets,
            "verdict_file": csv.name}


def run(keys: list[str], out_dir: Path, near_t: int, workers: int, n_examples: int,
        verify: bool = True, primary: str = "plantvillage") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifests, status = {}, {}
    for k in keys:
        try:
            man = BUILDERS[k]()
            manifests[k] = man
            status[k] = "AVAILABLE"
            print(f"[{k}] manifest: {len(man):,} rows")
        except DatasetMissing as e:
            status[k] = f"MISSING - {e}"
            print(f"[{k}] MISSING: {e}")

    audited = {k: audit_files(m, k, out_dir, workers) for k, m in manifests.items()}
    summary = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "near_duplicate_phash_threshold": near_t, "datasets": {}}

    for k in keys:
        info = DATASETS[k]
        entry = {"name": info.name, "url": info.url, "status": status[k], "licence": info.licence,
                 "citation": info.citation, "documented_by_publisher": info.documented}
        if k in audited:
            df = audited[k]
            entry["measured"] = describe(df)
            entry["measured"]["unreferenced_image_files"] = len(unreferenced_files(df))
            entry["metadata"] = metadata_check(k, manifests[k])
            entry["can_establish"], entry["cannot_establish"] = can_cannot(k, entry["measured"], entry["metadata"])
            if k == "coco_val2017":
                insp = coco_inspection_sheets(df, out_dir)
                entry["inspection"] = insp
            counts = df[df["labelled"] & df["label"].notna()]["label"].value_counts()
            if len(counts):
                f = plots.class_distribution(counts, f"{info.name}: class distribution", out_dir / f"fig_classes_{k}.png")
                entry["class_figure"] = f.name
        summary["datasets"][k] = entry

    if audited:
        allm = pd.concat(audited.values(), ignore_index=True)
        allm["exact_dup_group"] = dup.exact_duplicate_groups(allm)
        ok = allm.index[allm["decode_ok"] == True].to_numpy()  # noqa: E712
        h = dup.hex_to_uint64(allm.loc[ok, "phash"])
        t = time.time()
        pairs = dup.near_duplicate_pairs(h, max(THRESHOLDS))
        print(f"near-duplicate search over {len(h):,} images: {len(pairs):,} pairs <= {max(THRESHOLDS)} "
              f"in {time.time() - t:.0f}s")
        pairs_df = pd.DataFrame({"i": ok[pairs[:, 0]], "j": ok[pairs[:, 1]], "dist": pairs[:, 2]})
        for side in ("i", "j"):
            pairs_df[f"{side}_dataset"] = allm.loc[pairs_df[side], "dataset"].values
            pairs_df[f"{side}_image"] = allm.loc[pairs_df[side], "image_id"].values
            pairs_df[f"{side}_label"] = allm.loc[pairs_df[side], "label"].values
            pairs_df[f"{side}_group"] = allm.loc[pairs_df[side], "group_id"].values
        dh = dup.hex_to_uint64(allm["dhash"].fillna("0"))
        pairs_df["ddist"] = np.bitwise_count(dh[pairs_df["i"].to_numpy()] ^ dh[pairs_df["j"].to_numpy()]).astype(int)
        pairs_df["same_sha256"] = (allm.loc[pairs_df["i"], "sha256"].values == allm.loc[pairs_df["j"], "sha256"].values)

        # decision rule: BOTH hashes within threshold (pHash alone over-merges look-alike lab photos)
        sel = pairs_df[(pairs_df["dist"] <= near_t) & (pairs_df["ddist"] <= near_t)]
        # pair indices are positions in `ok`; map back from manifest row ids
        local = np.column_stack([np.searchsorted(ok, sel["i"]), np.searchsorted(ok, sel["j"]), sel["dist"]])
        labels = dup.group_pairs(len(ok), local)
        sizes = pd.Series(labels).map(pd.Series(labels).value_counts())
        allm["near_dup_group"] = None
        allm.loc[ok, "near_dup_group"] = np.where(sizes.values > 1, [f"nd{l}" for l in labels], None)

        # leakage-safe split unit: union of published leaf groups, exact duplicates and near duplicates.
        # Phase 2 must assign whole split_groups to train/val/test so no copy crosses a split.
        uf = dup.UnionFind(len(allm))
        for col in ("group_id", "exact_dup_group"):
            for idx in allm.index[allm[col].notna()].to_series().groupby(allm[col]).agg(list):
                for j in idx[1:]:
                    uf.union(idx[0], j)
        for i, j in sel[["i", "j"]].itertuples(index=False):
            uf.union(int(i), int(j))
        allm["split_group"] = [f"{allm.at[r, 'dataset']}:{r}" for r in uf.labels()]
        sizes_sg = allm.groupby("split_group").size()

        dup_summary = {"exact": {}, "near": {}, "near_pairs_by_threshold": {}, "cross_dataset": {},
                       "split_groups": {k: {"n_split_groups": int(allm[allm["dataset"] == k]["split_group"].nunique()),
                                            "largest_split_group": int(sizes_sg[allm[allm["dataset"] == k]["split_group"].unique()].max())}
                                        for k in audited}}
        for k in audited:
            sub = allm[allm["dataset"] == k]
            ex = sub.copy()
            ex["exact_dup_group"] = dup.exact_duplicate_groups(sub)
            dup_summary["exact"][k] = dup.summarise_groups(ex, "exact_dup_group")
            dup_summary["near"][k] = dup.summarise_groups(sub.assign(
                near_dup_group=sub["near_dup_group"].where(
                    sub["near_dup_group"].map(sub["near_dup_group"].value_counts()) > 1)), "near_dup_group")
            within = pairs_df[(pairs_df["i_dataset"] == k) & (pairs_df["j_dataset"] == k)]
            dup_summary["near_pairs_by_threshold"][k] = {
                f"<= {t}": {"pairs": int((within["dist"] <= t).sum()),
                            "pairs_both_hashes": int(((within["dist"] <= t) & (within["ddist"] <= t)).sum()),
                            "pairs_both_hashes_different_labels": int(((within["dist"] <= t) & (within["ddist"] <= t) &
                                                                       (within["i_label"] != within["j_label"])).sum()),
                            "pairs_both_hashes_different_leaf_ids": int(((within["dist"] <= t) & (within["ddist"] <= t) &
                                                                         within["i_group"].notna() &
                                                                         (within["i_group"] != within["j_group"])).sum()),
                            "pairs_with_different_labels": int(((within["dist"] <= t) &
                                                                (within["i_label"] != within["j_label"])).sum()),
                            "pairs_with_different_leaf_ids": int(((within["dist"] <= t) & within["i_group"].notna() &
                                                                  (within["i_group"] != within["j_group"])).sum())}
                for t in THRESHOLDS}
        cross = pairs_df[pairs_df["i_dataset"] != pairs_df["j_dataset"]]
        dup_summary["cross_dataset"] = {
            f"<= {t}": {f"{a} ~ {b}": int(n) for (a, b), n in
                        cross[(cross["dist"] <= t) & (cross["ddist"] <= t)].groupby(["i_dataset", "j_dataset"]).size().items()}
            for t in THRESHOLDS}
        dup_summary["exact_cross_dataset_groups"] = int(
            allm[allm["exact_dup_group"].notna()].groupby("exact_dup_group")["dataset"].nunique().gt(1).sum())
        summary["duplicates"] = dup_summary

        # examples for human inspection: pairs at the decision threshold and just above it
        rng = np.random.default_rng(0)
        ex_pairs = []
        accepted = (pairs_df["dist"] <= near_t) & (pairs_df["ddist"] <= near_t) & ~pairs_df["same_sha256"]
        bands = (("ACCEPTED", accepted & (pairs_df[["dist", "ddist"]].max(axis=1) >= max(near_t - 1, 0))),
                 ("REJECTED (pHash only)", (pairs_df["dist"] <= near_t) & (pairs_df["ddist"] > near_t)))
        for tag, mask in bands:
            cand = pairs_df[mask]
            for r in cand.iloc[rng.permutation(len(cand))[:n_examples]].itertuples():
                ex_pairs.append((allm.at[r.i, "path"], allm.at[r.j, "path"],
                                 f"{tag} pH={r.dist} dH={r.ddist} | {str(r.i_label)[:20]} vs {str(r.j_label)[:20]}"))
        f = plots.duplicate_examples(ex_pairs, out_dir / "fig_near_duplicate_examples.png")
        summary["near_duplicate_example_figure"] = f.name if f else None

        pairs_df.to_csv(out_dir / "near_duplicate_pairs.csv", index=False)
        allm.to_csv(out_dir / "audited_manifest.csv", index=False)

        uni = build_unified(allm)
        uni.to_csv(out_dir / "unified_manifest.csv", index=False)
        summary["unified_manifest"] = {
            "file": "unified_manifest.csv", "rows": int(len(uni)),
            "rows_per_dataset": {k: int(v) for k, v in uni["source_dataset"].value_counts().items()},
            "distinct_label_keys": int(uni["label_key"].nunique()),
            "usable_for_supervised": {k: int(v) for k, v in uni.groupby("source_dataset")["usable_for_supervised"].sum().items()},
            "redundant_exact_copies_flagged": int(uni["is_redundant_copy"].sum()),
            "label_strings_shared_across_datasets": sorted(
                set.intersection(*[set(g["label"].dropna()) for _, g in uni.groupby("source_dataset")])
                if uni["source_dataset"].nunique() > 1 else set()),
            "crop_overlap": crop_overlap(uni),
        }
        if "digigreen" in audited:
            cand = propose_digigreen_matches(uni)
            cfg = Path(__file__).resolve().parents[3] / "configs" / "digigreen_correspondence_candidates.csv"
            cand.to_csv(cfg, index=False)
            summary["unified_manifest"]["digigreen_candidates"] = cand.to_dict("records")
    else:
        uni = None

    summary["verification"] = verify_all(keys) if verify else {k: {"status": "NOT_RUN", "reason": "--no-verify"} for k in keys}
    summary["roles"] = assign_roles(summary, uni, primary)
    summary["feasibility"] = feasibility(summary, summary["roles"])
    summary["comparison"] = comparison_table(summary)

    (out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    from croptrust.audit.report import write_markdown
    write_markdown(summary, out_dir / "audit_report.md")
    print(f"wrote {out_dir / 'audit_report.md'}")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase 1 dataset audit")
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS), choices=list(DATASETS))
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[3] / "reports" / "audit")
    ap.add_argument("--near-threshold", type=int, default=4, help="pHash Hamming distance for near-duplicates")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--examples", type=int, default=4, help="example pairs per distance band in the figure")
    ap.add_argument("--no-verify", action="store_true", help="skip the publisher checksum/listing checks")
    ap.add_argument("--primary", default="plantvillage", choices=list(DATASETS),
                    help="dataset treated as in-distribution training data when assigning roles")
    a = ap.parse_args(argv)
    run(a.datasets, a.out, a.near_threshold, a.workers, a.examples, not a.no_verify, a.primary)


if __name__ == "__main__":
    main()

