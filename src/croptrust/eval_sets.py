"""Phase 3/4: build the list of evaluation images (one CSV, one row per image per set).

Every set follows docs/EXPERIMENTAL_DESIGN.md section 4 and configs/decisions.md. Nothing is
merged across datasets; a PlantVillage class name in `pv_label` only *translates* an external
image for evaluation (approved pairs in configs/label_correspondence.csv).

| set                        | source                                         | role                                  |
|----------------------------|------------------------------------------------|---------------------------------------|
| pv_train / pv_val / pv_calib / pv_test | reports/splits/plantvillage_indist_splits.csv | in-distribution                 |
| near_ood_pv_heldout        | the 4 held-out PlantVillage classes            | near-OOD (known crop, new disease)    |
| ext_pp_apple               | Plant Pathology 2020 scab, rust (APPROVED)     | external, label-compatible (shift)    |
| far_plant_pp_multiple      | Plant Pathology 2020 multiple_diseases         | far-OOD, plant (outside label space)  |
| far_plant_cassava          | Cassava labelled train images                  | far-OOD, plant (unfamiliar crop)      |
| far_plant_digigreen        | Digital Green crops absent from PlantVillage   | far-OOD, plant (unfamiliar crop)      |
| far_nonplant_coco          | COCO val2017 images passing the plant filter   | far-OOD, non-plant                    |

Excluded on purpose (status undecided, design section 4): Plant Pathology `healthy`
(mapping NOT APPROVED) and every Digital Green image of a crop PlantVillage also has (the
candidate pairs are still PROPOSED). Each exclusion is counted in the report, never dropped
silently.

`rel_path` is relative to that dataset's own folder (config.DATASETS[key].local_dir), so the
CSV works on any machine: feature extraction is given one root folder per dataset.

Usage (on the machine that ran Phase 1, where reports/audit/audited_manifest.csv exists):
    python -m croptrust.eval_sets
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from croptrust.config import DATASETS
from croptrust.splits import HELD_OUT_CLASSES

ID_SETS = ("pv_train", "pv_val", "pv_calib", "pv_test")
OOD_SETS = ("near_ood_pv_heldout", "far_plant_pp_multiple", "far_plant_cassava",
            "far_plant_digigreen", "far_nonplant_coco")
EXTERNAL_SETS = ("ext_pp_apple",)
SET_DATASET = {
    **{s: "plantvillage" for s in ID_SETS}, "near_ood_pv_heldout": "plantvillage",
    "ext_pp_apple": "plant_pathology_2020", "far_plant_pp_multiple": "plant_pathology_2020",
    "far_plant_cassava": "cassava", "far_plant_digigreen": "digigreen",
    "far_nonplant_coco": "coco_val2017",
}
OOD_KIND = {"near_ood_pv_heldout": "near", "far_plant_pp_multiple": "far_plant",
            "far_plant_cassava": "far_plant", "far_plant_digigreen": "far_plant",
            "far_nonplant_coco": "far_nonplant"}
COLUMNS = ["set", "dataset", "rel_path", "pv_label", "source_label", "ood_kind"]


def rel_to_dataset(path: str, dataset: str) -> str:
    """Path of an image relative to its dataset folder. Works for Windows and POSIX paths
    recorded on another machine: cuts at the LAST '/<dataset folder name>/' segment."""
    p = str(path).replace("\\", "/")
    marker = f"/{DATASETS[dataset].local_dir.name}/"
    i = p.rfind(marker)
    if i < 0:
        raise ValueError(f"cannot locate '{marker}' in recorded path {path!r}")
    return p[i + len(marker):]


def approved_pairs(correspondence_csv: Path) -> dict[str, str]:
    c = pd.read_csv(correspondence_csv)
    ok = c[c["status"].astype(str).str.startswith("APPROVED")]
    return dict(zip(ok["source_label"], ok["target_label"]))


def _norm_crop(s) -> str:
    return " ".join(str(s).lower().replace("_", " ").split())


def build_eval_sets(split_csv: Path, audited_manifest: Path | None, correspondence_csv: Path,
                    audit_summary: Path) -> tuple[pd.DataFrame, dict]:
    rows: list[pd.DataFrame] = []
    report: dict = {"sets": {}, "excluded": {}, "missing_sources": []}

    # ---------------- in-distribution: the committed Phase 2 splits (unchanged)
    sp = pd.read_csv(split_csv)
    for split in ("train", "val", "calib", "test"):
        s = sp[sp["split"] == split]
        rows.append(pd.DataFrame({"set": f"pv_{split}", "dataset": "plantvillage",
                                  "rel_path": s["image_id"].values, "pv_label": s["label"].values,
                                  "source_label": s["label"].values, "ood_kind": ""}))

    if audited_manifest is None or not Path(audited_manifest).is_file():
        report["missing_sources"].append(
            "audited_manifest.csv not found: only the PlantVillage in-distribution sets were built. "
            "Run `python scripts/phase1_complete.py` (or scripts/run_audit.py) first.")
    else:
        m = pd.read_csv(audited_manifest, low_memory=False)
        m = m[m["decode_ok"] == True]  # noqa: E712  (decode failures never enter evaluation)

        def add(set_name, df, pv_label, source_label):
            ds = SET_DATASET[set_name]
            # PlantVillage keeps the "<class>/<file>" image_id used by the Phase 2 split CSV
            rel = (df["image_id"].astype(str).tolist() if ds == "plantvillage"
                   else [rel_to_dataset(p, ds) for p in df["path"]])
            rows.append(pd.DataFrame({
                "set": set_name, "dataset": ds,
                "rel_path": rel,
                "pv_label": pv_label, "source_label": source_label,
                "ood_kind": OOD_KIND.get(set_name, "")}))

        # near-OOD: held-out PlantVillage classes (never trained on, never used for selection)
        pv = m[m["dataset"] == "plantvillage"]
        h = pv[pv["label"].isin(HELD_OUT_CLASSES)]
        add("near_ood_pv_heldout", h, "", h["label"].values)

        # Plant Pathology 2020: approved pairs -> external; multiple_diseases -> far-OOD plant
        pp = m[(m["dataset"] == "plant_pathology_2020") & m["label"].notna()]
        pairs = approved_pairs(correspondence_csv)
        ext = pp[pp["label"].isin(pairs)]
        add("ext_pp_apple", ext, ext["label"].map(pairs).values, ext["label"].values)
        mult = pp[pp["label"] == "multiple_diseases"]
        add("far_plant_pp_multiple", mult, "", mult["label"].values)
        rest = pp[~pp["label"].isin(list(pairs) + ["multiple_diseases"])]
        report["excluded"]["plant_pathology_2020 (no approved mapping, e.g. healthy)"] = \
            rest["label"].value_counts().to_dict()

        # Cassava: every labelled image is an unfamiliar crop
        cv = m[(m["dataset"] == "cassava") & m["label"].notna()]
        add("far_plant_cassava", cv, "", cv["label"].values)

        # Digital Green: only crops the audit measured as absent from PlantVillage
        roles = json.loads(Path(audit_summary).read_text(encoding="utf-8"))["roles"]["digigreen"]
        unseen = {_norm_crop(c) for c in roles["unseen_crops_vs_primary"]}
        shared = {_norm_crop(c) for c in roles["shared_crops_with_primary"]}
        dg = m[m["dataset"] == "digigreen"].copy()
        dg["_crop"] = dg["crop"].map(_norm_crop)
        dgu = dg[dg["_crop"].isin(unseen)]
        add("far_plant_digigreen", dgu, "", dgu["crop"].values)
        report["excluded"]["digigreen crop shared with PlantVillage (pairs not approved)"] = \
            int(dg["_crop"].isin(shared).sum())
        report["excluded"]["digigreen crop in neither audit list"] = \
            int((~dg["_crop"].isin(unseen | shared)).sum())

        # COCO: only images passing the Phase 1 plant filter
        cc = m[(m["dataset"] == "coco_val2017") & (m["non_plant_selected"] == True)]  # noqa: E712
        add("far_nonplant_coco", cc, "", "non_plant")
        report["excluded"]["coco images with plant content (filter)"] = \
            int(((m["dataset"] == "coco_val2017") & (m["non_plant_selected"] != True)).sum())  # noqa: E712

    out = pd.concat(rows, ignore_index=True)[COLUMNS]
    out = out.drop_duplicates(subset=["set", "dataset", "rel_path"])
    report["sets"] = out["set"].value_counts().reindex(
        list(ID_SETS) + list(EXTERNAL_SETS) + list(OOD_SETS)).fillna(0).astype(int).to_dict()
    return out, report


def write_report(report: dict, path: Path) -> None:
    lines = ["# Phase 3/4 evaluation sets", "", "| Set | Images |", "|---|---|",
             *[f"| {k} | {v:,} |" for k, v in report["sets"].items()], "",
             "## Excluded on purpose (status undecided; counted, not dropped silently)", ""]
    lines += [f"- {k}: {v}" for k, v in report["excluded"].items()] or ["- none"]
    if report["missing_sources"]:
        lines += ["", "## Missing sources", *[f"- {x}" for x in report["missing_sources"]]]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-csv", type=Path, default=Path("reports/splits/plantvillage_indist_splits.csv"))
    ap.add_argument("--audited-manifest", type=Path, default=Path("reports/audit/audited_manifest.csv"))
    ap.add_argument("--correspondence", type=Path, default=Path("configs/label_correspondence.csv"))
    ap.add_argument("--audit-summary", type=Path, default=Path("reports/audit/audit_summary.json"))
    ap.add_argument("--out-csv", type=Path, default=Path("reports/phase3/eval_sets.csv"))
    ap.add_argument("--out-report", type=Path, default=Path("reports/phase3/eval_sets_report.md"))
    a = ap.parse_args(argv)
    df, rep = build_eval_sets(a.split_csv, a.audited_manifest, a.correspondence, a.audit_summary)
    a.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out_csv, index=False)
    write_report(rep, a.out_report)
    print(a.out_report.read_text(encoding="utf-8"))
    print(f"Wrote {len(df):,} rows to {a.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
