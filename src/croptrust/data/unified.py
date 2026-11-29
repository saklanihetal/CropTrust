"""Unified manifest, dataset roles and design feasibility.

Unified manifest rules
----------------------
* One row per image file across all audited datasets.
* `source_dataset` and the label exactly as published (`label_raw`) are always kept.
* Class identity is NAMESPACED: `label_key = "<dataset>::<label>"`. Two datasets never share a
  class just because their label strings look alike. Nothing is merged into artificial common
  classes.
* A cross-dataset correspondence (e.g. Plant Pathology "scab" = PlantVillage "Apple___Apple_scab")
  lives ONLY in configs/label_correspondence.csv, is marked PROPOSED, and is used only for the
  external-test accuracy-drop experiment after approval. The manifest itself does not change.
* Crop names are normalised (synonyms only, e.g. "corn_(maize)" -> "maize") solely to measure
  which crops overlap between datasets. That is a statement about plant species, not about labels.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from croptrust.config import DATA_ROOT

CROP_SYNONYMS = {
    "corn_(maize)": "maize", "corn": "maize",
    "pepper,_bell": "bell pepper", "capsicum": "bell pepper",
    "cherry_(including_sour)": "cherry",
    "brinjal": "eggplant", "aubergine": "eggplant",
}
KEEP = ["uid", "source_dataset", "image_id", "rel_path", "labelled", "label", "label_raw", "label_key",
        "crop", "crop_norm", "condition", "n_labels", "multi_label", "n_annotations", "experts_agree",
        "group_id", "split_group", "site", "decode_ok", "width", "height", "sha256", "phash", "dhash",
        "exact_dup_group", "near_dup_group", "is_redundant_copy", "usable_for_supervised",
        "allowed_use", "ood_eligible", "coco_id", "license_id", "license_name", "license_url", "flickr_url",
        "non_plant_selected", "exclusion_reason"]


def norm_crop(c) -> str | None:
    if c is None or (isinstance(c, float) and pd.isna(c)):
        return None
    c = str(c).strip().lower()
    return CROP_SYNONYMS.get(c, c.replace("_", " "))


def build_unified(audited: pd.DataFrame, data_root: Path = DATA_ROOT) -> pd.DataFrame:
    u = audited.copy()
    u["source_dataset"] = u["dataset"]
    u["uid"] = u["dataset"] + "/" + u["image_id"].astype(str)
    def rel(p):
        # relative to the data root WITHOUT resolving symlinks, so the manifest is portable
        try:
            return Path(p).relative_to(Path(data_root)).as_posix()
        except ValueError:
            return Path(p).as_posix()

    u["rel_path"] = u["path"].map(rel)
    u["label_key"] = (u["dataset"] + "::" + u["label"].astype(str)).where(u["label"].notna())
    u["crop_norm"] = u["crop"].map(norm_crop)
    u["multi_label"] = u["n_labels"].fillna(1).astype(float) > 1
    for c in ("n_annotations", "experts_agree"):
        if c not in u:
            u[c] = None
    # keep the first file of each byte-identical group, flag the others
    u["is_redundant_copy"] = u["exact_dup_group"].notna() & u.duplicated("exact_dup_group")
    u["usable_for_supervised"] = (u["labelled"].astype(bool) & u["label"].notna() &
                                  (u["decode_ok"] == True) & ~u["is_redundant_copy"])  # noqa: E712
    from croptrust.config import OOD_ONLY_DATASETS, PRIMARY_TRAINING_DATASET

    u["allowed_use"] = u["dataset"].map(
        lambda d: "primary training + in-distribution evaluation" if d == PRIMARY_TRAINING_DATASET
        else "OOD evaluation only" if d in OOD_ONLY_DATASETS
        else "external evaluation / OOD (never training)")
    u["usable_for_supervised"] &= u["dataset"].eq(PRIMARY_TRAINING_DATASET)
    for c in ("coco_id", "license_id", "license_name", "license_url", "flickr_url", "non_plant_selected", "exclusion_reason"):
        if c not in u:
            u[c] = None
    is_coco = u["dataset"].isin(OOD_ONLY_DATASETS)
    u["ood_eligible"] = (u["decode_ok"] == True) & (~is_coco | (u["non_plant_selected"] == True))  # noqa: E712
    assert u["uid"].is_unique, "uid must be unique"
    return u[KEEP]


def _norm_disease(s: str) -> str:
    import re
    s = str(s).lower().replace("_", " ")
    s = re.sub(r"\(.*?\)", " ", s)          # drop parentheticals, e.g. "(Citrus_greening)"
    return " ".join(re.sub(r"[^a-z ]+", " ", s).split())


def propose_digigreen_matches(u: pd.DataFrame) -> pd.DataFrame:
    """Candidate PlantVillage <-> Digital Green label matches. Rule: same normalised crop AND the
    normalised PlantVillage disease name equals the normalised Digital Green diagnosis. Only
    single-diagnosis, expert-agreed Digital Green images count. Output is PROPOSED; never applied."""
    pv = u[u["source_dataset"] == "plantvillage"][["label", "crop_norm", "condition"]].drop_duplicates("label")
    dg = u[(u["source_dataset"] == "digigreen") & u["label"].notna() & (u["experts_agree"] != False)]  # noqa: E712
    if dg.empty or pv.empty:
        return pd.DataFrame(columns=["digigreen_crop", "digigreen_diagnosis", "plantvillage_label", "n_images", "status"])
    pv = pv.assign(key=pv["crop_norm"] + "|" + pv["condition"].map(_norm_disease))
    dg = dg.assign(key=dg["crop_norm"] + "|" + dg["label"].map(_norm_disease))
    m = dg.merge(pv[["key", "label"]].rename(columns={"label": "plantvillage_label"}), on="key")
    out = (m.groupby(["crop_norm", "label", "plantvillage_label"]).size().reset_index(name="n_images")
           .rename(columns={"crop_norm": "digigreen_crop", "label": "digigreen_diagnosis"}))
    out["status"] = "PROPOSED (needs approval)"
    out["allowed_use_if_approved"] = "cross-dataset external evaluation only"
    return out.sort_values("n_images", ascending=False)


def comparison_table(summary: dict) -> list[dict]:
    rows = []
    for k, d in summary["datasets"].items():
        m, meta = d.get("measured"), d.get("metadata", {})
        doc = d["documented_by_publisher"]
        rows.append({
            "dataset": k,
            "status": d["status"].split(" - ")[0],
            "images": f"{m['rows']:,}" if m else f"documented: {doc.get('images') or doc.get('labelled_images') or doc.get('rows', '?')}",
            "labelled for crop condition": f"{m['single_label_images']:,}" if m else "pending",
            "classes": str(m["n_classes"]) if m else str(doc.get("classes", "pending")),
            "crops": str(m["n_crops"]) if m else str(doc.get("crops", "pending")),
            "setting": doc.get("collection", doc.get("role", ""))[:90],
            "finest location": ("none" if m and not meta.get("site_values") else
                                ("state (measured)" if meta.get("site_values") else "documented: " +
                                 ("country/state" if k == "digigreen" else "none"))),
            "farm IDs": ("NO (measured)" if m and not meta.get("farm_or_farmer_id_column_present") else
                         "YES (measured)" if m else "no (documented)"),
            "licence": d["licence"].split(".")[0][:60],
            "role": {"plantvillage": "primary training + ID test", "coco_val2017": "non-plant OOD only",
                     "plant_pathology_2020": "external eval (approved apple scab/rust) + OOD",
                     "digigreen": "external eval where labels match (pending approval) + OOD",
                     "cassava": "unfamiliar-crop OOD / dataset shift"}.get(k, ""),
        })
    return rows


def crop_overlap(u: pd.DataFrame) -> dict:
    sets = {k: set(g["crop_norm"].dropna().str.split("|").explode()) for k, g in u.groupby("source_dataset")}
    out = {}
    for a in sets:
        for b in sets:
            if a < b:
                out[f"{a} & {b}"] = sorted(sets[a] & sets[b])
    return {"crops_per_dataset": {k: sorted(v) for k, v in sets.items()}, "shared_crops": out}


def assign_roles(summary: dict, u: pd.DataFrame | None, primary: str = "plantvillage") -> dict:
    """Roles per the 2026-11-25 decisions (configs/decisions.md); availability and crop overlap measured."""
    ds = summary["datasets"]
    avail = {k for k, d in ds.items() if d["status"].startswith("AVAILABLE")}
    overlap = crop_overlap(u) if u is not None and len(u) else {"crops_per_dataset": {}}
    prim_crops = set(overlap["crops_per_dataset"].get(primary, []))
    roles = {}
    for k, d in ds.items():
        r = {"available": k in avail, "roles": [], "basis": ["measured" if d.get("measured") else
                                                             "documented by publisher; PENDING download and audit"]}
        if k == primary:
            r["roles"] = ["supervised training (in-distribution)", "familiar-image test (held-out split_groups)",
                          "calibration + conformal calibration split (held-out split_groups)",
                          "unseen-disease test (classes held out from training)"]
        elif k == "coco_val2017":
            r["roles"] = ["non-plant OOD evaluation only (images passing the plant filter)"]
        else:
            r["roles"].append(f"unseen-domain (dataset-level) OOD relative to {primary}")
            crops = set(overlap["crops_per_dataset"].get(k, []))
            if crops:
                r["unseen_crops_vs_primary"] = sorted(crops - prim_crops)
                r["shared_crops_with_primary"] = sorted(crops & prim_crops)
            if k == "plant_pathology_2020":
                r["roles"] += ["external evaluation on APPROVED pairs: scab<->Apple___Apple_scab, rust<->Apple___Cedar_apple_rust",
                               "'healthy' pairing NOT approved; 'multiple_diseases' = outside label space"]
            if k == "cassava":
                r["roles"] += ["unfamiliar-crop OOD (cassava is not a PlantVillage crop)",
                               "no label-compatible external evaluation possible"]
            if k == "digigreen":
                r["roles"] += ["external evaluation on label-compatible pairs once approved "
                               "(configs/digigreen_correspondence_candidates.csv)",
                               "unfamiliar-crop OOD for crops absent from PlantVillage",
                               "per-state breakdown (Indian states) - NOT per-farm"]
        roles[k] = r
    return roles


def feasibility(summary: dict, roles: dict) -> list[dict]:
    ds = summary["datasets"]
    have = {k for k, d in ds.items() if d["status"].startswith("AVAILABLE")}
    farm_cols = {k: d["metadata"]["farm_or_farmer_id_column_present"] for k, d in ds.items() if "metadata" in d}
    any_farm = any(farm_cols.values())
    from croptrust.config import OOD_ONLY_DATASETS
    pending_farm = [k for k in ds if k not in farm_cols and k not in OOD_ONLY_DATASETS]

    def st(ok_keys, need_all=False):
        ok = set(ok_keys) <= have if need_all else bool(set(ok_keys) & have)
        return "FEASIBLE (verified on audited data)" if ok else "FEASIBLE once downloaded (not yet verified)"

    rows = [
        {"requirement": "Transfer-learning classifier (ConvNeXt/ViT), train/val/test",
         "status": st(["plantvillage"]), "basis": "PlantVillage audited: 38 classes, 54,305 decodable images, "
         "leakage-safe split_groups. Needs a GPU for practical training time."},
        {"requirement": "Familiar images", "status": st(["plantvillage"]),
         "basis": "Held-out PlantVillage split_groups."},
        {"requirement": "Unseen disease categories", "status": st(["plantvillage"]),
         "basis": "Hold some PlantVillage classes out of training (open-set split); Plant Pathology "
                  "'multiple_diseases' as an extra probe after download."},
        {"requirement": "Unfamiliar crop types", "status": st(["cassava", "digigreen"]),
         "basis": "Cassava is not a PlantVillage crop; Digital Green crops not in PlantVillage are listed after audit."},
        {"requirement": "Images from a different dataset", "status": st(["cassava", "digigreen", "plant_pathology_2020"]),
         "basis": "Field/orchard photos vs PlantVillage lab photos (dataset-level shift)."},
        {"requirement": "External evaluation / accuracy drop on the same labels (Plant Pathology)",
         "status": st(["plant_pathology_2020"]) + "; mapping APPROVED for scab and rust only",
         "basis": "Two approved apple disease pairs; evaluation only, datasets never merged. Restricted to "
                  "images whose true label is scab or rust, so it is a 2-disease slice, not full accuracy."},
        {"requirement": "External evaluation on Digital Green",
         "status": st(["digigreen"]) + "; label pairs need approval after the audit lists them",
         "basis": "Candidates = same crop and same disease name (configs/digigreen_correspondence_candidates.csv)."},
        {"requirement": "External evaluation on Cassava", "status": "NOT POSSIBLE (no compatible labels)",
         "basis": "Cassava is not a PlantVillage crop; Cassava is used for OOD / dataset shift only."},
        {"requirement": "Non-plant images", "status": st(["coco_val2017"]),
         "basis": "COCO 2017 val, filtered with official thing + stuff annotations, plus visual inspection sample."},
        {"requirement": "Unseen farms / leave-one-farm-out / per-farm coverage gap",
         "status": ("FEASIBLE" if any_farm else
                    "NOT FEASIBLE with verified data" + (f" (still to check: {', '.join(pending_farm)})" if pending_farm else "")),
         "basis": "No farm or farmer ID column in any audited label file. Publishers of the missing datasets "
                  "document none either (Cassava: farms mentioned but no IDs released; Plant Pathology: one orchard; "
                  "Digital Green: country/state only). Filename prefixes are not used as farm IDs."},
        {"requirement": "Per-domain performance / coverage gap",
         "status": "FEASIBLE at dataset level; at Indian-state level for Digital Green (small)",
         "basis": "Domain = source dataset; Digital Green 'state' is the finest published location."},
        {"requirement": "OOD (AUROC, FPR@95TPR), calibration (ECE, NLL, Brier), conformal, selective",
         "status": st(["plantvillage"]), "basis": "Need an in-distribution calibration split (from PlantVillage) "
         "and OOD sets (other datasets). Conformal coverage is guaranteed only under exchangeability, "
         "i.e. on PlantVillage-like data, not under shift; this will be measured, not assumed."},
    ]
    return rows
