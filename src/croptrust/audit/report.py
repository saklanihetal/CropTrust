"""Render audit_summary.json as a Markdown report."""
from __future__ import annotations

from pathlib import Path


def _fmt(v):
    return f"{v:,}" if isinstance(v, int) else str(v)


def write_markdown(s: dict, out: Path) -> None:
    L = ["# Dataset Audit Report - Phase 1", "",
         f"Generated (UTC): {s['generated_utc']}  ",
         "Every number below was computed by `croptrust.audit.run` from the files on disk, except "
         "blocks labelled **documented by publisher**, which are copied from the publisher's page/paper "
         "for comparison.", ""]

    L += ["## Availability", "", "| Dataset | Status |", "|---|---|"]
    for k, d in s["datasets"].items():
        L.append(f"| {d['name']} | {d['status'].split(' - ')[0]} |")
    missing = {k: d for k, d in s["datasets"].items() if not d["status"].startswith("AVAILABLE")}
    if missing:
        L += ["", "Missing datasets were **not** replaced with any substitute data. Reasons:", ""]
        L += [f"- **{k}**: {d['status']}" for k, d in missing.items()]
        log = out.parent / "download_attempt_log.txt"
        if log.exists():
            fails = [ln.strip() for ln in log.read_text(errors="replace").splitlines()
                     if ln.strip().startswith("- ") and ("FAILED" in ln or "Error" in ln)]
            L += ["", "Most recent download attempt (`download_attempt_log.txt`, captured verbatim):", ""]
            L += [f"    {ln}" for ln in fails] or ["    (no failures recorded)"]
    L.append("")

    for k, d in s["datasets"].items():
        L += [f"## {d['name']}", "", f"Source: {d['url']}  ", f"Licence: {d['licence']}  ",
              f"Citation: {d['citation']}", ""]
        L += ["**Documented by publisher** (not measured):", ""]
        L += [f"- {kk}: {vv}" for kk, vv in d["documented_by_publisher"].items()]
        L.append("")
        if "measured" not in d:
            L += ["_Not audited: files not available._", ""]
            continue
        m, meta = d["measured"], d["metadata"]
        L += ["**Measured**", "", "| Quantity | Value |", "|---|---|"]
        for q in ("rows", "files_missing_on_disk", "unreferenced_image_files", "decode_failures",
                  "decode_warnings", "labelled_images", "unlabelled_images", "single_label_images",
                  "multi_or_unresolved_label_images", "n_classes", "imbalance_ratio_max_over_min", "n_crops"):
            v = m.get(q)
            if isinstance(v, float):
                v = f"{v:.1f}"
            L.append(f"| {q} | {_fmt(v)} |")
        L.append(f"| size on disk | {m['total_bytes'] / 1e6:,.0f} MB |")
        L.append(f"| formats | {m['formats']} |")
        L.append(f"| colour modes | {m['modes']} |")
        r = m["resolution"]
        L.append(f"| distinct resolutions | {r['distinct_sizes']:,} (most common: {'; '.join(r['most_common'])}) |")
        L.append(f"| width min/median/max | {r['width_min_median_max']} |")
        L.append(f"| height min/median/max | {r['height_min_median_max']} |")
        L.append("")
        if m["decode_failure_examples"]:
            L += ["Decode failures (first 10):", ""]
            L += [f"- `{e['image_id']}`: {e['error']}" for e in m["decode_failure_examples"]]
            L.append("")
        if d.get("class_figure"):
            L += [f"![class distribution]({d['class_figure']})", ""]
        L += ["<details><summary>Class counts</summary>", "", "| Class | Images |", "|---|---|"]
        L += [f"| {c} | {n:,} |" for c, n in m["class_counts"].items()]
        L += ["", "</details>", ""]

        L += ["**Metadata check (farm / location identifiers)**", ""]
        L.append(f"- Columns in label file: `{meta['label_file_columns']}`")
        L.append(f"- Location/farm-like columns found: `{meta['location_or_farm_like_columns'] or 'none'}`")
        L.append(f"- Farm or farmer ID column present: **{'YES' if meta['farm_or_farmer_id_column_present'] else 'NO'}**")
        if meta.get("site_values"):
            L.append(f"- Site values (finest published location): {meta['site_values']}")
        for kk in ("leaf_map_found", "images_matched_to_leaf_map", "images_unmatched_fallback_group",
                   "n_leaf_groups", "images_per_leaf_group", "leaf_groups_spanning_classes",
                   "filename_prefix_codes", "images_with_multiple_expert_annotations",
                   "multi_annotated_images_where_experts_agree", "multi_label_images",
                   "distinct_diagnosis_strings", "licence_types", "images_per_licence",
                   "stuff_annotations_available", "non_plant_selected", "excluded_for_plant_content",
                   "exclusion_reasons", "sensitivity_plant_stuff_area", "selected_by_licence"):
            if kk in meta:
                L.append(f"- {kk}: {meta[kk]}")
        L.append("")

        if "duplicates" in s:
            ex, ne = s["duplicates"]["exact"].get(k), s["duplicates"]["near"].get(k)
            L += ["**Duplicates within this dataset**", "",
                  "| | groups | images in groups | redundant copies | label conflicts | span >1 leaf id |",
                  "|---|---|---|---|---|---|"]
            for name, g in (("exact (SHA-256)", ex), (f"near (pHash and dHash <= {s['near_duplicate_phash_threshold']})", ne)):
                L.append(f"| {name} | {g['n_groups']:,} | {g['n_images_in_groups']:,} | {g['redundant_copies']:,} | "
                         f"{g['groups_with_conflicting_labels']:,} | {g['groups_spanning_leaf_ids']:,} |")
            L += ["", "Near-duplicate pairs by threshold (sensitivity analysis). 'pHash only' counts pairs whose pHash "
                  "alone is within the threshold; 'both' additionally requires the dHash to be within it.", "",
                  "| threshold | pHash only | pHash only, different labels | both | both, different labels | both, different leaf ids |",
                  "|---|---|---|---|---|---|"]
            for t, v in s["duplicates"]["near_pairs_by_threshold"][k].items():
                L.append(f"| {t} | {v['pairs']:,} | {v['pairs_with_different_labels']:,} | {v['pairs_both_hashes']:,} | "
                         f"{v['pairs_both_hashes_different_labels']:,} | {v['pairs_both_hashes_different_leaf_ids']:,} |")
            sg = s["duplicates"].get("split_groups", {}).get(k)
            if sg:
                L += ["", f"Leakage-safe split units (leaf groups + exact + near duplicates merged): "
                      f"{sg['n_split_groups']:,} groups, largest has {sg['largest_split_group']:,} images. "
                      "Column `split_group` in audited_manifest.csv; Phase 2 splits on it."]
            L.append("")

        if d.get("inspection"):
            ins = d["inspection"]
            L += ["**Visual inspection of selected non-plant images**", ""]
            if ins.get("status") == "SHEETS_READY":
                L += [f"Random sample of {ins['sample_size']} selected images (seed {ins['seed']}). Verdicts go in "
                      f"`{ins['verdict_file']}` (column `plant_visible`):", ""]
                L += [f"![sheet]({x})" for x in ins["sheets"]]
                if ins.get("verdicts"):
                    L += ["", f"Recorded verdicts: {ins['verdicts']}"]
            else:
                L.append(f"- {ins}")
            L.append("")

        L += ["**What this dataset can establish**", ""] + [f"- {x}" for x in d["can_establish"]]
        L += ["", "**What it cannot establish**", ""] + [f"- {x}" for x in d["cannot_establish"]] + [""]

    if "duplicates" in s:
        dd = s["duplicates"]
        L += ["## Cross-dataset overlap", "",
              f"Byte-identical images shared between datasets: {dd['exact_cross_dataset_groups']:,} groups", "",
              "Near-duplicate pairs across datasets (pHash and dHash both within threshold):", ""]
        for t, v in dd["cross_dataset"].items():
            L.append(f"- {t}: {v or 'none'}")
        L.append("")
        if s.get("near_duplicate_example_figure"):
            L += ["## Near-duplicate examples (for visual verification)", "",
                  "Random pairs ACCEPTED by the rule (near the threshold, different bytes) and pairs REJECTED "
                  "because only the pHash matched. Judge by eye whether the rule is sensible.", "",
                  f"![examples]({s['near_duplicate_example_figure']})", ""]

    L += _comparison(s) + _verification(s) + _unified(s) + _roles(s) + _feasibility(s)
    out.write_text("\n".join(L))


def _comparison(s: dict) -> list[str]:
    rows = s.get("comparison")
    if not rows:
        return []
    cols = list(rows[0])
    L = ["## Dataset comparison", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    L += ["| " + " | ".join(str(r[c]).replace("|", "/") for c in cols) + " |" for r in rows]
    return L + ["", "'documented' = from the publisher, not yet measured; 'measured' = computed from files.", ""]


def _verification(s: dict) -> list[str]:
    v = s.get("verification", {})
    if not v:
        return []
    L = ["## Download verification (is each file the publisher's genuine copy?)", "",
         "| Dataset | Status | Details |", "|---|---|---|"]
    for k, r in v.items():
        det = {kk: vv for kk, vv in r.items() if kk != "status"}
        L.append(f"| {k} | {r['status']} | `{det}` |")
    L += ["", "PASS = checked against the publisher's own hashes/listing. NOT_RUN = could not be "
          "checked; this is never counted as a pass.", ""]
    return L


def _unified(s: dict) -> list[str]:
    u = s.get("unified_manifest")
    if not u:
        return []
    L = ["## Unified manifest", "",
         f"`{u['file']}`: {u['rows']:,} rows, {u['distinct_label_keys']:,} distinct namespaced classes "
         "(`<dataset>::<label>`). Original labels are kept in `label` and `label_raw`; no classes were merged.", "",
         "| Dataset | rows | usable for supervised training |", "|---|---|---|"]
    for k, n in u["rows_per_dataset"].items():
        L.append(f"| {k} | {n:,} | {u['usable_for_supervised'].get(k, 0):,} |")
    L += ["", f"Byte-identical extra copies flagged (`is_redundant_copy`): {u['redundant_exact_copies_flagged']:,}",
          f"Label strings that happen to be identical across datasets (still kept separate): "
          f"{u['label_strings_shared_across_datasets'] or 'none'}", ""]
    if u.get("digigreen_candidates") is not None:
        c = u["digigreen_candidates"]
        L += ["Digital Green <-> PlantVillage label-compatible candidates (PROPOSED, not applied):", ""]
        L += ([f"- {x['digigreen_crop']} / {x['digigreen_diagnosis']} -> {x['plantvillage_label']} ({x['n_images']} images)"
               for x in c] or ["- none found by exact crop + disease-name agreement"])
        L.append("")
    co = u["crop_overlap"]
    if co.get("shared_crops"):
        L += ["Crops shared between datasets (after crop-name synonyms only):", ""]
        L += [f"- {k}: {v or 'none'}" for k, v in co["shared_crops"].items()]
        L.append("")
    return L


def _roles(s: dict) -> list[str]:
    r = s.get("roles")
    if not r:
        return []
    L = ["## Dataset roles", "", "| Dataset | Available | Roles | Basis |", "|---|---|---|---|"]
    for k, v in r.items():
        L.append(f"| {k} | {'yes' if v['available'] else 'no'} | " + "<br>".join(v["roles"]) +
                 f" | {'; '.join(v['basis'])} |")
    extra = [(k, v) for k, v in r.items() if "unseen_crops_vs_primary" in v]
    for k, v in extra:
        L += ["", f"- {k}: crops absent from the training set: {v['unseen_crops_vs_primary']}; "
                  f"shared: {v['shared_crops_with_primary']}"]
    L += ["", "Label correspondences (configs/label_correspondence.csv): Plant Pathology scab and rust <-> "
          "PlantVillage apple scab and cedar apple rust are APPROVED for external evaluation only; 'healthy' is "
          "not approved; Digital Green pairs are proposed after its audit. Datasets are never merged.", ""]
    return L


def _feasibility(s: dict) -> list[str]:
    f = s.get("feasibility")
    if not f:
        return []
    L = ["## Feasibility of the original experimental design", "", "| Requirement | Status | Basis |", "|---|---|---|"]
    L += [f"| {x['requirement']} | {x['status']} | {x['basis']} |" for x in f]
    return L + [""]
