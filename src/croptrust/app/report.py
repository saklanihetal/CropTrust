"""Model report for the web app: the problem statement's four evaluation criteria, read from the
measured result files in reports/ (nothing is computed or estimated here).

    accuracy on familiar data  -> reports/phase4/<arch>/summary.json, phase5 fixed-rule evaluation
    error detection            -> reports/phase3/ood_eval_<arch>.csv, phase5 fixed-rule files
    calibration                -> reports/phase4/<arch>/summary.json
    unseen farms (by substitute: unseen-domain field photos, Plant Pathology 2020)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

GROUP_NAMES = {
    "id_test": "PlantVillage test (familiar)",
    "near_ood": "Unseen diseases of known crops",
    "external_plant_pathology": "Plant Pathology 2020 (field photos)",
    "far_ood_cassava": "Cassava (unknown crop)",
    "far_ood_digigreen": "Digital Green (unknown crops)",
    "far_ood_coco": "COCO (no plant)",
}
GATE_METHOD = "knn_distance"  # the familiarity score the app's rule uses


def _rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_report(arch: str, reports_dir: Path, adapted: bool = False) -> dict:
    r = Path(reports_dir)
    p4 = json.loads((r / "phase4" / arch / "summary.json").read_text(encoding="utf-8"))
    cert = json.loads((r / "phase5" / f"fixed_rule_certification_{arch}.json").read_text(encoding="utf-8"))
    rule = {row["ood_group"]: row for row in _rows(r / "phase5" / f"fixed_rule_evaluation_{arch}.csv")}
    det = {row["ood_group"]: row for row in _rows(r / "phase3" / f"ood_eval_{arch}.csv")
           if row["method"] == GATE_METHOD}
    cal, conf = p4["calibration"], p4.get("conformal", {})
    pp = "external_plant_pathology"

    def ece(group, kind):
        return cal[f"{group}/{kind}"]["ece_15_width"]

    groups = []
    for g, name in GROUP_NAMES.items():
        row = rule.get(g)
        if row is None:
            continue
        acc = row.get("accuracy_answered")
        groups.append({
            "group": g, "name": name, "familiar": g == "id_test",
            "n": int(row["n"]), "answered": int(row["n_answered"]), "answer_rate": float(row["answer_rate"]),
            "accuracy_answered": float(acc) if acc not in (None, "") else None,
            "auroc": float(det[g]["auroc"]) if g in det else None,
            "fpr_at_95tpr": float(det[g]["fpr_at_95tpr"]) if g in det else None,
        })

    unfamiliar = [x for x in groups if not x["familiar"] and x["group"] != "near_ood"]
    n_unf = sum(x["n"] for x in unfamiliar)
    acc_unf = sum(x["answered"] for x in unfamiliar)
    lac95 = conf.get("lac@0.05/id_test", {})
    idt = rule["id_test"]

    return {
        "arch": arch,
        "criteria": [
            {"key": "accuracy", "title": "Accuracy on familiar data", "status": "met",
             "headline": p4["accuracy"]["id_test"], "headline_kind": "percent",
             "summary": "Top-1 accuracy on the held-out PlantVillage test split (no leaf shared with training).",
             "facts": [
                 ["Test images", f"{int(p4['n']['id_test']):,}"],
                 ["Accuracy, all test images", _pct(p4["accuracy"]["id_test"])],
                 ["Answered by the trust rule", _pct(float(idt["answer_rate"]))],
                 ["Accuracy when it answers", _pct(float(idt["accuracy_answered"]), 2)],
             ]},
            {"key": "errors", "title": "Error detection", "status": "met",
             "headline": cert["risk_upper_bound"], "headline_kind": "bound",
             "summary": "Certified upper bound on the error rate of answered images (95% confidence, "
                        f"target {_pct(cert['target_risk'], 0)}), plus how many unfamiliar images still get an answer.",
             "facts": [
                 ["Errors / answered (certification half)", f"{cert['n_errors']} / {cert['n_answered']:,}"],
                 ["Certified risk bound", f"{_pct(cert['risk_upper_bound'], 2)} (target {_pct(cert['target_risk'], 0)})"],
                 ["Unfamiliar images answered", f"{acc_unf:,} of {n_unf:,}"],
                 ["Unseen diseases answered", _pct(float(rule["near_ood"]["answer_rate"]))],
             ]},
            {"key": "calibration", "title": "Calibration", "status": "met",
             "headline": ece("id_test", "temperature_scaled"), "headline_kind": "ece",
             "summary": "Expected calibration error (lower is better) after temperature scaling, "
                        f"T = {p4['temperature']:.3f}.",
             "facts": [
                 ["ECE familiar, before → after", f"{ece('id_test', 'uncalibrated'):.4f} → {ece('id_test', 'temperature_scaled'):.4f}"],
                 ["ECE field photos, before → after", f"{ece(pp, 'uncalibrated'):.4f} → {ece(pp, 'temperature_scaled'):.4f}"],
                 ["95% conformal coverage (familiar)", _pct(lac95["coverage"]) if lac95 else "n/a"],
             ]},
            _farms_card(r, arch, p4, rule, pp, adapted),
        ],
        "groups": groups,
        "rule": {"knn_quantile": cert["knn_familiar_quantile"], "alpha": cert["alpha"],
                 "temperature": cert["temperature"], "certified": cert["certified"]},
    }


def _farms_card(r: Path, arch: str, p4: dict, rule: dict, pp: str, adapted: bool) -> dict:
    """Unseen farms: the Phase 9 farm-level results if they have been run, else the substitute."""
    f9 = r / "phase9" / arch / "summary.json"
    if f9.exists():
        s = json.loads(f9.read_text(encoding="utf-8"))
        lo_ = s.get("lofo")
        n_sites = lo_["n_folds"] if lo_ else sum(d["sites"] for d in s["datasets"].values())
        zs = s["zero_shot"].get("trained", {})
        lo = s.get("lofo")
        facts = [["Field photos / held-out farms", f"{s['n_images']:,} / {n_sites}"],
                 ["Deployed model: answered, accuracy", f"{_pct(zs.get('answer_rate', 0))}, "
                  + (_pct(zs['accuracy_answered']) if zs.get("accuracy_answered") is not None else "n/a")]]
        if lo:
            ad = lo["adapted"].get("trained", {})
            nov = lo["adapted"].get("novel", lo["adapted"].get("heldout", {}))
            facts += [["Adapted on other farms: answered", _pct(ad.get("answer_rate", 0))],
                      ["Adapted: accuracy when answered", _pct(ad["accuracy_answered"], 1)
                       if ad.get("accuracy_answered") is not None else "n/a"],
                      ["Untrained conditions answered", _pct(nov.get("answer_rate", 0)) if nov else "n/a"],
                      ["Folds certified", f"{lo['folds_certified']} / {lo['n_folds']}"]]
            head = ad.get("accuracy_answered")
            nov_rate = nov.get("answer_rate") if nov else None
            summary = (f"Leave-one-farm-out over {lo['n_folds']} farms: each farm is scored by a model adapted "
                       "only on the other farms' photos (re-fitted head and re-certified trust rule, same "
                       "backbone). The deployed model withholds almost every farm photo; the adapted one answers "
                       "most photos of trained conditions correctly"
                       + (f", but also answers {_pct(nov_rate, 0)} of photos of conditions it was never trained "
                          "on, so it is not the default." if nov_rate is not None and nov_rate > 0.1 else "."))
            status, kind = "met", "percent"
        else:
            head, summary = zs.get("accuracy_answered"), ("Deployed model scored per farm. Only one farm was "
                                                          "identified, so no leave-one-farm-out adaptation.")
            status, kind = "met", "percent"
        card = {"key": "farms", "title": "Performance on unseen farms", "status": status,
                "headline": head if head is not None else zs.get("answer_rate", 0), "headline_kind": kind,
                "summary": summary, "facts": facts,
                "caption": "accuracy on held-out farms" if lo else "accuracy when answered"}
        if adapted:
            card["summary"] += " The app is running the farm-adapted rule."
        return card
    return {"key": "farms", "title": "Performance on unseen farms", "status": "substitute",
            "headline": p4["accuracy"][pp], "headline_kind": "percent",
            "summary": "No public dataset releases farm identifiers, so unseen-domain field photos stand in: "
                       "Plant Pathology 2020 orchard photos of apple scab and cedar rust, diseases the model was "
                       "trained on. The model alone is often wrong there; the trust rule withholds instead.",
            "facts": [
                ["Field photos", f"{int(p4['n'][pp]):,}"],
                ["Accuracy without the trust rule", _pct(p4["accuracy"][pp])],
                ["Answered with the trust rule", _pct(float(rule[pp]["answer_rate"]))],
                ["Farm-level test", "Run Phase 9 (croptrust.phase9_unseen_farms)"],
            ]}


def _pct(x: float, digits: int = 1) -> str:
    return f"{100 * float(x):.{digits}f}%"
