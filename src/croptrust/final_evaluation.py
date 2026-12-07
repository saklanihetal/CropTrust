"""Final evaluation: every metric for one backbone, from the cached Phase 3 features and logits.

Recomputes everything from rows.csv / features.npy / logits.npy plus the Phase 4 temperature,
so the numbers are produced by one script and can be checked against the earlier phases:

  1. Classification on the PlantVillage test split (no abstention): accuracy, balanced accuracy,
     top-3/top-5, macro and weighted precision/recall/F1, Cohen's kappa, MCC, one-vs-rest AUROC,
     per-class report and confusion matrix. Same metrics on Plant Pathology field photos
     (scab/rust, the two classes the model was trained on).
  2. Calibration before/after temperature scaling: ECE, adaptive ECE, MCE, NLL, Brier.
  3. Error detection: AUROC of each confidence score at separating correct from wrong
     predictions, and AURC.
  4. Familiarity detection per unfamiliar set: AUROC, AUPR-in, AUPR-out, FPR@95 for MSP, energy,
     k-NN and Mahalanobis.
  5. The certified two-step rule (re-fitted exactly as Phase 5): certification, answer rate per
     set, selective accuracy / macro F1, and the withhold decision scored as a binary classifier
     (precision, recall, F1 of "withhold" against "image is unfamiliar").
  6. Conformal LAC/APS coverage and set size at alpha 0.10 and 0.05.

Usage:
    python -m croptrust.final_evaluation --arch convnext --features-dir <phase3 cache> \
        --phase4-dir reports/phase4/convnext --out-dir reports/final_eval/convnext
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics as skm

from .calibration import brier, ece, mce, nll, softmax
from .conformal import calibrate, conformal_quantile, lac_scores, lac_sets, predict_sets
from .ood_scores import KNNDistanceScorer, MahalanobisScorer, energy_score, softmax_confidence
from .phase5_fixed_rule import ALPHA, KNN_FAMILIAR_QUANTILE, SEED, _clopper_pearson_upper, _stratified_half_split
from .selective import aurc

UNFAMILIAR = ["near_ood", "external_plant_pathology", "far_ood_cassava", "far_ood_digigreen", "far_ood_coco"]
PP_MAP = {"scab": "Apple___Apple_scab", "rust": "Apple___Cedar_apple_rust"}


def _adaptive_ece(probs, labels, n_bins=15) -> float:
    conf = probs.max(1)
    correct = probs.argmax(1) == labels
    order = np.argsort(conf)
    total = 0.0
    for b in np.array_split(order, n_bins):
        if len(b):
            total += len(b) / len(conf) * abs(correct[b].mean() - conf[b].mean())
    return float(total)


def classification_metrics(probs, labels, n_classes, present_only=False) -> dict:
    pred = probs.argmax(1)
    lab_set = np.unique(labels) if present_only else np.arange(n_classes)
    p, r, f, _ = skm.precision_recall_fscore_support(labels, pred, labels=lab_set, average="macro", zero_division=0)
    pw, rw, fw, _ = skm.precision_recall_fscore_support(labels, pred, labels=lab_set, average="weighted", zero_division=0)
    top = np.argsort(-probs, 1)
    out = {
        "n": int(len(labels)),
        "accuracy": float((pred == labels).mean()),
        "balanced_accuracy": float(np.mean([(pred[labels == c] == c).mean() for c in np.unique(labels)])),
        "top3_accuracy": float((top[:, :3] == labels[:, None]).any(1).mean()),
        "top5_accuracy": float((top[:, :5] == labels[:, None]).any(1).mean()),
        "macro_precision": float(p), "macro_recall": float(r), "macro_f1": float(f),
        "weighted_precision": float(pw), "weighted_recall": float(rw), "weighted_f1": float(fw),
        "cohen_kappa": float(skm.cohen_kappa_score(labels, pred)),
        "mcc": float(skm.matthews_corrcoef(labels, pred)),
        "errors": int((pred != labels).sum()),
    }
    if not present_only:
        out["macro_ovr_auroc"] = float(skm.roc_auc_score(labels, probs, multi_class="ovr", average="macro",
                                                          labels=np.arange(n_classes)))
    return out


def ood_metrics(id_score, ood_score) -> dict:
    y = np.r_[np.ones(len(id_score)), np.zeros(len(ood_score))]
    s = np.r_[id_score, ood_score]
    thr = np.percentile(id_score, 5)  # 95% of familiar images accepted
    return {
        "auroc": float(skm.roc_auc_score(y, s)),
        "aupr_in": float(skm.average_precision_score(y, s)),
        "aupr_out": float(skm.average_precision_score(1 - y, -s)),
        "fpr_at_95tpr": float((ood_score >= thr).mean()),
    }


def run(features_dir: Path, arch: str, phase4_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(features_dir / "rows.csv", keep_default_na=False, low_memory=False)
    feats = np.load(features_dir / "features.npy")
    logits = np.load(features_dir / "logits.npy")
    T = json.loads((phase4_dir / "temperature.json").read_text())["temperature"]
    g = rows["ood_group"].to_numpy()

    train = g == "fit_train"
    classes = sorted(rows.loc[train, "label"].unique())
    c2i = {c: i for i, c in enumerate(classes)}
    K = len(classes)
    enc = lambda idx: rows.loc[idx, "label"].map(lambda s: c2i[PP_MAP.get(s, s)]).to_numpy()
    idx_of = lambda name: np.flatnonzero(g == name)

    knn = KNNDistanceScorer(k=10).fit(feats[train])
    maha = MahalanobisScorer().fit(feats[train], rows.loc[train, "label"].map(c2i).to_numpy())

    test = idx_of("id_test")
    pp = idx_of("external_plant_pathology")
    y_test, y_pp = enc(test), enc(pp)
    p_test, p_pp = softmax(logits[test], T), softmax(logits[pp], T)
    res: dict = {"arch": arch, "temperature": T, "classes": classes}

    # 1. classification
    res["classification"] = {
        "plantvillage_test": classification_metrics(p_test, y_test, K),
        "plant_pathology_field": classification_metrics(p_pp, y_pp, K, present_only=True),
    }
    pred = p_test.argmax(1)
    pr, rc, f1, sup = skm.precision_recall_fscore_support(y_test, pred, labels=np.arange(K), zero_division=0)
    pd.DataFrame({"class": classes, "precision": pr, "recall": rc, "f1": f1, "support": sup}).to_csv(
        out_dir / "per_class_test.csv", index=False)
    cm = skm.confusion_matrix(y_test, pred, labels=np.arange(K))
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(out_dir / "confusion_test.csv")
    cm_pp = skm.confusion_matrix(y_pp, p_pp.argmax(1), labels=np.arange(K))
    keep = cm_pp.sum(0) > 0
    pd.DataFrame(cm_pp[[c2i[PP_MAP['scab']], c2i[PP_MAP['rust']]]][:, keep],
                 index=["scab", "rust"], columns=np.array(classes)[keep]).to_csv(out_dir / "confusion_plant_pathology.csv")

    # 2. calibration
    cal = {}
    for name, idx, y in [("plantvillage_test", test, y_test), ("plant_pathology_field", pp, y_pp)]:
        for tag, t in [("before", 1.0), ("after", T)]:
            p = softmax(logits[idx], t)
            cal[f"{name}_{tag}"] = {"ece": float(ece(p, y)), "adaptive_ece": _adaptive_ece(p, y),
                                    "mce": float(mce(p, y)), "nll": float(nll(logits[idx], y, t)),
                                    "brier": float(brier(p, y))}
    res["calibration"] = cal

    # scores for every group
    def scores(idx):
        return {"msp": softmax_confidence(logits[idx] / T), "energy": energy_score(logits[idx]),
                "knn": knn.score(feats[idx]), "mahalanobis": maha.score(feats[idx])}

    s_test = scores(test)

    # 3. error detection (correct vs wrong)
    err = {}
    for name, idx, y, s in [("plantvillage_test", test, y_test, s_test), ("plant_pathology_field", pp, y_pp, scores(pp))]:
        correct = logits[idx].argmax(1) == y
        err[name] = {k: {"auroc_correct_vs_wrong": float(skm.roc_auc_score(correct, v)) if 0 < correct.sum() < len(correct) else None,
                         "aurc": float(aurc(v, correct))} for k, v in s.items()}
    res["error_detection"] = err

    # 4. familiarity detection
    ood = {}
    s_ood_all = {}
    for grp in UNFAMILIAR:
        s_o = scores(idx_of(grp))
        s_ood_all[grp] = s_o
        ood[grp] = {k: ood_metrics(s_test[k], s_o[k]) for k in s_test}
    res["familiarity_detection"] = ood

    # 5. certified two-step rule, fitted exactly as Phase 5
    calib = idx_of("fit_calib")
    sel_l, cert_l = _stratified_half_split(rows.loc[calib, "label"].to_numpy(), seed=SEED)
    sel, cert = calib[sel_l], calib[cert_l]
    thr = float(np.percentile(knn.score(feats[sel]), KNN_FAMILIAR_QUANTILE))
    qhat = float(conformal_quantile(lac_scores(softmax(logits[sel], T), enc(sel)), ALPHA))

    def rule(idx):
        sets = lac_sets(softmax(logits[idx], T), qhat)
        fam = knn.score(feats[idx]) >= thr
        single = sets.sum(1) == 1
        return fam & single, sets.argmax(1), fam

    a, pr_c, _ = rule(cert)
    e = int((pr_c[a] != enc(cert)[a]).sum())
    ub = _clopper_pearson_upper(e, int(a.sum()))
    res["certification"] = {"knn_threshold": thr, "qhat": qhat, "n_certification": int(len(cert)),
                            "answered": int(a.sum()), "errors": e, "risk_upper_bound": ub,
                            "target": 0.05, "certified": bool(ub <= 0.05)}

    rule_rows, trust = [], []
    a_t, pred_t, fam_t = rule(test)
    sel_pred, sel_true = pred_t[a_t], y_test[a_t]
    sp, sr, sf, _ = skm.precision_recall_fscore_support(sel_true, sel_pred, labels=np.arange(K), average="macro", zero_division=0)
    res["selective_test"] = {"answer_rate": float(a_t.mean()), "answered": int(a_t.sum()),
                             "selective_accuracy": float((sel_pred == sel_true).mean()),
                             "selective_macro_f1": float(sf), "selective_errors": int((sel_pred != sel_true).sum()),
                             "withheld_unfamiliar": int((~fam_t).sum()), "withheld_not_confident": int((fam_t & ~a_t).sum()),
                             "errors_without_rule": int((logits[test].argmax(1) != y_test).sum()),
                             "errors_caught": int(((logits[test].argmax(1) != y_test) & ~a_t).sum())}
    trust.append({"set": "id_test", "n": len(test), "answered_correct": int((a_t & (pred_t == y_test)).sum()),
                  "answered_wrong": int((a_t & (pred_t != y_test)).sum()), "withheld_unrecognised": int((~fam_t).sum()),
                  "withheld_not_confident": int((fam_t & ~a_t).sum())})
    withhold_true, withhold_pred = [np.zeros(len(test), bool)], [~a_t]
    for grp in UNFAMILIAR:
        idx = idx_of(grp)
        a_o, pred_o, fam_o = rule(idx)
        row = {"set": grp, "n": len(idx), "answered_correct": 0, "answered_wrong": int(a_o.sum()),
               "withheld_unrecognised": int((~fam_o).sum()), "withheld_not_confident": int((fam_o & ~a_o).sum())}
        if grp == "external_plant_pathology":  # trained classes: an answer can be right
            row["answered_correct"] = int((a_o & (pred_o == y_pp)).sum())
            row["answered_wrong"] = int((a_o & (pred_o != y_pp)).sum())
        trust.append(row)
        withhold_true.append(np.ones(len(idx), bool))
        withhold_pred.append(~a_o)
    trust_df = pd.DataFrame(trust)
    trust_df["answer_rate"] = (trust_df.answered_correct + trust_df.answered_wrong) / trust_df.n
    trust_df.to_csv(out_dir / "trust_outcomes.csv", index=False)
    wt, wp = np.concatenate(withhold_true), np.concatenate(withhold_pred)
    p_, r_, f_, _ = skm.precision_recall_fscore_support(wt, wp, average="binary", zero_division=0)
    tn, fp, fn, tp = skm.confusion_matrix(wt, wp, labels=[False, True]).ravel()
    res["withhold_decision"] = {"precision": float(p_), "recall": float(r_), "f1": float(f_),
                                "specificity": float(tn / (tn + fp)), "balanced_accuracy": float((r_ + tn / (tn + fp)) / 2),
                                "tp_withheld_unfamiliar": int(tp), "fn_answered_unfamiliar": int(fn),
                                "fp_withheld_familiar": int(fp), "tn_answered_familiar": int(tn)}
    # without the far-OOD bulk (Cassava dominates the pool): familiar test vs near-OOD only
    nm = np.r_[np.zeros(len(test), bool), np.ones(len(idx_of('near_ood')), bool)]
    a_n, _, _ = rule(idx_of("near_ood"))
    wp_n = np.r_[~a_t, ~a_n]
    p_, r_, f_, _ = skm.precision_recall_fscore_support(nm, wp_n, average="binary", zero_division=0)
    res["withhold_decision_near_ood"] = {"precision": float(p_), "recall": float(r_), "f1": float(f_)}

    # 6. conformal
    cal_idx = calib
    conf = {}
    pc = softmax(logits[cal_idx], T)
    for alpha in (0.10, 0.05):
        for meth in ("lac", "aps", "aps_rand"):  # aps = deterministic (Phase 4 / paper), aps_rand = Romano et al.
            q = calibrate(meth, pc, enc(cal_idx), alpha)
            sets = predict_sets(meth, p_test, q)
            size = sets.sum(1)
            conf[f"{meth}_alpha{alpha}"] = {"coverage": float(sets[np.arange(len(test)), y_test].mean()),
                                            "target": 1 - alpha, "mean_size": float(size.mean()),
                                            "singleton_rate": float((size == 1).mean())}
    res["conformal_test"] = conf

    (out_dir / "metrics.json").write_text(json.dumps(res, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arch", required=True)
    ap.add_argument("--features-dir", type=Path, required=True)
    ap.add_argument("--phase4-dir", "--calibration-dir", dest="phase4_dir", type=Path, default=None,
                    help="folder with temperature.json (default: reports/phase4/<arch>)")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.phase4_dir is None:
        a.phase4_dir = Path("reports/phase4") / a.arch
    r = run(a.features_dir, a.arch, a.phase4_dir, a.out_dir)
    print(json.dumps({k: r[k] for k in ("classification", "certification", "selective_test", "withhold_decision")}, indent=1))


if __name__ == "__main__":
    main()
